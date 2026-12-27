"""Per-job encryption keys: made with the job, released only to the device that is assigned to it (ticket A12).

A job's key is an age X25519 keypair (`ekido_core.jobkeys`). Its public half (the recipient) is stored in the clear.
Its secret half (the identity) is stored only wrapped by KMS, bound to the job id. To let a device decrypt, the
coordinator unwraps the identity in memory, encrypts it to a one-off recipient the device made for this assignment,
and sends that. The unwrapped identity is never logged, never put in an error and is dropped as soon as it is encrypted.

A release is refused (`KeyRefused`) for: a device that is not assigned to the job, a stale fencing token, an assignment
that has ended, a job that has ended, a key that was destroyed, and a recipient that is not a valid age key.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_core import jobkeys
from ekido_core.job_states import JobState
from ekido_core.jobkeys import IdentityWrapper, JobKeyError

from .models import Job, JobAssignment, JobKey

log = logging.getLogger(__name__)

LIVE_ASSIGNMENT_STATES = frozenset({"ASSIGNED", "RUNNING"})
ENDED_JOB_STATES = frozenset({JobState.SETTLED.value, JobState.FAILED.value, JobState.CANCELLED.value, JobState.REFUNDED.value})


class KeyRefused(Exception):
    """A key release was refused. `code` is a fixed, safe string; the message never contains key material."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


_wrapper: IdentityWrapper | None = None


def make_wrapper(mode: str, *, key_id: str = jobkeys.KMS_KEY_ALIAS, region: str = "ap-south-1", local_identity: str = "") -> IdentityWrapper:
    """`gcp-kms` for a server on Google Cloud (`key_id` is the key's full name), `kms` for one on AWS; `local` for tests and a
    laptop, and only with a configured identity.

    This fails closed. A wrapper whose key disappears when the process stops would make every job's data unreadable after the
    next restart, with no error until someone tries to decrypt, so there is no default and no throwaway key: an empty mode,
    `local` without `LOCAL_WRAP_IDENTITY`, or anything else is refused here, at startup."""
    if mode == "kms":
        return jobkeys.KmsWrapper.from_boto3(region_name=region, key_id=key_id)
    if mode == "gcp-kms":
        return jobkeys.GcpKmsWrapper.from_google(key_id)
    if mode == "local":
        if not local_identity:
            raise ValueError("JOB_KEY_WRAP=local needs LOCAL_WRAP_IDENTITY (an age secret key), or job keys cannot be read after a restart; use JOB_KEY_WRAP=gcp-kms or kms on a server")
        return jobkeys.LocalWrapper(local_identity)
    shown = mode if re.fullmatch(r"[A-Za-z_-]{0,12}", mode) else "<hidden: not a mode name>"  # a secret pasted into this setting must never be echoed
    raise ValueError(f"JOB_KEY_WRAP must be set to 'gcp-kms' or 'kms' (servers) or 'local' with LOCAL_WRAP_IDENTITY (tests and laptops); got {shown!r}")

def configure(wrapper: IdentityWrapper) -> None:
    global _wrapper
    _wrapper = wrapper


def get_wrapper() -> IdentityWrapper:
    """The configured wrapper. There is no lazy fallback: tests call `configure()` (tests/conftest.py does), the app does at startup."""
    if _wrapper is None:
        raise RuntimeError("job keys have no wrapper configured; call job_keys.configure() (the app does this at startup)")
    return _wrapper

def create_for_job(session: Session, job_id: str, wrapper: IdentityWrapper | None = None) -> JobKey:
    """Make and store a job's key. Called when the job is created."""
    key = jobkeys.create_job_key()
    wrapped = jobkeys.wrap_job_key(key, job_id, wrapper or get_wrapper())
    row = JobKey(job_id=job_id, recipient=key.recipient, wrapped_identity=wrapped)
    session.add(row)
    session.flush()
    return row


def release_to_device(
    session: Session, *, job_id: str, provider_id: str, fencing_token: int, agent_recipient: str, wrapper: IdentityWrapper | None = None
) -> bytes:
    """The job identity, encrypted to the device's own recipient. Raises `KeyRefused` for every case in the module doc."""
    job = session.get(Job, job_id)
    if job is None:
        raise KeyRefused("NO_JOB")
    assignment = session.scalar(select(JobAssignment).where(JobAssignment.job_id == job_id, JobAssignment.fencing_token == fencing_token))
    if assignment is None or assignment.provider_id != provider_id:
        raise KeyRefused("NOT_ASSIGNED")
    if job.fencing_token != fencing_token:
        raise KeyRefused("STALE_FENCING")
    if assignment.state not in LIVE_ASSIGNMENT_STATES:
        raise KeyRefused("ASSIGNMENT_ENDED")
    if job.state in ENDED_JOB_STATES:
        raise KeyRefused("JOB_ENDED")
    row = session.scalar(select(JobKey).where(JobKey.job_id == job_id))
    if row is None or row.destroyed_at is not None or row.wrapped_identity is None:
        raise KeyRefused("NO_KEY")
    try:
        identity = jobkeys.unwrap_job_key(row.wrapped_identity, job_id, wrapper or get_wrapper()).identity
    except JobKeyError:
        log.error("job %s: could not unwrap its key", job_id)  # fixed text: nothing about the key
        raise KeyRefused("UNWRAP_FAILED") from None
    try:
        return jobkeys.encrypt_bytes(identity.encode("ascii"), agent_recipient)
    except JobKeyError:
        raise KeyRefused("BAD_RECIPIENT") from None
    finally:
        del identity

def destroy(session: Session, job_id: str) -> bool:
    """Forget a job's identity for good ("delete my data", ticket A14): the wrapped identity is removed and the time is recorded.
    Everything encrypted to this job's key can then no longer be read by Ekido. Returns False if there was no key or it was already
    destroyed, so repeating it is safe.

    The limit that matters: this removes the key from the live database. A *backup* of the database taken earlier still holds the
    wrapped identity, and the shared KMS key (`alias/ekido-data`) can still unwrap it. Making backups unreadable too needs the
    identity wrapped under a key that belongs to the customer (or the job), with that KMS key scheduled for deletion at this point.
    """
    row = session.scalar(select(JobKey).where(JobKey.job_id == job_id))
    if row is None or row.destroyed_at is not None:
        return False
    row.wrapped_identity = None
    row.destroyed_at = datetime.now(timezone.utc)
    session.commit()
    log.info("job %s: its key was destroyed", job_id)
    return True


def release_to_verifier(session: Session, *, job_id: str, verifier_recipient: str, wrapper: IdentityWrapper | None = None) -> bytes:
    """The job identity, encrypted to a verifier's one-off recipient, so it can read the checkpoints it judges (ticket A12).

    The caller must already have checked who the verifier is (a signed session) and that it holds a claimed evaluation of this job
    (`QuorumQuality.is_working_on`). Refused like a device: no such job, an ended job, no key or a destroyed one, a bad recipient. A
    job that is VALIDATING or COMPLETED still has a key to give: verification happens before it ends.
    """
    job = session.get(Job, job_id)
    if job is None:
        raise KeyRefused("NO_JOB")
    if job.state in ENDED_JOB_STATES:
        raise KeyRefused("JOB_ENDED")
    row = session.scalar(select(JobKey).where(JobKey.job_id == job_id))
    if row is None or row.destroyed_at is not None or row.wrapped_identity is None:
        raise KeyRefused("NO_KEY")
    try:
        identity = jobkeys.unwrap_job_key(row.wrapped_identity, job_id, wrapper or get_wrapper()).identity
    except JobKeyError:
        log.error("job %s: could not unwrap its key", job_id)
        raise KeyRefused("UNWRAP_FAILED") from None
    try:
        return jobkeys.encrypt_bytes(identity.encode("ascii"), verifier_recipient)
    except JobKeyError:
        raise KeyRefused("BAD_RECIPIENT") from None
    finally:
        del identity


def open_model(session: Session, job_id: str, sealed: bytes, plaintext_sha256: str | None, wrapper: IdentityWrapper | None = None) -> bytes:
    """A finished job's encrypted weights, opened for the customer's own download. The caller must already know the job's model was accepted.

    Unlike a release, this works after the job has ended (that is when a customer downloads) and the identity never leaves this
    function. Once the key was destroyed ("delete my data") nothing can open the model: `NO_KEY`. The result must match the
    plaintext hash the provider signed in the manifest, so what the customer gets is what the verifiers judged."""
    row = session.scalar(select(JobKey).where(JobKey.job_id == job_id))
    if row is None or row.destroyed_at is not None or row.wrapped_identity is None:
        raise KeyRefused("NO_KEY")
    try:
        identity = jobkeys.unwrap_job_key(row.wrapped_identity, job_id, wrapper or get_wrapper()).identity
    except JobKeyError:
        log.error("job %s: could not unwrap its key", job_id)
        raise KeyRefused("UNWRAP_FAILED") from None
    try:
        opened = jobkeys.decrypt_bytes(sealed, identity)
    except JobKeyError:
        log.error("job %s: its key does not open the stored model", job_id)
        raise KeyRefused("DECRYPT_FAILED") from None
    finally:
        del identity
    if jobkeys.sha256_hex(opened) != plaintext_sha256:
        log.error("job %s: the opened model does not match its manifest", job_id)
        raise KeyRefused("HASH_MISMATCH")
    return opened
