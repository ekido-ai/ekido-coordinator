"""Carries a generation job (`distill-gen/v1`) from the queue to a device, through our check, to the Platform (ticket #154).

    QUEUED -> RUNNING on one device -> CHECKING by one of our verifiers -> DONE, or FAILED (the Platform refunds in full)

- **One device, chosen by what it says it can do.** The 7B teacher needs its files and about 6 GB of GPU memory, so an agent offers this
  work itself (`--generate`). A device that is running anything else is left alone, and training leaves a generating device alone.
- **Nothing is lost with a device.** After every seed it sends all its rows so far. The next device goes on from there.
- **A device is never believed.** Its messages are signed by its enrolled key and carry the fencing token of its own try. Its rows count
  only after a verifier has run the filters again. Refused rows are dropped, and that device doesn't get the job again.
- **The Platform always hears how it ended.** The outcome is stored first and reported until the Platform has taken it.

The generation device isn't paid yet (contract, "Decided on 25 Nov"). The signing key and the hash of the accepted rows are kept, so that
it can be. The rows are customer data: never logged, and dropped when the job has ended.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy import or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ekido_core import distill_contract

from . import distillations
from .distillations import CHECKING, DONE, FAILED, QUEUED, RUNNING
from .jobs import StaleFencingToken
from .models import DistillationJob, Provider

log = logging.getLogger(__name__)

MAX_TRIES = 3
MAX_TEXT_BYTES = 1_500_000  # of the rows or the progress, in one message
MAX_REPORT_BYTES = 20_000
# The Platform gives up after 6 hours by itself, so everything here ends sooner.
WAIT_FOR_DEVICE = timedelta(hours=2)
WHOLE_JOB = timedelta(hours=5)
SILENCE = timedelta(minutes=30)  # one seed takes a few minutes, the first also loads the teacher
GONE = timedelta(minutes=2)
CHECK_AGAIN = timedelta(minutes=5)  # another verifier may take a check that got no answer
ORPHAN_WAIT = timedelta(hours=1)  # how long to keep retrying a 404 from the Platform after the outcome is known
KEEP_PROGRESS = ("DISCONNECT", "HEARTBEAT_LOST", "OOM", "PROCESS_EXIT", "START_FAILED", "STALLED")
SAME_DEVICE_AGAIN = ("DISCONNECT", "HEARTBEAT_LOST")


class Devices(Protocol):
    def is_connected(self, provider_id: str) -> bool: ...
    def offers(self, provider_id: str, template: str) -> bool: ...
    def start_run(self, provider_id: str, config: dict) -> None: ...
    def stop_run(self, provider_id: str, job_id: str, fencing_token: int) -> None: ...


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _age(moment: datetime | None) -> timedelta:
    if moment is None:
        return timedelta.max
    return _now() - (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc))


def _text(value: object, limit: int) -> str | None:
    """The value, if it is text that the database and the checkers can hold. None for anything a device made up to break them."""
    if not isinstance(value, str) or "\0" in value:
        return None
    try:
        return value if 0 < len(value.encode("utf-8")) <= limit else None
    except UnicodeEncodeError:
        return None


class Generations:
    def __init__(self, engine: Engine, devices: Devices, orchestrator, platform) -> None:
        self.engine, self.devices, self.orchestrator, self.platform = engine, devices, orchestrator, platform
        self._lock = threading.RLock()  # messages, the sweep and the verifiers arrive on different threads

    # -------------------------------------------------------------- the sweep

    def sweep(self) -> None:
        """Called every few seconds. One job's trouble never holds up the others."""
        with Session(self.engine) as session:
            open_jobs = session.scalars(select(DistillationJob.job_id).where(DistillationJob.state.in_((QUEUED, RUNNING, CHECKING)))
                                        .order_by(DistillationJob.created_at)).all()
        for job_id in open_jobs:
            try:
                self._advance(job_id)
            except Exception as exc:  # the type only: a database error can quote the customer's rows
                log.warning("generation job %s could not be moved on: %s", job_id, type(exc).__name__)

    def _advance(self, job_id: str) -> None:
        with self._lock, Session(self.engine) as session:
            row = session.get(DistillationJob, job_id)
            if row.outcome is None and _age(row.created_at) > WHOLE_JOB:
                self._end(session, row, {"failed": "it took too long"})
            elif row.outcome is None and row.state == QUEUED and _age(row.moved_at or row.created_at) > WAIT_FOR_DEVICE:
                self._end(session, row, {"failed": "no device was free to write the examples"})
            elif row.outcome is None and row.state == RUNNING:
                quiet = _age(row.moved_at)
                if quiet > SILENCE:
                    self._lost(session, row, "STALLED")
                elif quiet > GONE and not self.devices.is_connected(row.provider_id):
                    self._lost(session, row, "DISCONNECT")  # normally the gateway says so at once; after our own restart nobody does
            outcome, state = row.outcome, row.state
        if outcome is not None:
            self._report(job_id, outcome)
        elif state == QUEUED:
            self._place(job_id)

    def _report(self, job_id: str, outcome: dict) -> None:
        with Session(self.engine) as session:
            try:
                if "failed" in outcome:
                    distillations.fail(session, job_id, outcome["failed"], platform=self.platform)
                else:
                    rows = session.get(DistillationJob, job_id).rows_jsonl or ""
                    distillations.finish(session, job_id, rows_jsonl=rows, passed=outcome["passed"], reasons=outcome["reasons"], platform=self.platform)
            except distillations.PlatformRefused as exc:
                if exc.status != 404:
                    raise
                with self._lock:
                    row = session.get(DistillationJob, job_id)
                    if row is None or row.state in (DONE, FAILED):
                        return
                    if row.moved_at is None:
                        row.moved_at = _now()
                        session.commit()
                        raise
                    if _age(row.moved_at) >= ORPHAN_WAIT:
                        log.warning("generation job %s closed: not found on Platform", job_id)
                        distillations._close(row, FAILED)
                        session.commit()
                        return
                raise

    # --------------------------------------------------------------- devices

    def _place(self, job_id: str) -> None:
        with Session(self.engine) as session:
            row = session.get(DistillationJob, job_id)
            refused, busy = set(row.refused or []), self.orchestrator.busy(session, job_id)
            free = [p for p in session.scalars(select(Provider.id).order_by(Provider.name))
                    if p not in refused and p not in busy and self.devices.is_connected(p) and self.devices.offers(p, distill_contract.TEMPLATE)]
            provider_id = next((p for p in free if self.orchestrator.hold(session, p, job_id)), None)
        if provider_id is None:
            return
        try:
            with self._lock, Session(self.engine) as session:
                row = session.get(DistillationJob, job_id)
                if row.state != QUEUED or row.outcome is not None:
                    return
                row.state, row.provider_id, row.moved_at = RUNNING, provider_id, _now()
                row.fencing_token, row.tries = row.fencing_token + 1, row.tries + 1
                config = {"job_id": job_id, "attempt": row.tries, "fencing_token": row.fencing_token, "spec": row.spec, "seeds_jsonl": row.seeds_jsonl}
                if row.progress:
                    config["gen_progress"] = row.progress
                session.commit()
        finally:
            self.orchestrator.release(job_id)  # the database says it now
        log.info("generation job %s: try %s goes to device %s", job_id, config["attempt"], provider_id)
        try:
            self.devices.start_run(provider_id, config)
        except Exception as exc:
            log.warning("generation job %s could not be sent to device %s: %s", job_id, provider_id, type(exc).__name__)
            self.on_lost(job_id, config["fencing_token"], "DISCONNECT")

    def _lost(self, session: Session, row: DistillationJob, cause: str) -> None:
        """This try is over. Another device goes on, unless there have been enough."""
        provider_id, token = row.provider_id, row.fencing_token
        log.info("generation job %s: try %s on device %s ended: %s", row.job_id, row.tries, provider_id, cause)
        if cause not in SAME_DEVICE_AGAIN:
            row.refused = [*(row.refused or []), provider_id]
        if cause not in KEEP_PROGRESS:
            row.progress, row.seeds_done = None, 0
        row.state, row.provider_id, row.moved_at = QUEUED, None, _now()
        row.fencing_token += 1  # whatever that device still sends is refused from here on
        row.rows_jsonl = row.report = row.signer = row.checker = row.checked_at = None
        if row.tries >= MAX_TRIES:
            row.outcome = {"failed": f"{row.tries} devices could not finish it"}
        session.commit()
        if cause == "STALLED":
            try:
                self.devices.stop_run(provider_id, row.job_id, token)
            except Exception:
                log.info("could not reach device %s to stop its run", provider_id)

    @staticmethod
    def _end(session: Session, row: DistillationJob, outcome: dict) -> None:
        row.outcome = outcome
        row.moved_at = _now()
        row.fencing_token += 1
        session.commit()

    # ------------------------------------------------- what a device sends us

    def owns(self, job_id: str) -> bool:
        with Session(self.engine) as session:
            return session.scalar(select(DistillationJob.job_id).where(DistillationJob.job_id == job_id)) is not None

    def on_lost(self, job_id: str, fencing_token: int, cause: str) -> None:
        with self._lock, Session(self.engine) as session:
            row = session.get(DistillationJob, job_id)
            if row is not None and row.state == RUNNING and row.outcome is None and row.fencing_token == fencing_token:
                self._lost(session, row, cause)

    def on_message(self, provider_id: str, signer: str, kind: str, payload: dict, job_id: str, fencing_token: int) -> None:
        """The gateway has already checked the signature. Raises StaleFencingToken for a device this job no longer belongs to."""
        with self._lock, Session(self.engine) as session:
            row = session.get(DistillationJob, job_id)
            if row is None or row.fencing_token != fencing_token or row.provider_id != provider_id:
                raise StaleFencingToken(fencing_token, row.fencing_token if row is not None else -1)
            if row.state != RUNNING or row.outcome is not None:
                return  # its rows are being checked, so its goodbye changes nothing
            if kind == "gen.progress":
                saved, step = _text(payload.get("progress"), MAX_TEXT_BYTES), payload.get("step")
                if saved is None or type(step) is not int or not row.seeds_done < step <= row.spec["seeds"]["rows"]:
                    return
                row.progress, row.seeds_done = saved, step
            elif kind == "gen.ready":
                rows, report = _text(payload.get("rows_jsonl"), MAX_TEXT_BYTES), payload.get("report")
                if rows is None or not isinstance(report, dict) or len(json.dumps(report)) > MAX_REPORT_BYTES:
                    self._lost(session, row, "BAD_RESULT")
                    return
                row.state, row.rows_jsonl, row.report, row.signer = CHECKING, rows, report, signer
            elif kind == "run.exited":
                reason = payload.get("reason")
                self._lost(session, row, reason if reason in ("OOM", "START_FAILED", "PROCESS_EXIT") else "HEARTBEAT_LOST" if reason == "LEASE_LOST" else "ERROR")
                return
            elif kind != "run.started":
                return
            row.moved_at = _now()
            session.commit()

    # ------------------------------------------------------------- our check

    def claim_check(self, address: str) -> dict | None:
        """The oldest result without a verdict. One of our verifiers is enough: the check is plain arithmetic, the same on every machine."""
        with self._lock, Session(self.engine) as session:
            row = session.scalar(select(DistillationJob).where(
                DistillationJob.state == CHECKING, DistillationJob.outcome.is_(None),
                or_(DistillationJob.checked_at.is_(None), DistillationJob.checked_at < _now() - CHECK_AGAIN))
                .order_by(DistillationJob.created_at).limit(1))
            if row is None:
                return None
            row.checker, row.checked_at = address.lower(), _now()
            session.commit()
            return {"job_id": row.job_id, "fencing_token": row.fencing_token, "recipe_id": row.spec["recipe_id"], "rows_jsonl": row.rows_jsonl,
                    "report": row.report, "seeds_jsonl": row.seeds_jsonl, "test_input_sha256": row.spec["test_input_sha256"]}

    def checked(self, address: str, job_id: str, fencing_token: int, rows_sha256: str, passed: bool, reasons: list[str]) -> bool:
        """False when this verifier doesn't hold the check, or judged other bytes than the ones here."""
        with self._lock, Session(self.engine) as session:
            row = session.get(DistillationJob, job_id)
            if (row is None or row.state != CHECKING or row.outcome is not None or row.checker != address.lower() or row.fencing_token != fencing_token
                    or hashlib.sha256((row.rows_jsonl or "").encode("utf-8")).hexdigest() != rows_sha256):
                return False
            if passed:
                row.rows_sha256 = rows_sha256
                row.outcome = {"passed": True, "reasons": []}
                row.moved_at = _now()
                session.commit()
            elif row.tries >= MAX_TRIES:
                row.outcome = {"passed": False, "reasons": reasons[:40]}
                row.moved_at = _now()
                session.commit()
            else:
                log.warning("generation job %s: our check refused the rows of device %s: %s", job_id, row.provider_id, ", ".join(reasons[:10]))
                self._lost(session, row, "CHECK_FAILED")
            return True
