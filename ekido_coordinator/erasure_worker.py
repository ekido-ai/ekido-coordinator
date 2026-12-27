"""Carries out "delete my data" for jobs listed by the Platform.

    python -m ekido_coordinator.erasure_worker --database-url ... --platform-url http://127.0.0.1:8010

Set INTERNAL_TOKEN, ARTIFACT_DIR and ARTIFACT_S3_BUCKET (empty for local storage only).
Open jobs are cancelled. Running jobs and failed deletions are retried on the next pass.
Erasure affects the live stores, not older backups (see job_keys.destroy).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ekido_core.job_states import JobState

from . import job_keys, jobs
from .artifacts import ArtifactStore, S3Blobs
from .models import Checkpoint, Job
from .retention import blob_digests
from .request_id import forward_request_id

log = logging.getLogger(__name__)


class PlatformClient(Protocol):
    """The three Platform calls the worker uses. Tests pass a fake; production passes `HttpPlatformClient`."""

    def tasks(self, limit: int = 100) -> list[dict]:
        """Pending erasure tasks: `{id, kind, ref, attempts}`."""

    def complete(self, task_id: str) -> None:
        """Report a task done."""

    def failed(self, task_id: str) -> None:
        """Report a failed attempt (counted by the Platform)."""


class HttpPlatformClient:
    """The Platform's `/internal` routes. No redirects are followed and replies are capped, so a misdirected call cannot leak the token."""

    def __init__(self, base_url: str, token: str, *, timeout: float = 15.0, opener: Callable[[urllib.request.Request, float], Any] | None = None):
        if not token:
            raise ValueError("an internal token is needed to talk to the Platform")
        self._base, self._token, self._timeout = base_url.rstrip("/"), token, timeout

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        self._open = opener or (lambda request, timeout: urllib.request.build_opener(NoRedirect).open(request, timeout=timeout))

    def _call(self, method: str, path: str) -> Any:
        request = urllib.request.Request(self._base + path, method=method, headers={"X-Internal-Token": self._token}, data=b"" if method == "POST" else None)
        forward_request_id(request)
        try:
            with self._open(request, self._timeout) as response:
                return json.loads(response.read(2_000_000) or b"null")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"the Platform answered {exc.code} to {method} {path}") from None  # the status only: never the headers

    def tasks(self, limit: int = 100) -> list[dict]:
        return self._call("GET", f"/internal/erasure/tasks?limit={int(limit)}")

    def complete(self, task_id: str) -> None:
        self._call("POST", f"/internal/erasure/tasks/{task_id}/complete")

    def failed(self, task_id: str) -> None:
        self._call("POST", f"/internal/erasure/tasks/{task_id}/failed")


def _exclusive_digests(session: Session, job: Job) -> set[str]:
    """The job's dataset and checkpoint files, without those another job also has: equal files are stored once, whoever they belong to."""
    dataset = Job.spec["dataset"]["sha256"].as_string()
    digests = set(session.scalars(select(dataset).where(Job.id == job.id, dataset.is_not(None))))
    for manifest in session.scalars(select(Checkpoint.manifest).where(Checkpoint.job_id == job.id)):
        digests.update(blob_digests(manifest))
    if not digests:
        return digests
    others = (Job.id != job.id, Job.data_erased_at.is_(None))
    digests.difference_update(session.scalars(select(dataset).where(*others, dataset.is_not(None))))
    for manifest in session.scalars(select(Checkpoint.manifest).join(Job).where(*others).execution_options(yield_per=100)):
        digests.difference_update(blob_digests(manifest))
        if not digests:
            break
    return digests


class ErasureWorker:
    def __init__(self, engine: Engine, platform: PlatformClient, store: ArtifactStore, blobs: S3Blobs | None = None):
        self.engine, self.platform = engine, platform
        self.store, self.blobs = store, blobs
        self.broken = 0  # tasks of the last pass that hit an error, unlike a job that is only still running

    def run_once(self, limit: int = 100) -> dict[str, int]:
        """One pass over the pending tasks. Returns how many were done, asked to retry, or skipped."""
        counts, self.broken = {"done": 0, "retry": 0, "skipped": 0}, 0
        for task in self.platform.tasks(limit):
            if task.get("kind") != "job_data":
                counts["skipped"] += 1
                continue
            try:
                finished = self._erase(task["ref"])
            except Exception as exc:  # one bad job must not stop the others; the Platform counts the failed attempt
                self.broken += 1
                log.error("erasure task %s failed: %s", task.get("id"), type(exc).__name__)  # its text could name a file or a customer's row
                finished = False
            if finished:
                self.platform.complete(task["id"])
                counts["done"] += 1
            else:
                self.platform.failed(task["id"])
                counts["retry"] += 1
        return counts

    def _erase(self, job_id: str) -> bool:
        """True when the job's files and key are gone (or it was never here); False when it must be asked again later. The files go first:
        after a crash at any point the next pass finds the job not yet marked, and starts over."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if job is None:
                return True
            if job.state == JobState.OPEN.value:
                jobs.transition(session, job, JobState.CANCELLED, reason="customer deleted their data", actor="erasure")
                session.commit()
            elif job.state not in job_keys.ENDED_JOB_STATES:
                return False
            # Two workers must not each leave the same file for the other job.
            if self.engine.dialect.name == "postgresql":
                session.execute(text("SELECT pg_advisory_xact_lock(hashtext('ekido.erasure'))"))
            else:
                session.execute(text("BEGIN IMMEDIATE"))
            session.refresh(job)
            if job.data_erased_at is not None:
                return True
            for digest in _exclusive_digests(session, job):
                self.store.delete(digest)
                if self.blobs is not None:
                    self.blobs.delete(digest)
            job.data_erased_at = datetime.now(timezone.utc)
            job_keys.destroy(session, job_id)
            session.commit()  # destroy does not commit if the key was already gone.
            return True

    def run_forever(self, interval_seconds: float = 300.0) -> None:
        while True:
            try:
                counts = self.run_once()
                if any(counts.values()):
                    log.info("erasure pass: %s", counts)
            except Exception:
                log.exception("erasure pass failed; will try again")  # the Platform may be down: no secret is in this message
            time.sleep(interval_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL"), help="the Coordinator's database (or set DATABASE_URL)")
    parser.add_argument("--platform-url", default=os.environ.get("PLATFORM_URL", "http://127.0.0.1:8010"))
    parser.add_argument("--interval", type=float, default=300.0)
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    args = parser.parse_args(argv)
    token = os.environ.get("INTERNAL_TOKEN", "")
    if not args.database_url or not token:
        parser.error("set DATABASE_URL (or --database-url) and INTERNAL_TOKEN in the environment")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from .main import Settings, create_engine_for

    settings = Settings()
    root = Path(settings.artifact_dir)
    if not settings.artifact_dir.strip() or "artifact_dir" not in settings.model_fields_set or not root.is_dir():
        parser.error("set ARTIFACT_DIR to the Coordinator's existing artifact directory")
    if "artifact_s3_bucket" not in settings.model_fields_set:
        parser.error("set ARTIFACT_S3_BUCKET explicitly (empty for local storage only)")
    if settings.artifact_s3_bucket and not settings.artifact_s3_region.strip():
        parser.error("set ARTIFACT_S3_REGION for the Coordinator's bucket")
    blobs = S3Blobs(settings.artifact_s3_bucket, region=settings.artifact_s3_region) if settings.artifact_s3_bucket else None
    worker = ErasureWorker(create_engine_for(args.database_url, settings), HttpPlatformClient(args.platform_url, token), ArtifactStore(root), blobs)
    if args.once:
        print(json.dumps(worker.run_once()))
        return 1 if worker.broken else 0  # the timer's run then counts as failed, and the monitor reports it
    worker.run_forever(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
