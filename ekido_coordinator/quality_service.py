"""Connects the orchestrator to the verifiers, and turns signed reports into one quorum decision.

Verifiers pull work and return signed reports, so they need no inbound connection. Only allowlisted
signers count. These verifiers are permissioned and, in this prototype, team-operated. That's
disclosed in the product: it is not a decentralized verifier network.
"""

from __future__ import annotations

from collections.abc import Callable
import threading
import uuid
from time import monotonic
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_core.signing import verify_document
from .models import QualityDecision


class SavedReports:
    """Read signed evidence on demand, using the caller's connection during settlement."""

    def __init__(self, engine):
        self.engine = engine

    def for_job(self, session, job_id, hashes):
        return dict(session.execute(select(QualityDecision.checkpoint_hash, QualityDecision.reports).where(
            QualityDecision.job_id == job_id, QualityDecision.checkpoint_hash.in_(hashes))).all())

    def __getitem__(self, key):
        job_id, digest = key
        with Session(self.engine) as session:
            return self.for_job(session, job_id, [digest])[digest]


def reports_for(quality, session, job_id, hashes):
    reports = getattr(quality, "decided_reports", {})
    if isinstance(reports, SavedReports):
        return reports.for_job(session, job_id, hashes)
    return {digest: reports[job_id, digest] for digest in hashes if (job_id, digest) in reports}


class QualityTimeout(Exception):
    def __init__(self, message: str, *, unresponsive: tuple[str, ...] = ()):
        super().__init__(message)
        self.unresponsive = unresponsive


class EvaluationStopped(Exception):
    """Shutdown interrupts an asking without counting it as a failure."""


EVALUATION_CLAIM_LEASE_SECONDS = 180
PROGRESS_WINDOW = 600


@dataclass
class EvaluationTask:
    task_id: str
    job_id: str
    checkpoint_hash: str
    reference_hash: str | None
    is_final: bool
    reserve: Callable[[str, str, int], bool] | None = None
    providers: dict[str, str] = field(default_factory=dict)
    reports: list[dict] = field(default_factory=list)
    claimed_by: set[str] = field(default_factory=set)
    claimed_at: dict[str, float] = field(default_factory=dict)
    progress: dict[str, tuple[int, int]] = field(default_factory=dict)  # verifier -> (done, total), kept in memory only
    advanced: dict[str, tuple[int, float]] = field(default_factory=dict)  # highest done and when it increased
    deadline: float | None = None
    extended: bool = False
    decision: str | None = None
    done: threading.Event = field(default_factory=threading.Event)


class QuorumQuality:
    """Implements QualityLink. evaluate() blocks a worker thread until the verifiers decide."""

    def __init__(self, verifiers: set[str], quorum: int, timeout_seconds: float = 300.0, final_timeout_seconds: float | None = None, final_evaluation_max_seconds: float = 7200):
        if quorum < 1 or quorum > len(verifiers):
            raise ValueError("quorum must be between 1 and the number of verifiers")
        self.verifiers = {v.lower() for v in verifiers}
        self.quorum = quorum
        self.timeout = timeout_seconds
        # The final check scores a whole test set, on a CPU if the verifiers have no GPU, so it can be given longer than
        # the checks that recovery waits on.
        self.final_timeout = final_timeout_seconds or timeout_seconds
        self.final_max = max(self.final_timeout, final_evaluation_max_seconds)
        self.stopping = False
        self.tasks: dict[str, EvaluationTask] = {}
        self.last_poll: dict[str, float] = {}  # verifier -> when it last asked for work (monotonic); in memory, empty after a restart
        self.decided_reports: SavedReports | dict[tuple[str, str], list[dict]] = {}  # (job, checkpoint) -> signed reports.
        self.lock = threading.Lock()
        self.on_report = None  # Set by the app, to show each verifier's result on the dashboard.
        self.on_decision = None  # Persist signed evidence before making a decision visible.

    def evaluate(self, job_id: str, checkpoint_hash: str, reference_hash: str | None, *, is_final: bool, reserve: Callable[[str, str, int], bool] | None = None) -> str:
        task = EvaluationTask(uuid.uuid4().hex, job_id, checkpoint_hash, reference_hash, is_final)
        task.reserve = reserve
        timeout = self.final_timeout if is_final else self.timeout
        with self.lock:
            if is_final:
                if self.stopping:
                    raise EvaluationStopped()
                start = monotonic()
                task.deadline = start + self.final_max
            self.tasks[task.task_id] = task
        try:
            if not is_final:
                if not task.done.wait(timeout):
                    raise QualityTimeout(f"no quorum for {checkpoint_hash} within {timeout:.0f}s")
                return task.decision or "FAIL"
            wait = timeout
            while True:
                task.done.wait(wait)
                with self.lock:
                    if task.decision is not None:
                        return task.decision
                    if self.stopping:
                        raise EvaluationStopped()
                    now = monotonic()
                    wait = self._extra_wait(task, now) if not task.done.is_set() else 0
                    if wait <= 0:
                        task.done.set()  # close submissions before releasing the lock
                        reported = {r["signer"].lower() for r in task.reports}
                        # Keep responsive members of a partial quorum eligible to resend their signed result.
                        missing = tuple(pid for signer, pid in task.providers.items() if signer not in reported)
                        raise QualityTimeout(f"no quorum for {checkpoint_hash} within {max(timeout, now - start):.0f}s",
                                             unresponsive=missing)
                    task.extended = True
        finally:
            with self.lock:
                self.tasks.pop(task.task_id, None)

    def _extra_wait(self, task: EvaluationTask, now: float) -> float:
        """Only live, distinct signers can still add to the larger side of a split vote."""
        reported = {r["signer"].lower() for r in task.reports}
        pending = task.claimed_by - reported
        expires = [at + PROGRESS_WINDOW for signer, (_, at) in task.advanced.items()
                   if signer in pending and at + PROGRESS_WINDOW > now]
        needed = self.quorum - max(len(side) for side in _votes(task, self.verifiers).values())
        if len(expires) < needed:
            return 0
        return min(task.deadline, sorted(expires, reverse=True)[needed - 1]) - now

    def stop_final_checks(self) -> None:
        with self.lock:
            self.stopping = True
            for task in self.tasks.values():
                if task.is_final:
                    task.done.set()

    def claim(self, verifier: str, *, provider_id: str | None = None, device: str | None = None, free_mib: int | None = None) -> dict | None:
        """The next task this verifier hasn't taken yet. One verifier can't report twice."""
        verifier = verifier.lower()
        if verifier not in self.verifiers:
            raise PermissionError("not an allowlisted verifier")
        with self.lock:
            self.last_poll[verifier] = monotonic()
            for task in self.tasks.values():
                now = monotonic()
                claimed_at = task.claimed_at.get(verifier)
                if claimed_at is not None and verifier in task.advanced and now - task.advanced[verifier][1] < PROGRESS_WINDOW:
                    continue
                already_reported = any(str(report.get("signer", "")).lower() == verifier for report in task.reports)
                if not task.done.is_set() and not already_reported and (claimed_at is None or now - claimed_at >= EVALUATION_CLAIM_LEASE_SECONDS):
                    if task.reserve is not None:
                        # Only authenticated provider offers can open this task or obtain its job key.
                        if not provider_id or not device or not free_mib or verifier in task.claimed_by:
                            continue
                        # A split needs another independent vote, even if a quorum has already claimed.
                        pending = len(task.claimed_by) - len(task.reports)
                        best = max(len(side) for side in _votes(task, self.verifiers).values())
                        if best + pending >= self.quorum or not task.reserve(provider_id, device, free_mib):
                            continue
                        task.providers[verifier] = provider_id
                    task.claimed_by.add(verifier)
                    task.claimed_at[verifier] = now
                    return {
                        "task_id": task.task_id,
                        "job_id": task.job_id,
                        "checkpoint_hash": task.checkpoint_hash,
                        "reference_hash": task.reference_hash,
                        "is_final": task.is_final,
                        **({"verification_provider_id": provider_id} if task.reserve is not None else {}),
                    }
        return None

    def poll_status(self, within_seconds: float = 300.0) -> dict:
        """How many verifiers asked for work recently, against the quorum. Counts only, no address: for the monitor, which alerts when fewer
        than a quorum are polling. Right after a restart nobody has polled yet, which is true for a few seconds until they reconnect."""
        now = monotonic()
        with self.lock:
            recent = sum(1 for seen in self.last_poll.values() if now - seen <= within_seconds)
        return {"quorum": self.quorum, "verifiers": len(self.verifiers), "polled_recently": recent, "within_seconds": within_seconds}

    def is_working_on(self, verifier: str, job_id: str) -> bool:
        """True while this verifier holds a claimed, undecided evaluation of this job that it has not reported on yet. That is the only
        time it may be given the job's key (ticket A12): being on the allowlist alone is not enough."""
        verifier = verifier.lower()
        with self.lock:
            for task in self.tasks.values():
                if task.job_id != job_id or task.done.is_set() or verifier not in task.claimed_by:
                    continue
                if any(str(report.get("signer", "")).lower() == verifier for report in task.reports):
                    continue
                return True
        return False

    def record_progress(self, task_id: str, verifier: str, done: int, total: int) -> bool:
        """Record progress in memory for a verifier that has claimed this task and not yet reported on it."""
        verifier = verifier.lower()
        with self.lock:
            task = self.tasks.get(task_id)
            if task is None or task.done.is_set() or verifier not in task.claimed_by:
                return False
            if any(str(report.get("signer", "")).lower() == verifier for report in task.reports):
                return False
            previous = task.progress.get(verifier)
            if previous is not None and previous[1] == total and done < previous[0]:
                return True
            if task.is_final and done > task.advanced.get(verifier, (0, 0))[0]:
                task.advanced[verifier] = (done, monotonic())
            task.progress[verifier] = (done, total)
            return True

    def check_progress(self, job_id: str) -> dict[str, int] | None:
        """Slowest verifier progress for the job's current final check among claimed verifiers that have not reported."""
        with self.lock:
            for task in reversed(list(self.tasks.values())):
                if not task.is_final or task.job_id != job_id or task.done.is_set():
                    continue
                reported = {str(report.get("signer", "")).lower() for report in task.reports}
                pending = [
                    task.progress[verifier]
                    for verifier in task.claimed_by
                    if verifier not in reported and verifier in task.progress
                ]
                if not pending:
                    return None
                done, total = min(pending, key=lambda pair: (pair[0] / pair[1], pair[0] - pair[1]))
                return {"done": done, "total": total}
        return None

    def submit(self, task_id: str, report: dict) -> str | None:
        """Returns the decision if this report completed the quorum."""
        signer = str(report.get("signer", "")).lower()
        if signer not in self.verifiers:
            raise PermissionError("not an allowlisted verifier")
        if not verify_document(report, report.get("signature", ""), signer):
            raise PermissionError("report signature doesn't verify")
        with self.lock:
            task = self.tasks.get(task_id)
            if task is None or task.done.is_set():
                return None  # Already decided, or abandoned. A late report changes nothing.
            if task.deadline is not None and monotonic() >= task.deadline:
                return None
            if task.reserve is not None and signer not in task.claimed_by:
                raise PermissionError("verifier did not claim this provider evaluation")
            if report.get("checkpoint_hash") not in (task.checkpoint_hash, "0" * 64):
                raise ValueError("report is for a different checkpoint")
            if report.get("job_id") != task.job_id or report.get("reference_checkpoint_hash") != task.reference_hash or report.get("is_final") is not task.is_final:
                raise ValueError("report is for a different evaluation context")
            if any(str(existing.get("signer", "")).lower() == signer for existing in task.reports):
                raise ValueError("verifier has already submitted a report for this task")
            # A checkpoint too broken to load has no hash of its own, so the failure counts for this task.
            normalized = dict(report)
            task.reports.append(normalized)
            decision = quorum_decision_for_task(task, self.quorum, self.verifiers)
            if decision is not None:
                reports = [r for r in task.reports if r.get("verdict") == decision]
                try:
                    if self.on_decision is not None:
                        self.on_decision(task.job_id, task.checkpoint_hash, reports)
                except Exception:
                    task.reports.pop()
                    task.claimed_by.discard(signer)
                    task.claimed_at.pop(signer, None)
                    raise
                task.decision = decision
                if not isinstance(self.decided_reports, SavedReports):
                    self.decided_reports[(task.job_id, task.checkpoint_hash)] = reports
                task.done.set()
            elif task.extended and self._extra_wait(task, monotonic()) <= 0:
                task.done.set()  # a split vote can make quorum impossible before progress expires
        if self.on_report is not None:
            self.on_report(task.job_id, task.checkpoint_hash, report)
        return decision


def _votes(task: EvaluationTask, allowed: set[str]) -> dict[str, set[str]]:
    votes: dict[str, set[str]] = {"PASS": set(), "FAIL": set()}
    for report in task.reports:
        signer = str(report.get("signer", "")).lower()
        if signer not in allowed or report.get("verdict") not in votes:
            continue
        if report.get("checkpoint_hash") == "0" * 64 and report.get("verdict") != "FAIL":
            continue  # "Couldn't load it" can only ever count against a checkpoint.
        votes[report["verdict"]].add(signer)
    return votes


def quorum_decision_for_task(task: EvaluationTask, quorum: int, allowed: set[str]) -> str | None:
    votes = _votes(task, allowed)
    if len(votes["FAIL"]) >= quorum:
        return "FAIL"
    if len(votes["PASS"]) >= quorum:
        return "PASS"
    return None
