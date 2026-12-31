"""Runs a job's life: placement, failure, recovery, validation. Matches plan.md section C.

Synchronous on purpose, and meant to run in a worker thread: probes and evaluations take seconds,
and a plain sequence of steps is far easier to get right than a callback chain. Every stage commits
and emits an event as it finishes, so a coordinator restart and the dashboard both see real progress.
"""

from __future__ import annotations

import logging
import threading
from contextvars import copy_context
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, Protocol

from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ekido_core.compiler import Decision, ProbeResult, Target, build_adaptation_manifest, compile_for_target, verify_config, workload_key
from ekido_core.job_states import JobState

from . import jobs as job_service
from .events import EventBus, record_event
from .models import AdaptationManifest, Checkpoint, DashboardEventRow, DistillationJob, GpuHardware, Job, JobAssignment, JobKey, Provider, ProviderReputation, RecoveryEvent, TrainingRun, Wallet
from .quality_service import EvaluationStopped, QualityTimeout, reports_for
from .scheduler import Candidate, Requirements, rank

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 6
DEFAULT_PROBATION_STEPS = 50
DEVICE_STATES = (JobState.ASSIGNED, JobState.RUNNING, JobState.RECOVERING)


# How many times a job's final checkpoint may fail evaluation before the job is stopped, and the customer refunded, rather
# than retrained. A model below the recipe's quality bar counts too (ekido-ai/ekido-internal#182): a refund waits for the retries.
MAX_FINAL_EVALUATIONS = 3
MIN_FAILED_ASKINGS = 3  # askings without a quorum before a job past its deadline counts as stuck

# One model at a time (baseline, reference, candidate). Round weights up to GiB:
# ~0.5/1.5 billion parameters x 2 bytes (CUDA FP16) or 4 (CPU FP32),
# plus 1/2 GiB respectively for adapters, activations, generation cache and runtime.
# These are free MiB estimates. The small model retains its original unrestricted routing.
LARGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHECK_MEMORY_MIB = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"cuda": 2048, "cpu": 4096},
    LARGE_MODEL: {"cuda": 4096, "cpu": 8192},
}
NO_CHECK_DEVICE = "No other free provider with enough memory could complete the 1.5B final check."


class AgentLink(Protocol):
    """How the orchestrator reaches providers. The gateway implements it, and tests fake it. All calls block."""

    def is_connected(self, provider_id: str) -> bool:
        """True while the provider's agent holds an open connection."""

    def has_run(self, provider_id: str, job_id: str, fencing_token: int) -> bool:
        """Whether a connected agent still has this run, by what it said when it connected. True for an older agent, which doesn't say."""

    def probe(self, provider_id: str, config: dict) -> ProbeResult:
        """Runs one memory probe of this config on the provider and returns what it measured."""

    def start_run(self, provider_id: str, config: dict) -> None:
        """Raises on failure to start."""

    def stop_run(self, provider_id: str, job_id: str, fencing_token: int) -> None:
        """Asks the provider to stop the run that holds this fencing token."""


class QualityLink(Protocol):
    def evaluate(self, job_id: str, checkpoint_hash: str, reference_hash: str | None, *, is_final: bool, reserve: Callable[[str, str, int], bool] | None = None) -> str:
        """Blocks until a verifier quorum decides. Returns PASS or FAIL."""


@dataclass(frozen=True)
class Placement:
    provider_id: str
    exec_config: dict
    decision: Decision


class Orchestrator:
    def __init__(self, engine: Engine, bus: EventBus, agents: AgentLink, quality: QualityLink | None = None):
        self.engine = engine
        self.bus = bus
        self.agents = agents
        self.quality = quality
        self._evaluating: set[str] = set()  # jobs whose final check is being asked right now
        self._evaluating_lock = threading.Lock()
        self._reported_stuck: set[str] = set()  # stuck jobs already named to the operator since the last restart
        self._placing: set[str] = set()  # jobs whose first placement is running right now (probes take a while)
        self._placing_lock = threading.Lock()
        self._held: dict[str, str] = {}  # provider -> the job it was just chosen for, until the database says so
        self._seen_online: dict[str, set[str]] = {}  # waiting job -> providers that were connected at the last look
        self._interrupted: dict[str, tuple[int, str]] = {}
        self.may_retry = None  # Called with a job ID before a waiting job is started later. False: nobody is paying for it now.
        # (provider, workload key) -> what real probes found. In memory: a restart simply measures again.
        self._qualified: dict[tuple[str, str, float | None], Decision] = {}
        self._probation_done: dict[str, int] = {}  # job -> fencing token already checked.
        self._probations: dict[str, threading.Thread] = {}  # job -> its latest early check, which may still be running
        self.on_job_finished = None  # Set by the settlement service. Called with a job ID.
        # A13: when on, a run's config carries the job's public age key, so the runtime writes encrypted (GPCK/2) checkpoints. Off by default:
        # the verifier must be able to read them first, or every job would fail verification and be refunded.
        self.encrypt_checkpoints = False
        self.on_job_started = None  # Called with a job ID once placement succeeds.
        self.on_recovered = None  # Called with (job ID, attempt, adaptation manifest hash).
        self.max_job_storage_bytes: int | None = None  # Per-job checkpoint storage cap. Set from settings.

    # ------------------------------------------------------------- helpers

    def _emit(self, session: Session, event_type: str, job_id: str, data: dict) -> None:
        event = record_event(session, self.bus, event_type, job_id, data)
        session.commit()
        self.bus.publish(event)

    def emit_live(self, event_type: str, job_id: str, data: dict) -> None:
        """For high-rate events from the gateway, in their own short transaction."""
        with Session(self.engine) as session:
            self._emit(session, event_type, job_id, data)

    def _step(self, session: Session, job: Job, stage: str, detail: str, lost_steps: int | None = None, **extra) -> None:
        self._emit(session, "recovery.step", job.id, {"attempt": job.attempt, "stage": stage, "detail": detail, "lost_steps": lost_steps, "fencing_token": job.fencing_token, **extra})

    def _provider_of(self, session: Session, signer: str | None) -> str | None:
        """Which provider signed a checkpoint, for screens that show who did the work."""
        provider = job_service.providers_by_signer(session).get((signer or "").lower())
        return provider.id if provider else None

    def _move(self, session: Session, job: Job, target: JobState, reason: str) -> None:
        previous = job.state
        job_service.transition(session, job, target, reason=reason, actor="orchestrator")
        self._emit(session, "job.state_changed", job.id, {"from": previous, "to": target.value, "reason": reason})

    def _targets(self, session: Session, exclude: set[str]) -> list[tuple[Provider, Target]]:
        result = []
        for provider in session.scalars(select(Provider).order_by(Provider.name)):
            if provider.id in exclude:
                continue
            gpu = session.get(GpuHardware, provider.physical_gpu_id) if provider.physical_gpu_id else None
            capacity = provider.capacity_mib or (gpu.vram_mib if gpu else None)
            result.append(
                (
                    provider,
                    Target(
                        provider_id=provider.id,
                        online=self.agents.is_connected(provider.id),
                        capacity_mib=float(capacity) if capacity else None,
                        free_mib=None,
                        compute_cap=gpu.compute_cap if gpu else None,
                    ),
                )
            )
        return result

    def busy(self, session: Session, job_id: str | None = None) -> set[str]:
        """Devices at work on another job. A device runs one thing: starting a second job there stops the first customer's run."""
        with self._placing_lock:
            held = {provider_id for provider_id, holder in self._held.items() if holder != job_id}
        rows = session.scalars(select(JobAssignment.provider_id).join(Job, Job.id == JobAssignment.job_id).where(
            JobAssignment.fencing_token == Job.fencing_token, Job.state.in_(DEVICE_STATES), Job.id != job_id))
        generating = session.scalars(select(DistillationJob.provider_id).where(DistillationJob.state == "RUNNING", DistillationJob.job_id != job_id))
        return held | set(rows) | set(generating)

    def hold(self, session: Session, provider_id: str, job_id: str) -> bool:
        """Keeps the device for this job until `release`. False when another job got it first."""
        with self._placing_lock:
            if self._held.setdefault(provider_id, job_id) != job_id:
                return False
        if provider_id not in self.busy(session, job_id):
            return True
        self.release(job_id)
        return False

    def release(self, job_id: str) -> None:
        with self._placing_lock:
            self._held = {provider_id: holder for provider_id, holder in self._held.items() if holder != job_id}

    @staticmethod
    def _busy_decision(target: Target) -> Decision:
        return Decision(target.provider_id, approved=False, capacity_mib=target.capacity_mib, code="BUSY", reason="Running another job")

    def _excluded(self, session: Session, job: Job) -> set[str]:
        """Providers that already failed or were rejected on this job don't get it again."""
        rows = session.scalars(select(JobAssignment).where(JobAssignment.job_id == job.id, JobAssignment.state.in_(("FAILED", "REJECTED"))))
        return {row.provider_id for row in rows}

    def _seconds_left(self, job: Job) -> float:
        deadline = job.deadline if job.deadline.tzinfo else job.deadline.replace(tzinfo=timezone.utc)
        return (deadline - datetime.now(timezone.utc)).total_seconds()

    def _make_probe(self, spec: dict):
        # Padding is fixed-length, so memory per example doesn't depend on which examples are used.
        # A small subset gives the same peak memory, without tokenizing the whole dataset for each probe.
        probe_spec = dict(spec)
        if "train_examples" in probe_spec:
            probe_spec["train_examples"] = max(256, 8 * spec["logical_batch_size"])

        def probe(target: Target, config: dict) -> ProbeResult:
            return self.agents.probe(target.provider_id, {"spec": probe_spec, "exec": config, "capacity_mib": target.capacity_mib})

        return probe

    @staticmethod
    def _qualification_key(target: Target, spec: dict) -> tuple[str, str, float | None]:
        # Capacity is part of it: a measurement made under a different memory limit says nothing about this one.
        return target.provider_id, workload_key(spec), target.capacity_mib

    def _compile(self, spec: dict, target: Target, batch: int, remaining: int, seconds: float) -> Decision:
        """Reuses earlier measurements to keep recovery fast. An approval still needs one fresh probe now."""
        allow_cpu = spec.get("template") == "synthetic-linear/v1"
        key = self._qualification_key(target, spec)
        known = self._qualified.get(key)
        probe = self._make_probe(spec)
        if known is not None and target.online:
            if not known.approved:
                return Decision(target.provider_id, approved=False, capacity_mib=target.capacity_mib, code=known.code, reason=f"{known.reason} (measured earlier)", tried=known.tried)
            # Good enough to rank on. Whichever provider wins gets a fresh probe before it's used.
            return Decision(target.provider_id, approved=True, exec_config=known.exec_config, probe=known.probe, capacity_mib=target.capacity_mib, reason="Fits, measured earlier", tried=known.tried, needs_fresh_probe=True)
        decision = compile_for_target(target, batch, probe, remaining_steps=remaining, seconds_to_deadline=seconds, allow_cpu=allow_cpu)
        # Only measured outcomes are worth remembering. Being offline or short of time can change at any moment.
        if decision.approved or decision.code in ("PROBE_OOM", "OVER_MEMORY_MARGIN"):
            self._qualified[key] = decision
        return decision

    def qualify_providers(self, spec: dict) -> list[dict]:
        """Run before a job, so the job and any recovery don't wait on the full probe search."""
        results = []
        with Session(self.engine) as session:
            targets = self._targets(session, set())
            names = {provider.id: provider.name for provider, _ in targets}
            busy = self.busy(session)
        for _, target in targets:
            self._qualified.pop(self._qualification_key(target, spec), None)
            decision = self._busy_decision(target) if target.provider_id in busy else self._compile(spec, target, spec["logical_batch_size"], 1, float("inf"))
            results.append(
                {
                    "provider_id": target.provider_id,
                    "name": names[target.provider_id],
                    "approved": decision.approved,
                    "code": decision.code,
                    "reason": decision.reason,
                    "exec": decision.exec_config,
                    "peak_mem_mib": decision.probe.peak_mem_mib if decision.probe else None,
                    "steps_per_s": decision.probe.steps_per_s if decision.probe else None,
                    "probes": len(decision.tried),
                }
            )
        return results

    def forget_provider(self, provider_id: str) -> None:
        """A reconnected provider may have changed, so its old measurements no longer count."""
        for key in [k for k in self._qualified if k[0] == provider_id]:
            self._qualified.pop(key, None)

    def _choose_placement(self, session: Session, job: Job, start_step: int) -> tuple[Placement | None, list[Decision]]:
        """Compile for every candidate, then rank the ones a real probe approved. The chosen device is held: the caller releases it."""
        remaining = job.spec["total_logical_steps"] - start_step
        seconds = self._seconds_left(job)
        batch = job.spec["logical_batch_size"]
        approved: dict[str, Decision] = {}
        rejected: list[Decision] = []
        candidates: list[Candidate] = []
        spent = self._spent(session, job)
        targets_by_id: dict[str, Target] = {}
        previous = session.scalar(select(JobAssignment).where(JobAssignment.job_id == job.id).order_by(JobAssignment.fencing_token.desc()).limit(1))
        from_exec = previous.exec_config if previous else None
        agreed = {term["provider_id"]: term for term in job.spec["provider_terms"]} if "provider_terms" in job.spec else None

        busy = self.busy(session, job.id)
        for provider, target in self._targets(session, self._excluded(session, job)):
            if agreed is not None:
                term = agreed.get(provider.id)
                wallet = session.get(Wallet, provider.wallet_id)
                if term is None or wallet is None or wallet.address.lower() != term["wallet"].lower() or Decimal(provider.price_per_step) != Decimal(str(term["price_per_step"])):
                    continue
            targets_by_id[provider.id] = target
            decision = self._busy_decision(target) if provider.id in busy else self._compile(job.spec, target, batch, remaining, seconds)
            self._emit(
                session,
                "compile.decision",
                job.id,
                {
                    "provider_id": provider.id,
                    "decision": "ACCEPTED" if decision.approved else "REJECTED",
                    "code": decision.code,
                    "reason": decision.reason or "Fits, confirmed by a real probe",
                    "exec": decision.exec_config,
                    "manifest_hash": None,
                    "attempt": job.attempt,
                    "from_exec": from_exec,
                    "capacity_mib": target.capacity_mib,
                    "peak_mem_mib": decision.probe.peak_mem_mib if decision.probe else None,
                    "steps_per_s": decision.probe.steps_per_s if decision.probe else None,
                },
            )
            if not decision.approved:
                rejected.append(decision)
                continue
            approved[provider.id] = decision
            reputation = session.scalar(select(ProviderReputation).where(ProviderReputation.provider_id == provider.id))
            ok, failed = (reputation.jobs_ok, reputation.jobs_failed) if reputation else (0, 0)
            candidates.append(
                Candidate(
                    provider_id=provider.id,
                    online=True,
                    excluded=False,
                    price_per_step=Decimal(provider.price_per_step),
                    measured_steps_per_s=decision.probe.steps_per_s,
                    peak_mem_mib=decision.probe.peak_mem_mib,
                    capacity_mib=target.capacity_mib,
                    jobs_total=ok + failed,
                    jobs_failed=failed,
                )
            )

        ranked, ranking_rejections = rank(candidates, Requirements(remaining, seconds, Decimal(job.budget) - spent))
        for item in ranking_rejections:
            decision = approved.pop(item.provider_id)
            decision.approved, decision.code, decision.reason = False, item.code, item.reason
            rejected.append(decision)
        probe = self._make_probe(job.spec)
        allow_cpu = job.spec.get("template") == "synthetic-linear/v1"
        for item in ranked:
            decision = approved[item.provider_id]
            if not self.hold(session, item.provider_id, job.id):  # the probes take a while: another job got it meanwhile
                rejected.append(self._busy_decision(targets_by_id[item.provider_id]))
                continue
            if not decision.needs_fresh_probe:
                return Placement(decision.provider_id, decision.exec_config, decision), rejected
            target = targets_by_id[item.provider_id]
            fresh = verify_config(target, decision.exec_config, probe, remaining_steps=remaining, seconds_to_deadline=seconds, allow_cpu=allow_cpu)
            if fresh.approved:
                return Placement(fresh.provider_id, fresh.exec_config, fresh), rejected
            self.release(job.id)
            # What was measured earlier no longer holds. Forget it, so the next job searches again.
            self._qualified.pop(self._qualification_key(target, job.spec), None)
            self._emit(session, "compile.decision", job.id, {"provider_id": item.provider_id, "decision": "REJECTED", "code": fresh.code, "reason": fresh.reason, "exec": None, "manifest_hash": None, "attempt": job.attempt, "from_exec": from_exec, "capacity_mib": target.capacity_mib, "peak_mem_mib": None, "steps_per_s": None})
            rejected.append(fresh)
        return None, rejected

    def _spent(self, session: Session, job: Job) -> Decimal:
        """What accepted work already costs, so a replacement can't overrun the budget."""
        tip = job_service.latest_accepted_checkpoint(session, job)
        if tip is None:
            return Decimal(0)
        steps = job_service.steps_by_signer(job_service.accepted_lineage(session, tip))
        owners = job_service.providers_by_signer(session)
        terms = {term["provider_id"]: Decimal(str(term["price_per_step"])) for term in job.spec["provider_terms"]} if "provider_terms" in job.spec else None
        total = Decimal(0)
        for signer, count in steps.items():
            provider = owners.get(signer)
            if provider is None or (terms is not None and provider.id not in terms):
                raise ValueError("accepted checkpoint signer has no agreed provider rate")
            rate = terms[provider.id] if terms is not None else Decimal(provider.price_per_step)
            total += count * rate
        return total

    def _job_recipient(self, job_id: str) -> str | None:
        """The job's public key, if it has one that has not been destroyed. Never the secret half."""
        with Session(self.engine) as session:
            return session.scalar(select(JobKey.recipient).where(JobKey.job_id == job_id, JobKey.destroyed_at.is_(None)))

    def _run_config(self, job: Job, assignment: JobAssignment, provider: Provider, checkpoint: Checkpoint | None, adaptation_hash: str | None) -> dict:
        config = {
            "job_id": job.id,
            "attempt": assignment.attempt,
            "fencing_token": assignment.fencing_token,
            "spec": job.spec,
            "exec": assignment.exec_config,
            "capacity_mib": provider.capacity_mib,
            "signer": provider.enrolled_key,
            "provider_kind": provider.kind,
            "adaptation_manifest_hash": adaptation_hash,
            "resume_from_hash": checkpoint.manifest_hash if checkpoint else None,
            "resume_manifest": checkpoint.manifest if checkpoint else None,
        }
        recipient = self._job_recipient(job.id) if self.encrypt_checkpoints else None
        if recipient:
            config["job_recipient"] = recipient
        return config

    def _launch(self, session: Session, job: Job, placement: Placement, checkpoint: Checkpoint | None, adaptation_hash: str | None) -> None:
        provider = session.get(Provider, placement.provider_id)
        assignment = job_service.assign(session, job, provider.id, placement.exec_config, already_fenced=job.state == JobState.RECOVERING.value)
        session.add(TrainingRun(assignment_id=assignment.id, start_step=checkpoint.logical_step if checkpoint else 0))
        session.commit()
        self.agents.start_run(provider.id, self._run_config(job, assignment, provider, checkpoint, adaptation_hash))

    # ------------------------------------------------------- public actions

    def remember_interrupted_runs(self) -> None:
        """Snapshot before accepting connections. Never race a new placement or recovery."""
        with Session(self.engine) as session:
            rows = session.execute(select(Job.id, Job.fencing_token, Job.state).where(
                Job.state.in_((*DEVICE_STATES, JobState.VALIDATING))))
            self._interrupted = {key: (token, state) for key, token, state in rows}

    def _still_on(self, provider_id: str, job_id: str, token: int) -> bool:
        return self.agents.is_connected(provider_id) and self.agents.has_run(provider_id, job_id, token)

    def _retry_interrupted(self) -> None:
        # By the first placement tick agents have had time to reconnect. A socket lost across a restart cannot trigger the gateway's
        # normal disconnect hook, and a device that came back without its run (the start never reached it) would never report an end.
        for job_id, (token, state) in list(self._interrupted.items()):
            try:
                with Session(self.engine) as session:
                    job = session.get(Job, job_id)
                    if job is None or job.fencing_token != token or (job.state != state and job.state != JobState.RUNNING):
                        del self._interrupted[job_id]
                        continue
                    if job.state == JobState.VALIDATING:
                        # on_run_finished commits VALIDATING before it checks for a final checkpoint.
                        if self._final_checkpoint(session, job) is not None:
                            del self._interrupted[job_id]
                            continue
                    owner = session.scalar(select(JobAssignment.provider_id).where(
                        JobAssignment.job_id == job_id, JobAssignment.fencing_token == token))
                    if state != JobState.VALIDATING and owner and self._still_on(owner, job_id, token):
                        continue
                if self.may_retry is not None and not self.may_retry(job_id):
                    continue
                if state != JobState.VALIDATING and owner and self._still_on(owner, job_id, token):
                    continue  # reconnected during the payment check
                cause = "NO_FINAL_CHECKPOINT" if state == JobState.VALIDATING else "COORDINATOR_RESTART"
                self.on_failure(job_id, provider_id=owner, cause=cause, fencing_token=token)
                del self._interrupted[job_id]
            except Exception:
                log.exception("could not resume interrupted job %s", job_id)

    def retry_waiting(self) -> list[str]:
        """Tries again to place jobs that were activated while no provider could take them, when a provider has connected since the last
        look. Without this such a job stays OPEN for ever: placement otherwise runs only at activation. Returns the jobs it placed.

        Only an OPEN job with a NO_PROVIDER warning is retried for first placement. That warning is written by `start_job` alone, so the job got through
        activation (funded, or a rupee job the Platform had checked); a job that was created and never activated is left alone."""
        self._retry_interrupted()
        with Session(self.engine) as session:
            providers = session.scalars(select(Provider.id)).all()
            warning = select(DashboardEventRow.pk).where(DashboardEventRow.job_id == Job.id,
                DashboardEventRow.event["type"].as_string() == "failure.warning",
                DashboardEventRow.event["data"]["rule"].as_string() == "NO_PROVIDER").exists()
            waiting = [job.id for job in session.execute(select(Job.id, Job.deadline).where(Job.state == JobState.OPEN.value, warning))
                       if self._seconds_left(job) > 0]
            busy = self.busy(session)
        online = {provider for provider in providers if self.agents.is_connected(provider)} - busy  # one that got free counts as new
        self._seen_online = {job_id: seen for job_id, seen in self._seen_online.items() if job_id in waiting}
        placed = []
        for job_id in waiting:
            new = online - self._seen_online.get(job_id, set())
            if not new:
                self._seen_online[job_id] = set(online)
                continue  # nothing has connected since the last try: asking again would only repeat the same refusals
            try:
                if self.may_retry is not None and not self.may_retry(job_id):
                    continue  # not remembered as seen, so it is asked again: the Platform links an order just after activation
                self._seen_online[job_id] = set(online)
                if self.start_job(job_id) != JobState.OPEN.value:
                    placed.append(job_id)
            except Exception:
                logging.getLogger(__name__).exception("retrying placement of job %s failed", job_id)
        return placed

    def start_job(self, job_id: str) -> str:
        """First placement. Returns the new state."""
        with self._placing_lock:
            busy = job_id in self._placing
            self._placing.add(job_id)
        if busy:  # an activation and the retry sweep must not both place one job
            with Session(self.engine) as session:
                return session.get(Job, job_id).state
        try:
            return self._place_first(job_id)
        finally:
            self.release(job_id)
            with self._placing_lock:
                self._placing.discard(job_id)

    def _place_first(self, job_id: str) -> str:
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if job.state != JobState.OPEN.value:
                return job.state  # Already started: a repeated call changes nothing.
            placement, rejected = self._choose_placement(session, job, 0)
            if placement is None:
                reasons = "; ".join(f"{d.provider_id}: {d.code}" for d in rejected) or "no providers"
                self._emit(session, "failure.warning", job.id, {"rule": "NO_PROVIDER", "detail": reasons})
                return job.state
            if self.on_job_started is not None:
                self.on_job_started(job.id)  # Marks it active on-chain before any work starts.
            self._move(session, job, JobState.ASSIGNED, f"Provider chosen on measured throughput and price: {placement.provider_id}")
            self._launch(session, job, placement, None, None)
            return job.state

    def on_run_started(self, job_id: str, fencing_token: int) -> None:
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            job_service.require_current_token(job, fencing_token)
            if job.state in (JobState.ASSIGNED.value, JobState.RECOVERING.value):
                was_recovering = job.state == JobState.RECOVERING.value
                self._move(session, job, JobState.RUNNING, "Training resumed" if was_recovering else "Training started")
                if was_recovering:
                    event = session.scalar(
                        select(RecoveryEvent).where(RecoveryEvent.job_id == job.id).order_by(RecoveryEvent.created_at.desc()).limit(1)
                    )
                    if event is not None:
                        event.resumed_at = datetime.now(timezone.utc)
                    self._step(session, job, "RESUMED", "Training is running on the replacement")

    def on_checkpoint(self, job_id: str, manifest: dict, *, fencing_token: int, signer: str | None, verified: bool = True) -> Checkpoint:
        """Commit first, then mark verified. Fencing and lineage checks live in commit_checkpoint."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            checkpoint = job_service.commit_checkpoint(
                session, job, manifest, fencing_token=fencing_token, signer=signer, max_job_bytes=self.max_job_storage_bytes
            )
            data = {"checkpoint_hash": checkpoint.manifest_hash, "step": checkpoint.logical_step, "signer": signer, "reason": None, "provider_id": self._provider_of(session, signer)}
            self._emit(session, "checkpoint.committed", job.id, data)
            if verified and checkpoint.state == "COMMITTED":
                checkpoint.state = "VERIFIED"
                self._emit(session, "checkpoint.verified", job.id, data)
            session.commit()
            # Committing expires loaded fields, so reload them for use after this session closes.
            session.refresh(checkpoint)
            session.expunge(checkpoint)
            return checkpoint

    def check_probation(self, job_id: str, checkpoint: Checkpoint, fencing_token: int) -> threading.Thread | None:
        """A replacement's first checkpoints get evaluated early, while training continues.

        Waiting for the end would pay for a whole run of bad work before finding out. Returns the
        evaluation thread when one starts, so tests can wait on it.
        """
        if self.quality is None:
            return None
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if job.attempt < 2 or job.state != JobState.RUNNING.value or job.fencing_token != fencing_token:
                return None
            if self._probation_done.get(job_id) == fencing_token or checkpoint.logical_step >= job.spec["total_logical_steps"]:
                return None
            reference = job_service.latest_accepted_checkpoint(session, job)
            reference_step = reference.logical_step if reference else 0
            if checkpoint.logical_step - reference_step < job.policy.get("probation_steps", DEFAULT_PROBATION_STEPS):
                return None
            self._probation_done[job_id] = fencing_token
            reference_hash = reference.manifest_hash if reference else None
        thread = threading.Thread(target=copy_context().run, args=(self._run_probation, job_id, checkpoint.manifest_hash, reference_hash, fencing_token), daemon=True, name="probation")
        self._probations[job_id] = thread
        thread.start()
        return thread

    def _run_probation(self, job_id: str, checkpoint_hash: str, reference_hash: str | None, fencing_token: int) -> None:
        try:
            verdict = self.quality.evaluate(job_id, checkpoint_hash, reference_hash, is_final=False)
        except Exception as exc:  # No quorum: leave the checkpoint unaccepted. The final evaluation still guards payment.
            log.warning("probation evaluation for job %s didn't finish: %s", job_id, exc)
            return
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if job.fencing_token != fencing_token:
                return  # This worker was already replaced, so the answer no longer matters.
            if verdict == "PASS":
                checkpoint = session.scalar(select(Checkpoint).where(Checkpoint.job_id == job_id, Checkpoint.manifest_hash == checkpoint_hash))
                checkpoint.state = "ACCEPTED"
                self._emit(session, "checkpoint.accepted", job_id, {"checkpoint_hash": checkpoint_hash, "step": checkpoint.logical_step, "signer": checkpoint.signer, "reason": None, "provider_id": self._provider_of(session, checkpoint.signer)})
                return
        self.on_candidate_rejected(job_id, checkpoint_hash, None, ["FAILED_QUALITY_PROBATION"])

    def on_failure(self, job_id: str, *, provider_id: str | None, cause: str, injected: bool = False, last_step: int | None = None, fencing_token: int | None = None) -> str:
        """Entry point for every failure. Returns the job's state afterwards."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if fencing_token is not None and fencing_token != job.fencing_token:
                # A report from an attempt that's already been replaced. Recovering again would kill the replacement.
                log.info("ignoring failure from stale token %s on job %s", fencing_token, job_id)
                return job.state
            restarting = cause == "COORDINATOR_RESTART" and fencing_token is not None
            if restarting and job.state == JobState.VALIDATING:
                return job.state  # the final check took over while we checked payment
            interrupted = restarting and job.state == JobState.RECOVERING
            if not interrupted and job.state not in (JobState.ASSIGNED.value, JobState.RUNNING.value, JobState.VALIDATING.value):
                return job.state  # Duplicate report, or the job is already finished.

            if interrupted and provider_id is None:
                # The previous process fenced the worker but never assigned its successor.
                previous = session.scalar(select(JobAssignment).where(JobAssignment.job_id == job_id)
                                          .order_by(JobAssignment.fencing_token.desc()).limit(1))
                record = session.scalar(select(RecoveryEvent).where(RecoveryEvent.job_id == job_id, RecoveryEvent.attempt == job.attempt))
                if record is None:
                    record = RecoveryEvent(job_id=job_id, attempt=job.attempt, kind="FAILURE", cause=cause, detected_at=datetime.now(timezone.utc))
                    session.add(record)
                return self._recover(session, job, record, previous.provider_id if previous else None, previous.exec_config if previous else None, None)

            self._emit(session, "failure.detected", job.id, {"provider_id": provider_id, "cause": cause, "injected": injected, "last_step": last_step})
            if not interrupted:
                self._move(session, job, JobState.RECOVERING, f"{cause}{' (injected)' if injected else ''}")

            # Fence before anything else, so the old worker can't write from this moment on.
            old = session.scalar(select(JobAssignment).where(JobAssignment.job_id == job.id, JobAssignment.fencing_token == job.fencing_token))
            old_exec = old.exec_config if old else None
            old_provider = old.provider_id if old else provider_id
            if old is not None:
                old.state = "FAILED"
            job_service.bump_fencing(session, job)
            session.commit()
            record = RecoveryEvent(job_id=job.id, attempt=job.attempt, kind="FAILURE", cause=cause, injected=injected, detected_at=datetime.now(timezone.utc), fenced_at=datetime.now(timezone.utc))
            session.add(record)
            self._step(session, job, "DETECTED", f"{cause} on provider {old_provider}", provider_id=old_provider)
            self._step(session, job, "FENCED", f"Writes below token {job.fencing_token} are now refused")
            if old is not None:
                try:
                    self.agents.stop_run(old.provider_id, job.id, old.fencing_token)
                except Exception:  # The provider may simply be gone, which is why we're here.
                    log.info("could not reach provider %s to stop its run", old.provider_id)
            return self._recover(session, job, record, old_provider, old_exec, last_step)

    def on_candidate_rejected(self, job_id: str, checkpoint_hash: str, provider_id: str | None, reasons: list[str], *, blame: bool = True) -> str:
        """The Quality Guard refused a checkpoint: no pay for that segment, then roll back. `blame` counts it against the device."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            checkpoint = session.scalar(select(Checkpoint).where(Checkpoint.job_id == job.id, Checkpoint.manifest_hash == checkpoint_hash))
            if checkpoint is None:
                raise ValueError(f"unknown checkpoint {checkpoint_hash}")
            checkpoint.state = "REJECTED"
            # Everything built on the rejected checkpoint goes with it, and so does anything else this
            # attempt wrote that wasn't accepted: that provider's word no longer counts on this job.
            for descendant in self._descendants(session, job, checkpoint):
                descendant.state = "REJECTED"
            for sibling in session.scalars(select(Checkpoint).where(Checkpoint.job_id == job.id, Checkpoint.fencing_token == checkpoint.fencing_token, Checkpoint.state != "ACCEPTED")):
                sibling.state = "REJECTED"
            self._emit(session, "checkpoint.rejected", job.id, {"checkpoint_hash": checkpoint_hash, "step": checkpoint.logical_step, "signer": checkpoint.signer, "reason": ", ".join(reasons), "provider_id": self._provider_of(session, checkpoint.signer)})

            old = session.scalar(select(JobAssignment).where(JobAssignment.job_id == job.id, JobAssignment.fencing_token == job.fencing_token))
            if old is not None:
                old.state = "REJECTED"
            target_provider = provider_id or (old.provider_id if old else None)
            if target_provider and blame:
                reputation = session.scalar(select(ProviderReputation).where(ProviderReputation.provider_id == target_provider))
                if reputation is None:
                    reputation = ProviderReputation(provider_id=target_provider)
                    session.add(reputation)
                    session.flush()
                reputation.rejected_candidates = (reputation.rejected_candidates or 0) + 1
            if job.state in (JobState.RUNNING.value, JobState.VALIDATING.value, JobState.ASSIGNED.value):
                self._move(session, job, JobState.RECOVERING, "Quality Guard rejected a candidate: " + ", ".join(reasons))
            old_exec = old.exec_config if old else None
            job_service.bump_fencing(session, job)
            session.commit()
            record = RecoveryEvent(job_id=job.id, attempt=job.attempt, kind="ROLLBACK", cause="QUALITY_REJECTED", injected=False, detected_at=datetime.now(timezone.utc), fenced_at=datetime.now(timezone.utc))
            session.add(record)
            self._step(session, job, "FENCED", "Rejected worker can no longer write", provider_id=target_provider)
            if old is not None:
                try:
                    self.agents.stop_run(old.provider_id, job.id, old.fencing_token)
                except Exception:
                    log.info("could not reach provider %s to stop its run", old.provider_id)
            return self._recover(session, job, record, target_provider, old_exec, None)

    @staticmethod
    def _final_checkpoint(session: Session, job: Job) -> Checkpoint | None:
        return session.scalar(select(Checkpoint).where(
            Checkpoint.job_id == job.id, Checkpoint.state.in_(("VERIFIED", "ACCEPTED")),
            Checkpoint.logical_step >= job.spec["total_logical_steps"]
        ).order_by(Checkpoint.logical_step.desc()).limit(1))

    @staticmethod
    def provider_check(spec: dict) -> bool:
        model = spec.get("model")
        return isinstance(model, dict) and model.get("id") == LARGE_MODEL

    def _reserve_verifier(self, job_id: str, provider_id: str, device: str, free_mib: int, excluded: set[str]) -> bool:
        required = CHECK_MEMORY_MIB[LARGE_MODEL].get(device)
        if not required or free_mib < required or provider_id in excluded or not self.agents.is_connected(provider_id):
            return False
        with Session(self.engine) as session:
            provider = session.get(Provider, provider_id)
            if not provider or (provider.capacity_mib is not None and provider.capacity_mib < required):
                return False
            hardware = session.get(GpuHardware, provider.physical_gpu_id) if provider.physical_gpu_id else None
            if device == "cuda" and (not hardware or hardware.vram_mib < required or hardware.compute_cap == "cpu"):
                return False
            # Exclude all training attempts, including a replaced trainer or another profile on its GPU.
            trainers = session.scalars(select(Provider).join(JobAssignment, JobAssignment.provider_id == Provider.id)
                                       .where(JobAssignment.job_id == job_id))
            for trainer in trainers:
                if trainer.id == provider_id or trainer.wallet_id == provider.wallet_id:
                    return False
                if hardware and trainer.physical_gpu_id:
                    other = session.get(GpuHardware, trainer.physical_gpu_id)
                    if other and (other.id == hardware.id or (hardware.uuid_hash and other.uuid_hash == hardware.uuid_hash)):
                        return False
            return self.hold(session, provider_id, f"check:{job_id}:{provider_id}")

    def on_run_finished(self, job_id: str, fencing_token: int, *, background: bool = False) -> str:
        """Finished training doesn't complete the job. Only the Quality Guard can."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            job_service.require_current_token(job, fencing_token)
            if job.state != JobState.RUNNING.value:
                return job.state
            reason = ("Training finished. Waiting for another provider with enough memory to check the 1.5B model."
                      if self.provider_check(job.spec) else "Training finished, final evaluation running")
            self._move(session, job, JobState.VALIDATING, reason)
            if self._final_checkpoint(session, job) is None:
                # A provider saying it's finished without a final checkpoint proves nothing.
                session.commit()
                return self.on_failure(job_id, provider_id=None, cause="NO_FINAL_CHECKPOINT", fencing_token=fencing_token)
            if self.quality is None:
                return job.state
            session.commit()
        if background:
            self._start_final_check(job_id)
            return JobState.VALIDATING.value
        return self.evaluate_final(job_id)

    def pending_evaluations(self) -> list[str]:
        """Jobs waiting for their final check."""
        with Session(self.engine) as session:
            return list(session.scalars(select(Job.id).where(Job.state == JobState.VALIDATING.value)))

    def retry_final_checks(self) -> list[threading.Thread]:
        """Asks again about every job waiting for its final check, each in its own thread. One asking blocks until a quorum or the
        timeout, so asking one after another let a job whose check can never finish hold up all the others for the whole timeout, every
        round. evaluate_final leaves a job already being checked alone, so calling this again is safe."""
        return [Orchestrator._start_final_check(self, job_id) for job_id in self.pending_evaluations()]

    def _start_final_check(self, job_id: str) -> threading.Thread:
        """Keep long waits out of the gateway's shared executor."""
        def ask() -> None:
            try:
                self.evaluate_final(job_id)
            except Exception:
                log.exception("final evaluation failed for job %s", job_id)

        thread = threading.Thread(target=copy_context().run, args=(ask,), daemon=True, name=f"final-check-{job_id[:8]}")
        thread.start()
        return thread

    def end_stuck_checks(self, after_hours: float) -> list[str]:
        """Looks for jobs whose final check cannot succeed: VALIDATING, past the deadline, and asked at least MIN_FAILED_ASKINGS times
        without a quorum. Each is logged for the operator. With `after_hours` above zero, one that is that long past its deadline is ended
        as FAILED, which refunds the customer. Returns the jobs ended.

        With `after_hours` at 0 only provider-only final checks expire automatically. A verdict that arrives
        after a job was ended changes nothing (on_final_verdict looks at the state first)."""
        ended = []
        now = datetime.now(timezone.utc)
        with Session(self.engine) as session:
            waiting = list(session.scalars(select(Job.id).where(Job.state == JobState.VALIDATING.value)))
        for job_id in waiting:
            with self._evaluating_lock:
                if job_id in self._evaluating:
                    continue  # let the current asking finish before acting on older timeouts
            try:
                with Session(self.engine) as session:
                    job = session.get(Job, job_id)
                    if job.state != JobState.VALIDATING.value or self._seconds_left(job) > 0:
                        continue
                    large = self.provider_check(job.spec)
                    if self.quality is None and not large:
                        continue
                    misses = select(func.count()).select_from(DashboardEventRow).where(
                        DashboardEventRow.job_id == job_id, DashboardEventRow.event["type"].as_string() == "failure.warning",
                        DashboardEventRow.event["data"]["rule"].as_string() == "NO_VERIFIER_QUORUM")
                    if large:
                        # Earlier recovery checks and rejected checkpoints cannot shorten this wait.
                        tip = self._final_checkpoint(session, job)
                        if tip is None:
                            continue
                        misses = misses.where(DashboardEventRow.event["data"]["checkpoint_hash"].as_string() == tip.manifest_hash)
                    failed = session.scalar(misses)
                    if self.quality is not None and failed < MIN_FAILED_ASKINGS:
                        continue
                    overdue = timedelta(seconds=-self._seconds_left(job))
                    if job_id not in self._reported_stuck:
                        self._reported_stuck.add(job_id)
                        log.error("job %s: final check has no quorum after %d askings and is %.0f hours past its deadline. "
                                  "Check verifier refusal warnings (RUNBOOK, stuck final check).", job_id, failed, overdue.total_seconds() / 3600)
                    if (not large and after_hours <= 0) or overdue < timedelta(hours=after_hours):
                        continue
                    self._move(session, job, JobState.FAILED, NO_CHECK_DEVICE if large else "the final check could not be completed")  # also records it on the timeline
                    self._emit(session, "failure.warning", job_id, {"rule": "CHECK_ABANDONED", "detail": f"no quorum after {failed} askings"})
                ended.append(job_id)
                self._notify_finished(job_id)  # a rupee job is refunded here, or by the fiat sweep if the Platform is down
            except Exception:
                log.exception("could not look at the stuck job %s", job_id)
        return ended

    def evaluate_final(self, job_id: str) -> str:
        """Asks the verifiers about a VALIDATING job's last checkpoint and applies their answer. Safe to call again: a job
        already being checked, or no longer VALIDATING, is left alone. The sweeper calls it for jobs whose check got no
        quorum or was cut off by a restart; without that such a job waits forever, with the customer's money held."""
        with self._evaluating_lock:
            if job_id in self._evaluating:
                return JobState.VALIDATING.value
            self._evaluating.add(job_id)
        try:
            # A fast replacement can finish training while its early check still runs. If that check then passes, its checkpoint is the
            # one the final check must compare with: verifiers refuse to sign the payout for any other, on every retry, and the money
            # would stay held. The early check has its own timeout, so this wait ends.
            early = self._probations.pop(job_id, None)
            if early is not None and early is not threading.current_thread():
                early.join()
            with Session(self.engine) as session:
                job = session.get(Job, job_id)
                if job.state != JobState.VALIDATING.value or self.quality is None:
                    return job.state
                tip = self._final_checkpoint(session, job)
                if tip is None:
                    return job.state
                reference = job_service.latest_accepted_checkpoint(session, job)
                tip_hash = tip.manifest_hash
                reference_hash = reference.manifest_hash if reference else None
                large = self.provider_check(job.spec)
                reserved: set[str] = set()
                previous: set[str] = set()
                if large:
                    warnings = session.scalars(select(DashboardEventRow.event).where(
                        DashboardEventRow.job_id == job_id, DashboardEventRow.event["type"].as_string() == "failure.warning",
                        DashboardEventRow.event["data"]["checkpoint_hash"].as_string() == tip_hash))
                    for warning in warnings:
                        previous.update(warning["data"].get("check_providers", []))
                session.commit()

                def reserve(provider_id: str, device: str, free_mib: int) -> bool:
                    if not self._reserve_verifier(job_id, provider_id, device, free_mib, previous | reserved):
                        return False
                    reserved.add(provider_id)
                    return True

                try:
                    if large:
                        verdict = self.quality.evaluate(job_id, tip_hash, reference_hash, is_final=True, reserve=reserve)
                    else:
                        verdict = self.quality.evaluate(job_id, tip_hash, reference_hash, is_final=True)
                except EvaluationStopped:
                    return JobState.VALIDATING.value
                except Exception as exc:
                    # No quorum isn't a pass. The job stays in VALIDATING, and the money stays locked.
                    warning = {"rule": "NO_VERIFIER_QUORUM", "detail": str(exc)[:200]}
                    if large and isinstance(exc, QualityTimeout):
                        warning.update(detail=NO_CHECK_DEVICE, checkpoint_hash=tip_hash, check_providers=sorted(exc.unresponsive))
                    self._emit(session, "failure.warning", job.id, warning)
                    return job.state
                finally:
                    for provider_id in reserved:
                        self.release(f"check:{job_id}:{provider_id}")
            return self.on_final_verdict(job_id, tip_hash, verdict)
        finally:
            with self._evaluating_lock:
                self._evaluating.discard(job_id)

    def on_final_verdict(self, job_id: str, checkpoint_hash: str, verdict: str, reasons: list[str] | None = None) -> str:
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if job.state != JobState.VALIDATING.value:
                return job.state
            if verdict != "PASS":
                reports = reports_for(self.quality, session, job_id, [checkpoint_hash]).get(checkpoint_hash, [])
                quality_reasons = {'BELOW_ABSOLUTE_FLOOR', 'BASE_MODEL_NOT_BEATEN'}
                recipe_failure = (job.spec.get('template') == 'llm-lora/v1' and bool(reports)
                                  and all(r.get('is_final') is True and r.get('verdict') == 'FAIL'
                                          and r.get('job_id') == job_id and r.get('checkpoint_hash') == checkpoint_hash
                                          and isinstance(r.get('reasons'), list)
                                          and all(isinstance(reason, str) for reason in r['reasons'])
                                          and bool(quality_reasons.intersection(r['reasons'])) for r in reports))
                if recipe_failure:
                    reasons = sorted({reason for r in reports for reason in r['reasons']})
                reasons = reasons or ["FINAL_EVALUATION_FAILED"]
                # A final checkpoint that keeps failing would otherwise retrain and fail again until the deadline. After
                # MAX_FINAL_EVALUATIONS, stop: only then does the job fail and the refund start.
                total = job.spec.get("total_logical_steps")
                earlier = session.scalar(select(func.count()).select_from(Checkpoint).where(
                    Checkpoint.job_id == job.id, Checkpoint.state == "REJECTED", Checkpoint.logical_step == total,
                    Checkpoint.manifest_hash != checkpoint_hash)) or 0
                if earlier + 1 >= MAX_FINAL_EVALUATIONS:
                    checkpoint = session.scalar(select(Checkpoint).where(Checkpoint.job_id == job.id, Checkpoint.manifest_hash == checkpoint_hash))
                    if checkpoint is not None:
                        checkpoint.state = "REJECTED"
                        self._emit(session, "checkpoint.rejected", job.id, {"checkpoint_hash": checkpoint_hash, "step": checkpoint.logical_step,
                                                                            "signer": checkpoint.signer, "reason": ", ".join(reasons)})
                    state = self._abort(session, job, f"The final model failed evaluation {earlier + 1} times; stopping instead of retraining again")
                    session.commit()
                    return state
                session.commit()
                # A model below the bar says nothing bad about the device that trained it, so its reputation is left alone.
                return self.on_candidate_rejected(job_id, checkpoint_hash, None, reasons, blame=not recipe_failure)
            else:
                checkpoint = session.scalar(select(Checkpoint).where(Checkpoint.job_id == job.id, Checkpoint.manifest_hash == checkpoint_hash))
                checkpoint.state = "ACCEPTED"
                self._emit(session, "checkpoint.accepted", job.id, {"checkpoint_hash": checkpoint_hash, "step": checkpoint.logical_step, "signer": checkpoint.signer, "reason": None})
                self._move(session, job, JobState.COMPLETED, "Final checkpoint accepted by verifier quorum")
            state = job.state
        self._notify_finished(job_id)
        return state

    # ------------------------------------------------------------ internals

    def _descendants(self, session: Session, job: Job, root: Checkpoint) -> list[Checkpoint]:
        found: list[Checkpoint] = []
        frontier = [root.manifest_hash]
        while frontier:
            current = frontier.pop()
            for child in session.scalars(select(Checkpoint).where(Checkpoint.job_id == job.id, Checkpoint.parent_hash == current)):
                found.append(child)
                frontier.append(child.manifest_hash)
        return found

    def _select_checkpoint(self, session: Session, job: Job) -> Checkpoint | None:
        """The newest verified checkpoint. One failing its handover check is rejected, and the next one is tried."""
        unavailable: set[str] = set()
        while True:
            checkpoint = session.scalar(
                select(Checkpoint)
                .where(Checkpoint.job_id == job.id, Checkpoint.state.in_(("VERIFIED", "ACCEPTED")), Checkpoint.manifest_hash.not_in(unavailable))
                .order_by(Checkpoint.logical_step.desc(), Checkpoint.created_at.desc())
                .limit(1)
            )
            if checkpoint is None:
                return None
            if checkpoint.state == "ACCEPTED" or self.quality is None:
                return checkpoint
            self._step(session, job, "HANDOVER_EVAL", f"Evaluating the checkpoint at step {checkpoint.logical_step} before building on it")
            reference = job_service.latest_accepted_checkpoint(session, job)
            job_id, digest = job.id, checkpoint.manifest_hash
            reference_hash = reference.manifest_hash if reference else None
            session.commit()
            try:
                verdict = self.quality.evaluate(job_id, digest, reference_hash, is_final=False)
            except Exception as exc:
                # A missing answer is not a failed evaluation. Try an older checkpoint without rejecting this one.
                self._emit(session, "failure.warning", job.id, {"rule": "NO_VERIFIER_QUORUM", "detail": str(exc)[:200]})
                unavailable.add(checkpoint.manifest_hash)
                continue
            data = {"checkpoint_hash": checkpoint.manifest_hash, "step": checkpoint.logical_step, "signer": checkpoint.signer, "reason": None}
            if verdict == "PASS":
                checkpoint.state = "ACCEPTED"
                self._emit(session, "checkpoint.accepted", job.id, data)
                return checkpoint
            checkpoint.state = "REJECTED"
            self._emit(session, "checkpoint.rejected", job.id, dict(data, reason="Failed the handover evaluation"))

    def _abort(self, session: Session, job: Job, reason: str) -> str:
        self._step(session, job, "ABORT", reason)
        self._move(session, job, JobState.FAILED, reason)
        self._notify_finished(job.id)
        return job.state

    def _notify_finished(self, job_id: str) -> None:
        """Settlement can't be allowed to break the job flow, so its failures are only logged here."""
        self._probation_done.pop(job_id, None)
        self._reported_stuck.discard(job_id)
        if self.on_job_finished is None:
            return
        try:
            self.on_job_finished(job_id)
        except Exception:
            log.exception("settlement couldn't start for job %s", job_id)

    def _recover(self, session: Session, job: Job, record: RecoveryEvent, old_provider: str | None, old_exec: dict | None, last_step: int | None) -> str:
        job_id = job.id
        try:
            return self._resume_elsewhere(session, job, record, old_provider, old_exec, last_step)
        finally:
            self.release(job_id)

    def _resume_elsewhere(self, session: Session, job: Job, record: RecoveryEvent, old_provider: str | None, old_exec: dict | None, last_step: int | None) -> str:
        if job.attempt > MAX_ATTEMPTS:
            return self._abort(session, job, f"Gave up after {MAX_ATTEMPTS} attempts")

        checkpoint = self._select_checkpoint(session, job)
        start_step = checkpoint.logical_step if checkpoint else 0
        lost = max(0, last_step - start_step) if last_step is not None else None
        record.from_checkpoint_id = checkpoint.id if checkpoint else None
        record.lost_steps = lost
        detail = f"Resuming from the checkpoint at step {start_step}" if checkpoint else "No valid checkpoint yet, restarting from step 0"
        self._step(session, job, "SELECT_CHECKPOINT", detail, lost, checkpoint_hash=checkpoint.manifest_hash if checkpoint else None, resume_step=start_step)

        self._step(session, job, "FIND_CANDIDATES", "Compiling for each available provider")
        placement, rejected = self._choose_placement(session, job, start_step)
        if placement is None:
            reasons = "; ".join(f"{d.provider_id}: {d.code}" for d in rejected) or "no providers available"
            return self._abort(session, job, f"No eligible replacement: {reasons}")

        adaptation_hash = None
        from_hash = checkpoint.manifest_hash if checkpoint else "0" * 64
        manifest, adaptation_hash = build_adaptation_manifest(
            job_id=job.id,
            attempt=job.attempt,
            from_checkpoint=from_hash,
            from_provider=old_provider or placement.provider_id,
            from_exec=old_exec or placement.exec_config,
            immutable_hash=job.spec_hash,
            logical_batch_size=job.spec["logical_batch_size"],
            approved=placement.decision,
            rejected=rejected,
        )
        session.add(
            AdaptationManifest(job_id=job.id, attempt=job.attempt, target_provider_id=placement.provider_id, manifest=manifest, manifest_hash=adaptation_hash, verdict="ACCEPTED")
        )
        self._step(session, job, "COMPILE", f"Approved micro-batch {placement.exec_config['micro_batch']} x {placement.exec_config['accumulation']}, {placement.exec_config['amp']}")
        self._step(session, job, "ASSIGN", f"Provider {placement.provider_id}", provider_id=placement.provider_id)
        try:
            self._launch(session, job, placement, checkpoint, adaptation_hash)
        except Exception as exc:
            session.rollback()
            log.warning("could not start run on %s: %s", placement.provider_id, exc)
            assignment = session.scalar(select(JobAssignment).where(JobAssignment.job_id == job.id, JobAssignment.fencing_token == job.fencing_token))
            if assignment is not None:
                assignment.state = "FAILED"
            job_service.bump_fencing(session, job)
            session.commit()
            return self._recover(session, job, record, placement.provider_id, placement.exec_config, last_step)
        self._step(session, job, "RESTORE", "Replacement is restoring the checkpoint")
        if self.on_recovered is not None:
            try:
                self.on_recovered(job.id, job.attempt, adaptation_hash)
            except Exception:  # Anchoring is a public log, and recovery doesn't depend on it.
                log.exception("couldn't anchor the recovery of job %s", job.id)
        return job.state
