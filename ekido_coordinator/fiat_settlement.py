"""Settles a job paid in rupees through the Platform, when the job ends (tickets C7, A5, A9).

A fiat job has no on-chain escrow: the customer's money is held by the Platform (a paid order linked to the job through
`POST /internal/payments/orders/{id}/job`). When a job ends, `FiatSettlement.on_job_finished` tells the Platform what to do:

- COMPLETED (the final checkpoint was already accepted by the verifier quorum): split the order's provider budget between
  the providers in proportion to what each earned (steps x rate, as in `jobs.compute_payouts`), in whole paise, and call settle;
- FAILED or CANCELLED: call refund (the customer gets everything back, no one is paid);
- a job with no linked order (a crypto job) gets a 404 from the Platform and is ignored here.

The split always adds up to the Platform's provider budget exactly (largest remainder), which is what the Platform demands.

**Product rule, for whoever reads payouts later:** the WHOLE provider budget is shared out, even when the recorded work (steps x rate) comes to
less than the budget. Steps x rate only decides each provider's *share*, not the total. This fits the fixed-price quote (the customer paid a
fixed price for the finished job, so the providers who did the accepted work split what the quote set aside for them). The consequence is that a
job which finishes early or cheaply does not refund its unspent budget to the customer; changing that is a business decision (the fee and GST
on the unspent part, and the invoice, which is issued on the full amount), not a rounding detail. A job that earned nothing is refunded in full.
Both Platform calls are idempotent, so a retry is safe. If the Platform cannot be reached the error is raised so the caller
can log it; `sweep` finishes anything missed (run it from the same process on a timer).

**Proof.** A settled job also gets the record that goes on the chain in the next batch (proof_batcher.py): the hash of the quote the customer
paid for, the hash of the checkers' signed verdict, and the salted hash of the split. The quote's hash and the split come from the Platform's
own books, so the record says what was really paid, also when the settlement was finished by a later attempt. Recording never holds up a
payment: if it fails, the sweep records it.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Callable, Protocol

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ekido_core.canonical import document_hash
from ekido_core.job_states import JobState

from . import jobs as job_service
from . import proof_batcher
from .models import Job, Proof, QualityDecision
from .rails import FIAT
from .request_id import forward_request_id

log = logging.getLogger(__name__)
ENDED = (JobState.COMPLETED.value, JobState.FAILED.value, JobState.CANCELLED.value)


class NoOrder(Exception):
    """The Platform has no paid order for this job."""


class PlatformPayments(Protocol):
    def order(self, job_id: str) -> dict: ...
    def settle(self, job_id: str, payouts: dict[str, int]) -> None: ...
    def refund(self, job_id: str) -> None: ...


class HttpPlatformPayments:
    """The Platform's `/internal/payments` routes. No redirects, replies capped, errors name only the status."""

    def __init__(self, base_url: str, token: str, *, timeout: float = 15.0, opener: Callable[[urllib.request.Request, float], Any] | None = None):
        if not token:
            raise ValueError("an internal token is needed to talk to the Platform")
        self._base, self._token, self._timeout = base_url.rstrip("/"), token, timeout

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        self._open = opener or (lambda request, timeout: urllib.request.build_opener(NoRedirect).open(request, timeout=timeout))

    def _call(self, method: str, path: str, body: dict | None = None) -> Any:
        headers = {"X-Internal-Token": self._token}
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        request = urllib.request.Request(self._base + path, method=method, headers=headers, data=data)
        forward_request_id(request)
        try:
            with self._open(request, self._timeout) as response:
                return json.loads(response.read(2_000_000) or b"null")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NoOrder(path) from None
            raise RuntimeError(f"the Platform answered {exc.code} to {method} {path}") from None

    def order(self, job_id: str) -> dict:
        return self._call("GET", f"/internal/payments/jobs/{job_id}")

    def settle(self, job_id: str, payouts: dict[str, int]) -> None:
        self._call("POST", f"/internal/payments/jobs/{job_id}/settle", {"payouts": payouts})

    def refund(self, job_id: str) -> None:
        self._call("POST", f"/internal/payments/jobs/{job_id}/refund")

    def clean_up(self) -> None:
        """The Platform's own clean-ups, which wait for someone to start them. One failing doesn't stop the other."""
        for path in ("/internal/distillations/sweep", "/internal/inference/sweep"):
            try:
                self._call("POST", path)  # refunds example writing that hung, and closes model requests that never ended
            except Exception:
                log.exception("the Platform's clean-up %s failed", path)


def split_paise(budget_paise: int, earned: dict[str, Decimal]) -> dict[str, int]:
    """Share `budget_paise` in proportion to `earned`, in whole paise, adding up exactly (largest remainder)."""
    total = sum(earned.values(), Decimal(0))
    if budget_paise <= 0 or total <= 0:
        return {}
    exact = {key: Decimal(budget_paise) * amount / total for key, amount in earned.items() if amount > 0}
    shares = {key: int(value) for key, value in exact.items()}
    leftover = budget_paise - sum(shares.values())
    for key in sorted(exact, key=lambda k: (exact[k] - shares[k], k), reverse=True)[:leftover]:
        shares[key] += 1
    return {key: value for key, value in shares.items() if value > 0}


class FiatSettlement:
    def __init__(self, engine: Engine, platform: PlatformPayments):
        self.engine, self.platform = engine, platform

    def on_job_finished(self, job_id: str) -> str:
        """Returns 'settled', 'refunded', 'not-fiat', or 'done' for a job already closed. Raises when the Platform cannot be reached, so the caller logs it."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            if job is not None and job.state in (JobState.SETTLED.value, JobState.REFUNDED.value):
                return "done"  # already recorded; a second notification changes nothing
            if job is None or job.state not in ENDED:
                raise ValueError(f"job {job_id} has not ended")
            state = job.state
        try:
            if state != JobState.COMPLETED.value:
                self.platform.refund(job_id)
                self._close(job_id, "refunded")  # FAILED becomes REFUNDED; a CANCELLED job stays cancelled
                return "refunded"
            info = self.platform.order(job_id)
            # A previous POST may have committed before we lost its reply. Provider rates
            # can change between attempts, so never reconstruct a split already paid.
            if info.get("status") in ("SETTLED", "REFUNDED"):
                outcome = info["status"].lower()
                self._close(job_id, outcome)
                if outcome == "settled":
                    self._try_proof(job_id)
                return outcome
            with Session(self.engine) as session:
                payouts = self._earned(session, session.get(Job, job_id))
            split = split_paise(int(info["provider_budget_paise"]), payouts)
            if not split:  # a passed job that earned nothing: nobody to pay, so the customer gets it back
                self.platform.refund(job_id)
                self._close(job_id, "refunded")
                return "refunded"
            self.platform.settle(job_id, split)
            self._close(job_id, "settled")
            self._try_proof(job_id)
            return "settled"
        except NoOrder:
            return "not-fiat"

    def _try_proof(self, job_id: str) -> bool:
        """Record a settled job's proof. The money is already done with, so a failure is only logged; the sweep tries again."""
        try:
            return self._record_proof(job_id)
        except Exception:
            log.exception("couldn't record the proof of rupee job %s", job_id)
            return False

    def _record_proof(self, job_id: str) -> bool:
        with Session(self.engine) as session:
            tip = job_service.latest_accepted_checkpoint(session, session.get(Job, job_id))
            decision = session.scalar(select(QualityDecision).where(QualityDecision.job_id == job_id, QualityDecision.checkpoint_hash == tip.manifest_hash)) if tip else None
            if decision is None or not decision.reports:
                return False  # no signed verdict for the accepted model: there is nothing to prove
            verdict_hash = document_hash({"job_id": job_id, "checkpoint_hash": decision.checkpoint_hash, "reports": decision.reports})
        info = self.platform.order(job_id)
        if info.get("status") != "SETTLED" or not info.get("terms_hash") or not info.get("payouts"):
            return False  # not settled in the Platform's books, or a Platform from before it said these
        with Session(self.engine) as session:
            proof_batcher.record_proof(session, job_id=job_id, terms_hash=info["terms_hash"], verdict_hash=verdict_hash, payouts=info["payouts"])
        return True

    def record_missing_proofs(self) -> int:
        """Settled rupee jobs with a signed verdict and no proof yet: a first try that failed, or a job from before proofs."""
        with Session(self.engine) as session:
            ids = list(session.scalars(select(Job.id).where(Job.state == JobState.SETTLED.value, Job.payment_rail == FIAT,
                                                            Job.id.in_(select(QualityDecision.job_id)), Job.id.not_in(select(Proof.job_id)))))
        return sum(self._try_proof(job_id) for job_id in ids)

    def _close(self, job_id: str, outcome: str) -> None:
        """Record on the job that its money is done with, only after the Platform has confirmed it.

        Without this a rupee job that passed stays COMPLETED for ever: it never counts as ended, so "delete my data" is refused, its key is
        never destroyed and its page keeps saying it is being checked. The on-chain rail does the same in `SettlementService`."""
        steps = {
            (JobState.COMPLETED.value, "settled"): (JobState.SETTLED,),
            (JobState.COMPLETED.value, "refunded"): (JobState.DISPUTED, JobState.REFUNDED),  # the state machine has no direct step
            (JobState.FAILED.value, "refunded"): (JobState.REFUNDED,),
        }
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            targets = steps.get((job.state, outcome), ()) if job is not None else ()
            try:
                for target in targets:
                    job_service.transition(session, job, target, reason=f"Rupee payment {outcome} by the Platform", actor="fiat-settlement")
            except job_service.StaleVersion:
                # transition rolled back. Only a matching concurrent close is success.
                if session.get(Job, job_id).state != targets[-1].value:
                    raise
                return
            if targets:
                session.commit()

    def _earned(self, session: Session, job: Job) -> dict[str, Decimal]:
        tip = job_service.latest_accepted_checkpoint(session, job)
        chain = job_service.accepted_lineage(session, tip)
        steps = job_service.steps_by_signer(chain)
        by_key = job_service.providers_by_signer(session)
        earned: dict[str, Decimal] = {}
        for signer, count in steps.items():
            provider = by_key.get(signer)
            if provider is None:
                raise RuntimeError(f"no provider has the enrolled key {signer}")
            earned[provider.id] = earned.get(provider.id, Decimal(0)) + count * Decimal(provider.price_per_step)
        return earned

    def cancel_expired(self) -> list[str]:
        """Cancel paid jobs that reached their deadline without ever starting, so the sweep refunds them. Without this such a job stays
        OPEN for ever and the customer's money stays held: the deadline otherwise only stops a device being chosen.

        Only a job whose order the Platform says is HELD is touched. A chain job (no order) belongs to the escrow, which has its own
        deadline refund. Returns the jobs it cancelled."""
        now = datetime.now(timezone.utc)
        with Session(self.engine) as session:
            expired = [job.id for job in session.execute(select(Job.id, Job.deadline).where(Job.state == JobState.OPEN.value))
                       if (job.deadline if job.deadline.tzinfo else job.deadline.replace(tzinfo=timezone.utc)) < now]
        cancelled = []
        for job_id in expired:
            try:
                if self.platform.order(job_id).get("status") != "HELD":
                    continue
                with Session(self.engine) as session:
                    job = session.get(Job, job_id)
                    if job is None or job.state != JobState.OPEN.value:
                        continue
                    job_service.transition(session, job, JobState.CANCELLED, reason="deadline passed before any device took the job",
                                           actor="fiat-settlement")
                    session.commit()
                cancelled.append(job_id)
            except NoOrder:
                continue
            except Exception:
                log.exception("could not cancel expired job %s", job_id)
        return cancelled

    def sweep(self) -> dict[str, int]:
        """Run on a timer: finish ended jobs whose first attempt failed. Jobs the Platform does not know are skipped quickly."""
        counts = {"settled": 0, "refunded": 0, "not-fiat": 0, "error": 0}
        self.cancel_expired()  # they are then among the ended jobs below
        with Session(self.engine) as session:
            ids = list(session.scalars(select(Job.id).where(Job.state.in_(ENDED))))
        for job_id in ids:
            try:
                outcome = self.on_job_finished(job_id)
                if outcome != "done":  # the direct callback won after the scan
                    counts[outcome] += 1
            except Exception:
                log.exception("fiat settlement of job %s failed", job_id)
                counts["error"] += 1
        self.record_missing_proofs()
        return counts
