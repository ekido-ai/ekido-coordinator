"""How a job is paid: in rupees through the Platform ("fiat"), or from an on-chain escrow (the default, no marker).

A server that has an escrow configured used to treat every job as an on-chain job, so it refused rupee jobs: they carry no wallet
binding, no signed provider quotes and no deposit. The Platform now says so when it creates a rupee job (`payment_rail: "fiat"`), the
Coordinator remembers it on the job, and each chain step below is skipped for that job. A job is one rail or the other, never both.

`POST /jobs` is the operator API (it needs the operator token), and a fiat job is accepted only on a server where the Platform rail is
switched on (`platform_url` and `platform_internal_token` set). The Platform has already checked that the order is paid before it asks.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from .models import Job

log = logging.getLogger(__name__)
FIAT = "fiat"


def fiat_rail_enabled(platform_url: str, platform_internal_token: str) -> bool:
    return bool(platform_url and platform_internal_token)


def fiat_creation_problem(*, rail_enabled: bool, wallet_fields: bool, signed_terms: bool) -> str | None:
    """Why a job that asks to be paid in rupees can't be created, or None. Mixing the rails is refused, not guessed at."""
    if not rail_enabled:
        return "payment_rail fiat needs the Platform rail on this server (platform_url and platform_internal_token)"
    if wallet_fields or signed_terms:
        return "a job is paid in rupees or on-chain, not both: remove payment_rail, or the wallet fields and provider_terms"
    return None


def is_fiat(job: Job | None) -> bool:
    return job is not None and job.payment_rail == FIAT


def chain_only(engine: Engine, hook: Callable[..., Any]) -> Callable[..., Any]:
    """The chain step `hook`, run for every job except a rupee job. The first argument of every chain hook is the job ID."""

    def guarded(job_id: str, *args: Any, **kwargs: Any) -> Any:
        with Session(engine) as session:
            fiat = is_fiat(session.get(Job, job_id))
        if fiat:
            log.debug("job %s is paid in rupees: skipping the on-chain step %s", job_id, getattr(hook, "__name__", "hook"))
            return None
        return hook(job_id, *args, **kwargs)

    guarded.__name__ = getattr(hook, "__name__", "guarded")
    return guarded
