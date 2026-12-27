# ekido-coordinator

The coordinator schedules training on spare GPUs. It tracks assignments,
checkpoints, verifier decisions and settlement in a Python FastAPI service.

The service listens on 127.0.0.1:8003 and its tables live in the `coordinator` schema.

Each HTTP response returns `X-Request-Id`. Look for it in the JSON request log and on calls to the Platform.

Part of [Ekido](https://github.com/ekido-ai): your own small AI model, trained on spare devices and paid for only when it works. The API contract and the evidence behind every number live in [ekido-core](https://github.com/ekido-ai/ekido-core).

## How it fits

The platform submits jobs. Provider agents connect to the coordinator.
Independent verifiers check the result. The coordinator uses the shared
[core library](https://github.com/ekido-ai/ekido-core) to build verdicts.
A failed final check calls for a full refund. The chain is Base Sepolia.

## Final checks and refusals

The initial wait is `FINAL_EVALUATION_TIMEOUT_SECONDS` (1800 seconds). After that, enough verifiers must have signed matching reports or increased their completed count within the last ten minutes for a quorum to remain possible. The wait ends at `FINAL_EVALUATION_MAX_SECONDS` (7200 seconds by default, at least the initial wait). A timeout leaves the job in VALIDATING for a retry. Only signed reports decide it.

A signed-in verifier can send `POST /verifier/refusals` with `job_id`, `kind` (verdict or evaluation) and a fixed `code`. These warnings carry no vote. With the operator bearer token, `GET /verifiers/status` includes the last 200 distinct refusals in memory. Duplicates from the same verifier are suppressed until eviction or restart.

## Run locally

Use Bash, Git and a clean Python 3.12 environment at the repository root.
For a disposable database, generate a local wrapping identity in this shell.
Losing it makes saved job data unreadable. Never reuse this setup for persistent jobs.

```bash
python -m pip install "ekido-core @ git+https://github.com/ekido-ai/ekido-core@v0.4.7#subdirectory=packages/ekido_core" "sqlalchemy>=2" "fastapi>=0.115" httpx pydantic-settings websockets "uvicorn>=0.30" web3 "pyyaml==6.0.2"
export JOB_KEY_WRAP=local
export LOCAL_WRAP_IDENTITY="$(python -c 'import pyrage; print(pyrage.x25519.Identity.generate())')"
python -m uvicorn ekido_coordinator.main:create_app --factory --port 8003
```

Open [health](http://localhost:8003/healthz). The default database is in-memory
SQLite. Restarting clears it. This starts the API without a chain or workers.

- `TRUSTED_PROXIES` accepts comma-separated IPv4 or IPv6 addresses or CIDRs (no /0) for forwarded client limits only. Empty keeps the existing loopback rules.

## Test

Stop the server and run in the same shell.

```bash
python -m unittest discover -s tests
```

CI also checks PostgreSQL migrations.

## Build and deploy

The [Dockerfile](Dockerfile) pins core v0.4.7. A push to `main` builds,
smoke-tests and publishes `ghcr.io/ekido-ai/ekido-coordinator` tagged with
the full commit. Merging does not deploy it.

Live runs systemd services. Kubernetes files live in ekido-infra, but the
live server does not run Kubernetes. In ekido-infra, `python tools/promote.py`
prepares a reviewed pull request updating `deploy.live.json`. Live runs
those exact commits. Revert that pull request to roll back.

### Proof salts

Before [migration 0008](alembic/versions/0008_proof_payouts_salt.py), run
`select count(*), count(batch_id) from coordinator.proofs` on PostgreSQL.
A nonzero second count blocks the upgrade. Downgrading destroys the salts
needed to reproduce proofs. Restore a backup if proofs exist.

## Read more

[Scheduling](ekido_coordinator/scheduler.py) · [Settlement](ekido_coordinator/settlement_service.py) · [Verifier progress tests](tests/test_verifier_progress.py)

## Rules

- Every change is a pull request with the full report (the PR template); the **Gate** check refuses it otherwise.
- Testnet and test money only. Never commit keys, `.env` contents, wallet keys or customer data.
- Every number we quote is measured and has its raw file.

Licence: all rights reserved (see [LICENSE](LICENSE)).
