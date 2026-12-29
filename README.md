<img src="https://raw.githubusercontent.com/ekido-ai/.github/main/profile/banner.svg" alt="Ekido: train on spare GPUs, pay only for what works" width="100%">

# ekido-coordinator

**Runs each training job: picks devices, moves work when one drops out, checks the result and settles.**

[![CI](https://github.com/ekido-ai/ekido-coordinator/actions/workflows/ci.yml/badge.svg)](https://github.com/ekido-ai/ekido-coordinator/actions/workflows/ci.yml)
![Licence](https://img.shields.io/badge/licence-all%20rights%20reserved-131E29)
![Language](https://img.shields.io/badge/language-Python%203.12-FE5000)

Status: prototype. Chain settlement runs on Base Sepolia (testnet). Verifiers are run by the team, so verification is permissioned.

## What it does

- Accepts jobs from `ekido-platform` and assigns them to connected provider agents over WebSocket.
- Tracks job lifecycle, heartbeats, leases, failover, and checkpoint lineage in PostgreSQL (or in-memory SQLite locally).
- Collects signed reports from verifiers and prepares payout verdicts using `ekido-core`.
- Submits verdicts and indexes contract events on Base Sepolia.
- Listens on port `8003` and returns `X-Request-Id` on every HTTP response.

## How it fits in Ekido

```mermaid
flowchart LR
  web[ekido-web] --> platform[ekido-platform]
  platform --> coord[ekido-coordinator]
  workers[ekido-workers] <--> coord
  coord --> contracts[ekido-contracts]
  coord --> core[ekido-core]
  inference[ekido-inference] --> platform
  platform -.-> devices[ekido-devices]
  infra[ekido-infra] -.-> coord
  style coord fill:#FE5000,stroke:#131E29,color:#FFFFFF
```

| Repository | Role |
| --- | --- |
| [ekido-core](https://github.com/ekido-ai/ekido-core) | Shared Python library, API specs, schemas, and experiment records |
| [ekido-contracts](https://github.com/ekido-ai/ekido-contracts) | Escrow, provider registry, and proof anchor contracts (Solidity) |
| [ekido-platform](https://github.com/ekido-ai/ekido-platform) | Accounts, teams, API keys, quotes, and test-mode payments (Python) |
| [ekido-workers](https://github.com/ekido-ai/ekido-workers) | Provider agent, training runtime, verifier, and provider kit (Python) |
| [ekido-inference](https://github.com/ekido-ai/ekido-inference) | Model serving gateway (Rust) |
| [ekido-devices](https://github.com/ekido-ai/ekido-devices) | Small pieces of AI work on phones, and the Windows app; early stage (Rust, Kotlin) |
| [ekido-web](https://github.com/ekido-ai/ekido-web) | Web app and in-browser PII remover (TypeScript, Rust/Wasm) |
| [ekido-infra](https://github.com/ekido-ai/ekido-infra) | Deployment configs, end-to-end tests, and operations runbook |
| [.github](https://github.com/ekido-ai/.github) | Organisation profile |

## Quick start

Use Python 3.12 and Bash. Dependencies match `.github/workflows/ci.yml`:

```bash
python -m pip install "sqlalchemy>=2" "fastapi>=0.115" httpx pydantic-settings websockets "uvicorn>=0.30" eth-account web3 "pyyaml==6.0.2" "ekido-core @ git+https://github.com/ekido-ai/ekido-core@v0.4.7#subdirectory=packages/ekido_core"
export JOB_KEY_WRAP=local
export LOCAL_WRAP_IDENTITY="$(python -c 'import pyrage; print(pyrage.x25519.Identity.generate())')"
python -m uvicorn ekido_coordinator.main:create_app --factory --port 8003
```

Check `http://localhost:8003/healthz`. The default database is in-memory SQLite, so restarting clears state. The generated identity is for disposable local runs: losing it makes saved job data unreadable.

## Tests

Run the unit suite in the same environment (with `JOB_KEY_WRAP` and `LOCAL_WRAP_IDENTITY` set):

```bash
python -m unittest discover -s tests
```

CI also verifies PostgreSQL migrations using `alembic`:

```bash
DATABASE_URL="$SERVICE_URL" python -m alembic -c alembic/alembic.ini upgrade head
DATABASE_URL="$SERVICE_URL" python -m alembic -c alembic/alembic.ini check
TEST_DATABASE_URL="$SERVICE_URL" python -m unittest -v tests.test_postgres
DATABASE_URL="$SERVICE_URL" python -m alembic -c alembic/alembic.ini downgrade base
```

Before running migration `0008` on an existing PostgreSQL database, check `select count(*), count(batch_id) from coordinator.proofs`. A non-zero second count blocks the upgrade. Downgrading removes salts needed to reproduce proofs. More in [`docs/final-checks.md`](docs/final-checks.md).

## Layout

| Path | Contents |
| --- | --- |
| `ekido_coordinator/` | FastAPI app, scheduler, orchestrator, agent gateway, chain indexer, settlement, retention, erasure |
| `alembic/` | Database migrations targeting the `coordinator` schema |
| `tests/` | Unit and PostgreSQL migration tests |
| `Dockerfile` | Container image pinned to `ekido-core` `v0.4.7` |
| `sepolia_coordinator.py` | Entry script for Base Sepolia coordinator runs |

## Configuration

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Database connection URL (defaults to in-memory SQLite) |
| `JOB_KEY_WRAP` | Key wrapping mode (`local` for disposable local runs) |
| `LOCAL_WRAP_IDENTITY` | Local X25519 wrapping identity when `JOB_KEY_WRAP=local` |
| `TRUSTED_PROXIES` | Comma-separated proxy IPs or CIDRs (no `/0`) for forwarded client limits |
| `FINAL_EVALUATION_TIMEOUT_SECONDS` | Initial wait for final evaluation (default `1800`) |
| `FINAL_EVALUATION_MAX_SECONDS` | Maximum wait for final evaluation (default `7200`) |

How the final check waits, and what a verifier can refuse: [`docs/final-checks.md`](docs/final-checks.md).

## Contributing

Open a pull request using `.github/pull_request_template.md`. The Gate workflow checks pull request reports before merge.

Merging to `main` builds the container image on GitHub Container Registry and does not deploy to live. Promotions are managed in [ekido-infra](https://github.com/ekido-ai/ekido-infra).

## Licence

All rights reserved. See [`LICENSE`](LICENSE).
