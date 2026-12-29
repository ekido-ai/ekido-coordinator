# Final checks and refusals

The initial wait is `FINAL_EVALUATION_TIMEOUT_SECONDS` (1800 seconds). After that, enough verifiers must have signed matching reports or increased their completed count within the last ten minutes for a quorum to remain possible. The wait ends at `FINAL_EVALUATION_MAX_SECONDS` (7200 seconds by default, at least the initial wait). A timeout leaves the job in VALIDATING for a retry. Only signed reports decide it.

A signed-in verifier can send `POST /verifier/refusals` with `job_id`, `kind` (verdict or evaluation) and a fixed `code`. These warnings carry no vote. With the operator bearer token, `GET /verifiers/status` includes the last 200 distinct refusals in memory. Duplicates from the same verifier are suppressed until eviction or restart.

## Proof salts

Before [migration 0008](../alembic/versions/0008_proof_payouts_salt.py), run
`select count(*), count(batch_id) from coordinator.proofs` on PostgreSQL.
A nonzero second count blocks the upgrade. Downgrading destroys the salts
needed to reproduce proofs. Restore a backup if proofs exist.
