"""Index frequent lookups and ordered pages."""

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX ix_jobs_state ON jobs (state)")
    op.execute("CREATE INDEX ix_jobs_created_at ON jobs (created_at)")
    op.execute("CREATE INDEX ix_checkpoints_job_id_logical_step_created_at ON checkpoints (job_id, logical_step, created_at)")
    op.execute("CREATE INDEX ix_checkpoints_job_id_parent_hash ON checkpoints (job_id, parent_hash)")
    op.execute("CREATE INDEX ix_settlements_status ON settlements (status)")
    op.execute("CREATE INDEX ix_settlements_created_at_job_id ON settlements (created_at, job_id)")
    op.execute("CREATE INDEX ix_proof_batches_status_created_at ON proof_batches (status, created_at)")
    op.execute("CREATE INDEX ix_recovery_events_job_id_attempt ON recovery_events (job_id, attempt)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_recovery_events_job_id_attempt")
    op.execute("DROP INDEX ix_proof_batches_status_created_at")
    op.execute("DROP INDEX ix_settlements_created_at_job_id")
    op.execute("DROP INDEX ix_settlements_status")
    op.execute("DROP INDEX ix_checkpoints_job_id_parent_hash")
    op.execute("DROP INDEX ix_checkpoints_job_id_logical_step_created_at")
    op.execute("DROP INDEX ix_jobs_created_at")
    op.execute("DROP INDEX ix_jobs_state")
