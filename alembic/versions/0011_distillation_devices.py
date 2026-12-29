"""What a generation job needs to go to a device, survive losing it, and be checked (ekido-internal #154). Only adds columns."""

from alembic import op
import sqlalchemy as sa

revision = '0011'
down_revision = '0010'
branch_labels = None
depends_on = None

COLUMNS = (
    sa.Column('provider_id', sa.String(36), nullable=True),
    sa.Column('fencing_token', sa.Integer, nullable=False, server_default='0'),
    sa.Column('tries', sa.Integer, nullable=False, server_default='0'),
    sa.Column('refused', sa.JSON, nullable=True),
    sa.Column('progress', sa.Text, nullable=True),
    sa.Column('seeds_done', sa.Integer, nullable=False, server_default='0'),
    sa.Column('rows_jsonl', sa.Text, nullable=True),
    sa.Column('report', sa.JSON, nullable=True),
    sa.Column('signer', sa.String(42), nullable=True),
    sa.Column('rows_sha256', sa.String(64), nullable=True),
    sa.Column('checker', sa.String(42), nullable=True),
    sa.Column('checked_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('outcome', sa.JSON, nullable=True),
    sa.Column('moved_at', sa.DateTime(timezone=True), nullable=True),
)


def upgrade() -> None:
    for column in COLUMNS:
        op.add_column('distillation_jobs', column.copy())


def downgrade() -> None:
    for column in reversed(COLUMNS):
        op.drop_column('distillation_jobs', column.name)
