"""Which way a job is paid: rupees through the Platform, or an on-chain escrow (rails.py).

Revision ID: 0007
Revises: 0006
"""
from alembic import op
import sqlalchemy as sa

revision = '0007'
down_revision = '0006'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Nullable with no default: every existing job keeps its on-chain behaviour, and the running service needs no data change.
    op.add_column('jobs', sa.Column('payment_rail', sa.String(8), nullable=True))


def downgrade() -> None:
    op.drop_column('jobs', 'payment_rail')
