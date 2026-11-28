"""A random salt per proof, so a customer cannot work out which providers trained their job (core #99).

`payouts_hash` in a proof record is now `sha256(salt || canonical(payouts))` (ekido_core.proofs). The salt is kept here, next to the
payouts, and goes only to the operator and the providers paid; the customer's proof (`proof_for_job`) never carries it.

Proofs recorded before this change were hashed without a salt and are not valid any more. Nothing calls `record_proof` from
settlement yet and nothing has been anchored, so there should be none; if there are, the ones not yet in a batch get a fresh salt
here, and the upgrade stops if any is already in a batch (an anchored or pending root cannot be re-salted).

Revision ID: 0007
Revises: 0006
"""
import secrets

from alembic import op
import sqlalchemy as sa

revision = '0007'
down_revision = '0006'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("proofs", sa.Column("payouts_salt", sa.String(64), nullable=True))
    bind = op.get_bind()
    proofs = sa.table("proofs", sa.column("id", sa.String), sa.column("batch_id", sa.String), sa.column("payouts_salt", sa.String))
    if bind.execute(sa.select(sa.func.count()).select_from(proofs).where(proofs.c.batch_id.is_not(None))).scalar():
        raise RuntimeError("proofs already in a batch were hashed without a salt and cannot be re-salted: empty the proofs and proof_batches tables first")
    for (proof_id,) in bind.execute(sa.select(proofs.c.id)).all():
        bind.execute(proofs.update().where(proofs.c.id == proof_id).values(payouts_salt=secrets.token_hex(32)))


def downgrade() -> None:
    op.drop_column("proofs", "payouts_salt")
