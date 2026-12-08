"""Add durable outbox leases, claim ownership, and stable delivery_id.

Revision ID: 002_outbox_leases
Revises: 001_initial
Create Date: 2026-12-05
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "002_outbox_leases"
down_revision = "001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    outbox_cols = {c["name"] for c in insp.get_columns("outbox_jobs")}
    outbox_idxs = {i["name"] for i in insp.get_indexes("outbox_jobs")}

    with op.batch_alter_table("outbox_jobs") as batch_op:
        if "delivery_id" not in outbox_cols:
            batch_op.add_column(sa.Column("delivery_id", sa.String(length=36), nullable=True))
        if "claim_token" not in outbox_cols:
            batch_op.add_column(sa.Column("claim_token", sa.String(length=36), nullable=True))
        if "claimed_by" not in outbox_cols:
            batch_op.add_column(sa.Column("claimed_by", sa.String(length=64), nullable=True))
        if "lease_expires_at" not in outbox_cols:
            batch_op.add_column(sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True))

    # Backfill existing queued, accepted, failed, and unknown jobs with stable delivery_id = id
    op.execute("UPDATE outbox_jobs SET delivery_id = id WHERE delivery_id IS NULL")

    with op.batch_alter_table("outbox_jobs") as batch_op:
        batch_op.alter_column("delivery_id", existing_type=sa.String(length=36), nullable=False)
        if "ix_outbox_jobs_delivery_id" not in outbox_idxs:
            batch_op.create_index("ix_outbox_jobs_delivery_id", ["delivery_id"], unique=True)
        if "ix_outbox_jobs_claim_token" not in outbox_idxs:
            batch_op.create_index("ix_outbox_jobs_claim_token", ["claim_token"], unique=False)
        if "ix_outbox_jobs_lease_expires_at" not in outbox_idxs:
            batch_op.create_index("ix_outbox_jobs_lease_expires_at", ["lease_expires_at"], unique=False)

    att_cols = {c["name"] for c in insp.get_columns("delivery_attempts")}
    if "claim_token" not in att_cols:
        with op.batch_alter_table("delivery_attempts") as batch_op:
            batch_op.add_column(sa.Column("claim_token", sa.String(length=36), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("delivery_attempts") as batch_op:
        batch_op.drop_column("claim_token")

    with op.batch_alter_table("outbox_jobs") as batch_op:
        batch_op.drop_index("ix_outbox_jobs_lease_expires_at")
        batch_op.drop_index("ix_outbox_jobs_claim_token")
        batch_op.drop_index("ix_outbox_jobs_delivery_id")
        batch_op.drop_column("lease_expires_at")
        batch_op.drop_column("claimed_by")
        batch_op.drop_column("claim_token")
        batch_op.drop_column("delivery_id")
