"""Initial DiaControl schema.

Revision ID: 001_initial
Create Date: 2026-12-05
"""
from __future__ import annotations

from alembic import op
from backend.app.models import Base

revision = "001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    Base.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(bind=op.get_bind())
