"""Add an ordered partial index for length-bucketed embedding batches.

Revision ID: 0003_pending_length
Revises: 0002_stage1
Create Date: 2026-08-19
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_pending_length"
down_revision: str | None = "0002_stage1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_chunks_pending_length",
        "knowledge_chunks",
        ["token_count", "chunk_id"],
        postgresql_where=sa.text("index_status IN ('pending', 'failed')"),
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_pending_length", table_name="knowledge_chunks")
