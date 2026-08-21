"""Add a stored English full-text vector and GIN index for lexical retrieval.

Revision ID: 0004_chunk_fts
Revises: 0003_pending_length
Create Date: 2026-08-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_chunk_fts"
down_revision: str | None = "0003_pending_length"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "knowledge_chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', coalesce(chunk_text, ''))", persisted=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_chunks_search_vector_gin",
        "knowledge_chunks",
        ["search_vector"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_search_vector_gin", table_name="knowledge_chunks")
    op.drop_column("knowledge_chunks", "search_vector")
