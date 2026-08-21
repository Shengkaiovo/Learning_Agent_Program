"""Establish the stage 0 migration baseline without business tables.

Revision ID: 0001_stage0
Revises:
Create Date: 2026-08-17
"""

from collections.abc import Sequence

revision: str = "0001_stage0"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create no application tables during stage 0."""


def downgrade() -> None:
    """Remove no application tables during stage 0."""
