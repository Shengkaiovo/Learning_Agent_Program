"""Add learner identity, canonical memory, candidates, and operation ledger.

Revision ID: 0005_learning_memory
Revises: 0004_chunk_fts
Create Date: 2026-08-23
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_learning_memory"
down_revision: str | None = "0004_chunk_fts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "learner_users",
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "status IN ('active', 'disabled', 'deleted')", name="ck_learner_user_status"
        ),
        sa.PrimaryKeyConstraint("user_id"),
    )
    op.create_table(
        "agent_runs",
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'cancelled')",
            name="ck_agent_run_status",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index("ix_agent_runs_user", "agent_runs", ["user_id", "started_at"])
    op.create_table(
        "memory_records",
        sa.Column("memory_id", sa.String(length=36), nullable=False),
        sa.Column("mem0_id", sa.String(length=100), nullable=True),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("agent_id", sa.String(length=100), nullable=False),
        sa.Column("memory_scope", sa.String(length=20), nullable=False),
        sa.Column("memory_type", sa.String(length=30), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("subject", sa.String(length=100), nullable=True),
        sa.Column("topic", sa.String(length=100), nullable=True),
        sa.Column("scene", sa.String(length=100), nullable=True),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("importance", sa.Float(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "memory_scope IN ('session', 'long_term')", name="ck_memory_record_scope"
        ),
        sa.CheckConstraint(
            "memory_type IN ('profile', 'preference', 'learning_goal', "
            "'self_reported_gap', 'learning_event', 'session_summary')",
            name="ck_memory_record_type",
        ),
        sa.CheckConstraint(
            "status IN ('index_pending', 'active', 'needs_review', 'superseded', "
            "'expired', 'deleted', 'index_failed')",
            name="ck_memory_record_status",
        ),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_memory_confidence"),
        sa.CheckConstraint("importance >= 0 AND importance <= 1", name="ck_memory_importance"),
        sa.ForeignKeyConstraint(["run_id"], ["agent_runs.run_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("memory_id"),
    )
    op.create_index("ix_memory_records_user_status", "memory_records", ["user_id", "status"])
    op.create_index("ix_memory_records_expiry", "memory_records", ["expires_at"])
    op.create_index("ix_memory_records_mem0_id", "memory_records", ["mem0_id"], unique=True)
    op.create_table(
        "memory_candidates",
        sa.Column("candidate_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=100), nullable=False),
        sa.Column("proposed_type", sa.String(length=30), nullable=False),
        sa.Column("proposed_content", sa.Text(), nullable=False),
        sa.Column("evidence_quote", sa.Text(), nullable=False),
        sa.Column("reason_for_confirmation", sa.Text(), nullable=False),
        sa.Column("content_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'confirmed', 'corrected', 'rejected', 'expired')",
            name="ck_memory_candidate_status",
        ),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_candidate_confidence"),
        sa.ForeignKeyConstraint(["run_id"], ["agent_runs.run_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("candidate_id"),
        sa.UniqueConstraint("user_id", "content_fingerprint", name="uq_candidate_fingerprint"),
    )
    op.create_index("ix_memory_candidates_user_status", "memory_candidates", ["user_id", "status"])
    op.create_index("ix_memory_candidates_expiry", "memory_candidates", ["expires_at"])
    op.create_table(
        "memory_operations",
        sa.Column("operation_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("memory_id", sa.String(length=36), nullable=True),
        sa.Column("agent_id", sa.String(length=100), nullable=False),
        sa.Column("operation_type", sa.String(length=20), nullable=False),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "operation_type IN ('add', 'update', 'delete')",
            name="ck_memory_operation_type",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_memory_operation_status",
        ),
        sa.ForeignKeyConstraint(["memory_id"], ["memory_records.memory_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["run_id"], ["agent_runs.run_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("operation_id"),
    )
    op.create_index("ix_memory_operations_user", "memory_operations", ["user_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_memory_operations_user", table_name="memory_operations")
    op.drop_table("memory_operations")
    op.drop_index("ix_memory_candidates_expiry", table_name="memory_candidates")
    op.drop_index("ix_memory_candidates_user_status", table_name="memory_candidates")
    op.drop_table("memory_candidates")
    op.drop_index("ix_memory_records_mem0_id", table_name="memory_records")
    op.drop_index("ix_memory_records_expiry", table_name="memory_records")
    op.drop_index("ix_memory_records_user_status", table_name="memory_records")
    op.drop_table("memory_records")
    op.drop_index("ix_agent_runs_user", table_name="agent_runs")
    op.drop_table("agent_runs")
    op.drop_table("learner_users")
