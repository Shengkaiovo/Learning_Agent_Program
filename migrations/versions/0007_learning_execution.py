"""Add bounded learning sessions and typed execution events.

Revision ID: 0007_learning_execution
Revises: 0006_learning_goals_plans
Create Date: 2026-08-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0007_learning_execution"
down_revision: str | None = "0006_learning_goals_plans"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "learning_sessions",
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("goal_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("plan_item_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('active', 'completed', 'blocked', 'abandoned')",
            name="ck_learning_session_status",
        ),
        sa.ForeignKeyConstraint(["goal_id"], ["learning_goals.goal_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["plan_id"], ["study_plans.plan_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["plan_item_id"], ["study_plan_items.plan_item_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["run_id"], ["agent_runs.run_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("session_id"),
    )
    op.create_index(
        "ix_learning_sessions_user_started", "learning_sessions", ["user_id", "started_at"]
    )
    op.create_index(
        "uq_learning_sessions_user_active",
        "learning_sessions",
        ["user_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_table(
        "learning_session_events",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("event_type", sa.String(length=30), nullable=False),
        sa.Column("event_data", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("idempotency_key", sa.String(length=100), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "event_type IN ('started', 'rag_answer', 'rag_failed', 'reflection', "
            "'completed', 'blocked', 'abandoned')",
            name="ck_learning_session_event_type",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"], ["learning_sessions.session_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("event_id"),
        sa.UniqueConstraint("session_id", "idempotency_key", name="uq_session_event_idempotency"),
    )
    op.create_index(
        "ix_learning_session_events_session_created",
        "learning_session_events",
        ["session_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_learning_session_events_session_created", table_name="learning_session_events"
    )
    op.drop_table("learning_session_events")
    op.drop_index("uq_learning_sessions_user_active", table_name="learning_sessions")
    op.drop_index("ix_learning_sessions_user_started", table_name="learning_sessions")
    op.drop_table("learning_sessions")
