"""Add learning goals, self-assessments, concepts, plans, and progress.

Revision ID: 0006_learning_goals_plans
Revises: 0005_learning_memory
Create Date: 2026-08-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006_learning_goals_plans"
down_revision: str | None = "0005_learning_memory"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "learning_goals",
        sa.Column("goal_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("subject", sa.String(length=100), nullable=False),
        sa.Column("target_outcome", sa.Text(), nullable=False),
        sa.Column("current_background", sa.Text(), nullable=True),
        sa.Column("deadline", sa.Date(), nullable=False),
        sa.Column("weekly_minutes", sa.Integer(), nullable=False),
        sa.Column("preferred_session_minutes", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("priority", sa.SmallInteger(), nullable=False),
        sa.Column(
            "constraints",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("memory_sync_status", sa.String(length=20), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "status IN ('draft', 'pending_confirmation', 'active', 'paused', "
            "'completed', 'cancelled')",
            name="ck_learning_goal_status",
        ),
        sa.CheckConstraint("weekly_minutes > 0", name="ck_learning_goal_weekly_minutes"),
        sa.CheckConstraint(
            "preferred_session_minutes > 0", name="ck_learning_goal_session_minutes"
        ),
        sa.CheckConstraint(
            "memory_sync_status IN ('pending', 'synced', 'failed', 'not_required')",
            name="ck_learning_goal_memory_sync",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("goal_id"),
    )
    op.create_index("ix_learning_goals_user_status", "learning_goals", ["user_id", "status"])
    op.create_table(
        "learning_concepts",
        sa.Column("concept_id", sa.String(length=100), nullable=False),
        sa.Column("subject", sa.String(length=100), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("difficulty", sa.SmallInteger(), nullable=False),
        sa.Column("estimated_minutes", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("version", sa.String(length=30), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("difficulty BETWEEN 1 AND 5", name="ck_learning_concept_difficulty"),
        sa.CheckConstraint("estimated_minutes > 0", name="ck_learning_concept_minutes"),
        sa.CheckConstraint("status IN ('active', 'deprecated')", name="ck_learning_concept_status"),
        sa.PrimaryKeyConstraint("concept_id"),
    )
    op.create_index("ix_learning_concepts_subject", "learning_concepts", ["subject", "status"])
    op.create_table(
        "learning_concept_edges",
        sa.Column("parent_concept_id", sa.String(length=100), nullable=False),
        sa.Column("child_concept_id", sa.String(length=100), nullable=False),
        sa.Column("relation_type", sa.String(length=30), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False),
        sa.CheckConstraint(
            "relation_type IN ('prerequisite', 'related', 'part_of')",
            name="ck_learning_concept_edge_relation",
        ),
        sa.CheckConstraint("weight > 0 AND weight <= 1", name="ck_learning_concept_edge_weight"),
        sa.ForeignKeyConstraint(
            ["child_concept_id"], ["learning_concepts.concept_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["parent_concept_id"], ["learning_concepts.concept_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("parent_concept_id", "child_concept_id", "relation_type"),
    )
    op.create_table(
        "learner_self_assessments",
        sa.Column("assessment_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("goal_id", sa.String(length=36), nullable=False),
        sa.Column("subject", sa.String(length=100), nullable=False),
        sa.Column("overall_level", sa.SmallInteger(), nullable=False),
        sa.Column("practical_experience", sa.Text(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("overall_level BETWEEN 0 AND 4", name="ck_self_assessment_level"),
        sa.CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_self_assessment_confidence"
        ),
        sa.CheckConstraint(
            "status IN ('active', 'superseded', 'expired')",
            name="ck_self_assessment_status",
        ),
        sa.ForeignKeyConstraint(["goal_id"], ["learning_goals.goal_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("assessment_id"),
    )
    op.create_index(
        "ix_self_assessments_user_goal",
        "learner_self_assessments",
        ["user_id", "goal_id", "status"],
    )
    op.create_table(
        "learner_self_assessment_items",
        sa.Column("assessment_item_id", sa.String(length=36), nullable=False),
        sa.Column("assessment_id", sa.String(length=36), nullable=False),
        sa.Column("concept_id", sa.String(length=100), nullable=False),
        sa.Column("self_reported_level", sa.SmallInteger(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("evidence_note", sa.Text(), nullable=True),
        sa.Column("source_quote", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("self_reported_level BETWEEN 0 AND 4", name="ck_assessment_item_level"),
        sa.CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_assessment_item_confidence"
        ),
        sa.ForeignKeyConstraint(
            ["assessment_id"], ["learner_self_assessments.assessment_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["concept_id"], ["learning_concepts.concept_id"]),
        sa.PrimaryKeyConstraint("assessment_item_id"),
        sa.UniqueConstraint("assessment_id", "concept_id", name="uq_assessment_concept"),
    )
    op.create_table(
        "study_plans",
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("goal_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("assessment_id", sa.String(length=36), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("generation_source", sa.String(length=50), nullable=False),
        sa.Column("prompt_version", sa.String(length=50), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("total_estimated_minutes", sa.Integer(), nullable=False),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("target_end_date", sa.Date(), nullable=False),
        sa.Column("supersedes_plan_id", sa.String(length=36), nullable=True),
        sa.Column("assumptions", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('draft', 'pending_confirmation', 'active', 'paused', "
            "'completed', 'superseded', 'cancelled')",
            name="ck_study_plan_status",
        ),
        sa.CheckConstraint("version > 0", name="ck_study_plan_version"),
        sa.CheckConstraint("total_estimated_minutes > 0", name="ck_study_plan_minutes"),
        sa.ForeignKeyConstraint(["assessment_id"], ["learner_self_assessments.assessment_id"]),
        sa.ForeignKeyConstraint(["goal_id"], ["learning_goals.goal_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["supersedes_plan_id"], ["study_plans.plan_id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("plan_id"),
        sa.UniqueConstraint("goal_id", "version", name="uq_study_plan_goal_version"),
    )
    op.create_index("ix_study_plans_user_status", "study_plans", ["user_id", "status"])
    op.create_table(
        "study_plan_items",
        sa.Column("plan_item_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("concept_id", sa.String(length=100), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("learning_objective", sa.Text(), nullable=False),
        sa.Column("estimated_minutes", sa.Integer(), nullable=False),
        sa.Column("scheduled_date", sa.Date(), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("completion_criteria", sa.Text(), nullable=False),
        sa.Column("resource_query", sa.Text(), nullable=False),
        sa.Column("strategy", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("sequence > 0", name="ck_study_plan_item_sequence"),
        sa.CheckConstraint("estimated_minutes > 0", name="ck_study_plan_item_minutes"),
        sa.CheckConstraint(
            "status IN ('not_started', 'in_progress', 'completed', 'skipped', "
            "'blocked', 'cancelled')",
            name="ck_study_plan_item_status",
        ),
        sa.ForeignKeyConstraint(["concept_id"], ["learning_concepts.concept_id"]),
        sa.ForeignKeyConstraint(["plan_id"], ["study_plans.plan_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("plan_item_id"),
        sa.UniqueConstraint("plan_id", "concept_id", name="uq_study_plan_item_concept"),
        sa.UniqueConstraint("plan_id", "sequence", name="uq_study_plan_item_sequence"),
    )
    op.create_index("ix_study_plan_items_plan_status", "study_plan_items", ["plan_id", "status"])
    op.create_table(
        "learning_progress_events",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("goal_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("plan_item_id", sa.String(length=36), nullable=True),
        sa.Column("event_type", sa.String(length=30), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("event_data", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "event_type IN ('started', 'completed', 'skipped', 'blocked', "
            "'rescheduled', 'user_feedback', 'plan_revised')",
            name="ck_learning_progress_event_type",
        ),
        sa.ForeignKeyConstraint(["goal_id"], ["learning_goals.goal_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["plan_id"], ["study_plans.plan_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["plan_item_id"], ["study_plan_items.plan_item_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["learner_users.user_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index(
        "ix_learning_progress_user_created",
        "learning_progress_events",
        ["user_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_learning_progress_user_created", table_name="learning_progress_events")
    op.drop_table("learning_progress_events")
    op.drop_index("ix_study_plan_items_plan_status", table_name="study_plan_items")
    op.drop_table("study_plan_items")
    op.drop_index("ix_study_plans_user_status", table_name="study_plans")
    op.drop_table("study_plans")
    op.drop_table("learner_self_assessment_items")
    op.drop_index("ix_self_assessments_user_goal", table_name="learner_self_assessments")
    op.drop_table("learner_self_assessments")
    op.drop_table("learning_concept_edges")
    op.drop_index("ix_learning_concepts_subject", table_name="learning_concepts")
    op.drop_table("learning_concepts")
    op.drop_index("ix_learning_goals_user_status", table_name="learning_goals")
    op.drop_table("learning_goals")
