from __future__ import annotations

import os
from datetime import date
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from studypilot.config import get_settings
from studypilot.db.models import (
    AgentRun,
    LearnerSelfAssessment,
    LearnerUser,
    LearningGoal,
    LearningProgressEvent,
    LearningSessionEvent,
    StudyPlan,
    StudyPlanItem,
)
from studypilot.db.session import create_db_engine
from studypilot.execution.repository import PostgresExecutionRepository
from studypilot.execution.schemas import SessionOutcome, SessionStatus
from studypilot.planning.catalog import load_concept_catalog
from studypilot.planning.repository import PostgresPlanningRepository

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_INTEGRATION") != "1",
    reason="set RUN_POSTGRES_INTEGRATION=1 to use the local PostgreSQL database",
)


@pytest.mark.parametrize(
    ("outcome", "expected_item_status", "expected_progress_events"),
    [
        (SessionOutcome.COMPLETED, "completed", 2),
        (SessionOutcome.BLOCKED, "blocked", 2),
        (SessionOutcome.ABANDONED, "not_started", 1),
    ],
)
def test_session_lifecycle_is_owned_atomic_and_idempotent(
    outcome: SessionOutcome,
    expected_item_status: str,
    expected_progress_events: int,
) -> None:
    engine = create_db_engine(get_settings())
    user_id = str(uuid4())
    other_user_id = str(uuid4())
    run_id = str(uuid4())
    goal_id = str(uuid4())
    assessment_id = str(uuid4())
    plan_id = str(uuid4())
    plan_item_id = str(uuid4())
    try:
        PostgresPlanningRepository(engine).seed_catalog(load_concept_catalog())
        with Session(engine) as db, db.begin():
            db.add_all(
                [
                    LearnerUser(user_id=user_id, status="active"),
                    LearnerUser(user_id=other_user_id, status="active"),
                ]
            )
            db.flush()
            db.add(
                AgentRun(
                    run_id=run_id,
                    user_id=user_id,
                    agent_id="execution-integration-test",
                    status="running",
                )
            )
            db.flush()
            db.add(
                LearningGoal(
                    goal_id=goal_id,
                    user_id=user_id,
                    title="执行模块集成测试",
                    subject="machine_learning",
                    target_outcome="验证执行会话事务",
                    current_background="已经理解决策树",
                    deadline=date(2027, 1, 1),
                    weekly_minutes=300,
                    preferred_session_minutes=30,
                    status="active",
                    priority=3,
                    constraints={},
                    memory_sync_status="not_required",
                )
            )
            db.flush()
            db.add(
                LearnerSelfAssessment(
                    assessment_id=assessment_id,
                    user_id=user_id,
                    goal_id=goal_id,
                    subject="machine_learning",
                    overall_level=2,
                    confidence=1.0,
                    status="active",
                )
            )
            db.flush()
            db.add(
                StudyPlan(
                    plan_id=plan_id,
                    goal_id=goal_id,
                    user_id=user_id,
                    assessment_id=assessment_id,
                    version=1,
                    status="active",
                    generation_source="integration_test",
                    prompt_version="integration_test",
                    input_hash="0" * 64,
                    total_estimated_minutes=30,
                    start_date=date(2026, 8, 26),
                    target_end_date=date(2027, 1, 1),
                    assumptions=[],
                )
            )
            db.flush()
            db.add(
                StudyPlanItem(
                    plan_item_id=plan_item_id,
                    plan_id=plan_id,
                    concept_id="random_forests",
                    sequence=1,
                    title="随机森林",
                    learning_objective="解释方差降低机制",
                    estimated_minutes=30,
                    scheduled_date=date(2026, 8, 26),
                    status="not_started",
                    completion_criteria="能解释 bagging 和特征采样",
                    resource_query="random forest variance",
                    strategy={},
                )
            )

        repository = PostgresExecutionRepository(engine)
        started = repository.start_session(
            user_id=user_id, run_id=run_id, plan_item_id=plan_item_id
        )
        duplicate_start = repository.start_session(
            user_id=user_id, run_id=run_id, plan_item_id=plan_item_id
        )
        assert duplicate_start.session_id == started.session_id
        assert repository.get_session(user_id=other_user_id, session_id=started.session_id) is None

        ended = repository.end_session(
            user_id=user_id,
            session_id=started.session_id,
            outcome=outcome,
            evidence_quote="我明确结束这一节",
        )
        duplicate_end = repository.end_session(
            user_id=user_id,
            session_id=started.session_id,
            outcome=outcome,
            evidence_quote="我明确结束这一节",
        )
        assert ended.status is SessionStatus(outcome.value)
        assert duplicate_end.status is SessionStatus(outcome.value)

        with pytest.raises(ValueError, match="current user"):
            repository.end_session(
                user_id=other_user_id,
                session_id=started.session_id,
                outcome=SessionOutcome.BLOCKED,
                evidence_quote="我卡住了",
            )

        with Session(engine) as db:
            item = db.get(StudyPlanItem, plan_item_id)
            assert item is not None and item.status == expected_item_status
            session_events = db.scalar(
                select(func.count(LearningSessionEvent.event_id)).where(
                    LearningSessionEvent.session_id == started.session_id
                )
            )
            progress_events = db.scalar(
                select(func.count(LearningProgressEvent.event_id)).where(
                    LearningProgressEvent.plan_item_id == plan_item_id,
                    LearningProgressEvent.source == "learning_session",
                )
            )
            assert session_events == 2
            assert progress_events == expected_progress_events
    finally:
        with Session(engine) as db, db.begin():
            user = db.get(LearnerUser, user_id)
            other = db.get(LearnerUser, other_user_id)
            if user is not None:
                db.delete(user)
            if other is not None:
                db.delete(other)
        engine.dispose()
