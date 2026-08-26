from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from studypilot.db.models import (
    LearningGoal,
    LearningProgressEvent,
    LearningSession,
    LearningSessionEvent,
    StudyPlan,
    StudyPlanItem,
)
from studypilot.execution.schemas import (
    ExecutionEventView,
    LearningSessionView,
    SessionEndedEventData,
    SessionEventType,
    SessionOutcome,
    SessionStartedEventData,
    SessionStatus,
)


class PostgresExecutionRepository:
    """Canonical, user-scoped storage with atomic session transitions."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def start_session(
        self,
        *,
        user_id: str,
        run_id: str | None,
        plan_item_id: str | None,
    ) -> LearningSessionView:
        with Session(self._engine) as db, db.begin():
            active = db.scalars(
                select(LearningSession).where(
                    LearningSession.user_id == user_id,
                    LearningSession.status == SessionStatus.ACTIVE.value,
                )
            ).first()
            if active is not None:
                return _session_view(db, active)

            statement = (
                select(StudyPlanItem, StudyPlan, LearningGoal)
                .join(StudyPlan, StudyPlan.plan_id == StudyPlanItem.plan_id)
                .join(LearningGoal, LearningGoal.goal_id == StudyPlan.goal_id)
                .where(
                    StudyPlan.user_id == user_id,
                    StudyPlan.status == "active",
                    LearningGoal.user_id == user_id,
                )
            )
            if plan_item_id is not None:
                statement = statement.where(StudyPlanItem.plan_item_id == plan_item_id)
            else:
                statement = statement.where(
                    StudyPlanItem.status.not_in(["completed", "skipped", "cancelled"])
                ).order_by(StudyPlanItem.sequence)
            row = db.execute(statement).first()
            if row is None:
                raise ValueError("no runnable item exists in the user's active study plan")
            item, plan, goal = row
            if item.status == "completed":
                raise ValueError("completed plan items cannot start a new session")
            record = LearningSession(
                session_id=str(uuid4()),
                user_id=user_id,
                run_id=run_id,
                goal_id=goal.goal_id,
                plan_id=plan.plan_id,
                plan_item_id=item.plan_item_id,
                status=SessionStatus.ACTIVE.value,
            )
            item.status = "in_progress"
            db.add(record)
            db.flush()
            db.add(
                LearningSessionEvent(
                    event_id=str(uuid4()),
                    session_id=record.session_id,
                    user_id=user_id,
                    event_type=SessionEventType.STARTED.value,
                    event_data=SessionStartedEventData(
                        plan_item_id=item.plan_item_id, item_title=item.title
                    ).model_dump(mode="json"),
                    idempotency_key="session:start",
                )
            )
            db.add(
                LearningProgressEvent(
                    event_id=str(uuid4()),
                    user_id=user_id,
                    goal_id=goal.goal_id,
                    plan_id=plan.plan_id,
                    plan_item_id=item.plan_item_id,
                    event_type="started",
                    source="learning_session",
                    event_data={"session_id": record.session_id},
                )
            )
            db.flush()
            return _session_view(db, record)

    def get_session(
        self, *, user_id: str, session_id: str | None = None
    ) -> LearningSessionView | None:
        statement = select(LearningSession).where(LearningSession.user_id == user_id)
        if session_id is not None:
            statement = statement.where(LearningSession.session_id == session_id)
        else:
            statement = statement.order_by(
                (LearningSession.status == SessionStatus.ACTIVE.value).desc(),
                LearningSession.started_at.desc(),
            )
        with Session(self._engine) as db:
            record = db.scalars(statement).first()
            return _session_view(db, record) if record is not None else None

    def get_event(
        self, *, user_id: str, session_id: str, idempotency_key: str
    ) -> ExecutionEventView | None:
        with Session(self._engine) as db:
            record = db.scalars(
                select(LearningSessionEvent).where(
                    LearningSessionEvent.user_id == user_id,
                    LearningSessionEvent.session_id == session_id,
                    LearningSessionEvent.idempotency_key == idempotency_key,
                )
            ).first()
            return _event_view(record) if record is not None else None

    def append_event(
        self,
        *,
        user_id: str,
        session_id: str,
        event_type: SessionEventType,
        event_data: dict[str, object],
        idempotency_key: str,
    ) -> ExecutionEventView:
        with Session(self._engine) as db, db.begin():
            session_record = _owned_session(db, session_id, user_id)
            if session_record.status != SessionStatus.ACTIVE.value:
                raise ValueError("events can only be appended to an active learning session")
            existing = db.scalars(
                select(LearningSessionEvent).where(
                    LearningSessionEvent.session_id == session_id,
                    LearningSessionEvent.idempotency_key == idempotency_key,
                )
            ).first()
            if existing is not None:
                return _event_view(existing)
            record = LearningSessionEvent(
                event_id=str(uuid4()),
                session_id=session_id,
                user_id=user_id,
                event_type=event_type.value,
                event_data=event_data,
                idempotency_key=idempotency_key,
            )
            db.add(record)
            db.flush()
            db.refresh(record)
            return _event_view(record)

    def end_session(
        self,
        *,
        user_id: str,
        session_id: str,
        outcome: SessionOutcome,
        evidence_quote: str,
    ) -> LearningSessionView:
        with Session(self._engine) as db, db.begin():
            record = db.scalars(
                select(LearningSession)
                .where(LearningSession.session_id == session_id)
                .with_for_update()
            ).first()
            if record is None or record.user_id != user_id:
                raise ValueError("record does not belong to the current user")
            if record.status != SessionStatus.ACTIVE.value:
                return _session_view(db, record)

            now = datetime.now(UTC)
            record.status = outcome.value
            record.ended_at = now
            item = db.get(StudyPlanItem, record.plan_item_id)
            if item is None:
                raise RuntimeError("learning session refers to a missing plan item")
            progress_type: str | None = None
            if outcome is SessionOutcome.COMPLETED:
                item.status = "completed"
                progress_type = "completed"
            elif outcome is SessionOutcome.BLOCKED:
                item.status = "blocked"
                progress_type = "blocked"
            else:
                item.status = "not_started"

            event_key = f"session:end:{outcome.value}"
            db.add(
                LearningSessionEvent(
                    event_id=str(uuid4()),
                    session_id=session_id,
                    user_id=user_id,
                    event_type=outcome.value,
                    event_data=SessionEndedEventData(
                        outcome=outcome, evidence_quote=evidence_quote
                    ).model_dump(mode="json"),
                    idempotency_key=event_key,
                )
            )
            if progress_type is not None:
                db.add(
                    LearningProgressEvent(
                        event_id=str(uuid4()),
                        user_id=user_id,
                        goal_id=record.goal_id,
                        plan_id=record.plan_id,
                        plan_item_id=record.plan_item_id,
                        event_type=progress_type,
                        source="learning_session",
                        event_data={
                            "session_id": session_id,
                            "evidence_quote": evidence_quote,
                        },
                    )
                )
            db.flush()
            return _session_view(db, record)


def _owned_session(db: Session, session_id: str, user_id: str) -> LearningSession:
    record = db.get(LearningSession, session_id)
    if record is None or record.user_id != user_id:
        raise ValueError("record does not belong to the current user")
    return record


def _session_view(db: Session, record: LearningSession) -> LearningSessionView:
    item = db.get(StudyPlanItem, record.plan_item_id)
    goal = db.get(LearningGoal, record.goal_id)
    if item is None or goal is None:
        raise RuntimeError("learning session context is incomplete")
    return LearningSessionView(
        session_id=record.session_id,
        user_id=record.user_id,
        run_id=record.run_id,
        goal_id=record.goal_id,
        plan_id=record.plan_id,
        plan_item_id=record.plan_item_id,
        item_title=item.title,
        learning_objective=item.learning_objective,
        completion_criteria=item.completion_criteria,
        resource_query=item.resource_query,
        goal_background=goal.current_background,
        subject=goal.subject,
        status=SessionStatus(record.status),
        started_at=record.started_at,
        ended_at=record.ended_at,
    )


def _event_view(record: LearningSessionEvent) -> ExecutionEventView:
    return ExecutionEventView(
        event_id=record.event_id,
        session_id=record.session_id,
        event_type=SessionEventType(record.event_type),
        event_data=record.event_data,
        idempotency_key=record.idempotency_key,
        created_at=record.created_at,
    )
