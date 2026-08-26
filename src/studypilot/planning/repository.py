from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from studypilot.db.models import (
    LearnerSelfAssessment,
    LearnerSelfAssessmentItem,
    LearningConcept,
    LearningConceptEdge,
    LearningGoal,
    LearningProgressEvent,
    StudyPlan,
    StudyPlanItem,
)
from studypilot.planning.catalog import ConceptCatalog
from studypilot.planning.schemas import (
    GoalDraft,
    GoalView,
    PlanItemNarrative,
    PlanItemView,
    PlanNextItem,
    ScheduledConcept,
    SelfAssessmentInput,
    SelfAssessmentItemInput,
    SelfAssessmentView,
    StudyPlanSummary,
    StudyPlanView,
)


class PostgresPlanningRepository:
    """User-scoped canonical storage for planning data."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def seed_catalog(self, catalog: ConceptCatalog) -> int:
        with Session(self._engine) as session, session.begin():
            for item in catalog.concepts:
                record = session.get(LearningConcept, item.concept_id)
                values = item.model_dump()
                if record is None:
                    session.add(LearningConcept(**values, status="active", version=catalog.version))
                else:
                    for key, value in values.items():
                        setattr(record, key, value)
                    record.status = "active"
                    record.version = catalog.version
            for edge in catalog.edges:
                edge_key = (
                    edge.parent_concept_id,
                    edge.child_concept_id,
                    edge.relation_type,
                )
                if session.get(LearningConceptEdge, edge_key) is None:
                    session.add(LearningConceptEdge(**edge.model_dump(), weight=1.0))
        return len(catalog.concepts)

    def create_goal(self, *, user_id: str, draft: GoalDraft) -> GoalView:
        record = LearningGoal(
            goal_id=str(uuid4()),
            user_id=user_id,
            **draft.model_dump(),
            status="pending_confirmation",
            memory_sync_status="not_required",
        )
        with Session(self._engine) as session, session.begin():
            session.add(record)
            session.flush()
            session.refresh(record)
            session.expunge(record)
        return _goal_view(record)

    def get_goal(self, *, user_id: str, goal_id: str | None = None) -> GoalView | None:
        statement = select(LearningGoal).where(LearningGoal.user_id == user_id)
        if goal_id is not None:
            statement = statement.where(LearningGoal.goal_id == goal_id)
        else:
            statement = statement.where(
                LearningGoal.status.in_(["active", "pending_confirmation"])
            ).order_by(LearningGoal.updated_at.desc())
        with Session(self._engine) as session:
            record = session.scalars(statement).first()
        return _goal_view(record) if record is not None else None

    def confirm_goal(self, *, user_id: str, goal_id: str) -> GoalView:
        with Session(self._engine) as session, session.begin():
            record = _owned_goal(session, goal_id, user_id)
            if record.status not in {"pending_confirmation", "active"}:
                raise ValueError("only a pending learning goal can be confirmed")
            record.status = "active"
            record.memory_sync_status = "pending"
            session.flush()
            session.refresh(record)
            session.expunge(record)
        return _goal_view(record)

    def mark_goal_memory_sync(self, *, user_id: str, goal_id: str, succeeded: bool) -> None:
        with Session(self._engine) as session, session.begin():
            record = _owned_goal(session, goal_id, user_id)
            record.memory_sync_status = "synced" if succeeded else "failed"

    def save_assessment(self, *, user_id: str, value: SelfAssessmentInput) -> SelfAssessmentView:
        with Session(self._engine) as session, session.begin():
            goal = _owned_goal(session, value.goal_id, user_id)
            if goal.status != "active":
                raise ValueError("confirm the learning goal before self-assessment")
            subject = goal.subject
            known = set(
                session.scalars(
                    select(LearningConcept.concept_id).where(
                        LearningConcept.concept_id.in_([item.concept_id for item in value.items]),
                        LearningConcept.subject == subject,
                        LearningConcept.status == "active",
                    )
                )
            )
            requested = {item.concept_id for item in value.items}
            if known != requested:
                raise ValueError("self-assessment contains unknown or out-of-subject concepts")
            now = datetime.now(UTC)
            active = session.scalars(
                select(LearnerSelfAssessment).where(
                    LearnerSelfAssessment.user_id == user_id,
                    LearnerSelfAssessment.goal_id == value.goal_id,
                    LearnerSelfAssessment.status == "active",
                )
            )
            for prior in active:
                prior.status = "superseded"
                prior.superseded_at = now
            assessment_id = str(uuid4())
            record = LearnerSelfAssessment(
                assessment_id=assessment_id,
                user_id=user_id,
                goal_id=value.goal_id,
                subject=subject,
                overall_level=value.overall_level,
                practical_experience=value.practical_experience,
                confidence=value.confidence,
                status="active",
            )
            session.add(record)
            for item in value.items:
                session.add(
                    LearnerSelfAssessmentItem(
                        assessment_item_id=str(uuid4()),
                        assessment_id=assessment_id,
                        **item.model_dump(),
                    )
                )
            session.flush()
            session.expunge(record)
        return SelfAssessmentView(
            assessment_id=assessment_id,
            user_id=user_id,
            subject=subject,
            status="active",
            **value.model_dump(),
        )

    def get_assessment(self, *, user_id: str, goal_id: str) -> SelfAssessmentView | None:
        statement = select(LearnerSelfAssessment).where(
            LearnerSelfAssessment.user_id == user_id,
            LearnerSelfAssessment.goal_id == goal_id,
            LearnerSelfAssessment.status == "active",
        )
        with Session(self._engine) as session:
            record = session.scalars(statement).first()
            if record is None:
                return None
            items = list(
                session.scalars(
                    select(LearnerSelfAssessmentItem).where(
                        LearnerSelfAssessmentItem.assessment_id == record.assessment_id
                    )
                )
            )
            return SelfAssessmentView(
                assessment_id=record.assessment_id,
                user_id=record.user_id,
                goal_id=record.goal_id,
                subject=record.subject,
                overall_level=record.overall_level,
                practical_experience=record.practical_experience,
                confidence=record.confidence,
                status=record.status,
                items=[_assessment_item(item) for item in items],
            )

    def create_plan(
        self,
        *,
        user_id: str,
        goal: GoalView,
        assessment: SelfAssessmentView,
        schedule: list[ScheduledConcept],
        narratives: dict[str, PlanItemNarrative],
        assumptions: list[str],
        input_hash: str,
        start_date: date,
    ) -> StudyPlanView:
        with Session(self._engine) as session, session.begin():
            latest = session.scalar(
                select(func.max(StudyPlan.version)).where(StudyPlan.goal_id == goal.goal_id)
            )
            version = int(latest or 0) + 1
            previous = session.scalars(
                select(StudyPlan)
                .where(StudyPlan.goal_id == goal.goal_id)
                .order_by(StudyPlan.version.desc())
            ).first()
            plan_id = str(uuid4())
            record = StudyPlan(
                plan_id=plan_id,
                goal_id=goal.goal_id,
                user_id=user_id,
                assessment_id=assessment.assessment_id,
                version=version,
                status="pending_confirmation",
                generation_source="deterministic_plus_qwen",
                prompt_version="study_plan_narratives_v1",
                input_hash=input_hash,
                total_estimated_minutes=sum(item.estimated_minutes for item in schedule),
                start_date=start_date,
                target_end_date=goal.deadline,
                supersedes_plan_id=previous.plan_id if previous else None,
                assumptions=assumptions,
            )
            session.add(record)
            plan_items: list[StudyPlanItem] = []
            for item in schedule:
                narrative = narratives[item.concept_id]
                plan_item = StudyPlanItem(
                    plan_item_id=str(uuid4()),
                    plan_id=plan_id,
                    concept_id=item.concept_id,
                    sequence=item.sequence,
                    title=item.title,
                    estimated_minutes=item.estimated_minutes,
                    scheduled_date=item.scheduled_date,
                    learning_objective=narrative.learning_objective,
                    completion_criteria=narrative.completion_criteria,
                    resource_query=narrative.resource_query,
                    strategy=narrative.strategy,
                    status="not_started",
                )
                session.add(plan_item)
                plan_items.append(plan_item)
            session.flush()
            return _plan_view(record, plan_items)

    def get_plan(
        self, *, user_id: str, plan_id: str | None = None, goal_id: str | None = None
    ) -> StudyPlanView | None:
        statement = select(StudyPlan).where(StudyPlan.user_id == user_id)
        if plan_id:
            statement = statement.where(StudyPlan.plan_id == plan_id)
        elif goal_id:
            statement = statement.where(StudyPlan.goal_id == goal_id).order_by(
                StudyPlan.version.desc()
            )
        else:
            statement = statement.where(
                StudyPlan.status.in_(["active", "pending_confirmation"])
            ).order_by(StudyPlan.created_at.desc())
        with Session(self._engine) as session:
            record = session.scalars(statement).first()
            if record is None:
                return None
            items = list(
                session.scalars(
                    select(StudyPlanItem)
                    .where(StudyPlanItem.plan_id == record.plan_id)
                    .order_by(StudyPlanItem.sequence)
                )
            )
            return _plan_view(record, items)

    def get_plan_summary(
        self, *, user_id: str, goal_id: str | None = None
    ) -> StudyPlanSummary | None:
        statement = select(StudyPlan).where(StudyPlan.user_id == user_id)
        if goal_id is not None:
            statement = statement.where(StudyPlan.goal_id == goal_id).order_by(
                StudyPlan.version.desc()
            )
        else:
            statement = statement.where(
                StudyPlan.status.in_(["active", "pending_confirmation"])
            ).order_by(StudyPlan.created_at.desc())
        with Session(self._engine) as session:
            record = session.scalars(statement).first()
            if record is None:
                return None
            total_items, completed_items = session.execute(
                select(
                    func.count(StudyPlanItem.plan_item_id),
                    func.count(StudyPlanItem.plan_item_id).filter(
                        StudyPlanItem.status == "completed"
                    ),
                ).where(StudyPlanItem.plan_id == record.plan_id)
            ).one()
            next_rows = session.execute(
                select(
                    StudyPlanItem.plan_item_id,
                    StudyPlanItem.title,
                    StudyPlanItem.status,
                    StudyPlanItem.scheduled_date,
                )
                .where(
                    StudyPlanItem.plan_id == record.plan_id,
                    StudyPlanItem.status != "completed",
                )
                .order_by(StudyPlanItem.sequence)
                .limit(3)
            ).all()
            return StudyPlanSummary(
                plan_id=record.plan_id,
                goal_id=record.goal_id,
                version=record.version,
                status=record.status,
                total_estimated_minutes=record.total_estimated_minutes,
                completed_items=completed_items,
                total_items=total_items,
                next_items=[
                    PlanNextItem(
                        plan_item_id=row.plan_item_id,
                        title=row.title,
                        status=row.status,
                        scheduled_date=row.scheduled_date,
                    )
                    for row in next_rows
                ],
            )

    def confirm_plan(self, *, user_id: str, plan_id: str) -> StudyPlanView:
        with Session(self._engine) as session, session.begin():
            record = _owned_plan(session, plan_id, user_id)
            if record.status not in {"pending_confirmation", "active"}:
                raise ValueError("only a pending study plan can be confirmed")
            active = session.scalars(
                select(StudyPlan).where(
                    StudyPlan.user_id == user_id,
                    StudyPlan.goal_id == record.goal_id,
                    StudyPlan.status == "active",
                    StudyPlan.plan_id != plan_id,
                )
            )
            for prior in active:
                prior.status = "superseded"
            record.status = "active"
            record.confirmed_at = datetime.now(UTC)
            items = list(
                session.scalars(
                    select(StudyPlanItem)
                    .where(StudyPlanItem.plan_id == record.plan_id)
                    .order_by(StudyPlanItem.sequence)
                )
            )
            session.flush()
            return _plan_view(record, items)

    def update_progress(
        self,
        *,
        user_id: str,
        plan_id: str,
        plan_item_id: str,
        status: str,
        feedback: str | None,
    ) -> StudyPlanView:
        allowed = {"in_progress", "completed", "skipped", "blocked"}
        if status not in allowed:
            raise ValueError(f"progress status must be one of {sorted(allowed)}")
        with Session(self._engine) as session, session.begin():
            plan = _owned_plan(session, plan_id, user_id)
            if plan.status != "active":
                raise ValueError("progress can only update a confirmed active plan")
            item = session.get(StudyPlanItem, plan_item_id)
            if item is None or item.plan_id != plan_id:
                raise ValueError("plan item does not belong to the current plan")
            item.status = status
            event_type = "started" if status == "in_progress" else status
            session.add(
                LearningProgressEvent(
                    event_id=str(uuid4()),
                    user_id=user_id,
                    goal_id=plan.goal_id,
                    plan_id=plan_id,
                    plan_item_id=plan_item_id,
                    event_type=event_type,
                    source="explicit_user_update",
                    event_data={"feedback": feedback} if feedback else {},
                )
            )
            items = list(
                session.scalars(
                    select(StudyPlanItem)
                    .where(StudyPlanItem.plan_id == plan_id)
                    .order_by(StudyPlanItem.sequence)
                )
            )
            session.flush()
            return _plan_view(plan, items)


def _owned_goal(session: Session, key: str, user_id: str) -> LearningGoal:
    record = session.get(LearningGoal, key)
    if record is None or record.user_id != user_id:
        raise ValueError("record does not belong to the current user")
    return record


def _owned_plan(session: Session, key: str, user_id: str) -> StudyPlan:
    record = session.get(StudyPlan, key)
    if record is None or record.user_id != user_id:
        raise ValueError("record does not belong to the current user")
    return record


def _goal_view(record: LearningGoal) -> GoalView:
    return GoalView(
        goal_id=record.goal_id,
        user_id=record.user_id,
        title=record.title,
        subject=record.subject,
        target_outcome=record.target_outcome,
        current_background=record.current_background,
        deadline=record.deadline,
        weekly_minutes=record.weekly_minutes,
        preferred_session_minutes=record.preferred_session_minutes,
        priority=record.priority,
        constraints=record.constraints,
        status=record.status,
        memory_sync_status=record.memory_sync_status,
    )


def _assessment_item(record: LearnerSelfAssessmentItem) -> SelfAssessmentItemInput:
    return SelfAssessmentItemInput(
        concept_id=record.concept_id,
        self_reported_level=record.self_reported_level,
        confidence=record.confidence,
        evidence_note=record.evidence_note,
        source_quote=record.source_quote,
    )


def _plan_view(record: StudyPlan, items: list[StudyPlanItem]) -> StudyPlanView:
    return StudyPlanView(
        plan_id=record.plan_id,
        goal_id=record.goal_id,
        user_id=record.user_id,
        assessment_id=record.assessment_id,
        version=record.version,
        status=record.status,
        total_estimated_minutes=record.total_estimated_minutes,
        start_date=record.start_date,
        target_end_date=record.target_end_date,
        assumptions=list(record.assumptions),
        items=[
            PlanItemView(
                plan_item_id=item.plan_item_id,
                concept_id=item.concept_id,
                sequence=item.sequence,
                title=item.title,
                learning_objective=item.learning_objective,
                estimated_minutes=item.estimated_minutes,
                scheduled_date=item.scheduled_date,
                status=item.status,
                completion_criteria=item.completion_criteria,
                resource_query=item.resource_query,
                strategy=item.strategy,
            )
            for item in items
        ],
    )
