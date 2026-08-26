from __future__ import annotations

import asyncio
from datetime import date
from typing import cast

import pytest

from studypilot.planning.catalog import ConceptCatalog, load_concept_catalog
from studypilot.planning.planner import DeterministicNarrativeGenerator, validate_narratives
from studypilot.planning.repository import PostgresPlanningRepository
from studypilot.planning.scheduler import InfeasiblePlanError, build_schedule, topological_concepts
from studypilot.planning.schemas import (
    ConceptEdgeView,
    GoalDraft,
    GoalView,
    PlanItemView,
    PlanNarratives,
    PlanNextItem,
    PlanningCommand,
    PlanningContext,
    PlanningToolRequest,
    PlanningToolResult,
    SelfAssessmentInput,
    SelfAssessmentItemInput,
    SelfAssessmentView,
    StudyPlanSummary,
    StudyPlanView,
)
from studypilot.planning.service import PlanningService
from studypilot.planning.tools import PlanningTool, _compact_payload


def _goal() -> GoalView:
    return GoalView(
        goal_id="goal-1",
        user_id="user-1",
        title="机器学习入门",
        subject="machine_learning",
        target_outcome="能够完成一个基础分类项目",
        deadline=date(2027, 1, 1),
        weekly_minutes=600,
        preferred_session_minutes=60,
        status="active",
        memory_sync_status="synced",
    )


def _assessment(catalog: ConceptCatalog) -> SelfAssessmentView:
    value = SelfAssessmentInput(
        goal_id="goal-1",
        overall_level=1,
        practical_experience="只看过概念",
        confidence=0.9,
        items=[
            SelfAssessmentItemInput(concept_id=item.concept_id, self_reported_level=1)
            for item in catalog.concepts
        ],
    )
    return SelfAssessmentView(
        assessment_id="assessment-1",
        user_id="user-1",
        subject="machine_learning",
        status="active",
        **value.model_dump(),
    )


def test_catalog_is_acyclic_and_prerequisites_precede_children() -> None:
    catalog = load_concept_catalog()
    ordered = topological_concepts(catalog)
    positions = {concept_id: index for index, concept_id in enumerate(ordered)}

    assert len(ordered) == 14
    for edge in catalog.edges:
        assert positions[edge.parent_concept_id] < positions[edge.child_concept_id]


def test_catalog_cycle_is_rejected() -> None:
    catalog = load_concept_catalog()
    cyclic = catalog.model_copy(
        update={
            "edges": [
                *catalog.edges,
                ConceptEdgeView(
                    parent_concept_id="random_forests",
                    child_concept_id="linear_algebra",
                ),
            ]
        }
    )

    with pytest.raises(ValueError, match="cycle"):
        topological_concepts(cyclic)


def test_self_report_reduces_time_but_never_silently_skips_a_concept() -> None:
    catalog = load_concept_catalog()
    levels = {item.concept_id: 4 for item in catalog.concepts}

    schedule = build_schedule(
        catalog,
        levels=levels,
        start_date=date(2026, 9, 1),
        deadline=date(2027, 1, 1),
        weekly_minutes=600,
    )

    assert len(schedule) == len(catalog.concepts)
    assert all(item.estimated_minutes >= 15 for item in schedule)
    original = sum(item.estimated_minutes for item in catalog.concepts)
    assert sum(item.estimated_minutes for item in schedule) < original


def test_infeasible_deadline_returns_actionable_error() -> None:
    catalog = load_concept_catalog()

    with pytest.raises(InfeasiblePlanError, match="建议至少预留"):
        build_schedule(
            catalog,
            levels={},
            start_date=date(2026, 9, 1),
            deadline=date(2026, 9, 2),
            weekly_minutes=60,
        )


def test_narrative_model_cannot_change_fixed_concept_order() -> None:
    catalog = load_concept_catalog()
    schedule = build_schedule(
        catalog,
        levels={},
        start_date=date(2026, 9, 1),
        deadline=date(2027, 1, 1),
        weekly_minutes=600,
    )
    valid = DeterministicNarrativeGenerator().generate(
        goal=_goal(), assessment=_assessment(catalog), schedule=schedule
    )
    invalid = PlanNarratives(items=list(reversed(valid.items)), assumptions=[])

    with pytest.raises(ValueError, match="fixed concept IDs"):
        validate_narratives(schedule, invalid)


class _FakePlanningService:
    async def create_goal(self, *, user_id: str, draft: GoalDraft) -> GoalView:
        return GoalView(
            goal_id="goal-1",
            user_id=user_id,
            status="pending_confirmation",
            memory_sync_status="not_required",
            **draft.model_dump(),
        )

    def context(self, *, user_id: str) -> PlanningContext:
        del user_id
        return PlanningContext()


def test_planning_tool_marks_goal_draft_as_requiring_confirmation() -> None:
    tool = PlanningTool(cast(PlanningService, _FakePlanningService()))
    request = PlanningToolRequest(
        command=PlanningCommand.CREATE_GOAL,
        goal=GoalDraft(
            title="机器学习入门",
            subject="machine_learning",
            target_outcome="能够完成一个基础分类项目",
            deadline=date(2027, 1, 1),
            weekly_minutes=600,
            preferred_session_minutes=60,
        ),
    )

    result = asyncio.run(tool.invoke(request, user_id="user-1"))

    assert isinstance(result, PlanningToolResult)
    assert result.success
    assert result.requires_confirmation
    assert result.payload.status == "pending_confirmation"
    assert set(result.payload.model_dump(exclude_none=True)) == {
        "goal_id",
        "title",
        "status",
        "deadline",
        "weekly_minutes",
        "item_count",
        "items",
    }


def test_plan_payload_only_includes_outline_when_user_needs_it() -> None:
    plan = StudyPlanView(
        plan_id="plan-1",
        goal_id="goal-1",
        user_id="user-1",
        assessment_id="assessment-1",
        version=1,
        status="pending_confirmation",
        total_estimated_minutes=90,
        start_date=date(2026, 9, 1),
        target_end_date=date(2027, 1, 1),
        assumptions=[],
        items=[
            PlanItemView(
                plan_item_id="item-1",
                concept_id="python_data_processing",
                sequence=1,
                title="Python 数据处理",
                estimated_minutes=90,
                scheduled_date=date(2026, 9, 1),
                learning_objective="掌握基础数据处理",
                completion_criteria="完成一次数据清洗",
                resource_query="如何使用 Pandas 完成数据清洗?",
                strategy={"type": "practice"},
                status="not_started",
            )
        ],
    )

    generated = _compact_payload(PlanningCommand.GENERATE_PLAN, plan)
    confirmed = _compact_payload(PlanningCommand.CONFIRM_PLAN, plan)

    assert generated.item_count == 1
    assert len(generated.items) == 1
    assert confirmed.item_count == 1
    assert confirmed.items == []


def test_user_assertion_commands_require_an_evidence_quote() -> None:
    with pytest.raises(ValueError, match="exact quote"):
        PlanningToolRequest(
            command=PlanningCommand.UPDATE_PROGRESS,
            plan_id="plan-1",
            plan_item_id="item-1",
            progress_status="completed",
        )


class _ResolverPlanningService:
    def __init__(self) -> None:
        self.context_calls = 0

    def context(self, *, user_id: str) -> PlanningContext:
        self.context_calls += 1
        return PlanningContext(
            active_goal=_goal().model_copy(update={"user_id": user_id}),
            active_plan=StudyPlanSummary(
                plan_id="plan-1",
                goal_id="goal-1",
                version=1,
                status="active",
                total_estimated_minutes=600,
                completed_items=0,
                total_items=2,
                next_items=[
                    PlanNextItem(
                        plan_item_id="item-1",
                        title="Python 数据处理",
                        status="not_started",
                        scheduled_date=date(2026, 9, 1),
                    ),
                    PlanNextItem(
                        plan_item_id="item-2",
                        title="线性代数基础",
                        status="not_started",
                        scheduled_date=date(2026, 9, 2),
                    ),
                ],
            ),
        )

    async def show_goal(self, *, user_id: str, goal_id: str | None) -> GoalView:
        del goal_id
        return _goal().model_copy(update={"user_id": user_id})


def test_tool_resolves_current_plan_next_item_and_progress_status() -> None:
    service = _ResolverPlanningService()
    tool = PlanningTool(cast(PlanningService, service))
    request = PlanningToolRequest(
        command=PlanningCommand.UPDATE_PROGRESS,
        evidence_quote="我已经开始学习计划中的第一个项目, 请更新为进行中",
    )

    context = tool.context(user_id="user-1")
    resolved = tool._resolve_request(request, context=context)

    assert resolved.goal_id == "goal-1"
    assert resolved.plan_id == "plan-1"
    assert resolved.plan_item_id == "item-1"
    assert resolved.progress_status == "in_progress"


def test_tool_resolves_current_goal_and_plan_for_confirmation() -> None:
    service = _ResolverPlanningService()
    tool = PlanningTool(cast(PlanningService, service))
    context = tool.context(user_id="user-1")

    goal_request = tool._resolve_request(
        PlanningToolRequest(
            command=PlanningCommand.CONFIRM_GOAL,
            evidence_quote="我确认这个目标",
        ),
        context=context,
    )
    plan_request = tool._resolve_request(
        PlanningToolRequest(
            command=PlanningCommand.CONFIRM_PLAN,
            evidence_quote="我确认这个计划",
        ),
        context=context,
    )

    assert goal_request.goal_id == "goal-1"
    assert plan_request.plan_id == "plan-1"


def test_tool_reuses_prefetched_context_without_querying_it_again() -> None:
    service = _ResolverPlanningService()
    tool = PlanningTool(cast(PlanningService, service))
    context = service.context(user_id="user-1")

    result = asyncio.run(
        tool.invoke(
            PlanningToolRequest(command=PlanningCommand.SHOW_GOAL),
            user_id="user-1",
            context=context,
        )
    )

    assert result.success
    assert service.context_calls == 1


def test_assessment_concept_names_normalize_to_controlled_ids() -> None:
    service = PlanningService(
        repository=cast(PostgresPlanningRepository, object()),
        catalog=load_concept_catalog(),
        narrative_generator=DeterministicNarrativeGenerator(),
    )
    value = SelfAssessmentInput(
        goal_id="model-guessed-goal",
        overall_level=2,
        items=[
            SelfAssessmentItemInput(
                concept_id="Python 数据处理",
                self_reported_level=3,
            ),
            SelfAssessmentItemInput(
                concept_id="概率与统计基础",
                self_reported_level=1,
            ),
        ],
    )

    normalized = service.normalize_assessment(value, goal_id="goal-1")

    assert normalized.goal_id == "goal-1"
    assert [item.concept_id for item in normalized.items] == [
        "python_data_processing",
        "probability_statistics",
    ]
