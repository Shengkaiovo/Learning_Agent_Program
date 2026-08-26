from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import date

from studypilot.memory.schemas import MemoryScope, MemoryType, MemoryWrite
from studypilot.memory.service import MemoryService
from studypilot.planning.catalog import ConceptCatalog
from studypilot.planning.planner import NarrativeGenerator
from studypilot.planning.repository import PostgresPlanningRepository
from studypilot.planning.scheduler import build_schedule
from studypilot.planning.schemas import (
    ConceptOption,
    GoalDraft,
    GoalView,
    PlanningContext,
    SelfAssessmentInput,
    SelfAssessmentView,
    StudyPlanView,
)


class PlanningService:
    def __init__(
        self,
        *,
        repository: PostgresPlanningRepository,
        catalog: ConceptCatalog,
        narrative_generator: NarrativeGenerator,
        memory_service: MemoryService | None = None,
    ) -> None:
        self._repository = repository
        self._catalog = catalog
        self._narrative_generator = narrative_generator
        self._memory_service = memory_service

    def seed_catalog(self) -> int:
        return self._repository.seed_catalog(self._catalog)

    async def create_goal(self, *, user_id: str, draft: GoalDraft) -> GoalView:
        if draft.subject != self._catalog.subject:
            raise ValueError(f"first version only supports subject={self._catalog.subject}")
        return await asyncio.to_thread(self._repository.create_goal, user_id=user_id, draft=draft)

    async def show_goal(self, *, user_id: str, goal_id: str | None) -> GoalView | None:
        return await asyncio.to_thread(self._repository.get_goal, user_id=user_id, goal_id=goal_id)

    async def confirm_goal(self, *, user_id: str, goal_id: str) -> GoalView:
        goal = await asyncio.to_thread(
            self._repository.confirm_goal, user_id=user_id, goal_id=goal_id
        )
        if self._memory_service is None:
            await asyncio.to_thread(
                self._repository.mark_goal_memory_sync,
                user_id=user_id,
                goal_id=goal_id,
                succeeded=False,
            )
            return await self.show_goal(user_id=user_id, goal_id=goal_id) or goal
        write = MemoryWrite(
            content=(
                f"用户已确认学习目标: {goal.title}; 目标结果: {goal.target_outcome}; "
                f"截止日期: {goal.deadline.isoformat()}; 每周投入 {goal.weekly_minutes} 分钟。"
            ),
            memory_scope=MemoryScope.LONG_TERM,
            memory_type=MemoryType.LEARNING_GOAL,
            subject=goal.subject,
            topic=goal.title,
            source="confirmed_learning_goal",
            confidence=1.0,
            importance=0.9,
            attributes={"goal_id": goal.goal_id, "canonical_store": "postgresql"},
        )
        try:
            await self._memory_service.add(
                write,
                user_id=user_id,
                run_id=None,
                idempotency_key=f"goal:{goal.goal_id}:confirmed",
            )
        except Exception:
            await asyncio.to_thread(
                self._repository.mark_goal_memory_sync,
                user_id=user_id,
                goal_id=goal_id,
                succeeded=False,
            )
        else:
            await asyncio.to_thread(
                self._repository.mark_goal_memory_sync,
                user_id=user_id,
                goal_id=goal_id,
                succeeded=True,
            )
        return await self.show_goal(user_id=user_id, goal_id=goal_id) or goal

    async def save_assessment(
        self, *, user_id: str, value: SelfAssessmentInput
    ) -> SelfAssessmentView:
        assessment = await asyncio.to_thread(
            self._repository.save_assessment, user_id=user_id, value=value
        )
        gaps = [item for item in assessment.items if item.self_reported_level <= 1]
        if (gaps or assessment.overall_level <= 1) and self._memory_service is not None:
            names = {item.concept_id for item in gaps}
            named_gaps = "、".join(
                concept.name for concept in self._catalog.concepts if concept.concept_id in names
            )
            summary = named_gaps or f"{assessment.subject}整体基础"
            try:
                await self._memory_service.add(
                    MemoryWrite(
                        content=(
                            f"用户自评在以下主题基础较弱: {summary}。"
                            "这只是用户自评, 不是客观测评结论。"
                        ),
                        memory_scope=MemoryScope.LONG_TERM,
                        memory_type=MemoryType.SELF_REPORTED_GAP,
                        subject=assessment.subject,
                        topic="self_assessment",
                        source="explicit_self_assessment",
                        confidence=assessment.confidence,
                        importance=0.7,
                        attributes={
                            "assessment_id": assessment.assessment_id,
                            "goal_id": assessment.goal_id,
                            "canonical_store": "postgresql",
                        },
                    ),
                    user_id=user_id,
                    run_id=None,
                    idempotency_key=f"assessment:{assessment.assessment_id}:gaps",
                )
            except Exception:
                pass
        return assessment

    async def show_assessment(self, *, user_id: str, goal_id: str) -> SelfAssessmentView | None:
        return await asyncio.to_thread(
            self._repository.get_assessment, user_id=user_id, goal_id=goal_id
        )

    async def generate_plan(
        self, *, user_id: str, goal_id: str, start_date: date | None = None
    ) -> StudyPlanView:
        return await asyncio.to_thread(
            self._generate_plan,
            user_id=user_id,
            goal_id=goal_id,
            start_date=start_date,
        )

    def _generate_plan(
        self, *, user_id: str, goal_id: str, start_date: date | None
    ) -> StudyPlanView:
        goal = self._repository.get_goal(user_id=user_id, goal_id=goal_id)
        if goal is None or goal.status != "active":
            raise ValueError("an active confirmed learning goal is required")
        assessment = self._repository.get_assessment(user_id=user_id, goal_id=goal_id)
        if assessment is None:
            raise ValueError("ask the user for a self-assessment before generating a plan")
        start = start_date or date.today()
        levels = {
            concept.concept_id: assessment.overall_level for concept in self._catalog.concepts
        }
        levels.update({item.concept_id: item.self_reported_level for item in assessment.items})
        schedule = build_schedule(
            self._catalog,
            levels=levels,
            start_date=start,
            deadline=goal.deadline,
            weekly_minutes=goal.weekly_minutes,
        )
        narratives = self._narrative_generator.generate(
            goal=goal, assessment=assessment, schedule=schedule
        )
        narrative_map = {item.concept_id: item for item in narratives.items}
        digest = hashlib.sha256(
            json.dumps(
                {
                    "goal": goal.model_dump(mode="json"),
                    "assessment": assessment.model_dump(mode="json"),
                    "schedule": [item.model_dump(mode="json") for item in schedule],
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        return self._repository.create_plan(
            user_id=user_id,
            goal=goal,
            assessment=assessment,
            schedule=schedule,
            narratives=narrative_map,
            assumptions=[
                *narratives.assumptions,
                "未逐项自评的概念沿用用户的整体自评等级。",
            ],
            input_hash=digest,
            start_date=start,
        )

    async def show_plan(
        self, *, user_id: str, plan_id: str | None, goal_id: str | None
    ) -> StudyPlanView | None:
        return await asyncio.to_thread(
            self._repository.get_plan,
            user_id=user_id,
            plan_id=plan_id,
            goal_id=goal_id,
        )

    async def confirm_plan(self, *, user_id: str, plan_id: str) -> StudyPlanView:
        return await asyncio.to_thread(
            self._repository.confirm_plan, user_id=user_id, plan_id=plan_id
        )

    async def update_progress(
        self,
        *,
        user_id: str,
        plan_id: str,
        plan_item_id: str,
        status: str,
        feedback: str | None,
    ) -> StudyPlanView:
        return await asyncio.to_thread(
            self._repository.update_progress,
            user_id=user_id,
            plan_id=plan_id,
            plan_item_id=plan_item_id,
            status=status,
            feedback=feedback,
        )

    def context(self, *, user_id: str) -> PlanningContext:
        goal = self._repository.get_goal(user_id=user_id)
        assessment = (
            self._repository.get_assessment(user_id=user_id, goal_id=goal.goal_id)
            if goal is not None
            else None
        )
        plan_summary = (
            self._repository.get_plan_summary(user_id=user_id, goal_id=goal.goal_id)
            if goal
            else None
        )
        return PlanningContext(
            active_goal=goal,
            active_assessment=assessment,
            active_plan=plan_summary,
            available_concepts=[
                ConceptOption(concept_id=item.concept_id, name=item.name)
                for item in self._catalog.concepts
            ],
        )

    def normalize_assessment(
        self, value: SelfAssessmentInput, *, goal_id: str
    ) -> SelfAssessmentInput:
        aliases: dict[str, str] = {}
        for concept in self._catalog.concepts:
            aliases[_concept_key(concept.concept_id)] = concept.concept_id
            aliases[_concept_key(concept.name)] = concept.concept_id
        normalized_items = []
        for item in value.items:
            concept_id = aliases.get(_concept_key(item.concept_id), item.concept_id)
            normalized_items.append(item.model_copy(update={"concept_id": concept_id}))
        return value.model_copy(update={"goal_id": goal_id, "items": normalized_items})


def _concept_key(value: str) -> str:
    return "".join(character.casefold() for character in value if character.isalnum())
