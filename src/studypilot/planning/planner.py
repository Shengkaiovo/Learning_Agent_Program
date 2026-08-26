from __future__ import annotations

import json
from typing import Protocol

from studypilot.planning.schemas import (
    GoalView,
    PlanItemNarrative,
    PlanNarratives,
    ScheduledConcept,
    SelfAssessmentView,
)
from studypilot.rag.model import StructuredChatModel


class NarrativeGenerator(Protocol):
    def generate(
        self,
        *,
        goal: GoalView,
        assessment: SelfAssessmentView,
        schedule: list[ScheduledConcept],
    ) -> PlanNarratives: ...


class QwenNarrativeGenerator:
    def __init__(self, model: StructuredChatModel, system_prompt: str) -> None:
        self._model = model
        self._system_prompt = system_prompt

    def generate(
        self,
        *,
        goal: GoalView,
        assessment: SelfAssessmentView,
        schedule: list[ScheduledConcept],
    ) -> PlanNarratives:
        prompt = json.dumps(
            {
                "goal": goal.model_dump(mode="json"),
                "self_assessment": assessment.model_dump(mode="json"),
                "fixed_schedule": [item.model_dump(mode="json") for item in schedule],
            },
            ensure_ascii=False,
        )
        try:
            result = self._invoke(prompt)
            validate_narratives(schedule, result)
            return result
        except ValueError as first_error:
            repair = json.dumps(
                {
                    "validation_error": str(first_error),
                    "required_concept_ids_in_exact_order": [item.concept_id for item in schedule],
                    "instruction": "修正上一次输出, 只返回符合 Schema 的完整结果。",
                    "original_input": json.loads(prompt),
                },
                ensure_ascii=False,
            )
            result = self._invoke(repair)
            validate_narratives(schedule, result)
            return result

    def _invoke(self, prompt: str) -> PlanNarratives:
        return self._model.invoke_structured(
            system_prompt=self._system_prompt,
            user_prompt=prompt,
            response_model=PlanNarratives,
            max_output_tokens=4000,
        )


class DeterministicNarrativeGenerator:
    """Offline-safe wording used in tests and if a caller intentionally avoids an LLM."""

    def generate(
        self,
        *,
        goal: GoalView,
        assessment: SelfAssessmentView,
        schedule: list[ScheduledConcept],
    ) -> PlanNarratives:
        del assessment
        return PlanNarratives(
            assumptions=["学习时长依据用户自评调整; 自评不代表客观掌握度。"],
            items=[
                PlanItemNarrative(
                    concept_id=item.concept_id,
                    learning_objective=f"理解{item.title}并能将其用于“{goal.target_outcome}”。",
                    completion_criteria=f"用户能够用自己的话解释{item.title}并完成一个小例子。",
                    resource_query=f"请提供关于{item.title}的核心概念、直观解释和应用示例。",
                    strategy={"focus": item.title, "review": "完成后由用户自行确认进度"},
                )
                for item in schedule
            ],
        )


def validate_narratives(schedule: list[ScheduledConcept], value: PlanNarratives) -> None:
    expected = [item.concept_id for item in schedule]
    actual = [item.concept_id for item in value.items]
    if actual != expected:
        raise ValueError("model changed the fixed concept IDs or their order")
