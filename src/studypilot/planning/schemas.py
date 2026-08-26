from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GoalDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=300)
    subject: str = Field(min_length=2, max_length=100)
    target_outcome: str = Field(min_length=3, max_length=2000)
    current_background: str | None = Field(default=None, max_length=2000)
    deadline: date
    weekly_minutes: int = Field(gt=0, le=10080)
    preferred_session_minutes: int = Field(gt=0, le=480)
    priority: int = Field(default=3, ge=1, le=5)
    constraints: dict[str, object] = Field(default_factory=dict)


class GoalView(GoalDraft):
    goal_id: str
    user_id: str
    status: str
    memory_sync_status: str


class ConceptView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    subject: str
    name: str
    description: str
    difficulty: int = Field(ge=1, le=5)
    estimated_minutes: int = Field(gt=0)


class ConceptOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    name: str


class ConceptEdgeView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parent_concept_id: str
    child_concept_id: str
    relation_type: str = "prerequisite"


class SelfAssessmentItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    self_reported_level: int = Field(ge=0, le=4)
    confidence: float = Field(default=1.0, ge=0, le=1)
    evidence_note: str | None = Field(default=None, max_length=1000)
    source_quote: str | None = Field(default=None, max_length=1000)


class SelfAssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal_id: str
    overall_level: int = Field(ge=0, le=4)
    practical_experience: str | None = Field(default=None, max_length=2000)
    confidence: float = Field(default=1.0, ge=0, le=1)
    items: list[SelfAssessmentItemInput] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_concepts(self) -> SelfAssessmentInput:
        ids = [item.concept_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("self-assessment contains duplicate concept IDs")
        return self


class SelfAssessmentView(SelfAssessmentInput):
    assessment_id: str
    user_id: str
    subject: str
    status: str


class ScheduledConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    sequence: int = Field(gt=0)
    title: str
    estimated_minutes: int = Field(gt=0)
    scheduled_date: date


class PlanItemNarrative(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str
    learning_objective: str = Field(min_length=3, max_length=1000)
    completion_criteria: str = Field(min_length=3, max_length=1000)
    resource_query: str = Field(min_length=8, max_length=500)
    strategy: dict[str, object] = Field(default_factory=dict)


class PlanNarratives(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[PlanItemNarrative]
    assumptions: list[str] = Field(default_factory=list, max_length=10)


class PlanItemView(ScheduledConcept):
    plan_item_id: str
    learning_objective: str
    completion_criteria: str
    resource_query: str
    strategy: dict[str, object]
    status: str


class StudyPlanView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    goal_id: str
    user_id: str
    assessment_id: str
    version: int
    status: str
    total_estimated_minutes: int
    start_date: date
    target_end_date: date
    assumptions: list[str]
    items: list[PlanItemView]


class PlanNextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_item_id: str
    title: str
    status: str
    scheduled_date: date


class StudyPlanSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    goal_id: str
    version: int
    status: str
    total_estimated_minutes: int
    completed_items: int
    total_items: int
    next_items: list[PlanNextItem] = Field(default_factory=list, max_length=3)


class PlanningCommand(StrEnum):
    CREATE_GOAL = "create_goal"
    SHOW_GOAL = "show_goal"
    CONFIRM_GOAL = "confirm_goal"
    SAVE_SELF_ASSESSMENT = "save_self_assessment"
    SHOW_SELF_ASSESSMENT = "show_self_assessment"
    GENERATE_PLAN = "generate_plan"
    SHOW_PLAN = "show_plan"
    CONFIRM_PLAN = "confirm_plan"
    UPDATE_PROGRESS = "update_progress"


class PlanningToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: PlanningCommand
    goal: GoalDraft | None = None
    goal_id: str | None = None
    assessment: SelfAssessmentInput | None = None
    plan_id: str | None = None
    plan_item_id: str | None = None
    progress_status: str | None = None
    feedback: str | None = Field(default=None, max_length=1000)
    evidence_quote: str | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def require_evidence_for_user_assertions(self) -> PlanningToolRequest:
        requires_evidence = {
            PlanningCommand.CONFIRM_GOAL,
            PlanningCommand.SAVE_SELF_ASSESSMENT,
            PlanningCommand.CONFIRM_PLAN,
            PlanningCommand.UPDATE_PROGRESS,
        }
        if self.command in requires_evidence and not self.evidence_quote:
            raise ValueError("command requires an exact quote from the current user message")
        return self


class PlanningResultItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence: int
    title: str
    estimated_minutes: int
    status: str


class PlanningResultPayload(BaseModel):
    """Compact checkpoint-safe projection of a canonical planning record."""

    model_config = ConfigDict(extra="forbid")

    goal_id: str | None = None
    assessment_id: str | None = None
    plan_id: str | None = None
    title: str | None = None
    status: str | None = None
    deadline: date | None = None
    weekly_minutes: int | None = None
    overall_level: int | None = None
    version: int | None = None
    total_estimated_minutes: int | None = None
    target_end_date: date | None = None
    item_count: int = 0
    items: list[PlanningResultItem] = Field(default_factory=list)


class PlanningToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: PlanningCommand
    success: bool
    message: str
    payload: PlanningResultPayload = Field(default_factory=PlanningResultPayload)
    requires_confirmation: bool = False


class PlanningContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_goal: GoalView | None = None
    active_assessment: SelfAssessmentView | None = None
    active_plan: StudyPlanSummary | None = None
    available_concepts: list[ConceptOption] = Field(default_factory=list)
