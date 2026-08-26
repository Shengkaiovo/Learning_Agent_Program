from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from studypilot.rag.schemas import RAGResult


class ExecutionCommand(StrEnum):
    START_SESSION = "start_session"
    SHOW_SESSION = "show_session"
    STUDY = "study"
    RECORD_REFLECTION = "record_reflection"
    END_SESSION = "end_session"


class SessionStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    ABANDONED = "abandoned"


class SessionOutcome(StrEnum):
    COMPLETED = "completed"
    BLOCKED = "blocked"
    ABANDONED = "abandoned"


class SessionEventType(StrEnum):
    STARTED = "started"
    RAG_ANSWER = "rag_answer"
    RAG_FAILED = "rag_failed"
    REFLECTION = "reflection"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    ABANDONED = "abandoned"


class ReflectionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    self_reported_level: int | None = Field(default=None, ge=0, le=4)
    confidence: float = Field(ge=0, le=1)
    unclear_points: list[str] = Field(default_factory=list, max_length=10)
    summary: str = Field(min_length=1, max_length=2000)
    evidence_quote: str = Field(min_length=1, max_length=1000)


class ExecutionToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: ExecutionCommand
    session_id: str | None = None
    plan_item_id: str | None = None
    question: str | None = Field(default=None, max_length=4000)
    reflection: ReflectionInput | None = None
    outcome: SessionOutcome | None = None
    evidence_quote: str | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_command_payload(self) -> ExecutionToolRequest:
        if self.command is ExecutionCommand.END_SESSION and (
            self.outcome is None or not self.evidence_quote
        ):
            raise ValueError("end_session requires outcome and exact evidence quote")
        return self


class LearningSessionView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    user_id: str
    run_id: str | None
    goal_id: str
    plan_id: str
    plan_item_id: str
    item_title: str
    learning_objective: str
    completion_criteria: str
    resource_query: str
    goal_background: str | None
    subject: str
    status: SessionStatus
    started_at: datetime
    ended_at: datetime | None = None


class SessionStartedEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_item_id: str
    item_title: str


class RAGAnswerEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_question: str
    contextual_query: str
    result: RAGResult


class RAGFailedEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_question: str
    contextual_query: str
    error_type: str
    result: RAGResult | None = None


class ReflectionEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reflection: ReflectionInput


class SessionEndedEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: SessionOutcome
    evidence_quote: str


class ExecutionEventView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    session_id: str
    event_type: SessionEventType
    event_data: dict[str, object]
    idempotency_key: str
    created_at: datetime


class ExecutionResultPayload(BaseModel):
    """Compact checkpoint projection; PostgreSQL remains canonical."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    goal_id: str | None = None
    plan_id: str | None = None
    plan_item_id: str | None = None
    item_title: str | None = None
    session_status: SessionStatus | None = None


class ExecutionToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: ExecutionCommand
    success: bool
    message: str
    payload: ExecutionResultPayload = Field(default_factory=ExecutionResultPayload)
    rag_result: RAGResult | None = None
