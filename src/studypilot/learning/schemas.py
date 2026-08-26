from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from studypilot.execution.schemas import ExecutionToolRequest, ExecutionToolResult
from studypilot.memory.schemas import MemoryHit, MemoryScope, MemoryType, PendingMemoryCandidate
from studypilot.planning.schemas import PlanningToolRequest, PlanningToolResult
from studypilot.rag.schemas import Citation, PrimarySubject, RAGStatus, TemporalStatus


class ConversationRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: ConversationRole
    content: str = Field(min_length=1, max_length=8000)


class ReActAction(StrEnum):
    SEARCH_MEMORY = "search_memory"
    ASK_RAG = "ask_rag"
    MANAGE_PLANNING = "manage_planning"
    MANAGE_EXECUTION = "manage_execution"
    FINAL = "final"


class ReActDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ReActAction
    action_summary: str = Field(min_length=3, max_length=300)
    query: str | None = Field(default=None, max_length=1000)
    memory_scope: MemoryScope = MemoryScope.LONG_TERM
    memory_types: list[MemoryType] = Field(default_factory=list, max_length=3)
    primary_subject: PrimarySubject | None = None
    final_answer: str | None = Field(default=None, max_length=8000)
    planning_request: PlanningToolRequest | None = None
    execution_request: ExecutionToolRequest | None = None

    @model_validator(mode="after")
    def validate_action_payload(self) -> ReActDecision:
        if self.action in {ReActAction.SEARCH_MEMORY, ReActAction.ASK_RAG} and not self.query:
            raise ValueError("tool actions require a query")
        if self.action is ReActAction.FINAL and not self.final_answer:
            raise ValueError("final action requires final_answer")
        if self.action is ReActAction.MANAGE_PLANNING and self.planning_request is None:
            raise ValueError("planning action requires planning_request")
        if self.action is ReActAction.MANAGE_EXECUTION and self.execution_request is None:
            raise ValueError("execution action requires execution_request")
        return self


class ToolTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    query: str
    action_summary: str
    success: bool
    observation: str = Field(max_length=2000)


class LearningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    run_id: str
    message: str = Field(min_length=1, max_length=4000)
    primary_subject: PrimarySubject | None = None

    @field_validator("user_id", "run_id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        try:
            return str(UUID(value))
        except ValueError as error:
            raise ValueError("identifier must be a UUID") from error

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("message must not be blank")
        return normalized


class LearningResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    run_id: str
    answer: str
    rag_status: RAGStatus | None = None
    citations: list[Citation] = Field(default_factory=list)
    temporal_status: TemporalStatus | None = None
    memory_used: list[MemoryHit] = Field(default_factory=list)
    pending_confirmations: list[PendingMemoryCandidate] = Field(default_factory=list)
    tool_trace: list[ToolTrace] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    planning_result: PlanningToolResult | None = None
    execution_result: ExecutionToolResult | None = None
