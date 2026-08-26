from __future__ import annotations

from typing import TypedDict

from studypilot.execution.schemas import ExecutionToolResult
from studypilot.learning.intent import ResolvedIntent
from studypilot.learning.schemas import (
    ConversationTurn,
    LearningResponse,
    ReActDecision,
    ToolTrace,
)
from studypilot.memory.schemas import MemoryHit, PendingMemoryCandidate, SessionSummary
from studypilot.planning.schemas import PlanningContext, PlanningToolResult
from studypilot.rag.schemas import PrimarySubject, RAGResult


class LearningState(TypedDict, total=False):
    user_id: str
    run_id: str
    agent_id: str
    incoming_message: str
    primary_subject: PrimarySubject | None
    intent: ResolvedIntent
    recent_messages: list[ConversationTurn]
    session_summary: SessionSummary | None
    session_summary_memory_id: str | None
    memory_hits: list[MemoryHit]
    rag_result: RAGResult | None
    planning_context: PlanningContext | None
    planning_result: PlanningToolResult | None
    execution_result: ExecutionToolResult | None
    react_decision: ReActDecision | None
    react_steps: int
    tool_trace: list[ToolTrace]
    pending_confirmations: list[PendingMemoryCandidate]
    degraded_components: list[str]
    response: LearningResponse
