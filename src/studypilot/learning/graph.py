from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, TypeVar, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from studypilot.config import Settings
from studypilot.execution.schemas import (
    ExecutionCommand,
    ExecutionToolRequest,
    ExecutionToolResult,
    ReflectionInput,
)
from studypilot.execution.tools import ExecutionTool
from studypilot.learning.intent import IntentResolver, PassthroughIntentResolver
from studypilot.learning.prompts.loader import load_learning_prompt
from studypilot.learning.schemas import (
    ConversationRole,
    ConversationTurn,
    LearningRequest,
    LearningResponse,
    ReActAction,
    ReActDecision,
    ToolTrace,
)
from studypilot.learning.state import LearningState
from studypilot.memory.repository import (
    PostgresIdentityRepository,
    PostgresMemoryRepository,
)
from studypilot.memory.schemas import (
    MemoryCandidateBatch,
    MemoryCandidatePayload,
    MemoryHit,
    MemoryQuery,
    MemoryScope,
    MemoryType,
    MemoryWrite,
    PendingMemoryCandidate,
    SessionSummary,
)
from studypilot.memory.service import MemoryService
from studypilot.planning.schemas import (
    PlanningCommand,
    PlanningResultPayload,
    PlanningToolRequest,
    PlanningToolResult,
    SelfAssessmentInput,
)
from studypilot.planning.tools import PlanningTool
from studypilot.rag.model import StructuredChatModel
from studypilot.rag.schemas import Citation, RAGRequest, RAGResult, RAGStatus, TemporalStatus

MAX_REACT_STEPS = 4
_ModelOutput = TypeVar("_ModelOutput", bound=BaseModel)
RouteAfterReason = Literal[
    "search_memory", "ask_rag", "manage_planning", "manage_execution", "extract_memory"
]
RouteAfterPlanning = Literal["reason", "finalize"]
RouteAfterExecution = Literal["reason", "finalize"]


class RAGInvoker(Protocol):
    def invoke(self, request: RAGRequest) -> RAGResult: ...


class LearningWorkflowNodes:
    def __init__(
        self,
        *,
        settings: Settings,
        model: StructuredChatModel,
        memory_service: MemoryService,
        memory_repository: PostgresMemoryRepository,
        rag_agent: RAGInvoker,
        intent_resolver: IntentResolver,
        planning_tool: PlanningTool | None = None,
        execution_tool: ExecutionTool | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._settings = settings
        self._model = model
        self._memory_service = memory_service
        self._memory_repository = memory_repository
        self._rag_agent = rag_agent
        self._intent_resolver = intent_resolver
        self._planning_tool = planning_tool
        self._execution_tool = execution_tool
        self._now = now

    async def initialize(self, state: LearningState) -> dict[str, object]:
        message = state["incoming_message"]
        recent = [
            item if isinstance(item, ConversationTurn) else ConversationTurn.model_validate(item)
            for item in state.get("recent_messages", [])
        ]
        recent.append(ConversationTurn(role=ConversationRole.USER, content=message))
        return {
            "recent_messages": recent,
            "memory_hits": [],
            "rag_result": None,
            "planning_result": None,
            "execution_result": None,
            "react_decision": None,
            "react_steps": 0,
            "tool_trace": [],
            "pending_confirmations": [],
            "degraded_components": [],
        }

    async def resolve_intent(self, state: LearningState) -> dict[str, object]:
        intent = await self._intent_resolver.resolve(state["incoming_message"])
        return {"intent": intent}

    async def compact_short_term(self, state: LearningState) -> dict[str, object]:
        messages = state["recent_messages"]
        estimated_tokens = sum(_estimate_tokens(item.content) for item in messages)
        if (
            len(messages) <= self._settings.short_term_max_messages
            and estimated_tokens <= self._settings.short_term_max_tokens
        ):
            return {}
        keep = self._settings.short_term_recent_messages
        older = messages[:-keep]
        if not older:
            return {}
        previous_summary = state.get("session_summary")
        prompt = json.dumps(
            {
                "previous_summary": (
                    previous_summary.model_dump(mode="json")
                    if previous_summary is not None
                    else None
                ),
                "older_messages": [item.model_dump(mode="json") for item in older],
            },
            ensure_ascii=False,
        )
        try:
            summary = await self._invoke_structured(
                system_prompt=load_learning_prompt("session_summary_v1.txt"),
                user_prompt=prompt,
                response_model=SessionSummary,
                max_output_tokens=self._settings.short_term_summary_max_tokens,
            )
            write = MemoryWrite(
                content=json.dumps(summary.model_dump(mode="json"), ensure_ascii=False),
                memory_scope=MemoryScope.SESSION,
                memory_type=MemoryType.SESSION_SUMMARY,
                source="conversation_compaction",
                confidence=1.0,
                importance=0.5,
                expires_at=self._now() + timedelta(days=30),
            )
            summary_memory_id = state.get("session_summary_memory_id")
            if summary_memory_id:
                await self._memory_service.update(
                    summary_memory_id,
                    write,
                    user_id=state["user_id"],
                    idempotency_key=f"{state['run_id']}:compact:{len(messages)}",
                )
            else:
                stored = await self._memory_service.add(
                    write,
                    user_id=state["user_id"],
                    run_id=state["run_id"],
                    idempotency_key=f"{state['run_id']}:compact:{len(messages)}",
                )
                summary_memory_id = stored.memory_id
        except Exception:
            return {"degraded_components": [*state["degraded_components"], "compaction"]}
        return {
            "recent_messages": messages[-keep:],
            "session_summary": summary,
            "session_summary_memory_id": summary_memory_id,
        }

    async def prefetch_memory(self, state: LearningState) -> dict[str, object]:
        query_text = _complete_memory_query(state["incoming_message"])
        searches = [
            self._memory_service.search(
                MemoryQuery(query=query_text, scope=MemoryScope.LONG_TERM, limit=5),
                user_id=state["user_id"],
                run_id=None,
            ),
            self._memory_service.search(
                MemoryQuery(query=query_text, scope=MemoryScope.SESSION, limit=3),
                user_id=state["user_id"],
                run_id=state["run_id"],
            ),
        ]
        results = await asyncio.gather(*searches, return_exceptions=True)
        memories: list[MemoryHit] = []
        degraded = list(state["degraded_components"])
        for result in results:
            if isinstance(result, BaseException):
                if "memory" not in degraded:
                    degraded.append("memory")
                continue
            memories.extend(result.memories)
        return {
            "memory_hits": _deduplicate_memories(memories, limit=8),
            "degraded_components": degraded,
        }

    async def prefetch_planning(self, state: LearningState) -> dict[str, object]:
        if self._planning_tool is None:
            return {"planning_context": None}
        try:
            context = await asyncio.to_thread(self._planning_tool.context, user_id=state["user_id"])
        except Exception:
            return {
                "planning_context": None,
                "degraded_components": _append_unique(
                    state["degraded_components"], "planning_context"
                ),
            }
        return {"planning_context": context}

    async def reason(self, state: LearningState) -> dict[str, object]:
        steps = state["react_steps"]
        if steps >= MAX_REACT_STEPS:
            fallback = _fallback_answer(state.get("rag_result"))
            return {
                "react_decision": ReActDecision(
                    action=ReActAction.FINAL,
                    action_summary="Stopped at the bounded ReAct step limit.",
                    final_answer=fallback,
                )
            }
        session_summary = state.get("session_summary")
        rag_result = state.get("rag_result")
        planning_context = state.get("planning_context")
        planning_result = state.get("planning_result")
        execution_result = state.get("execution_result")
        context = {
            "current_message": state["incoming_message"],
            "primary_subject": state.get("primary_subject"),
            "intent_extension_point": state["intent"].model_dump(mode="json"),
            "session_summary": (
                session_summary.model_dump(mode="json") if session_summary is not None else None
            ),
            "recent_messages": [item.model_dump(mode="json") for item in state["recent_messages"]],
            "memories": [item.model_dump(mode="json") for item in state["memory_hits"]],
            "rag_result": rag_result.model_dump(mode="json") if rag_result is not None else None,
            "planning_context": (
                planning_context.model_dump(mode="json") if planning_context is not None else None
            ),
            "planning_result": (
                planning_result.model_dump(mode="json") if planning_result is not None else None
            ),
            "execution_result": (
                execution_result.model_dump(mode="json") if execution_result is not None else None
            ),
            "tool_trace": [item.model_dump(mode="json") for item in state["tool_trace"]],
            "current_step": steps + 1,
            "maximum_steps": MAX_REACT_STEPS,
        }
        try:
            decision = await self._invoke_structured(
                system_prompt=load_learning_prompt("react_agent_v1.txt"),
                user_prompt=json.dumps(context, ensure_ascii=False),
                response_model=ReActDecision,
                max_output_tokens=1200,
            )
        except Exception:
            decision = ReActDecision(
                action=ReActAction.FINAL,
                action_summary="The ReAct model failed; use the safest available result.",
                final_answer=_fallback_answer(state.get("rag_result")),
            )
        return {"react_decision": decision, "react_steps": steps + 1}

    def route_after_reason(self, state: LearningState) -> RouteAfterReason:
        decision = state["react_decision"]
        if decision is None:
            return "extract_memory"
        if decision.action is ReActAction.SEARCH_MEMORY:
            return "search_memory"
        if decision.action is ReActAction.ASK_RAG:
            return "ask_rag"
        if decision.action is ReActAction.MANAGE_PLANNING:
            return "manage_planning"
        if decision.action is ReActAction.MANAGE_EXECUTION:
            return "manage_execution"
        return "extract_memory"

    async def search_memory(self, state: LearningState) -> dict[str, object]:
        decision = _required_decision(state, ReActAction.SEARCH_MEMORY)
        query = decision.query or state["incoming_message"]
        if _is_duplicate_tool_call(state["tool_trace"], "search_memory", query):
            trace = ToolTrace(
                tool="search_memory",
                query=query,
                action_summary=decision.action_summary,
                success=False,
                observation="Skipped an identical repeated memory search.",
            )
            return {"tool_trace": [*state["tool_trace"], trace]}
        try:
            result = await self._memory_service.search(
                MemoryQuery(
                    query=_complete_memory_query(query),
                    memory_types=decision.memory_types,
                    scope=decision.memory_scope,
                    subject=state.get("primary_subject"),
                    limit=5,
                ),
                user_id=state["user_id"],
                run_id=state["run_id"] if decision.memory_scope is MemoryScope.SESSION else None,
            )
            memories = _deduplicate_memories([*state["memory_hits"], *result.memories], limit=8)
            trace = ToolTrace(
                tool="search_memory",
                query=query,
                action_summary=decision.action_summary,
                success=True,
                observation=f"Retrieved {len(result.memories)} validated user memories.",
            )
            return {"memory_hits": memories, "tool_trace": [*state["tool_trace"], trace]}
        except Exception as error:
            trace = ToolTrace(
                tool="search_memory",
                query=query,
                action_summary=decision.action_summary,
                success=False,
                observation=f"Memory search failed: {type(error).__name__}",
            )
            return {
                "tool_trace": [*state["tool_trace"], trace],
                "degraded_components": _append_unique(state["degraded_components"], "memory"),
            }

    async def ask_rag(self, state: LearningState) -> dict[str, object]:
        decision = _required_decision(state, ReActAction.ASK_RAG)
        query = decision.query or state["incoming_message"]
        if _is_duplicate_tool_call(state["tool_trace"], "ask_rag", query):
            trace = ToolTrace(
                tool="ask_rag",
                query=query,
                action_summary=decision.action_summary,
                success=False,
                observation="Skipped an identical repeated textbook RAG call.",
            )
            return {"tool_trace": [*state["tool_trace"], trace]}
        try:
            result = await asyncio.to_thread(
                self._rag_agent.invoke,
                RAGRequest(
                    question=query,
                    primary_subject=decision.primary_subject or state.get("primary_subject"),
                ),
            )
            trace = ToolTrace(
                tool="ask_rag",
                query=query,
                action_summary=decision.action_summary,
                success=result.status is not RAGStatus.FAILED,
                observation=(
                    f"RAG status={result.status.value}; citations={len(result.citations)}; "
                    f"temporal_status={result.temporal_status.value}."
                ),
            )
            return {"rag_result": result, "tool_trace": [*state["tool_trace"], trace]}
        except Exception as error:
            trace = ToolTrace(
                tool="ask_rag",
                query=query,
                action_summary=decision.action_summary,
                success=False,
                observation=f"RAG failed: {type(error).__name__}",
            )
            return {
                "tool_trace": [*state["tool_trace"], trace],
                "degraded_components": _append_unique(state["degraded_components"], "rag"),
            }

    async def manage_planning(self, state: LearningState) -> dict[str, object]:
        decision = _required_decision(state, ReActAction.MANAGE_PLANNING)
        request = decision.planning_request
        if self._planning_tool is None or request is None:
            trace = ToolTrace(
                tool="manage_planning",
                query=request.command.value if request else "missing_request",
                action_summary=decision.action_summary,
                success=False,
                observation="Planning tool is unavailable.",
            )
            return {
                "tool_trace": [*state["tool_trace"], trace],
                "degraded_components": _append_unique(state["degraded_components"], "planning"),
            }
        try:
            request = _enrich_planning_request(request, state["incoming_message"])
            request = await self._complete_planning_request(request, state)
            if request.evidence_quote and not _quote_is_exact(
                request.evidence_quote, state["incoming_message"]
            ):
                raise ValueError("planning evidence_quote is not present in the user message")
            result = await self._planning_tool.invoke(
                request,
                user_id=state["user_id"],
                context=state.get("planning_context"),
            )
            trace = ToolTrace(
                tool="manage_planning",
                query=request.command.value,
                action_summary=decision.action_summary,
                success=result.success,
                observation=result.message,
            )
            return {
                "planning_result": result,
                "tool_trace": [*state["tool_trace"], trace],
            }
        except Exception as error:
            trace = ToolTrace(
                tool="manage_planning",
                query=request.command.value,
                action_summary=decision.action_summary,
                success=False,
                observation=f"Planning operation failed: {type(error).__name__}: {error}",
            )
            return {"tool_trace": [*state["tool_trace"], trace]}

    async def _complete_planning_request(
        self, request: PlanningToolRequest, state: LearningState
    ) -> PlanningToolRequest:
        if (
            request.command is not PlanningCommand.SAVE_SELF_ASSESSMENT
            or request.assessment is not None
        ):
            return request
        context = state.get("planning_context")
        if context is None or context.active_goal is None:
            return request
        assessment = await self._invoke_structured(
            system_prompt=load_learning_prompt("self_assessment_extractor_v1.txt"),
            user_prompt=json.dumps(
                {
                    "user_message": state["incoming_message"],
                    "goal_id": context.active_goal.goal_id,
                    "available_concepts": [
                        item.model_dump(mode="json") for item in context.available_concepts
                    ],
                },
                ensure_ascii=False,
            ),
            response_model=SelfAssessmentInput,
            max_output_tokens=1200,
        )
        return request.model_copy(update={"assessment": assessment})

    def route_after_planning(self, state: LearningState) -> RouteAfterPlanning:
        result = state.get("planning_result")
        return "finalize" if result is not None and result.success else "reason"

    async def manage_execution(self, state: LearningState) -> dict[str, object]:
        decision = _required_decision(state, ReActAction.MANAGE_EXECUTION)
        request = decision.execution_request
        if self._execution_tool is None or request is None:
            trace = ToolTrace(
                tool="manage_execution",
                query=request.command.value if request else "missing_request",
                action_summary=decision.action_summary,
                success=False,
                observation="Execution tool is unavailable.",
            )
            return {
                "tool_trace": [*state["tool_trace"], trace],
                "degraded_components": _append_unique(state["degraded_components"], "execution"),
            }
        try:
            request = await self._complete_execution_request(request, state)
            result = await self._execution_tool.invoke(
                request,
                user_id=state["user_id"],
                run_id=state["run_id"],
                current_message=state["incoming_message"],
            )
            trace = ToolTrace(
                tool="manage_execution",
                query=request.command.value,
                action_summary=decision.action_summary,
                success=result.success,
                observation=result.message,
            )
            return {
                "execution_result": result,
                "tool_trace": [*state["tool_trace"], trace],
            }
        except Exception as error:
            trace = ToolTrace(
                tool="manage_execution",
                query=request.command.value,
                action_summary=decision.action_summary,
                success=False,
                observation=f"Execution operation failed: {type(error).__name__}: {error}",
            )
            return {"tool_trace": [*state["tool_trace"], trace]}

    async def _complete_execution_request(
        self, request: ExecutionToolRequest, state: LearningState
    ) -> ExecutionToolRequest:
        if request.command is ExecutionCommand.STUDY and not request.question:
            return request.model_copy(update={"question": state["incoming_message"]})
        if request.command is not ExecutionCommand.RECORD_REFLECTION or request.reflection:
            return request
        reflection = await self._invoke_structured(
            system_prompt=load_learning_prompt("reflection_extractor_v1.txt"),
            user_prompt=json.dumps({"user_message": state["incoming_message"]}, ensure_ascii=False),
            response_model=ReflectionInput,
            max_output_tokens=800,
        )
        return request.model_copy(update={"reflection": reflection})

    def route_after_execution(self, state: LearningState) -> RouteAfterExecution:
        result = state.get("execution_result")
        return "finalize" if result is not None and result.success else "reason"

    async def extract_memory(self, state: LearningState) -> dict[str, object]:
        prompt = json.dumps({"user_message": state["incoming_message"]}, ensure_ascii=False)
        try:
            batch = await self._invoke_structured(
                system_prompt=load_learning_prompt("memory_candidates_v1.txt"),
                user_prompt=prompt,
                response_model=MemoryCandidateBatch,
                max_output_tokens=1000,
            )
        except Exception:
            return {
                "degraded_components": _append_unique(
                    state["degraded_components"], "memory_extraction"
                )
            }
        pending: list[PendingMemoryCandidate] = []
        for index, candidate in enumerate(batch.candidates):
            if not _candidate_quote_is_exact(candidate, state["incoming_message"]):
                continue
            if _contains_sensitive_marker(candidate.proposed_content):
                continue
            auto_save = (
                not candidate.requires_confirmation
                and candidate.confidence >= 0.95
                and candidate.memory_type is MemoryType.PREFERENCE
            )
            if auto_save:
                try:
                    await self._memory_service.add(
                        MemoryWrite(
                            content=candidate.proposed_content,
                            memory_scope=MemoryScope.LONG_TERM,
                            memory_type=candidate.memory_type,
                            source="explicit_user_statement",
                            confidence=candidate.confidence,
                            importance=0.8,
                        ),
                        user_id=state["user_id"],
                        run_id=state["run_id"],
                        idempotency_key=f"{state['run_id']}:candidate:{index}",
                    )
                except Exception:
                    return {
                        "degraded_components": _append_unique(
                            state["degraded_components"], "memory_write"
                        )
                    }
                continue
            saved = await asyncio.to_thread(
                self._memory_repository.save_candidate,
                user_id=state["user_id"],
                run_id=state["run_id"],
                agent_id=state["agent_id"],
                candidate=candidate,
                expires_at=self._now() + timedelta(days=7),
            )
            if saved is not None:
                pending.append(saved)
        return {"pending_confirmations": pending[:1]}

    async def finalize(self, state: LearningState) -> dict[str, object]:
        rag_result = state.get("rag_result")
        decision = state.get("react_decision")
        planning_result = state.get("planning_result")
        execution_result = state.get("execution_result")
        citations: list[Citation]
        temporal_status: TemporalStatus | None
        rag_status: RAGStatus | None
        if execution_result is not None and execution_result.success:
            execution_rag = execution_result.rag_result
            if execution_rag is not None and execution_rag.status is RAGStatus.GROUNDED:
                answer = execution_rag.answer or ""
                citations = execution_rag.citations
                temporal_status = execution_rag.temporal_status
                rag_status = execution_rag.status
            elif execution_rag is not None:
                answer = "本次学习检索未获得足够的教材证据。"
                citations = []
                temporal_status = execution_rag.temporal_status
                rag_status = execution_rag.status
            else:
                answer = _execution_answer(execution_result)
                citations = []
                temporal_status = None
                rag_status = None
        elif planning_result is not None and planning_result.success:
            answer = _planning_answer(planning_result)
            citations = []
            temporal_status = None
            rag_status = None
        elif rag_result is not None and rag_result.status is RAGStatus.GROUNDED:
            answer = rag_result.answer or ""
            citations = rag_result.citations
            temporal_status = rag_result.temporal_status
            rag_status = rag_result.status
        elif rag_result is not None and rag_result.status is RAGStatus.INSUFFICIENT_EVIDENCE:
            answer = "现有教材证据不足。无法可靠回答这个问题。"
            citations = []
            temporal_status = rag_result.temporal_status
            rag_status = rag_result.status
        else:
            answer = (
                decision.final_answer
                if decision is not None and decision.final_answer
                else "当前无法生成可靠回答。"
            )
            citations = []
            temporal_status = None
            rag_status = rag_result.status if rag_result is not None else None
        recent = [
            *state["recent_messages"],
            ConversationTurn(role=ConversationRole.ASSISTANT, content=answer),
        ]
        response = LearningResponse(
            user_id=state["user_id"],
            run_id=state["run_id"],
            answer=answer,
            rag_status=rag_status,
            citations=citations,
            temporal_status=temporal_status,
            memory_used=state["memory_hits"],
            pending_confirmations=state["pending_confirmations"],
            tool_trace=state["tool_trace"],
            degraded_components=state["degraded_components"],
            planning_result=planning_result,
            execution_result=execution_result,
        )
        return {"recent_messages": recent, "response": response}

    async def _invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[_ModelOutput],
        max_output_tokens: int,
    ) -> _ModelOutput:
        return await asyncio.to_thread(
            self._model.invoke_structured,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            max_output_tokens=max_output_tokens,
        )


class LearningAgent:
    def __init__(
        self,
        *,
        graph: Any,
        identity_repository: PostgresIdentityRepository,
        agent_id: str,
        timeout_seconds: float,
    ) -> None:
        self._graph = graph
        self._identity_repository = identity_repository
        self._agent_id = agent_id
        self._timeout_seconds = timeout_seconds

    async def ainvoke(self, request: LearningRequest) -> LearningResponse:
        await asyncio.to_thread(
            self._identity_repository.ensure_run,
            user_id=request.user_id,
            run_id=request.run_id,
            agent_id=self._agent_id,
        )
        initial: LearningState = {
            "user_id": request.user_id,
            "run_id": request.run_id,
            "agent_id": self._agent_id,
            "incoming_message": request.message,
            "primary_subject": request.primary_subject,
        }
        try:
            async with asyncio.timeout(self._timeout_seconds):
                result = cast(
                    LearningState,
                    await self._graph.ainvoke(
                        initial,
                        config={"configurable": {"thread_id": request.run_id}},
                    ),
                )
        except Exception as error:
            await asyncio.to_thread(
                self._identity_repository.finish_run,
                run_id=request.run_id,
                succeeded=False,
                error_code=type(error).__name__,
            )
            raise
        response = result.get("response")
        if response is None:
            await asyncio.to_thread(
                self._identity_repository.finish_run,
                run_id=request.run_id,
                succeeded=False,
                error_code="MissingResponse",
            )
            raise RuntimeError("Learning Agent graph ended without a response")
        await asyncio.to_thread(
            self._identity_repository.finish_run,
            run_id=request.run_id,
            succeeded=True,
        )
        return response


def build_learning_agent(
    *,
    settings: Settings,
    model: StructuredChatModel,
    memory_service: MemoryService,
    memory_repository: PostgresMemoryRepository,
    identity_repository: PostgresIdentityRepository,
    rag_agent: RAGInvoker,
    planning_tool: PlanningTool | None = None,
    execution_tool: ExecutionTool | None = None,
    intent_resolver: IntentResolver | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> LearningAgent:
    nodes = LearningWorkflowNodes(
        settings=settings,
        model=model,
        memory_service=memory_service,
        memory_repository=memory_repository,
        rag_agent=rag_agent,
        intent_resolver=intent_resolver or PassthroughIntentResolver(),
        planning_tool=planning_tool,
        execution_tool=execution_tool,
    )
    builder = StateGraph(LearningState)
    builder.add_node("initialize", nodes.initialize)
    builder.add_node("resolve_intent", nodes.resolve_intent)
    builder.add_node("compact_short_term", nodes.compact_short_term)
    builder.add_node("prefetch_memory", nodes.prefetch_memory)
    builder.add_node("prefetch_planning", nodes.prefetch_planning)
    builder.add_node("reason", nodes.reason)
    builder.add_node("search_memory", nodes.search_memory)
    builder.add_node("ask_rag", nodes.ask_rag)
    builder.add_node("manage_planning", nodes.manage_planning)
    builder.add_node("manage_execution", nodes.manage_execution)
    builder.add_node("extract_memory", nodes.extract_memory)
    builder.add_node("finalize", nodes.finalize)
    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "resolve_intent")
    builder.add_edge("resolve_intent", "compact_short_term")
    builder.add_edge("compact_short_term", "prefetch_memory")
    builder.add_edge("prefetch_memory", "prefetch_planning")
    builder.add_edge("prefetch_planning", "reason")
    builder.add_conditional_edges(
        "reason",
        nodes.route_after_reason,
        {
            "search_memory": "search_memory",
            "ask_rag": "ask_rag",
            "manage_planning": "manage_planning",
            "manage_execution": "manage_execution",
            "extract_memory": "extract_memory",
        },
    )
    builder.add_edge("search_memory", "reason")
    builder.add_edge("ask_rag", "reason")
    builder.add_conditional_edges(
        "manage_planning",
        nodes.route_after_planning,
        {"reason": "reason", "finalize": "finalize"},
    )
    builder.add_conditional_edges(
        "manage_execution",
        nodes.route_after_execution,
        {"reason": "reason", "finalize": "finalize"},
    )
    builder.add_edge("extract_memory", "finalize")
    builder.add_edge("finalize", END)
    return LearningAgent(
        graph=builder.compile(checkpointer=checkpointer),
        identity_repository=identity_repository,
        agent_id=settings.memory_agent_id,
        timeout_seconds=settings.learning_agent_timeout_seconds,
    )


def _required_decision(state: LearningState, action: ReActAction) -> ReActDecision:
    decision = state.get("react_decision")
    if decision is None or decision.action is not action:
        raise RuntimeError(f"expected ReAct decision {action.value}")
    return decision


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _complete_memory_query(message: str) -> str:
    normalized = " ".join(message.split())
    if len(normalized) >= 8:
        return normalized
    return f"请查找与用户当前请求“{normalized}”相关的学习记忆。"


def _deduplicate_memories(memories: list[MemoryHit], *, limit: int) -> list[MemoryHit]:
    unique: dict[str, MemoryHit] = {}
    for memory in memories:
        existing = unique.get(memory.memory_id)
        if existing is None or (memory.score or -1) > (existing.score or -1):
            unique[memory.memory_id] = memory
    return list(unique.values())[:limit]


def _is_duplicate_tool_call(trace: list[ToolTrace], tool: str, query: str) -> bool:
    normalized = " ".join(query.lower().split())
    return any(
        item.tool == tool and " ".join(item.query.lower().split()) == normalized for item in trace
    )


def _fallback_answer(result: RAGResult | None) -> str:
    if result is not None and result.status is RAGStatus.GROUNDED and result.answer:
        return result.answer
    return "当前可用信息不足。无法生成可靠回答。"


def _planning_answer(result: PlanningToolResult) -> str:
    payload = result.payload
    command = result.command
    overall_level = payload.overall_level if payload.overall_level is not None else ""
    if command is PlanningCommand.CREATE_GOAL:
        return (
            f"学习目标草案已保存。标题: {payload.title or ''}; "
            f"截止日期: {payload.deadline or ''}; 每周: {payload.weekly_minutes or ''} "
            "分钟。请确认后再激活。"
        )
    if command is PlanningCommand.CONFIRM_GOAL:
        return f"学习目标已确认并激活: {payload.title or ''}。"
    if command is PlanningCommand.SHOW_GOAL:
        return (
            f"当前学习目标: {payload.title or ''}; 状态: {payload.status or ''}; "
            f"截止日期: {payload.deadline or ''}; 每周 "
            f"{payload.weekly_minutes or ''} 分钟。"
        )
    if command is PlanningCommand.SAVE_SELF_ASSESSMENT:
        return f"用户自评已保存: 整体等级 {overall_level}/4。该等级是用户自评, 不是客观掌握度。"
    if command is PlanningCommand.SHOW_SELF_ASSESSMENT:
        return (
            "当前用户自评: 整体等级 "
            f"{overall_level}/4; "
            f"状态: {payload.status or ''}。这不是客观掌握度。"
        )
    if command is PlanningCommand.GENERATE_PLAN:
        return (
            f"学习计划草案已生成: 共 {payload.item_count} 项, 预计 "
            f"{payload.total_estimated_minutes or ''} 分钟, 目标日期 "
            f"{payload.target_end_date or ''}。\n{_plan_outline(payload, show_minutes=True)}"
            "\n请确认后再激活。"
        )
    if command is PlanningCommand.CONFIRM_PLAN:
        return (
            f"学习计划已确认并激活: 共 {payload.item_count} 项, "
            f"预计 {payload.total_estimated_minutes or ''} 分钟。"
        )
    if command is PlanningCommand.SHOW_PLAN:
        return (
            f"当前学习计划: 状态 {payload.status or ''}, 共 "
            f"{payload.item_count} 项, 预计 "
            f"{payload.total_estimated_minutes or ''} 分钟。\n"
            f"{_plan_outline(payload)}"
        )
    if command is PlanningCommand.UPDATE_PROGRESS:
        return "学习进度已根据你的明确说明更新。"
    return result.message


def _execution_answer(result: ExecutionToolResult) -> str:
    payload = result.payload
    title = payload.item_title or "当前计划项"
    if result.command is ExecutionCommand.START_SESSION:
        return f"已开始学习“{title}”。你可以直接提出本节中的具体问题。"
    if result.command is ExecutionCommand.SHOW_SESSION:
        return f"当前学习会话: {title}; 状态: {payload.session_status or ''}。"
    if result.command is ExecutionCommand.RECORD_REFLECTION:
        return "本次学习反思已记录, 但不会自动写入长期记忆或改动学习计划。"
    if result.command is ExecutionCommand.END_SESSION:
        return f"学习会话已结束: {title}; 结果: {payload.session_status or ''}。"
    return result.message


def _plan_outline(payload: PlanningResultPayload, *, show_minutes: bool = False) -> str:
    return "\n".join(
        f"{item.sequence}. {item.title} "
        f"({f'{item.estimated_minutes} 分钟' if show_minutes else item.status})"
        for item in payload.items
    )


def _enrich_planning_request(request: PlanningToolRequest, message: str) -> PlanningToolRequest:
    if request.command is not PlanningCommand.CREATE_GOAL or request.goal is None:
        return request
    if request.goal.current_background:
        return request
    background = _extract_background(message)
    if background is None:
        return request
    return request.model_copy(
        update={"goal": request.goal.model_copy(update={"current_background": background})}
    )


def _extract_background(message: str) -> str | None:
    segments = [item.strip() for item in re.split(r"[。\uFF01\uFF1F!?\uFF1B;\uFF0C,]", message)]
    strong_markers = ("目前", "现在", "只会", "已经会", "学过", "经验")
    for segment in segments:
        if segment and any(marker in segment for marker in strong_markers):
            return segment
    return None


def _candidate_quote_is_exact(candidate: MemoryCandidatePayload, message: str) -> bool:
    return _quote_is_exact(candidate.evidence_quote, message)


def _quote_is_exact(evidence_quote: str, message: str) -> bool:
    quote = " ".join(evidence_quote.casefold().split())
    source = " ".join(message.casefold().split())
    return bool(quote) and quote in source


def _contains_sensitive_marker(text: str) -> bool:
    normalized = text.casefold()
    markers = ("password", "api key", "secret key", "密码", "密钥", "token=")
    return any(marker in normalized for marker in markers)


def _append_unique(values: list[str], value: str) -> list[str]:
    return values if value in values else [*values, value]
