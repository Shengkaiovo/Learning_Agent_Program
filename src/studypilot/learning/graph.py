from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, TypeVar, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from studypilot.config import Settings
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
from studypilot.rag.model import StructuredChatModel
from studypilot.rag.schemas import Citation, RAGRequest, RAGResult, RAGStatus, TemporalStatus

MAX_REACT_STEPS = 4
_ModelOutput = TypeVar("_ModelOutput", bound=BaseModel)
RouteAfterReason = Literal["search_memory", "ask_rag", "extract_memory"]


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
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._settings = settings
        self._model = model
        self._memory_service = memory_service
        self._memory_repository = memory_repository
        self._rag_agent = rag_agent
        self._intent_resolver = intent_resolver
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
                and candidate.memory_type in {MemoryType.PREFERENCE, MemoryType.LEARNING_GOAL}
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
        citations: list[Citation]
        temporal_status: TemporalStatus | None
        rag_status: RAGStatus | None
        if rag_result is not None and rag_result.status is RAGStatus.GROUNDED:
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
    )
    builder = StateGraph(LearningState)
    builder.add_node("initialize", nodes.initialize)
    builder.add_node("resolve_intent", nodes.resolve_intent)
    builder.add_node("compact_short_term", nodes.compact_short_term)
    builder.add_node("prefetch_memory", nodes.prefetch_memory)
    builder.add_node("reason", nodes.reason)
    builder.add_node("search_memory", nodes.search_memory)
    builder.add_node("ask_rag", nodes.ask_rag)
    builder.add_node("extract_memory", nodes.extract_memory)
    builder.add_node("finalize", nodes.finalize)
    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "resolve_intent")
    builder.add_edge("resolve_intent", "compact_short_term")
    builder.add_edge("compact_short_term", "prefetch_memory")
    builder.add_edge("prefetch_memory", "reason")
    builder.add_conditional_edges(
        "reason",
        nodes.route_after_reason,
        {
            "search_memory": "search_memory",
            "ask_rag": "ask_rag",
            "extract_memory": "extract_memory",
        },
    )
    builder.add_edge("search_memory", "reason")
    builder.add_edge("ask_rag", "reason")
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


def _candidate_quote_is_exact(candidate: MemoryCandidatePayload, message: str) -> bool:
    quote = " ".join(candidate.evidence_quote.casefold().split())
    source = " ".join(message.casefold().split())
    return bool(quote) and quote in source


def _contains_sensitive_marker(text: str) -> bool:
    normalized = text.casefold()
    markers = ("password", "api key", "secret key", "密码", "密钥", "token=")
    return any(marker in normalized for marker in markers)


def _append_unique(values: list[str], value: str) -> list[str]:
    return values if value in values else [*values, value]
