from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Protocol, cast

from studypilot.execution.query import build_study_query
from studypilot.execution.repository import PostgresExecutionRepository
from studypilot.execution.schemas import (
    LearningSessionView,
    RAGAnswerEventData,
    RAGFailedEventData,
    ReflectionEventData,
    ReflectionInput,
    SessionEventType,
    SessionOutcome,
)
from studypilot.rag.schemas import PrimarySubject, RAGRequest, RAGResult, RAGStatus


class ExecutionRAGInvoker(Protocol):
    def invoke(self, request: RAGRequest) -> RAGResult: ...


class ExecutionService:
    """Application boundary for deterministic session transitions and RAG study calls."""

    def __init__(
        self,
        *,
        repository: PostgresExecutionRepository,
        rag_agent: ExecutionRAGInvoker,
    ) -> None:
        self._repository = repository
        self._rag_agent = rag_agent

    async def start_session(
        self, *, user_id: str, run_id: str, plan_item_id: str | None
    ) -> LearningSessionView:
        return await asyncio.to_thread(
            self._repository.start_session,
            user_id=user_id,
            run_id=run_id,
            plan_item_id=plan_item_id,
        )

    async def show_session(
        self, *, user_id: str, session_id: str | None
    ) -> LearningSessionView | None:
        return await asyncio.to_thread(
            self._repository.get_session, user_id=user_id, session_id=session_id
        )

    async def study(
        self, *, user_id: str, session_id: str | None, question: str
    ) -> tuple[LearningSessionView, RAGResult]:
        session = await self._require_active_session(user_id=user_id, session_id=session_id)
        contextual_query = build_study_query(session, question)
        key = _idempotency_key("study", question)
        existing = await asyncio.to_thread(
            self._repository.get_event,
            user_id=user_id,
            session_id=session.session_id,
            idempotency_key=key,
        )
        if existing is not None:
            if existing.event_type is SessionEventType.RAG_ANSWER:
                stored = RAGAnswerEventData.model_validate(existing.event_data)
                return session, stored.result
            failed = RAGFailedEventData.model_validate(existing.event_data)
            if failed.result is not None:
                return session, failed.result
            raise RuntimeError(f"a prior RAG call failed with {failed.error_type}")

        try:
            result = await asyncio.to_thread(
                self._rag_agent.invoke,
                RAGRequest(
                    question=question,
                    retrieval_context=contextual_query,
                    primary_subject=_primary_subject(session.subject),
                ),
            )
        except Exception as error:
            payload = RAGFailedEventData(
                user_question=question,
                contextual_query=contextual_query,
                error_type=type(error).__name__,
            )
            await asyncio.to_thread(
                self._repository.append_event,
                user_id=user_id,
                session_id=session.session_id,
                event_type=SessionEventType.RAG_FAILED,
                event_data=payload.model_dump(mode="json"),
                idempotency_key=key,
            )
            raise

        if result.status is RAGStatus.FAILED:
            failed_payload = RAGFailedEventData(
                user_question=question,
                contextual_query=contextual_query,
                error_type=result.error_code.value if result.error_code else "RAG_FAILED",
                result=result,
            )
            event_type = SessionEventType.RAG_FAILED
            event_data = failed_payload.model_dump(mode="json")
        else:
            answer_payload = RAGAnswerEventData(
                user_question=question,
                contextual_query=contextual_query,
                result=result,
            )
            event_type = SessionEventType.RAG_ANSWER
            event_data = answer_payload.model_dump(mode="json")
        await asyncio.to_thread(
            self._repository.append_event,
            user_id=user_id,
            session_id=session.session_id,
            event_type=event_type,
            event_data=event_data,
            idempotency_key=key,
        )
        return session, result

    async def record_reflection(
        self,
        *,
        user_id: str,
        session_id: str | None,
        reflection: ReflectionInput,
        source_message: str,
    ) -> LearningSessionView:
        if not _quote_is_exact(reflection.evidence_quote, source_message):
            raise ValueError("reflection evidence quote is not present in the user message")
        session = await self._require_active_session(user_id=user_id, session_id=session_id)
        data = ReflectionEventData(reflection=reflection)
        await asyncio.to_thread(
            self._repository.append_event,
            user_id=user_id,
            session_id=session.session_id,
            event_type=SessionEventType.REFLECTION,
            event_data=data.model_dump(mode="json"),
            idempotency_key=_idempotency_key("reflection", data.model_dump(mode="json")),
        )
        return session

    async def end_session(
        self,
        *,
        user_id: str,
        session_id: str | None,
        outcome: SessionOutcome,
        evidence_quote: str,
        source_message: str,
    ) -> LearningSessionView:
        if not _quote_is_exact(evidence_quote, source_message):
            raise ValueError("session outcome evidence quote is not present in the user message")
        session = await self._require_session(user_id=user_id, session_id=session_id)
        return await asyncio.to_thread(
            self._repository.end_session,
            user_id=user_id,
            session_id=session.session_id,
            outcome=outcome,
            evidence_quote=evidence_quote,
        )

    async def _require_active_session(
        self, *, user_id: str, session_id: str | None
    ) -> LearningSessionView:
        session = await self._require_session(user_id=user_id, session_id=session_id)
        if session.status.value != "active":
            raise ValueError("an active learning session is required")
        return session

    async def _require_session(
        self, *, user_id: str, session_id: str | None
    ) -> LearningSessionView:
        session = await self.show_session(user_id=user_id, session_id=session_id)
        if session is None:
            raise ValueError("no learning session exists for the current user")
        return session


def _idempotency_key(prefix: str, value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _primary_subject(subject: str) -> PrimarySubject | None:
    supported = {"machine_learning", "programming", "mathematics", "chemistry"}
    return cast(PrimarySubject, subject) if subject in supported else None


def _quote_is_exact(quote: str, message: str) -> bool:
    normalized_quote = " ".join(quote.casefold().split())
    normalized_message = " ".join(message.casefold().split())
    return bool(normalized_quote) and normalized_quote in normalized_message
