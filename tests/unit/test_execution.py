from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import cast

import pytest

from studypilot.execution.query import build_study_query
from studypilot.execution.repository import PostgresExecutionRepository
from studypilot.execution.schemas import (
    ExecutionEventView,
    LearningSessionView,
    RAGAnswerEventData,
    ReflectionInput,
    SessionEventType,
    SessionOutcome,
    SessionStatus,
)
from studypilot.execution.service import ExecutionService
from studypilot.rag.schemas import Citation, RAGRequest, RAGResult, RAGStatus, TemporalStatus


def _session() -> LearningSessionView:
    return LearningSessionView(
        session_id="session-1",
        user_id="user-1",
        run_id="run-1",
        goal_id="goal-1",
        plan_id="plan-1",
        plan_item_id="item-1",
        item_title="随机森林",
        learning_objective="解释随机森林如何降低方差",
        completion_criteria="能说明装袋和特征采样的作用",
        resource_query="random forest bagging feature sampling variance",
        goal_background="已经理解决策树",
        subject="machine_learning",
        status=SessionStatus.ACTIVE,
        started_at=datetime(2026, 8, 26, tzinfo=UTC),
    )


def _rag_result() -> RAGResult:
    return RAGResult(
        status=RAGStatus.GROUNDED,
        answer="随机森林通过组合去相关的树来降低方差 [C1]。",
        citations=[
            Citation(
                alias="C1",
                chunk_id="chunk-1",
                document_id="doc-1",
                title="Random forests",
                section_path=["Ensembles"],
            )
        ],
        temporal_status=TemporalStatus.NOT_APPLICABLE,
        freshness_notes=[],
        original_query="query",
        final_query="query",
        used_queries=["query"],
        retrieval_attempts=1,
        answer_attempts=1,
        missing_information=[],
        error_code=None,
    )


class _FakeRepository:
    def __init__(self) -> None:
        self.session = _session()
        self.events: dict[str, ExecutionEventView] = {}

    def get_session(
        self, *, user_id: str, session_id: str | None = None
    ) -> LearningSessionView | None:
        if user_id != self.session.user_id:
            return None
        if session_id is not None and session_id != self.session.session_id:
            return None
        return self.session

    def get_event(
        self, *, user_id: str, session_id: str, idempotency_key: str
    ) -> ExecutionEventView | None:
        assert user_id == self.session.user_id
        assert session_id == self.session.session_id
        return self.events.get(idempotency_key)

    def append_event(
        self,
        *,
        user_id: str,
        session_id: str,
        event_type: SessionEventType,
        event_data: dict[str, object],
        idempotency_key: str,
    ) -> ExecutionEventView:
        record = ExecutionEventView(
            event_id=f"event-{len(self.events) + 1}",
            session_id=session_id,
            event_type=event_type,
            event_data=event_data,
            idempotency_key=idempotency_key,
            created_at=datetime(2026, 8, 26, tzinfo=UTC),
        )
        self.events.setdefault(idempotency_key, record)
        return self.events[idempotency_key]


class _FakeRAG:
    def __init__(self) -> None:
        self.requests: list[RAGRequest] = []

    def invoke(self, request: RAGRequest) -> RAGResult:
        self.requests.append(request)
        return _rag_result()


class _FailingRAG:
    def invoke(self, request: RAGRequest) -> RAGResult:
        del request
        raise TimeoutError("simulated timeout")


def test_build_study_query_is_complete_and_uses_canonical_context() -> None:
    query = build_study_query(_session(), "为什么要随机选择特征?")

    assert "随机森林" in query
    assert "解释随机森林如何降低方差" in query
    assert "random forest bagging feature sampling variance" in query
    assert "已经理解决策树" in query
    assert query.endswith("为什么要随机选择特征?")


def test_build_study_query_respects_rag_request_limit() -> None:
    query = build_study_query(
        _session().model_copy(
            update={
                "learning_objective": "目标" * 1000,
                "resource_query": "resource " * 200,
                "goal_background": "背景" * 1000,
            }
        ),
        "问题" * 3000,
    )

    assert len(query) <= 4000
    assert "本节学习目标" in query
    assert "教材检索方向" in query
    assert "学习者已说明的背景" in query
    assert "具体问题" in query


def test_study_persists_typed_rag_result_and_is_idempotent() -> None:
    repository = _FakeRepository()
    rag = _FakeRAG()
    service = ExecutionService(
        repository=cast(PostgresExecutionRepository, repository), rag_agent=rag
    )

    first = asyncio.run(
        service.study(user_id="user-1", session_id=None, question="为什么要随机选择特征?")
    )
    second = asyncio.run(
        service.study(user_id="user-1", session_id=None, question="为什么要随机选择特征?")
    )

    assert first[1] == second[1] == _rag_result()
    assert len(rag.requests) == 1
    assert rag.requests[0].question == "为什么要随机选择特征?"
    assert rag.requests[0].retrieval_context is not None
    assert "解释随机森林如何降低方差" in rag.requests[0].retrieval_context
    assert len(repository.events) == 1
    event = next(iter(repository.events.values()))
    assert event.event_type is SessionEventType.RAG_ANSWER
    assert RAGAnswerEventData.model_validate(event.event_data).result.status is RAGStatus.GROUNDED


def test_reflection_requires_an_exact_quote_before_persistence() -> None:
    repository = _FakeRepository()
    service = ExecutionService(
        repository=cast(PostgresExecutionRepository, repository), rag_agent=_FakeRAG()
    )
    reflection = ReflectionInput(
        self_reported_level=2,
        confidence=0.95,
        unclear_points=["特征采样"],
        summary="我还是不理解特征采样",
        evidence_quote="我还是不理解特征采样",
    )

    asyncio.run(
        service.record_reflection(
            user_id="user-1",
            session_id=None,
            reflection=reflection,
            source_message="学完后, 我还是不理解特征采样。",
        )
    )
    assert next(iter(repository.events.values())).event_type is SessionEventType.REFLECTION

    with pytest.raises(ValueError, match="not present"):
        asyncio.run(
            service.record_reflection(
                user_id="user-1",
                session_id=None,
                reflection=reflection.model_copy(update={"evidence_quote": "我完全理解了"}),
                source_message="学完后, 我还是不理解特征采样。",
            )
        )


def test_study_persists_rag_failure_before_propagating_error() -> None:
    repository = _FakeRepository()
    service = ExecutionService(
        repository=cast(PostgresExecutionRepository, repository), rag_agent=_FailingRAG()
    )

    with pytest.raises(TimeoutError, match="simulated timeout"):
        asyncio.run(service.study(user_id="user-1", session_id=None, question="解释特征采样"))

    event = next(iter(repository.events.values()))
    assert event.event_type is SessionEventType.RAG_FAILED
    assert event.event_data["error_type"] == "TimeoutError"


def test_session_outcomes_are_explicit_enum_values() -> None:
    assert {item.value for item in SessionOutcome} == {"completed", "blocked", "abandoned"}
