from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from typing import TypeVar, cast

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel, SecretStr

from studypilot.config import Settings
from studypilot.learning.factory import _ALLOWED_CHECKPOINT_MODULES
from studypilot.learning.graph import build_learning_agent
from studypilot.learning.intent import PassthroughIntentResolver
from studypilot.learning.schemas import LearningRequest, ReActAction, ReActDecision
from studypilot.memory.repository import PostgresIdentityRepository, PostgresMemoryRepository
from studypilot.memory.schemas import MemoryCandidateBatch, MemorySearchResult
from studypilot.memory.service import MemoryService
from studypilot.rag.schemas import Citation, RAGResult, RAGStatus, TemporalStatus

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


class _FakeModel:
    def __init__(self, responses: list[BaseModel]) -> None:
        grouped: defaultdict[type[BaseModel], deque[BaseModel]] = defaultdict(deque)
        for response in responses:
            grouped[type(response)].append(response)
        self._responses = grouped
        self.user_prompts: defaultdict[type[BaseModel], list[str]] = defaultdict(list)

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredOutput],
        max_output_tokens: int,
    ) -> StructuredOutput:
        assert system_prompt
        assert user_prompt
        assert max_output_tokens > 0
        self.user_prompts[response_model].append(user_prompt)
        return cast(StructuredOutput, self._responses[response_model].popleft())


class _FakeMemoryService:
    async def search(self, *args: object, **kwargs: object) -> MemorySearchResult:
        return MemorySearchResult(queries=["test query"], memories=[])


class _FakeMemoryRepository:
    pass


class _FakeIdentityRepository:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.finished: list[tuple[str, bool, str | None]] = []

    def ensure_run(self, *, user_id: str, run_id: str, agent_id: str) -> None:
        self.calls.append((user_id, run_id, agent_id))

    def finish_run(self, *, run_id: str, succeeded: bool, error_code: str | None = None) -> None:
        self.finished.append((run_id, succeeded, error_code))


class _FakeRAG:
    def invoke(self, request: object) -> RAGResult:
        return RAGResult(
            status=RAGStatus.GROUNDED,
            answer="Random forests reduce variance without increasing bias [C1].",
            citations=[
                Citation(
                    alias="C1",
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    title="Ensemble methods",
                    section_path=["Random forests"],
                )
            ],
            temporal_status=TemporalStatus.NOT_APPLICABLE,
            freshness_notes=[],
            original_query="What do random forests do?",
            final_query="What do random forests do?",
            used_queries=["What do random forests do?"],
            retrieval_attempts=1,
            answer_attempts=1,
            missing_information=[],
            error_code=None,
        )


def _settings() -> Settings:
    return Settings(
        database_url=SecretStr("postgresql+psycopg://user:password@localhost/db"),
        milvus_uri="data/milvus/test.db",
    )


def test_passthrough_intent_reserves_interface_without_classification() -> None:
    resolved = asyncio.run(PassthroughIntentResolver().resolve("Explain random forests"))

    assert resolved.name == "react"
    assert resolved.confidence == 1.0


def test_checkpoint_serializer_restores_typed_learning_state() -> None:
    serializer = JsonPlusSerializer(
        allowed_json_modules=_ALLOWED_CHECKPOINT_MODULES,
        allowed_msgpack_modules=_ALLOWED_CHECKPOINT_MODULES,
    )
    original = {
        "intent": asyncio.run(PassthroughIntentResolver().resolve("Explain random forests")),
        "recent_messages": [],
        "decision": ReActDecision(
            action=ReActAction.FINAL,
            action_summary="Enough evidence is available.",
            final_answer="Grounded answer.",
        ),
    }

    restored = serializer.loads_typed(serializer.dumps_typed(original))

    assert restored == original
    assert isinstance(restored["decision"], ReActDecision)


def test_react_agent_calls_rag_and_preserves_validated_answer() -> None:
    user_id = "0c85c3e7-e343-4b48-adfe-32d0f65a63bf"
    run_id = "e912961d-44dc-43ce-b28a-c394d2c36bf2"
    model = _FakeModel(
        [
            ReActDecision(
                action=ReActAction.ASK_RAG,
                action_summary="Use textbook evidence for the factual question.",
                query="What do random forests do to variance and bias?",
                primary_subject="machine_learning",
            ),
            ReActDecision(
                action=ReActAction.FINAL,
                action_summary="The grounded RAG result is sufficient.",
                final_answer="Use the validated RAG answer.",
            ),
            MemoryCandidateBatch(candidates=[]),
        ]
    )
    identities = _FakeIdentityRepository()
    agent = build_learning_agent(
        settings=_settings(),
        model=model,
        memory_service=cast(MemoryService, _FakeMemoryService()),
        memory_repository=cast(PostgresMemoryRepository, _FakeMemoryRepository()),
        identity_repository=cast(PostgresIdentityRepository, identities),
        rag_agent=_FakeRAG(),
    )

    result = asyncio.run(
        agent.ainvoke(
            LearningRequest(
                user_id=user_id,
                run_id=run_id,
                message="What do random forests do?",
                primary_subject="machine_learning",
            )
        )
    )

    assert result.rag_status is RAGStatus.GROUNDED
    assert result.answer == "Random forests reduce variance without increasing bias [C1]."
    assert result.citations[0].chunk_id == "chunk-1"
    assert [item.tool for item in result.tool_trace] == ["ask_rag"]
    assert identities.calls == [(user_id, run_id, "studypilot_learning_agent_v1")]


def test_checkpoint_keeps_short_term_conversation_across_invocations() -> None:
    user_id = "0c85c3e7-e343-4b48-adfe-32d0f65a63bf"
    run_id = "e912961d-44dc-43ce-b28a-c394d2c36bf2"
    model = _FakeModel(
        [
            ReActDecision(
                action=ReActAction.FINAL,
                action_summary="Answer the first conversational request.",
                final_answer="First answer.",
            ),
            ReActDecision(
                action=ReActAction.FINAL,
                action_summary="Answer with the prior turn available.",
                final_answer="Second answer.",
            ),
            MemoryCandidateBatch(candidates=[]),
            MemoryCandidateBatch(candidates=[]),
        ]
    )
    agent = build_learning_agent(
        settings=_settings(),
        model=model,
        memory_service=cast(MemoryService, _FakeMemoryService()),
        memory_repository=cast(PostgresMemoryRepository, _FakeMemoryRepository()),
        identity_repository=cast(PostgresIdentityRepository, _FakeIdentityRepository()),
        rag_agent=_FakeRAG(),
        checkpointer=InMemorySaver(),
    )

    first = asyncio.run(
        agent.ainvoke(LearningRequest(user_id=user_id, run_id=run_id, message="First question"))
    )
    second = asyncio.run(
        agent.ainvoke(LearningRequest(user_id=user_id, run_id=run_id, message="Follow-up question"))
    )

    assert first.answer == "First answer."
    assert second.answer == "Second answer."
    second_reason_prompt = model.user_prompts[ReActDecision][1]
    assert "First answer." in second_reason_prompt
    assert "Follow-up question" in second_reason_prompt
