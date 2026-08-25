from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import Engine

from studypilot.config import Settings
from studypilot.ingestion.milvus import SentenceTransformerEmbedder
from studypilot.learning.graph import LearningAgent, build_learning_agent
from studypilot.memory.backend import build_mem0_backend
from studypilot.memory.repository import PostgresIdentityRepository, PostgresMemoryRepository
from studypilot.memory.service import MemoryService
from studypilot.rag.factory import build_live_rag_agent
from studypilot.rag.model import QwenOpenAICompatibleModel, StructuredChatModel

_ALLOWED_CHECKPOINT_MODULES = [
    ("studypilot.learning.intent", "ResolvedIntent"),
    ("studypilot.learning.schemas", "ConversationRole"),
    ("studypilot.learning.schemas", "ConversationTurn"),
    ("studypilot.learning.schemas", "LearningResponse"),
    ("studypilot.learning.schemas", "ReActAction"),
    ("studypilot.learning.schemas", "ReActDecision"),
    ("studypilot.learning.schemas", "ToolTrace"),
    ("studypilot.memory.schemas", "MemoryHit"),
    ("studypilot.memory.schemas", "MemoryScope"),
    ("studypilot.memory.schemas", "MemoryType"),
    ("studypilot.memory.schemas", "PendingMemoryCandidate"),
    ("studypilot.memory.schemas", "SessionSummary"),
    ("studypilot.rag.schemas", "Citation"),
    ("studypilot.rag.schemas", "ErrorCode"),
    ("studypilot.rag.schemas", "PrimarySubject"),
    ("studypilot.rag.schemas", "RAGResult"),
    ("studypilot.rag.schemas", "RAGStatus"),
    ("studypilot.rag.schemas", "TemporalStatus"),
]


def _psycopg_connection_url(settings: Settings) -> str:
    return settings.database_url.get_secret_value().replace(
        "postgresql+psycopg://", "postgresql://", 1
    )


@dataclass(frozen=True)
class LiveLearningRuntime:
    agent: LearningAgent
    memory_service: MemoryService
    identity_repository: PostgresIdentityRepository
    checkpointer: AsyncPostgresSaver


@asynccontextmanager
async def live_learning_runtime(
    settings: Settings,
    engine: Engine,
    *,
    model: StructuredChatModel | None = None,
) -> AsyncIterator[LiveLearningRuntime]:
    """Own shared model, memory, RAG, and checkpointer resources for one process."""

    memory_repository = PostgresMemoryRepository(engine)
    identity_repository = PostgresIdentityRepository(engine)
    shared_embedder = SentenceTransformerEmbedder()
    memory_service = MemoryService(
        settings=settings,
        backend=build_mem0_backend(settings, embedder=shared_embedder),
        repository=memory_repository,
    )
    generation_model = model or QwenOpenAICompatibleModel(settings)
    serializer = JsonPlusSerializer(
        allowed_json_modules=_ALLOWED_CHECKPOINT_MODULES,
        allowed_msgpack_modules=_ALLOWED_CHECKPOINT_MODULES,
    )
    async with AsyncPostgresSaver.from_conn_string(
        _psycopg_connection_url(settings), serde=serializer
    ) as checkpointer:
        await checkpointer.setup()
        agent = build_learning_agent(
            settings=settings,
            model=generation_model,
            memory_service=memory_service,
            memory_repository=memory_repository,
            identity_repository=identity_repository,
            rag_agent=build_live_rag_agent(
                settings,
                engine,
                model=generation_model,
                embedder=shared_embedder,
            ),
            checkpointer=checkpointer,
        )
        yield LiveLearningRuntime(
            agent=agent,
            memory_service=memory_service,
            identity_repository=identity_repository,
            checkpointer=checkpointer,
        )


@asynccontextmanager
async def live_learning_agent(
    settings: Settings,
    engine: Engine,
    *,
    model: StructuredChatModel | None = None,
) -> AsyncIterator[LearningAgent]:
    """Own the async Learning Agent runtime for one CLI or service process."""

    async with live_learning_runtime(
        settings,
        engine,
        model=model,
    ) as runtime:
        yield runtime.agent
