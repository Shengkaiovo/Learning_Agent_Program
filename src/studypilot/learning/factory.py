from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import Engine

from studypilot.config import Settings
from studypilot.execution.repository import PostgresExecutionRepository
from studypilot.execution.service import ExecutionService
from studypilot.execution.tools import ExecutionTool
from studypilot.ingestion.milvus import SentenceTransformerEmbedder
from studypilot.learning.graph import LearningAgent, build_learning_agent
from studypilot.memory.backend import build_mem0_backend
from studypilot.memory.repository import PostgresIdentityRepository, PostgresMemoryRepository
from studypilot.memory.service import MemoryService
from studypilot.planning.catalog import load_concept_catalog
from studypilot.planning.planner import QwenNarrativeGenerator
from studypilot.planning.prompts.loader import load_planning_prompt
from studypilot.planning.repository import PostgresPlanningRepository
from studypilot.planning.service import PlanningService
from studypilot.planning.tools import PlanningTool
from studypilot.rag.factory import build_live_rag_agent
from studypilot.rag.model import QwenOpenAICompatibleModel, StructuredChatModel

_ALLOWED_CHECKPOINT_MODULES = [
    ("studypilot.execution.schemas", "ExecutionCommand"),
    ("studypilot.execution.schemas", "ExecutionResultPayload"),
    ("studypilot.execution.schemas", "ExecutionToolRequest"),
    ("studypilot.execution.schemas", "ExecutionToolResult"),
    ("studypilot.execution.schemas", "ReflectionInput"),
    ("studypilot.execution.schemas", "SessionOutcome"),
    ("studypilot.execution.schemas", "SessionStatus"),
    ("studypilot.learning.intent", "ResolvedIntent"),
    ("studypilot.learning.schemas", "ConversationRole"),
    ("studypilot.learning.schemas", "ConversationTurn"),
    ("studypilot.learning.schemas", "LearningResponse"),
    ("studypilot.learning.schemas", "ReActAction"),
    ("studypilot.learning.schemas", "ReActDecision"),
    ("studypilot.learning.schemas", "ToolTrace"),
    ("studypilot.planning.schemas", "GoalDraft"),
    ("studypilot.planning.schemas", "GoalView"),
    ("studypilot.planning.schemas", "ConceptOption"),
    ("studypilot.planning.schemas", "PlanningCommand"),
    ("studypilot.planning.schemas", "PlanningContext"),
    ("studypilot.planning.schemas", "PlanningResultItem"),
    ("studypilot.planning.schemas", "PlanningResultPayload"),
    ("studypilot.planning.schemas", "PlanningToolRequest"),
    ("studypilot.planning.schemas", "PlanningToolResult"),
    ("studypilot.planning.schemas", "PlanNextItem"),
    ("studypilot.planning.schemas", "SelfAssessmentInput"),
    ("studypilot.planning.schemas", "SelfAssessmentItemInput"),
    ("studypilot.planning.schemas", "SelfAssessmentView"),
    ("studypilot.planning.schemas", "StudyPlanView"),
    ("studypilot.planning.schemas", "StudyPlanSummary"),
    ("studypilot.planning.schemas", "PlanItemView"),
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
    planning_service: PlanningService
    execution_service: ExecutionService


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
    planning_repository = PostgresPlanningRepository(engine)
    planning_service = PlanningService(
        repository=planning_repository,
        catalog=load_concept_catalog(),
        narrative_generator=QwenNarrativeGenerator(
            generation_model,
            load_planning_prompt("study_plan_narratives_v1.txt"),
        ),
        memory_service=memory_service,
    )
    planning_service.seed_catalog()
    rag_agent = build_live_rag_agent(
        settings,
        engine,
        model=generation_model,
        embedder=shared_embedder,
    )
    execution_service = ExecutionService(
        repository=PostgresExecutionRepository(engine),
        rag_agent=rag_agent,
    )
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
            rag_agent=rag_agent,
            checkpointer=checkpointer,
            planning_tool=PlanningTool(planning_service),
            execution_tool=ExecutionTool(execution_service),
        )
        yield LiveLearningRuntime(
            agent=agent,
            memory_service=memory_service,
            identity_repository=identity_repository,
            checkpointer=checkpointer,
            planning_service=planning_service,
            execution_service=execution_service,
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
