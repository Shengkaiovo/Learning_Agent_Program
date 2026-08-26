from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from datetime import date
from typing import TypeVar, cast

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel, SecretStr

from studypilot.config import Settings
from studypilot.execution.schemas import (
    ExecutionCommand,
    ExecutionResultPayload,
    ExecutionToolRequest,
    ExecutionToolResult,
    SessionStatus,
)
from studypilot.execution.tools import ExecutionTool
from studypilot.learning.factory import _ALLOWED_CHECKPOINT_MODULES
from studypilot.learning.graph import build_learning_agent
from studypilot.learning.intent import PassthroughIntentResolver
from studypilot.learning.schemas import LearningRequest, ReActAction, ReActDecision
from studypilot.memory.repository import PostgresIdentityRepository, PostgresMemoryRepository
from studypilot.memory.schemas import MemoryCandidateBatch, MemorySearchResult
from studypilot.memory.service import MemoryService
from studypilot.planning.schemas import (
    ConceptOption,
    GoalDraft,
    GoalView,
    PlanningCommand,
    PlanningContext,
    PlanningResultPayload,
    PlanningToolRequest,
    PlanningToolResult,
    SelfAssessmentInput,
    SelfAssessmentItemInput,
)
from studypilot.planning.tools import PlanningTool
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


class _FakePlanningTool:
    def context(self, *, user_id: str) -> PlanningContext:
        del user_id
        return PlanningContext()

    async def invoke(
        self,
        request: PlanningToolRequest,
        *,
        user_id: str,
        context: PlanningContext | None = None,
    ) -> PlanningToolResult:
        del user_id
        del context
        return PlanningToolResult(
            command=request.command,
            success=True,
            message="已读取学习目标。",
            payload=PlanningResultPayload(
                title="机器学习入门",
                status="active",
                deadline=date(2027, 1, 31),
                weekly_minutes=600,
            ),
        )


class _FakeExecutionTool:
    def __init__(self) -> None:
        self.requests: list[ExecutionToolRequest] = []

    async def invoke(
        self,
        request: ExecutionToolRequest,
        *,
        user_id: str,
        run_id: str,
        current_message: str,
    ) -> ExecutionToolResult:
        assert user_id and run_id and current_message
        self.requests.append(request)
        return ExecutionToolResult(
            command=request.command,
            success=True,
            message="学习会话已开始。",
            payload=ExecutionResultPayload(
                session_id="session-1",
                plan_item_id="item-1",
                item_title="随机森林",
                session_status=SessionStatus.ACTIVE,
            ),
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
        "planning_context": PlanningContext(),
        "planning_result": PlanningToolResult(
            command=PlanningCommand.SHOW_GOAL,
            success=True,
            message="已读取学习目标。",
            payload=PlanningResultPayload(title="机器学习入门", status="active"),
        ),
        "execution_result": ExecutionToolResult(
            command=ExecutionCommand.SHOW_SESSION,
            success=True,
            message="已读取学习会话。",
            payload=ExecutionResultPayload(
                session_id="session-1", session_status=SessionStatus.ACTIVE
            ),
        ),
        "decision": ReActDecision(
            action=ReActAction.FINAL,
            action_summary="Enough evidence is available.",
            final_answer="Grounded answer.",
        ),
    }

    restored = serializer.loads_typed(serializer.dumps_typed(original))

    assert restored == original
    assert isinstance(restored["decision"], ReActDecision)
    assert isinstance(restored["planning_context"], PlanningContext)
    assert isinstance(restored["planning_result"].payload, PlanningResultPayload)
    assert isinstance(restored["execution_result"].payload, ExecutionResultPayload)


def test_react_agent_routes_execution_tool_and_returns_compact_result() -> None:
    user_id = "0c85c3e7-e343-4b48-adfe-32d0f65a63bf"
    run_id = "e912961d-44dc-43ce-b28a-c394d2c36bf2"
    model = _FakeModel(
        [
            ReActDecision(
                action=ReActAction.MANAGE_EXECUTION,
                action_summary="Start the next canonical plan item.",
                execution_request=ExecutionToolRequest(command=ExecutionCommand.START_SESSION),
            )
        ]
    )
    execution = _FakeExecutionTool()
    agent = build_learning_agent(
        settings=_settings(),
        model=model,
        memory_service=cast(MemoryService, _FakeMemoryService()),
        memory_repository=cast(PostgresMemoryRepository, _FakeMemoryRepository()),
        identity_repository=cast(PostgresIdentityRepository, _FakeIdentityRepository()),
        rag_agent=_FakeRAG(),
        execution_tool=cast(ExecutionTool, execution),
    )

    result = asyncio.run(
        agent.ainvoke(
            LearningRequest(
                user_id=user_id,
                run_id=run_id,
                message="开始学习下一个计划项",
            )
        )
    )

    assert result.answer == "已开始学习“随机森林”。你可以直接提出本节中的具体问题。"
    assert result.execution_result is not None
    assert result.execution_result.payload.session_status is SessionStatus.ACTIVE
    assert [item.tool for item in result.tool_trace] == ["manage_execution"]
    assert execution.requests[0].command is ExecutionCommand.START_SESSION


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


def test_react_agent_routes_planning_tool_and_returns_auditable_result() -> None:
    user_id = "0c85c3e7-e343-4b48-adfe-32d0f65a63bf"
    run_id = "e912961d-44dc-43ce-b28a-c394d2c36bf2"
    model = _FakeModel(
        [
            ReActDecision(
                action=ReActAction.MANAGE_PLANNING,
                action_summary="Read the canonical learning goal.",
                planning_request=PlanningToolRequest(command=PlanningCommand.SHOW_GOAL),
            ),
        ]
    )
    agent = build_learning_agent(
        settings=_settings(),
        model=model,
        memory_service=cast(MemoryService, _FakeMemoryService()),
        memory_repository=cast(PostgresMemoryRepository, _FakeMemoryRepository()),
        identity_repository=cast(PostgresIdentityRepository, _FakeIdentityRepository()),
        rag_agent=_FakeRAG(),
        planning_tool=cast(PlanningTool, _FakePlanningTool()),
    )

    result = asyncio.run(
        agent.ainvoke(LearningRequest(user_id=user_id, run_id=run_id, message="查看我的学习目标"))
    )

    assert "当前学习目标: 机器学习入门" in result.answer
    assert result.planning_result is not None
    assert result.planning_result.command is PlanningCommand.SHOW_GOAL
    assert [item.tool for item in result.tool_trace] == ["manage_planning"]
    assert len(model.user_prompts[ReActDecision]) == 1
    assert not model.user_prompts[MemoryCandidateBatch]


class _CapturingPlanningTool:
    def __init__(self) -> None:
        self.requests: list[PlanningToolRequest] = []

    def context(self, *, user_id: str) -> PlanningContext:
        del user_id
        return PlanningContext()

    async def invoke(
        self,
        request: PlanningToolRequest,
        *,
        user_id: str,
        context: PlanningContext | None = None,
    ) -> PlanningToolResult:
        del context
        self.requests.append(request)
        assert request.goal is not None
        return PlanningToolResult(
            command=request.command,
            success=True,
            message="学习目标草案已保存, 等待用户确认。",
            payload=PlanningResultPayload(
                goal_id="goal-1",
                title=request.goal.title,
                deadline=request.goal.deadline,
                weekly_minutes=request.goal.weekly_minutes,
                status="pending_confirmation",
            ),
            requires_confirmation=True,
        )


def test_successful_planning_is_terminal_preserves_background_and_skips_memory_extraction() -> None:
    user_id = "0c85c3e7-e343-4b48-adfe-32d0f65a63bf"
    run_id = "e912961d-44dc-43ce-b28a-c394d2c36bf2"
    tool = _CapturingPlanningTool()
    model = _FakeModel(
        [
            ReActDecision(
                action=ReActAction.MANAGE_PLANNING,
                action_summary="Create the complete goal draft.",
                planning_request=PlanningToolRequest(
                    command=PlanningCommand.CREATE_GOAL,
                    goal=GoalDraft(
                        title="机器学习入门",
                        subject="machine_learning",
                        target_outcome="独立完成基础分类项目",
                        deadline=date(2027, 1, 31),
                        weekly_minutes=600,
                        preferred_session_minutes=60,
                    ),
                ),
            )
        ]
    )
    agent = build_learning_agent(
        settings=_settings(),
        model=model,
        memory_service=cast(MemoryService, _FakeMemoryService()),
        memory_repository=cast(PostgresMemoryRepository, _FakeMemoryRepository()),
        identity_repository=cast(PostgresIdentityRepository, _FakeIdentityRepository()),
        rag_agent=_FakeRAG(),
        planning_tool=cast(PlanningTool, tool),
    )

    result = asyncio.run(
        agent.ainvoke(
            LearningRequest(
                user_id=user_id,
                run_id=run_id,
                message=(
                    "我想在2027年1月31日前学习机器学习。"
                    "目前只会Python基础, 每周学习600分钟, 每次60分钟。"
                ),
            )
        )
    )

    assert result.planning_result is not None and result.planning_result.success
    assert "学习目标草案已保存" in result.answer
    assert "信息不足" not in result.answer
    assert tool.requests[0].goal is not None
    assert tool.requests[0].goal.current_background == "目前只会Python基础"
    assert len(model.user_prompts[ReActDecision]) == 1
    assert not model.user_prompts[MemoryCandidateBatch]


class _AssessmentPlanningTool:
    def __init__(self) -> None:
        self.requests: list[PlanningToolRequest] = []

    def context(self, *, user_id: str) -> PlanningContext:
        return PlanningContext(
            active_goal=GoalView(
                goal_id="goal-1",
                user_id=user_id,
                title="机器学习入门",
                subject="machine_learning",
                target_outcome="完成分类项目",
                deadline=date(2027, 1, 31),
                weekly_minutes=600,
                preferred_session_minutes=60,
                status="active",
                memory_sync_status="synced",
            ),
            available_concepts=[
                ConceptOption(concept_id="python_data_processing", name="Python 数据处理"),
                ConceptOption(concept_id="probability_statistics", name="概率与统计基础"),
            ],
        )

    async def invoke(
        self,
        request: PlanningToolRequest,
        *,
        user_id: str,
        context: PlanningContext | None = None,
    ) -> PlanningToolResult:
        del context
        self.requests.append(request)
        assert request.assessment is not None
        return PlanningToolResult(
            command=request.command,
            success=True,
            message="用户自评已保存; 它不代表客观掌握度。",
            payload=PlanningResultPayload(
                goal_id=request.assessment.goal_id,
                assessment_id="assessment-1",
                overall_level=request.assessment.overall_level,
                status="active",
            ),
        )


def test_missing_assessment_payload_is_extracted_before_first_tool_call() -> None:
    user_id = "0c85c3e7-e343-4b48-adfe-32d0f65a63bf"
    run_id = "e912961d-44dc-43ce-b28a-c394d2c36bf2"
    tool = _AssessmentPlanningTool()
    model = _FakeModel(
        [
            ReActDecision(
                action=ReActAction.MANAGE_PLANNING,
                action_summary="Save the explicit self-assessment.",
                planning_request=PlanningToolRequest(
                    command=PlanningCommand.SAVE_SELF_ASSESSMENT,
                    evidence_quote="我的机器学习整体自评是2级",
                ),
            ),
            SelfAssessmentInput(
                goal_id="goal-1",
                overall_level=2,
                practical_experience="做过一次简单的数据清洗",
                confidence=0.9,
                items=[
                    SelfAssessmentItemInput(
                        concept_id="python_data_processing",
                        self_reported_level=3,
                    )
                ],
            ),
        ]
    )
    agent = build_learning_agent(
        settings=_settings(),
        model=model,
        memory_service=cast(MemoryService, _FakeMemoryService()),
        memory_repository=cast(PostgresMemoryRepository, _FakeMemoryRepository()),
        identity_repository=cast(PostgresIdentityRepository, _FakeIdentityRepository()),
        rag_agent=_FakeRAG(),
        planning_tool=cast(PlanningTool, tool),
    )

    result = asyncio.run(
        agent.ainvoke(
            LearningRequest(
                user_id=user_id,
                run_id=run_id,
                message=(
                    "我的机器学习整体自评是2级。Python数据处理是3级。做过一次简单的数据清洗。"
                ),
            )
        )
    )

    assert result.planning_result is not None and result.planning_result.success
    assert "整体等级 2/4" in result.answer
    assert len(tool.requests) == 1
    assert tool.requests[0].assessment is not None
    assert tool.requests[0].assessment.items[0].concept_id == "python_data_processing"
    assert len(model.user_prompts[ReActDecision]) == 1
    assert len(model.user_prompts[SelfAssessmentInput]) == 1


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
