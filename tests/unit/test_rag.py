from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from datetime import date
from types import SimpleNamespace
from typing import TypeVar, cast
from unittest.mock import Mock

from openai import OpenAI
from pydantic import BaseModel, SecretStr

from studypilot.config import Settings
from studypilot.rag.context import validate_and_build_citations
from studypilot.rag.graph import _unsafe_rewrite_reason, build_rag_agent
from studypilot.rag.model import QwenOpenAICompatibleModel
from studypilot.rag.prompts.loader import load_prompt
from studypilot.rag.schemas import (
    ErrorCode,
    Evidence,
    EvidenceAssessment,
    GroundedAnswerDraft,
    PrimarySubject,
    RAGRequest,
    RAGStatus,
    RewrittenQuery,
    SearchKnowledgeResult,
    TemporalAssessment,
    TemporalRequirement,
    TemporalSensitivity,
    TemporalStatus,
)

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


class FakeStructuredModel:
    def __init__(self, responses: list[BaseModel]) -> None:
        grouped: defaultdict[type[BaseModel], deque[BaseModel]] = defaultdict(deque)
        for response in responses:
            grouped[type(response)].append(response)
        self._responses = grouped
        self.calls: list[type[BaseModel]] = []
        self.user_prompts: defaultdict[type[BaseModel], list[str]] = defaultdict(list)

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredOutput],
        max_output_tokens: int,
    ) -> StructuredOutput:
        assert "StudyPilot" in system_prompt
        assert user_prompt
        assert max_output_tokens > 0
        self.calls.append(response_model)
        self.user_prompts[response_model].append(user_prompt)
        response = self._responses[response_model].popleft()
        return cast(StructuredOutput, response)


class FakeSearchTool:
    def __init__(
        self,
        results: list[list[Evidence]],
    ) -> None:
        self._results = deque(results)
        self.queries: list[str] = []
        self.consolidations: list[tuple[str, list[str]]] = []

    def invoke(
        self,
        *,
        query: str,
        primary_subject: PrimarySubject | None,
    ) -> SearchKnowledgeResult:
        assert primary_subject in {None, "machine_learning"}
        self.queries.append(query)
        evidence = self._results.popleft()
        return SearchKnowledgeResult(
            query=query,
            primary_subject=primary_subject,
            evidence=evidence,
            result_count=len(evidence),
        )

    def consolidate(
        self,
        *,
        question: str,
        evidence: list[Evidence],
        primary_subject: PrimarySubject | None,
    ) -> SearchKnowledgeResult:
        assert primary_subject in {None, "machine_learning"}
        self.consolidations.append((question, [item.chunk_id for item in evidence]))
        unique = list({item.chunk_id: item for item in evidence}.values())[:5]
        consolidated = [
            item.model_copy(update={"alias": f"C{index}", "rank": index})
            for index, item in enumerate(unique, start=1)
        ]
        return SearchKnowledgeResult(
            query=question,
            primary_subject=primary_subject,
            evidence=consolidated,
            result_count=len(consolidated),
        )


def _evidence(
    alias: str = "C1",
    *,
    chunk_id: str | None = None,
    text: str | None = None,
) -> Evidence:
    return Evidence(
        alias=alias,
        rank=int(alias[1:]),
        chunk_id=chunk_id or f"chunk-{alias}",
        document_id=f"doc-{alias}",
        title="Gradient descent",
        section_path=["Optimization"],
        content_type="prose",
        text=text or "Gradient descent updates parameters in the direction that reduces loss.",
        token_count=12,
        primary_subject="machine_learning",
        source_name="test-source",
        dataset_revision="fixed-revision",
    )


def _timeless() -> TemporalRequirement:
    return TemporalRequirement(
        sensitivity=TemporalSensitivity.NOT_APPLICABLE,
        reason="The question asks about a stable mathematical idea.",
    )


def _sufficient() -> EvidenceAssessment:
    return EvidenceAssessment(
        relevant=True,
        sufficient=True,
        selected_evidence_ids=["C1"],
        missing_information=[],
        reason="C1 directly answers the question.",
    )


def _today() -> date:
    return date(2026, 8, 21)


def test_grounded_graph_returns_validated_citation() -> None:
    model = FakeStructuredModel(
        [
            _timeless(),
            _sufficient(),
            GroundedAnswerDraft(
                answer="Gradient descent follows a loss-reducing direction [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(
        RAGRequest(
            question="How does gradient descent update parameters?",
            primary_subject="machine_learning",
        )
    )

    assert result.status is RAGStatus.GROUNDED
    assert result.temporal_status is TemporalStatus.NOT_APPLICABLE
    assert result.retrieval_attempts == 1
    assert result.answer_attempts == 1
    assert result.citations[0].chunk_id == "chunk-C1"
    assert tool.queries == ["How does gradient descent update parameters?"]


def test_graph_rewrites_once_then_answers() -> None:
    first_assessment = EvidenceAssessment(
        relevant=True,
        sufficient=False,
        selected_evidence_ids=[],
        missing_information=["The update direction is missing."],
        reason="The first passage is incomplete.",
    )
    model = FakeStructuredModel(
        [
            _timeless(),
            first_assessment,
            RewrittenQuery(
                query="How does gradient descent update parameters in a loss-reducing direction?",
                reason="Add the missing optimization terminology.",
            ),
            _sufficient(),
            GroundedAnswerDraft(
                answer="Parameters move in a loss-reducing direction [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    tool = FakeSearchTool([[_evidence()], [_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question="How are the parameters changed?"))

    assert result.status is RAGStatus.GROUNDED
    assert result.retrieval_attempts == 2
    assert result.used_queries == [
        "How are the parameters changed?",
        "How does gradient descent update parameters in a loss-reducing direction?",
    ]


def test_second_retrieval_keeps_first_round_evidence_and_reassigns_aliases() -> None:
    first_assessment = EvidenceAssessment(
        relevant=True,
        sufficient=False,
        selected_evidence_ids=["C1"],
        missing_information=["A comparison passage is missing."],
        reason="The first passage is useful but incomplete.",
    )
    merged_assessment = EvidenceAssessment(
        relevant=True,
        sufficient=True,
        selected_evidence_ids=["C1", "C2"],
        missing_information=[],
        reason="The merged passages answer the question.",
    )
    model = FakeStructuredModel(
        [
            _timeless(),
            first_assessment,
            RewrittenQuery(
                query="How do both pieces of evidence explain the update?",
                reason="Retrieve the missing comparison.",
            ),
            merged_assessment,
            GroundedAnswerDraft(
                answer="The first and second passages jointly explain the update [C1][C2].",
                citation_aliases=["C1", "C2"],
            ),
        ]
    )
    first = _evidence(chunk_id="first-round", text="Important first-round evidence.")
    second = _evidence(chunk_id="second-round", text="Complementary second-round evidence.")
    tool = FakeSearchTool([[first], [second]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question="How is the update explained?"))

    assert result.status is RAGStatus.GROUNDED
    assert [citation.chunk_id for citation in result.citations] == [
        "first-round",
        "second-round",
    ]
    assert tool.consolidations == [
        ("How is the update explained?", ["first-round", "second-round"])
    ]
    second_grader_prompt = model.user_prompts[EvidenceAssessment][1]
    assert "Important first-round evidence." in second_grader_prompt
    assert "Complementary second-round evidence." in second_grader_prompt


def test_retrieval_context_improves_search_without_expanding_answer_contract() -> None:
    model = FakeStructuredModel(
        [
            _timeless(),
            _sufficient(),
            GroundedAnswerDraft(
                answer="Averaging predictions lowers variance [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    retrieval_context = (
        "Learning objective: random-forest variance reduction. "
        "Search direction: bagging and feature sampling. "
        "Question: Why does averaging predictions lower variance?"
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(
        RAGRequest(
            question="Why does averaging predictions lower variance?",
            retrieval_context=retrieval_context,
        )
    )

    assert result.status is RAGStatus.GROUNDED
    assert result.original_query == "Why does averaging predictions lower variance?"
    assert result.final_query == retrieval_context
    assert tool.queries == [retrieval_context]
    grader_prompt = model.user_prompts[EvidenceAssessment][0]
    assert "Why does averaging predictions lower variance?" in grader_prompt
    assert retrieval_context in grader_prompt


def test_overlong_metadata_rewrite_stops_safely_without_second_retrieval() -> None:
    insufficient = EvidenceAssessment(
        relevant=True,
        sufficient=False,
        selected_evidence_ids=["C1"],
        missing_information=["A concise causal explanation is missing."],
        reason="The passage is incomplete.",
    )
    garbage = " ".join(
        [
            "bagging variance",
            "ISBN DOI publisher bibliography citation reference page number",
            *("extra" for _ in range(220)),
        ]
    )
    model = FakeStructuredModel(
        [
            _timeless(),
            insufficient,
            RewrittenQuery(query=garbage, reason="Attempt a broader search."),
        ]
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question="Why does bagging reduce variance?"))

    assert result.status is RAGStatus.INSUFFICIENT_EVIDENCE
    assert result.error_code is ErrorCode.INSUFFICIENT_COVERAGE
    assert result.retrieval_attempts == 1
    assert len(tool.queries) == 1
    assert "query rewriter produced an overlong query" in result.missing_information


def test_v2_prompts_keep_answer_scope_and_rewrite_bounded() -> None:
    grader = load_prompt("evidence_grader_v2.txt")
    rewriter = load_prompt("query_rewriter_v2.txt")

    assert "only answer contract" in grader
    assert "do not promote" in grader
    assert "at most 300 characters" in rewriter
    assert "Do not emit a keyword dump" in rewriter


def test_metadata_keyword_rewrite_is_rejected_even_when_short() -> None:
    reason = _unsafe_rewrite_reason(
        "bagging variance ISBN DOI publisher bibliography",
        previous_query="why does bagging reduce variance",
    )

    assert reason == "query rewriter produced a metadata keyword list"


def test_current_question_with_unknown_dates_is_refused_after_one_rewrite() -> None:
    temporal_requirement = TemporalRequirement(
        sensitivity=TemporalSensitivity.HIGH,
        reason="The question asks for current behavior.",
    )
    temporally_insufficient = TemporalAssessment(
        status=TemporalStatus.INSUFFICIENT,
        valid_evidence_ids=[],
        stale_evidence_ids=[],
        unknown_freshness_ids=["C1"],
        conflicting_evidence_ids=[],
        freshness_notes=["The passage has no verified publication date or software version."],
        reason="Current behavior requires dated or versioned evidence.",
    )
    model = FakeStructuredModel(
        [
            temporal_requirement,
            _sufficient(),
            temporally_insufficient,
            RewrittenQuery(
                query="current LangGraph PostgresSaver official version",
                reason="Preserve the current-version requirement.",
            ),
            _sufficient(),
            temporally_insufficient,
        ]
    )
    tool = FakeSearchTool([[_evidence()], [_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question="How does LangGraph currently use PostgresSaver?"))

    assert result.status is RAGStatus.INSUFFICIENT_EVIDENCE
    assert result.temporal_status is TemporalStatus.INSUFFICIENT
    assert result.error_code is ErrorCode.TEMPORAL_EVIDENCE_UNAVAILABLE
    assert result.answer is None
    assert result.retrieval_attempts == 2


def test_invalid_citation_is_repaired_once_then_fails() -> None:
    invalid = GroundedAnswerDraft(
        answer="Unsupported answer [C9].",
        citation_aliases=["C9"],
    )
    model = FakeStructuredModel([_timeless(), _sufficient(), invalid, invalid])
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question="Explain gradient descent."))

    assert result.status is RAGStatus.FAILED
    assert result.error_code is ErrorCode.INVALID_CITATION
    assert result.answer_attempts == 2
    assert result.answer is None


def test_citation_validator_rejects_declared_alias_not_used_in_answer() -> None:
    citations, error = validate_and_build_citations(
        GroundedAnswerDraft(
            answer="A grounded sentence [C1].",
            citation_aliases=["C1", "C2"],
        ),
        [_evidence("C1"), _evidence("C2")],
        allowed_aliases={"C1", "C2"},
    )

    assert citations == []
    assert error == "citation_aliases must exactly match citations used in answer"


def test_graph_builder_accepts_injected_date_provider() -> None:
    provider: Callable[[], date] = _today
    model = FakeStructuredModel(
        [
            _timeless(),
            _sufficient(),
            GroundedAnswerDraft(answer="Answer [C1].", citation_aliases=["C1"]),
        ]
    )
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence()]]),
        today=provider,
    )

    assert agent.invoke(RAGRequest(question="A stable question?")).status is RAGStatus.GROUNDED


def test_qwen_adapter_uses_snapshot_json_schema_and_disables_thinking() -> None:
    client = Mock(spec=OpenAI)
    client.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=_timeless().model_dump_json(),
                )
            )
        ],
    )
    settings = Settings(
        database_url=SecretStr("postgresql+psycopg://user:password@localhost/db"),
        milvus_uri="data/milvus/test.db",
        llm_api_key=SecretStr("test-key"),
    )
    model = QwenOpenAICompatibleModel(settings, client=cast(OpenAI, client))

    result = model.invoke_structured(
        system_prompt="system",
        user_prompt="user",
        response_model=TemporalRequirement,
        max_output_tokens=500,
    )

    assert result == _timeless()
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "qwen3.7-plus-2026-05-26"
    assert kwargs["extra_body"] == {"enable_thinking": False}
    assert kwargs["response_format"]["type"] == "json_schema"
    assert kwargs["response_format"]["json_schema"]["strict"] is True
    assert model.usage_snapshot().calls == 1
    assert model.usage_snapshot().total_tokens == 150
