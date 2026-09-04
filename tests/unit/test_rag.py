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
from studypilot.rag.graph import _unsafe_search_reason, build_rag_agent
from studypilot.rag.model import QwenOpenAICompatibleModel
from studypilot.rag.prompts.loader import load_prompt
from studypilot.rag.schemas import (
    AtomicEvidenceClaim,
    ConsistencyVerdict,
    ErrorCode,
    Evidence,
    EvidenceAnalysis,
    EvidenceConsistencyReview,
    EvidenceDecision,
    EvidenceJudgment,
    EvidenceRefusalReason,
    EvidenceSupportStatus,
    GroundedAnswerDraft,
    PrimarySubject,
    RAGRequest,
    RAGStatus,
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
    def __init__(self, results: list[list[Evidence]]) -> None:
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


def _analysis(
    question: str,
    *,
    evidence_ids: list[str] | None = None,
    status: EvidenceSupportStatus = EvidenceSupportStatus.SUPPORTED,
    missing: list[str] | None = None,
) -> EvidenceAnalysis:
    aliases = ["C1"] if evidence_ids is None else evidence_ids
    return EvidenceAnalysis(
        claims=[
            AtomicEvidenceClaim(
                claim_id="Q1",
                requirement=question,
                source_span=question,
                support_status=status,
                evidence_ids=aliases,
                missing_information=missing or [],
                reason="The supplied passages were analyzed against the explicit question.",
            )
        ],
        summary="Evidence analysis completed without making the final decision.",
    )


def _answer_judgment(*aliases: str) -> EvidenceJudgment:
    selected = list(aliases) or ["C1"]
    return EvidenceJudgment(
        decision=EvidenceDecision.ANSWER,
        refusal_reason=None,
        selected_evidence_ids=selected,
        missing_information=[],
        search_query=None,
        reason="The evidence supports a concise answer to the explicit question.",
    )


def _search_judgment(query: str, *, missing: str) -> EvidenceJudgment:
    return EvidenceJudgment(
        decision=EvidenceDecision.SEARCH_MORE,
        refusal_reason=None,
        selected_evidence_ids=["C1"],
        missing_information=[missing],
        search_query=query,
        reason="One focused search may resolve the necessary gap.",
    )


def _pass_review() -> EvidenceConsistencyReview:
    return EvidenceConsistencyReview(
        verdict=ConsistencyVerdict.PASS,
        issues=[],
        reason="The Judge decision is scoped and internally consistent.",
    )


def _revise_review(issue: str) -> EvidenceConsistencyReview:
    return EvidenceConsistencyReview(
        verdict=ConsistencyVerdict.REVISE,
        issues=[issue],
        reason="The Judge must correct the listed inconsistency.",
    )


def _today() -> date:
    return date(2026, 8, 21)


def test_grounded_graph_returns_agent_judgment_and_validated_citation() -> None:
    question = "How does gradient descent update parameters?"
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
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
            question=question,
            primary_subject="machine_learning",
            include_decision_trace=True,
        )
    )

    assert result.status is RAGStatus.GROUNDED
    assert result.temporal_status is TemporalStatus.NOT_APPLICABLE
    assert result.retrieval_attempts == 1
    assert result.answer_attempts == 1
    assert result.citations[0].chunk_id == "chunk-C1"
    assert tool.queries == [question]
    assert EvidenceJudgment in model.calls
    assert EvidenceConsistencyReview in model.calls
    assert [event.agent for event in result.decision_trace] == [
        "evidence_analyst",
        "evidence_judge",
        "consistency_critic",
        "temporal_agent",
    ]
    assert result.decision_trace[1].decision == "answer"
    assert result.decision_trace[0].notes == []
    assert result.decision_trace[0].summary == "Analyzed 1 explicit claim(s)."
    assert result.decision_trace[1].summary == "Evidence Judge selected answer."


def test_judge_requests_one_search_then_answers() -> None:
    question = "How are the parameters changed?"
    rewritten = "How does gradient descent update parameters in a loss-reducing direction?"
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(
                question,
                status=EvidenceSupportStatus.PARTIALLY_SUPPORTED,
                missing=["The update direction is missing."],
            ),
            _search_judgment(rewritten, missing="The update direction is missing."),
            _pass_review(),
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            GroundedAnswerDraft(
                answer="Parameters move in a loss-reducing direction [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    tool = FakeSearchTool([[_evidence()], [_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.GROUNDED
    assert result.retrieval_attempts == 2
    assert result.used_queries == [question, rewritten]


def test_second_retrieval_keeps_first_round_evidence_and_reassigns_aliases() -> None:
    question = "How is the update explained?"
    search_query = "How do both pieces of evidence explain the update?"
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(
                question,
                status=EvidenceSupportStatus.PARTIALLY_SUPPORTED,
                missing=["A comparison passage is missing."],
            ),
            _search_judgment(search_query, missing="A comparison passage is missing."),
            _pass_review(),
            _analysis(question, evidence_ids=["C1", "C2"]),
            _answer_judgment("C1", "C2"),
            _pass_review(),
            GroundedAnswerDraft(
                answer="The passages jointly explain the update [C1][C2].",
                citation_aliases=["C1", "C2"],
            ),
        ]
    )
    first = _evidence(chunk_id="first-round", text="Important first-round evidence.")
    second = _evidence(chunk_id="second-round", text="Complementary second-round evidence.")
    tool = FakeSearchTool([[first], [second]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.GROUNDED
    assert [citation.chunk_id for citation in result.citations] == [
        "first-round",
        "second-round",
    ]
    assert tool.consolidations == [(question, ["first-round", "second-round"])]
    second_analysis_prompt = model.user_prompts[EvidenceAnalysis][1]
    assert "Important first-round evidence." in second_analysis_prompt
    assert "Complementary second-round evidence." in second_analysis_prompt


def test_retrieval_context_improves_search_without_expanding_answer_contract() -> None:
    question = "Why does averaging predictions lower variance?"
    retrieval_context = (
        "Learning objective: random-forest variance reduction. "
        "Search direction: bagging and feature sampling. "
        "Question: Why does averaging predictions lower variance?"
    )
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            GroundedAnswerDraft(
                answer="Averaging predictions lowers variance [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question, retrieval_context=retrieval_context))

    assert result.status is RAGStatus.GROUNDED
    assert result.original_query == question
    assert result.final_query == retrieval_context
    assert tool.queries == [retrieval_context]
    analyst_prompt = model.user_prompts[EvidenceAnalysis][0]
    assert question in analyst_prompt
    assert retrieval_context in analyst_prompt


def test_critic_returns_scope_expansion_to_judge_once() -> None:
    question = "What is the main benefit of MobileNet V2?"
    premature_refusal = EvidenceJudgment(
        decision=EvidenceDecision.REFUSE,
        refusal_reason=EvidenceRefusalReason.INSUFFICIENT_COVERAGE,
        selected_evidence_ids=["C1"],
        missing_information=["A complete transfer-learning theory is missing."],
        search_query=None,
        reason="The passage answers the benefit but lacks deeper transfer-learning theory.",
    )
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(question),
            premature_refusal,
            _revise_review("The refusal demands theory not requested by the user."),
            _answer_judgment("C1"),
            _pass_review(),
            GroundedAnswerDraft(answer="It reduces computation [C1].", citation_aliases=["C1"]),
        ]
    )
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence()]]),
        today=_today,
    )

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.GROUNDED
    assert model.calls.count(EvidenceJudgment) == 2
    assert model.calls.count(EvidenceConsistencyReview) == 2


def test_second_critic_rejection_fails_instead_of_hiding_inconsistency() -> None:
    question = "What is the main benefit of MobileNet V2?"
    refusal = EvidenceJudgment(
        decision=EvidenceDecision.REFUSE,
        refusal_reason=EvidenceRefusalReason.INSUFFICIENT_COVERAGE,
        selected_evidence_ids=["C1"],
        missing_information=["Unrequested theory."],
        search_query=None,
        reason="The direct answer exists but more theory would be useful.",
    )
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(question),
            refusal,
            _revise_review("The refusal expands the question."),
            refusal,
            _revise_review("The revised refusal still expands the question."),
        ]
    )
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence()]]),
        today=_today,
    )

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.FAILED
    assert result.error_code is ErrorCode.INVALID_MODEL_OUTPUT
    assert result.missing_information == ["evidence judge remained inconsistent after one revision"]


def test_paraphrased_analyst_source_span_is_reviewed_by_agents() -> None:
    question = "What is gradient descent?"
    paraphrased = _analysis(question)
    paraphrased.claims[0].source_span = "the definition of gradient descent"
    model = FakeStructuredModel(
        [
            _timeless(),
            paraphrased,
            _answer_judgment("C1"),
            _pass_review(),
            GroundedAnswerDraft(
                answer="Gradient descent updates parameters to reduce loss [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence()]]),
        today=_today,
    )

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.GROUNDED


def test_overlong_agent_search_is_a_visible_model_failure() -> None:
    question = "Why does bagging reduce variance?"
    garbage = " ".join(["bagging variance", *("extra" for _ in range(220))])
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(
                question,
                status=EvidenceSupportStatus.PARTIALLY_SUPPORTED,
                missing=["A causal explanation is missing."],
            ),
            _search_judgment(garbage, missing="A causal explanation is missing."),
            _pass_review(),
        ]
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.FAILED
    assert result.error_code is ErrorCode.INVALID_MODEL_OUTPUT
    assert result.retrieval_attempts == 1
    assert len(tool.queries) == 1
    assert "overlong query" in result.missing_information[0]


def test_agent_prompts_separate_analysis_judgment_and_consistency_review() -> None:
    analyst = load_prompt("evidence_analyst_v1.txt")
    judge = load_prompt("evidence_judge_v1.txt")
    critic = load_prompt("evidence_critic_v1.txt")

    assert "Do not make the final" in analyst
    assert "exact, continuous excerpt" in analyst
    assert "You alone make the semantic decision" in judge
    assert "search_more" in judge
    assert "refusal_reason" in judge
    assert "do not replace the Judge" in critic
    assert "expands the user's requirements" in critic
    temporal_requirement = load_prompt("temporal_requirement_v1.txt")
    assert "MobileNet V2" in temporal_requirement
    assert "not a temporal requirement" in temporal_requirement
    assert "not_applicable whenever" in temporal_requirement
    assert "evolving practices or recommendations" in temporal_requirement


def test_metadata_keyword_search_is_rejected_even_when_short() -> None:
    reason = _unsafe_search_reason(
        "bagging variance ISBN DOI publisher bibliography",
        previous_query="why does bagging reduce variance",
    )

    assert reason == "agent search produced a metadata keyword list"


def test_current_question_with_unknown_dates_is_refused_after_one_agent_search() -> None:
    question = "How does LangGraph currently use PostgresSaver?"
    temporal_requirement = TemporalRequirement(
        sensitivity=TemporalSensitivity.HIGH,
        reason="The question asks for current behavior.",
    )
    first_temporal = TemporalAssessment(
        status=TemporalStatus.INSUFFICIENT,
        valid_evidence_ids=[],
        stale_evidence_ids=[],
        unknown_freshness_ids=["C1"],
        conflicting_evidence_ids=[],
        freshness_notes=["The passage has no verified publication date or software version."],
        search_query="Which current LangGraph version documents PostgresSaver usage?",
        reason="Current behavior requires dated or versioned evidence.",
    )
    final_temporal = first_temporal.model_copy(update={"search_query": None})
    model = FakeStructuredModel(
        [
            temporal_requirement,
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            first_temporal,
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            final_temporal,
        ]
    )
    tool = FakeSearchTool([[_evidence()], [_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.INSUFFICIENT_EVIDENCE
    assert result.temporal_status is TemporalStatus.INSUFFICIENT
    assert result.error_code is ErrorCode.TEMPORAL_EVIDENCE_UNAVAILABLE
    assert result.answer is None
    assert result.retrieval_attempts == 2


def test_terminal_temporal_status_ignores_advisory_search_query() -> None:
    question = "How are graph autoencoder embeddings evaluated?"
    temporal_requirement = TemporalRequirement(
        sensitivity=TemporalSensitivity.LOW,
        reason="The tutorial describes a stable method.",
    )
    temporal = TemporalAssessment(
        status=TemporalStatus.UNKNOWN_ACCEPTABLE,
        valid_evidence_ids=[],
        stale_evidence_ids=[],
        unknown_freshness_ids=["C1"],
        conflicting_evidence_ids=[],
        freshness_notes=["The stable method is usable despite unknown publication date."],
        search_query="Find a dated tutorial about graph autoencoder evaluation.",
        reason="The evidence is temporally acceptable for this stable conceptual question.",
    )
    model = FakeStructuredModel(
        [
            temporal_requirement,
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            temporal,
            GroundedAnswerDraft(
                answer="The embeddings are evaluated on link prediction [C1].",
                citation_aliases=["C1"],
            ),
        ]
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question, include_decision_trace=True))

    assert result.status is RAGStatus.GROUNDED
    assert result.retrieval_attempts == 1
    assert tool.queries == [question]
    assert result.decision_trace[-1].decision == "unknown_acceptable"
    assert any(
        note.startswith("ignored_advisory_search_query:")
        for note in result.decision_trace[-1].notes
    )


def test_agent_source_conflict_maps_to_explicit_result() -> None:
    question = "What value does the textbook assign to the parameter?"
    analysis = _analysis(question, evidence_ids=["C1", "C2"])
    analysis.claims[0].support_status = EvidenceSupportStatus.CONFLICTING
    judgment = EvidenceJudgment(
        decision=EvidenceDecision.SOURCE_CONFLICT,
        refusal_reason=None,
        selected_evidence_ids=["C1", "C2"],
        missing_information=["The two passages assign incompatible values."],
        search_query=None,
        reason="The supplied textbook passages materially conflict.",
    )
    model = FakeStructuredModel([_timeless(), analysis, judgment, _pass_review()])
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence("C1"), _evidence("C2")]]),
        today=_today,
    )

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.INSUFFICIENT_EVIDENCE
    assert result.error_code is ErrorCode.SOURCE_CONFLICT


def test_refusal_error_code_comes_from_evidence_judge() -> None:
    question = "What does this passage say about compiler optimization?"
    judgment = EvidenceJudgment(
        decision=EvidenceDecision.REFUSE,
        refusal_reason=EvidenceRefusalReason.INSUFFICIENT_RELEVANCE,
        selected_evidence_ids=["C1"],
        missing_information=["The passage does not discuss compiler optimization."],
        search_query=None,
        reason="Retrieved evidence exists but does not address the explicit question.",
    )
    model = FakeStructuredModel([_timeless(), _analysis(question), judgment, _pass_review()])
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence()]]),
        today=_today,
    )

    result = agent.invoke(RAGRequest(question=question))

    assert result.status is RAGStatus.INSUFFICIENT_EVIDENCE
    assert result.error_code is ErrorCode.INSUFFICIENT_RELEVANCE


def test_invalid_citation_is_repaired_once_then_fails() -> None:
    question = "Explain gradient descent."
    invalid = GroundedAnswerDraft(answer="Unsupported answer [C9].", citation_aliases=["C9"])
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            invalid,
            invalid,
        ]
    )
    tool = FakeSearchTool([[_evidence()]])
    agent = build_rag_agent(model=model, search_tool=tool, today=_today)

    result = agent.invoke(RAGRequest(question=question))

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
    question = "A stable question?"
    provider: Callable[[], date] = _today
    model = FakeStructuredModel(
        [
            _timeless(),
            _analysis(question),
            _answer_judgment("C1"),
            _pass_review(),
            GroundedAnswerDraft(answer="Answer [C1].", citation_aliases=["C1"]),
        ]
    )
    agent = build_rag_agent(
        model=model,
        search_tool=FakeSearchTool([[_evidence()]]),
        today=provider,
    )

    assert agent.invoke(RAGRequest(question=question)).status is RAGStatus.GROUNDED


def test_qwen_adapter_uses_snapshot_json_schema_and_disables_thinking() -> None:
    client = Mock(spec=OpenAI)
    client.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        choices=[SimpleNamespace(message=SimpleNamespace(content=_timeless().model_dump_json()))],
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
