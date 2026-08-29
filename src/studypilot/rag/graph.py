from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any, Literal, cast

from langgraph.graph import END, START, StateGraph

from studypilot.rag.context import format_evidence, validate_and_build_citations
from studypilot.rag.model import StructuredChatModel
from studypilot.rag.prompts.loader import load_prompt
from studypilot.rag.schemas import (
    ErrorCode,
    EvidenceAssessment,
    GroundedAnswerDraft,
    RAGRequest,
    RAGResult,
    RAGStatus,
    RewrittenQuery,
    TemporalAssessment,
    TemporalRequirement,
    TemporalSensitivity,
    TemporalStatus,
)
from studypilot.rag.state import RAGState
from studypilot.rag.tools import TextbookKnowledgeSearch

MAX_RETRIEVAL_ATTEMPTS = 2
MAX_ANSWER_ATTEMPTS = 2

RouteAfterRetrieve = Literal["assess_evidence", "finalize_failed"]
RouteAfterEvidence = Literal[
    "assess_temporal",
    "rewrite_query",
    "finalize_insufficient",
    "finalize_failed",
]
RouteAfterTemporal = Literal[
    "generate_answer",
    "rewrite_query",
    "finalize_insufficient",
    "finalize_failed",
]
RouteAfterRewrite = Literal["retrieve", "finalize_insufficient", "finalize_failed"]
RouteAfterCitation = Literal["complete", "generate_answer", "finalize_failed"]


class RAGWorkflowNodes:
    def __init__(
        self,
        *,
        model: StructuredChatModel,
        search_tool: TextbookKnowledgeSearch,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._model = model
        self._search_tool = search_tool
        self._today = today
        self._shared_prompt = load_prompt("shared_grounding_v1.txt")

    def initialize(self, state: RAGState) -> dict[str, object]:
        question = state["question"]
        initial_query = state.get("retrieval_context") or question
        return {
            "current_query": initial_query,
            "used_queries": [initial_query],
            "retrieval_attempts": 0,
            "answer_attempts": 0,
            "retrieved_evidence": [],
            "citation_error": None,
            "fatal_error_code": None,
            "fatal_error_detail": None,
            "rewrite_rejected": None,
        }

    def analyze_temporal_requirement(self, state: RAGState) -> dict[str, object]:
        prompt = load_prompt("temporal_requirement_v1.txt").format(
            question=state["question"],
            current_date=self._today().isoformat(),
        )
        try:
            requirement = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=TemporalRequirement,
                max_output_tokens=500,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        return {"temporal_requirement": requirement}

    def retrieve(self, state: RAGState) -> dict[str, object]:
        attempts = state["retrieval_attempts"] + 1
        try:
            result = self._search_tool.invoke(
                query=state["current_query"],
                primary_subject=state.get("primary_subject"),
            )
            evidence = result.evidence
            previous = state.get("retrieved_evidence", [])
            if previous:
                evidence = self._search_tool.consolidate(
                    question=state["question"],
                    evidence=[*previous, *evidence],
                    primary_subject=state.get("primary_subject"),
                ).evidence
        except Exception:
            return {
                "retrieval_attempts": attempts,
                "retrieved_evidence": [],
                "fatal_error_code": ErrorCode.RETRIEVAL_UNAVAILABLE.value,
                "fatal_error_detail": "textbook retrieval failed",
            }
        return {
            "retrieval_attempts": attempts,
            "retrieved_evidence": evidence,
            "evidence_assessment": None,
            "temporal_assessment": None,
            "answer_draft": None,
            "citation_error": None,
        }

    def route_after_retrieve(self, state: RAGState) -> RouteAfterRetrieve:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        return "assess_evidence"

    def assess_evidence(self, state: RAGState) -> dict[str, object]:
        evidence = state.get("retrieved_evidence", [])
        if not evidence:
            return {
                "evidence_assessment": EvidenceAssessment(
                    relevant=False,
                    sufficient=False,
                    selected_evidence_ids=[],
                    missing_information=["No textbook passage was retrieved."],
                    reason="The retrieval result was empty.",
                )
            }
        prompt = load_prompt("evidence_grader_v2.txt").format(
            question=state["question"],
            current_query=state["current_query"],
            evidence=format_evidence(evidence),
        )
        try:
            assessment = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=EvidenceAssessment,
                max_output_tokens=800,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        allowed = {item.alias for item in evidence}
        selected = set(assessment.selected_evidence_ids)
        if not selected.issubset(allowed) or (assessment.sufficient and not selected):
            return self._invalid_model_output("evidence grader returned invalid aliases")
        return {"evidence_assessment": assessment}

    def route_after_evidence(self, state: RAGState) -> RouteAfterEvidence:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        assessment = state["evidence_assessment"]
        if assessment.sufficient:
            return "assess_temporal"
        if state["retrieval_attempts"] < MAX_RETRIEVAL_ATTEMPTS:
            return "rewrite_query"
        return "finalize_insufficient"

    def assess_temporal(self, state: RAGState) -> dict[str, object]:
        requirement = state["temporal_requirement"]
        selected = set(state["evidence_assessment"].selected_evidence_ids)
        evidence = [item for item in state["retrieved_evidence"] if item.alias in selected]
        if requirement.sensitivity is TemporalSensitivity.NOT_APPLICABLE:
            return {
                "temporal_assessment": TemporalAssessment(
                    status=TemporalStatus.NOT_APPLICABLE,
                    valid_evidence_ids=sorted(selected),
                    stale_evidence_ids=[],
                    unknown_freshness_ids=[],
                    conflicting_evidence_ids=[],
                    freshness_notes=["The question was classified as time-independent."],
                    reason="Temporal freshness does not materially affect this answer.",
                )
            }
        prompt = load_prompt("temporal_grader_v1.txt").format(
            question=state["question"],
            temporal_requirement=requirement.model_dump_json(),
            evidence=format_evidence(evidence),
        )
        try:
            assessment = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=TemporalAssessment,
                max_output_tokens=800,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        referenced = (
            set(assessment.valid_evidence_ids)
            | set(assessment.stale_evidence_ids)
            | set(assessment.unknown_freshness_ids)
            | set(assessment.conflicting_evidence_ids)
        )
        if not referenced.issubset(selected):
            return self._invalid_model_output("temporal grader returned invalid aliases")
        usable = set(assessment.valid_evidence_ids)
        if assessment.status is TemporalStatus.UNKNOWN_ACCEPTABLE:
            usable |= set(assessment.unknown_freshness_ids)
        if (
            assessment.status
            in {
                TemporalStatus.VALID,
                TemporalStatus.UNKNOWN_ACCEPTABLE,
            }
            and not usable
        ):
            return self._invalid_model_output("acceptable temporal result has no usable evidence")
        return {"temporal_assessment": assessment}

    def route_after_temporal(self, state: RAGState) -> RouteAfterTemporal:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        status = state["temporal_assessment"].status
        if status in {
            TemporalStatus.VALID,
            TemporalStatus.UNKNOWN_ACCEPTABLE,
            TemporalStatus.NOT_APPLICABLE,
        }:
            return "generate_answer"
        if state["retrieval_attempts"] < MAX_RETRIEVAL_ATTEMPTS:
            return "rewrite_query"
        return "finalize_insufficient"

    def rewrite_query(self, state: RAGState) -> dict[str, object]:
        evidence_assessment = state["evidence_assessment"]
        temporal_assessment = state.get("temporal_assessment")
        missing = list(evidence_assessment.missing_information)
        reason = evidence_assessment.reason
        if temporal_assessment is not None:
            missing.extend(temporal_assessment.freshness_notes)
            reason = temporal_assessment.reason
        prompt = load_prompt("query_rewriter_v2.txt").format(
            question=state["question"],
            current_query=state["current_query"],
            temporal_requirement=state["temporal_requirement"].model_dump_json(),
            missing_information="\n".join(f"- {item}" for item in missing) or "(none)",
            assessment_reason=reason,
        )
        try:
            rewritten = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=RewrittenQuery,
                max_output_tokens=300,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        rejection = _unsafe_rewrite_reason(
            rewritten.query,
            previous_query=state["current_query"],
        )
        if rejection is not None:
            return {"rewrite_rejected": rejection}
        return {
            "current_query": rewritten.query,
            "used_queries": [*state["used_queries"], rewritten.query],
            "evidence_assessment": None,
            "temporal_assessment": None,
            "rewrite_rejected": None,
        }

    def route_after_rewrite(self, state: RAGState) -> RouteAfterRewrite:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        if state.get("rewrite_rejected"):
            return "finalize_insufficient"
        return "retrieve"

    def generate_answer(self, state: RAGState) -> dict[str, object]:
        evidence_assessment = state["evidence_assessment"]
        temporal_assessment = state["temporal_assessment"]
        allowed = self._usable_evidence_aliases(evidence_assessment, temporal_assessment)
        evidence = [item for item in state["retrieved_evidence"] if item.alias in allowed]
        prompt = load_prompt("answer_generator_v1.txt").format(
            question=state["question"],
            temporal_status=temporal_assessment.status.value,
            evidence=format_evidence(evidence),
            citation_error=state.get("citation_error") or "(none)",
        )
        try:
            draft = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=GroundedAnswerDraft,
                max_output_tokens=2000,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        return {
            "answer_attempts": state["answer_attempts"] + 1,
            "answer_draft": draft,
            "citation_error": None,
        }

    def validate_citations(self, state: RAGState) -> dict[str, object]:
        evidence_assessment = state["evidence_assessment"]
        temporal_assessment = state["temporal_assessment"]
        allowed = self._usable_evidence_aliases(evidence_assessment, temporal_assessment)
        citations, error = validate_and_build_citations(
            state["answer_draft"],
            state["retrieved_evidence"],
            allowed_aliases=allowed,
        )
        if error is not None:
            return {"citation_error": error}
        draft = state["answer_draft"]
        return {
            "result": RAGResult(
                status=RAGStatus.GROUNDED,
                answer=draft.answer,
                citations=citations,
                temporal_status=temporal_assessment.status,
                freshness_notes=temporal_assessment.freshness_notes,
                original_query=state["question"],
                final_query=state["current_query"],
                used_queries=state["used_queries"],
                retrieval_attempts=state["retrieval_attempts"],
                answer_attempts=state["answer_attempts"],
                missing_information=[],
                error_code=None,
            )
        }

    def route_after_citation(self, state: RAGState) -> RouteAfterCitation:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        if state.get("result") is not None:
            return "complete"
        if state["answer_attempts"] < MAX_ANSWER_ATTEMPTS:
            return "generate_answer"
        return "finalize_failed"

    def finalize_insufficient(self, state: RAGState) -> dict[str, object]:
        evidence_assessment = state["evidence_assessment"]
        temporal_assessment = state.get("temporal_assessment")
        temporal_status = (
            temporal_assessment.status
            if temporal_assessment is not None
            else TemporalStatus.INSUFFICIENT
        )
        freshness_notes = (
            temporal_assessment.freshness_notes if temporal_assessment is not None else []
        )
        if temporal_assessment is not None and temporal_status is TemporalStatus.CONFLICTING:
            error_code = ErrorCode.SOURCE_CONFLICT
        elif temporal_assessment is not None and temporal_status is TemporalStatus.INSUFFICIENT:
            error_code = ErrorCode.TEMPORAL_EVIDENCE_UNAVAILABLE
        elif not state.get("retrieved_evidence"):
            error_code = ErrorCode.NO_RESULTS
        elif not evidence_assessment.relevant:
            error_code = ErrorCode.INSUFFICIENT_RELEVANCE
        else:
            error_code = ErrorCode.INSUFFICIENT_COVERAGE
        missing = list(evidence_assessment.missing_information)
        if temporal_assessment is not None:
            missing.extend(temporal_assessment.freshness_notes)
        rewrite_rejected = state.get("rewrite_rejected")
        if rewrite_rejected:
            missing.append(rewrite_rejected)
        return {
            "result": RAGResult(
                status=RAGStatus.INSUFFICIENT_EVIDENCE,
                answer=None,
                citations=[],
                temporal_status=temporal_status,
                freshness_notes=freshness_notes,
                original_query=state["question"],
                final_query=state["current_query"],
                used_queries=state["used_queries"],
                retrieval_attempts=state["retrieval_attempts"],
                answer_attempts=state["answer_attempts"],
                missing_information=list(dict.fromkeys(missing)),
                error_code=error_code,
            )
        }

    def finalize_failed(self, state: RAGState) -> dict[str, object]:
        raw_code = state.get("fatal_error_code")
        if raw_code is None and state.get("citation_error"):
            raw_code = ErrorCode.INVALID_CITATION.value
        error_code = ErrorCode(raw_code or ErrorCode.INVALID_MODEL_OUTPUT.value)
        detail = state.get("fatal_error_detail") or state.get("citation_error")
        return {
            "result": RAGResult(
                status=RAGStatus.FAILED,
                answer=None,
                citations=[],
                temporal_status=TemporalStatus.INSUFFICIENT,
                freshness_notes=[],
                original_query=state["question"],
                final_query=state.get("current_query", state["question"]),
                used_queries=state.get("used_queries", [state["question"]]),
                retrieval_attempts=state.get("retrieval_attempts", 0),
                answer_attempts=state.get("answer_attempts", 0),
                missing_information=[detail] if detail else [],
                error_code=error_code,
            )
        }

    @staticmethod
    def _fatal_model_error(error: Exception) -> dict[str, object]:
        return {
            "fatal_error_code": ErrorCode.INVALID_MODEL_OUTPUT.value,
            "fatal_error_detail": f"model call failed ({type(error).__name__})",
        }

    @staticmethod
    def _invalid_model_output(detail: str) -> dict[str, object]:
        return {
            "fatal_error_code": ErrorCode.INVALID_MODEL_OUTPUT.value,
            "fatal_error_detail": detail,
        }

    @staticmethod
    def _usable_evidence_aliases(
        evidence_assessment: EvidenceAssessment,
        temporal_assessment: TemporalAssessment,
    ) -> set[str]:
        allowed = set(evidence_assessment.selected_evidence_ids)
        if temporal_assessment.status is TemporalStatus.NOT_APPLICABLE:
            return allowed
        temporally_usable = set(temporal_assessment.valid_evidence_ids)
        if temporal_assessment.status is TemporalStatus.UNKNOWN_ACCEPTABLE:
            temporally_usable.update(temporal_assessment.unknown_freshness_ids)
        return allowed & temporally_usable


class RAGAgent:
    """Validated public entry point for one stateless Agentic RAG request."""

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def invoke(self, request: RAGRequest) -> RAGResult:
        output = cast(
            RAGState,
            self._graph.invoke(
                {
                    "question": request.question,
                    "retrieval_context": request.retrieval_context,
                    "primary_subject": request.primary_subject,
                }
            ),
        )
        result = output.get("result")
        if result is None:
            raise RuntimeError("RAG graph ended without a result")
        return result


def build_rag_agent(
    *,
    model: StructuredChatModel,
    search_tool: TextbookKnowledgeSearch,
    today: Callable[[], date] = date.today,
) -> RAGAgent:
    nodes = RAGWorkflowNodes(model=model, search_tool=search_tool, today=today)
    builder = StateGraph(RAGState)
    builder.add_node("initialize", nodes.initialize)
    builder.add_node("analyze_temporal_requirement", nodes.analyze_temporal_requirement)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("assess_evidence", nodes.assess_evidence)
    builder.add_node("assess_temporal", nodes.assess_temporal)
    builder.add_node("rewrite_query", nodes.rewrite_query)
    builder.add_node("generate_answer", nodes.generate_answer)
    builder.add_node("validate_citations", nodes.validate_citations)
    builder.add_node("finalize_insufficient", nodes.finalize_insufficient)
    builder.add_node("finalize_failed", nodes.finalize_failed)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "analyze_temporal_requirement")
    builder.add_edge("analyze_temporal_requirement", "retrieve")
    builder.add_conditional_edges("retrieve", nodes.route_after_retrieve)
    builder.add_conditional_edges("assess_evidence", nodes.route_after_evidence)
    builder.add_conditional_edges("assess_temporal", nodes.route_after_temporal)
    builder.add_conditional_edges("rewrite_query", nodes.route_after_rewrite)
    builder.add_edge("generate_answer", "validate_citations")
    builder.add_conditional_edges(
        "validate_citations",
        nodes.route_after_citation,
        {
            "complete": END,
            "generate_answer": "generate_answer",
            "finalize_failed": "finalize_failed",
        },
    )
    builder.add_edge("finalize_insufficient", END)
    builder.add_edge("finalize_failed", END)
    return RAGAgent(builder.compile())


def _unsafe_rewrite_reason(query: str, *, previous_query: str) -> str | None:
    normalized = " ".join(query.casefold().split())
    previous = " ".join(previous_query.casefold().split())
    if normalized == previous:
        return "query rewriter repeated the previous query"
    if len(query) > 500 or len(query.split()) > 60:
        return "query rewriter produced an overlong query"
    metadata_markers = {
        "bibliography",
        "citation",
        "doi",
        "isbn",
        "page number",
        "publisher",
        "reference",
    }
    if sum(marker in normalized for marker in metadata_markers) >= 2:
        return "query rewriter produced a metadata keyword list"
    return None
