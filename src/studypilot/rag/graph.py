from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any, Literal, cast

from langgraph.graph import END, START, StateGraph

from studypilot.rag.context import format_evidence, validate_and_build_citations
from studypilot.rag.model import StructuredChatModel
from studypilot.rag.prompts.loader import load_prompt
from studypilot.rag.schemas import (
    AgentDecisionTrace,
    ConsistencyVerdict,
    ErrorCode,
    Evidence,
    EvidenceAnalysis,
    EvidenceConsistencyReview,
    EvidenceDecision,
    EvidenceJudgment,
    EvidenceRefusalReason,
    GroundedAnswerDraft,
    RAGRequest,
    RAGResult,
    RAGStatus,
    TemporalAssessment,
    TemporalRequirement,
    TemporalSensitivity,
    TemporalStatus,
)
from studypilot.rag.state import RAGState
from studypilot.rag.tools import TextbookKnowledgeSearch

MAX_RETRIEVAL_ATTEMPTS = 2
MAX_ANSWER_ATTEMPTS = 2
MAX_JUDGMENT_REVISIONS = 1

_REFUSAL_ERROR_CODES = {
    EvidenceRefusalReason.NO_RESULTS: ErrorCode.NO_RESULTS,
    EvidenceRefusalReason.INSUFFICIENT_RELEVANCE: ErrorCode.INSUFFICIENT_RELEVANCE,
    EvidenceRefusalReason.INSUFFICIENT_COVERAGE: ErrorCode.INSUFFICIENT_COVERAGE,
}

RouteAfterRetrieve = Literal["analyze_evidence", "finalize_failed"]
RouteAfterAnalysis = Literal["judge_evidence", "finalize_failed"]
RouteAfterJudgment = Literal["review_judgment", "finalize_failed"]
RouteAfterReview = Literal[
    "assess_temporal",
    "prepare_agent_search",
    "revise_judgment",
    "finalize_insufficient",
    "finalize_failed",
]
RouteAfterTemporal = Literal[
    "generate_answer",
    "prepare_temporal_search",
    "finalize_insufficient",
    "finalize_failed",
]
RouteAfterSearchPreparation = Literal["retrieve", "finalize_failed"]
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
            "judgment_revisions": 0,
            "retrieved_evidence": [],
            "citation_error": None,
            "fatal_error_code": None,
            "fatal_error_detail": None,
            "decision_trace": [],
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
            "evidence_analysis": None,
            "evidence_judgment": None,
            "consistency_review": None,
            "judgment_revisions": 0,
            "temporal_assessment": None,
            "answer_draft": None,
            "citation_error": None,
        }

    def route_after_retrieve(self, state: RAGState) -> RouteAfterRetrieve:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        return "analyze_evidence"

    def analyze_evidence(self, state: RAGState) -> dict[str, object]:
        evidence = state.get("retrieved_evidence", [])
        prompt = load_prompt("evidence_analyst_v1.txt").format(
            question=state["question"],
            current_query=state["current_query"],
            evidence=format_evidence(evidence) or "(no evidence retrieved)",
        )
        try:
            analysis = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=EvidenceAnalysis,
                max_output_tokens=1400,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        allowed = {item.alias for item in evidence}
        claim_ids = [claim.claim_id for claim in analysis.claims]
        if len(claim_ids) != len(set(claim_ids)):
            return self._invalid_model_output("evidence analyst returned duplicate claim IDs")
        for claim in analysis.claims:
            referenced = set(claim.evidence_ids)
            if not referenced.issubset(allowed):
                return self._invalid_model_output("evidence analyst returned invalid aliases")
        return {
            "evidence_analysis": analysis,
            **self._trace_update(
                state,
                AgentDecisionTrace(
                    agent="evidence_analyst",
                    retrieval_attempt=state["retrieval_attempts"],
                    judgment_revision=state["judgment_revisions"],
                    decision=", ".join(
                        f"{claim.claim_id}:{claim.support_status.value}"
                        for claim in analysis.claims
                    ),
                    evidence_ids=list(
                        dict.fromkeys(
                            alias for claim in analysis.claims for alias in claim.evidence_ids
                        )
                    ),
                    notes=[],
                    summary=f"Analyzed {len(analysis.claims)} explicit claim(s).",
                ),
            ),
        }

    def route_after_analysis(self, state: RAGState) -> RouteAfterAnalysis:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        return "judge_evidence"

    def judge_evidence(self, state: RAGState) -> dict[str, object]:
        evidence = state.get("retrieved_evidence", [])
        prompt = load_prompt("evidence_judge_v1.txt").format(
            question=state["question"],
            current_query=state["current_query"],
            retrieval_attempts=state["retrieval_attempts"],
            searches_remaining=self._searches_remaining(state),
            temporal_requirement=state["temporal_requirement"].model_dump_json(),
            evidence_analysis=state["evidence_analysis"].model_dump_json(),
            evidence=format_evidence(evidence) or "(no evidence retrieved)",
        )
        try:
            judgment = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=EvidenceJudgment,
                max_output_tokens=900,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        validation_error = self._judgment_alias_error(judgment, evidence)
        if validation_error:
            return self._invalid_model_output(validation_error)
        return {
            "evidence_judgment": judgment,
            **self._trace_update(
                state,
                self._judgment_trace(state, judgment),
            ),
        }

    def route_after_judgment(self, state: RAGState) -> RouteAfterJudgment:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        return "review_judgment"

    def review_judgment(self, state: RAGState) -> dict[str, object]:
        evidence = state.get("retrieved_evidence", [])
        prompt = load_prompt("evidence_critic_v1.txt").format(
            question=state["question"],
            searches_remaining=self._searches_remaining(state),
            evidence_analysis=state["evidence_analysis"].model_dump_json(),
            evidence_judgment=state["evidence_judgment"].model_dump_json(),
            evidence=format_evidence(evidence) or "(no evidence retrieved)",
        )
        try:
            review = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=EvidenceConsistencyReview,
                max_output_tokens=700,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        validation_error = self._consistency_review_error(review)
        if validation_error is not None:
            return self._invalid_model_output(validation_error)
        trace_update = self._trace_update(state, self._critic_trace(state, review))
        if (
            review.verdict is ConsistencyVerdict.REVISE
            and state["judgment_revisions"] >= MAX_JUDGMENT_REVISIONS
        ):
            return {
                "consistency_review": review,
                "fatal_error_code": ErrorCode.INVALID_MODEL_OUTPUT.value,
                "fatal_error_detail": "evidence judge remained inconsistent after one revision",
                **trace_update,
            }
        if review.verdict is ConsistencyVerdict.PASS:
            validation_error = self._passed_judgment_error(state, state["evidence_judgment"])
            if validation_error is not None:
                return self._invalid_model_output(validation_error)
        return {
            "consistency_review": review,
            **trace_update,
        }

    def route_after_review(self, state: RAGState) -> RouteAfterReview:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        if state["consistency_review"].verdict is ConsistencyVerdict.REVISE:
            return "revise_judgment"
        decision = state["evidence_judgment"].decision
        if decision is EvidenceDecision.ANSWER:
            return "assess_temporal"
        if decision is EvidenceDecision.SEARCH_MORE:
            return "prepare_agent_search"
        return "finalize_insufficient"

    def revise_judgment(self, state: RAGState) -> dict[str, object]:
        evidence = state.get("retrieved_evidence", [])
        prompt = load_prompt("evidence_judge_revision_v1.txt").format(
            question=state["question"],
            current_query=state["current_query"],
            searches_remaining=self._searches_remaining(state),
            evidence_analysis=state["evidence_analysis"].model_dump_json(),
            previous_judgment=state["evidence_judgment"].model_dump_json(),
            consistency_review=state["consistency_review"].model_dump_json(),
            evidence=format_evidence(evidence) or "(no evidence retrieved)",
        )
        try:
            judgment = self._model.invoke_structured(
                system_prompt=self._shared_prompt,
                user_prompt=prompt,
                response_model=EvidenceJudgment,
                max_output_tokens=900,
            )
        except Exception as error:
            return self._fatal_model_error(error)
        validation_error = self._judgment_alias_error(judgment, evidence)
        if validation_error:
            return self._invalid_model_output(validation_error)
        return {
            "evidence_judgment": judgment,
            "consistency_review": None,
            "judgment_revisions": state["judgment_revisions"] + 1,
            **self._trace_update(
                state,
                self._judgment_trace(
                    state,
                    judgment,
                    revision=state["judgment_revisions"] + 1,
                ),
            ),
        }

    def assess_temporal(self, state: RAGState) -> dict[str, object]:
        requirement = state["temporal_requirement"]
        selected = set(state["evidence_judgment"].selected_evidence_ids)
        evidence = [item for item in state["retrieved_evidence"] if item.alias in selected]
        if requirement.sensitivity is TemporalSensitivity.NOT_APPLICABLE:
            assessment = TemporalAssessment(
                status=TemporalStatus.NOT_APPLICABLE,
                valid_evidence_ids=sorted(selected),
                stale_evidence_ids=[],
                unknown_freshness_ids=[],
                conflicting_evidence_ids=[],
                freshness_notes=["The question was classified as time-independent."],
                search_query=None,
                reason="Temporal freshness does not materially affect this answer.",
            )
            return {
                "temporal_assessment": assessment,
                **self._trace_update(state, self._temporal_trace(state, assessment)),
            }
        prompt = load_prompt("temporal_grader_v1.txt").format(
            question=state["question"],
            temporal_requirement=requirement.model_dump_json(),
            evidence=format_evidence(evidence),
            searches_remaining=self._searches_remaining(state),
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
        if (
            assessment.status is TemporalStatus.INSUFFICIENT
            and assessment.search_query is not None
            and self._searches_remaining(state) > 0
        ):
            rejection = _unsafe_search_reason(
                assessment.search_query,
                previous_query=state["current_query"],
            )
            if rejection is not None:
                return self._invalid_model_output(rejection)
        return {
            "temporal_assessment": assessment,
            **self._trace_update(state, self._temporal_trace(state, assessment)),
        }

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
        if (
            status is TemporalStatus.INSUFFICIENT
            and state["temporal_assessment"].search_query is not None
            and self._searches_remaining(state) > 0
        ):
            return "prepare_temporal_search"
        return "finalize_insufficient"

    def prepare_agent_search(self, state: RAGState) -> dict[str, object]:
        query = state["evidence_judgment"].search_query
        if query is None or self._searches_remaining(state) == 0:
            return self._invalid_model_output("evidence judge requested an unavailable search")
        return self._prepare_search(state, query)

    def prepare_temporal_search(self, state: RAGState) -> dict[str, object]:
        query = state["temporal_assessment"].search_query
        if query is None or self._searches_remaining(state) == 0:
            return self._invalid_model_output("temporal grader requested an unavailable search")
        return self._prepare_search(state, query)

    def _prepare_search(self, state: RAGState, query: str) -> dict[str, object]:
        rejection = _unsafe_search_reason(query, previous_query=state["current_query"])
        if rejection is not None:
            return self._invalid_model_output(rejection)
        return {
            "current_query": query,
            "used_queries": [*state["used_queries"], query],
            "evidence_analysis": None,
            "evidence_judgment": None,
            "consistency_review": None,
            "judgment_revisions": 0,
            "temporal_assessment": None,
        }

    def route_after_search_preparation(self, state: RAGState) -> RouteAfterSearchPreparation:
        if state.get("fatal_error_code"):
            return "finalize_failed"
        return "retrieve"

    def generate_answer(self, state: RAGState) -> dict[str, object]:
        evidence_judgment = state["evidence_judgment"]
        temporal_assessment = state["temporal_assessment"]
        allowed = self._usable_evidence_aliases(evidence_judgment, temporal_assessment)
        evidence = [item for item in state["retrieved_evidence"] if item.alias in allowed]
        prompt = load_prompt("answer_generator_v1.txt").format(
            question=state["question"],
            temporal_status=temporal_assessment.status.value,
            evidence=format_evidence(evidence),
            evidence_analysis=state["evidence_analysis"].model_dump_json(),
            evidence_judgment=evidence_judgment.model_dump_json(),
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
        evidence_judgment = state["evidence_judgment"]
        temporal_assessment = state["temporal_assessment"]
        allowed = self._usable_evidence_aliases(evidence_judgment, temporal_assessment)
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
                decision_trace=self._result_trace(state),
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
        evidence_analysis = state["evidence_analysis"]
        evidence_judgment = state["evidence_judgment"]
        temporal_assessment = state.get("temporal_assessment")
        temporal_status = (
            temporal_assessment.status
            if temporal_assessment is not None
            else TemporalStatus.INSUFFICIENT
        )
        freshness_notes = (
            temporal_assessment.freshness_notes if temporal_assessment is not None else []
        )
        if evidence_judgment.decision is EvidenceDecision.SOURCE_CONFLICT or (
            temporal_assessment is not None and temporal_status is TemporalStatus.CONFLICTING
        ):
            error_code = ErrorCode.SOURCE_CONFLICT
        elif temporal_assessment is not None and temporal_status is TemporalStatus.INSUFFICIENT:
            error_code = ErrorCode.TEMPORAL_EVIDENCE_UNAVAILABLE
        else:
            refusal_reason = cast(EvidenceRefusalReason, evidence_judgment.refusal_reason)
            error_code = _REFUSAL_ERROR_CODES[refusal_reason]
        missing = list(evidence_judgment.missing_information)
        for claim in evidence_analysis.claims:
            missing.extend(claim.missing_information)
        if temporal_assessment is not None:
            missing.extend(temporal_assessment.freshness_notes)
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
                decision_trace=self._result_trace(state),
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
                decision_trace=self._result_trace(state),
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
        evidence_judgment: EvidenceJudgment,
        temporal_assessment: TemporalAssessment,
    ) -> set[str]:
        allowed = set(evidence_judgment.selected_evidence_ids)
        if temporal_assessment.status is TemporalStatus.NOT_APPLICABLE:
            return allowed
        temporally_usable = set(temporal_assessment.valid_evidence_ids)
        if temporal_assessment.status is TemporalStatus.UNKNOWN_ACCEPTABLE:
            temporally_usable.update(temporal_assessment.unknown_freshness_ids)
        return allowed & temporally_usable

    @staticmethod
    def _judgment_alias_error(
        judgment: EvidenceJudgment,
        evidence: Sequence[Evidence],
    ) -> str | None:
        allowed = {item.alias for item in evidence}
        if not set(judgment.selected_evidence_ids).issubset(allowed):
            return "evidence judge returned invalid aliases"
        return None

    @staticmethod
    def _consistency_review_error(review: EvidenceConsistencyReview) -> str | None:
        if review.verdict is ConsistencyVerdict.REVISE and not review.issues:
            return "consistency critic requested revision without issues"
        if review.verdict is ConsistencyVerdict.PASS and review.issues:
            return "consistency critic passed a judgment with issues"
        return None

    @staticmethod
    def _passed_judgment_error(
        state: RAGState,
        judgment: EvidenceJudgment,
    ) -> str | None:
        if judgment.decision is EvidenceDecision.SEARCH_MORE:
            if RAGWorkflowNodes._searches_remaining(state) == 0 or judgment.search_query is None:
                return "evidence judge requested an unavailable or missing search query"
        elif judgment.search_query is not None:
            return "evidence judge returned a search query for a terminal decision"
        if judgment.decision is EvidenceDecision.ANSWER and not judgment.selected_evidence_ids:
            return "evidence judge answered without evidence"
        return None

    @staticmethod
    def _searches_remaining(state: RAGState) -> int:
        return max(0, MAX_RETRIEVAL_ATTEMPTS - state["retrieval_attempts"])

    @staticmethod
    def _trace_update(
        state: RAGState,
        event: AgentDecisionTrace,
    ) -> dict[str, object]:
        if not state.get("include_decision_trace", False):
            return {}
        return {"decision_trace": [*state.get("decision_trace", []), event]}

    @staticmethod
    def _result_trace(state: RAGState) -> list[AgentDecisionTrace]:
        if not state.get("include_decision_trace", False):
            return []
        return state.get("decision_trace", [])

    @staticmethod
    def _judgment_trace(
        state: RAGState,
        judgment: EvidenceJudgment,
        *,
        revision: int | None = None,
    ) -> AgentDecisionTrace:
        notes: list[str] = []
        if judgment.search_query is not None:
            notes.append(f"search_query: {judgment.search_query}")
        return AgentDecisionTrace(
            agent="evidence_judge",
            retrieval_attempt=state["retrieval_attempts"],
            judgment_revision=(state["judgment_revisions"] if revision is None else revision),
            decision=judgment.decision.value,
            evidence_ids=judgment.selected_evidence_ids,
            notes=notes,
            summary=f"Evidence Judge selected {judgment.decision.value}.",
        )

    @staticmethod
    def _critic_trace(
        state: RAGState,
        review: EvidenceConsistencyReview,
    ) -> AgentDecisionTrace:
        return AgentDecisionTrace(
            agent="consistency_critic",
            retrieval_attempt=state["retrieval_attempts"],
            judgment_revision=state["judgment_revisions"],
            decision=review.verdict.value,
            evidence_ids=[],
            notes=review.issues,
            summary=f"Consistency Critic returned {review.verdict.value}.",
        )

    @staticmethod
    def _temporal_trace(
        state: RAGState,
        assessment: TemporalAssessment,
    ) -> AgentDecisionTrace:
        notes = list(assessment.freshness_notes)
        if assessment.search_query is not None:
            qualifier = (
                "actionable_search_query"
                if assessment.status is TemporalStatus.INSUFFICIENT
                and RAGWorkflowNodes._searches_remaining(state) > 0
                else "ignored_advisory_search_query"
            )
            notes.append(f"{qualifier}: {assessment.search_query}")
        evidence_ids = list(
            dict.fromkeys(
                [
                    *assessment.valid_evidence_ids,
                    *assessment.unknown_freshness_ids,
                    *assessment.stale_evidence_ids,
                    *assessment.conflicting_evidence_ids,
                ]
            )
        )
        return AgentDecisionTrace(
            agent="temporal_agent",
            retrieval_attempt=state["retrieval_attempts"],
            judgment_revision=state["judgment_revisions"],
            decision=assessment.status.value,
            evidence_ids=evidence_ids,
            notes=notes,
            summary=f"Temporal Agent selected {assessment.status.value}.",
        )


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
                    "include_decision_trace": request.include_decision_trace,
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
    builder.add_node("analyze_evidence", nodes.analyze_evidence)
    builder.add_node("judge_evidence", nodes.judge_evidence)
    builder.add_node("review_judgment", nodes.review_judgment)
    builder.add_node("revise_judgment", nodes.revise_judgment)
    builder.add_node("assess_temporal", nodes.assess_temporal)
    builder.add_node("prepare_agent_search", nodes.prepare_agent_search)
    builder.add_node("prepare_temporal_search", nodes.prepare_temporal_search)
    builder.add_node("generate_answer", nodes.generate_answer)
    builder.add_node("validate_citations", nodes.validate_citations)
    builder.add_node("finalize_insufficient", nodes.finalize_insufficient)
    builder.add_node("finalize_failed", nodes.finalize_failed)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "analyze_temporal_requirement")
    builder.add_edge("analyze_temporal_requirement", "retrieve")
    builder.add_conditional_edges("retrieve", nodes.route_after_retrieve)
    builder.add_conditional_edges("analyze_evidence", nodes.route_after_analysis)
    builder.add_conditional_edges("judge_evidence", nodes.route_after_judgment)
    builder.add_conditional_edges("review_judgment", nodes.route_after_review)
    builder.add_edge("revise_judgment", "review_judgment")
    builder.add_conditional_edges("assess_temporal", nodes.route_after_temporal)
    builder.add_conditional_edges("prepare_agent_search", nodes.route_after_search_preparation)
    builder.add_conditional_edges("prepare_temporal_search", nodes.route_after_search_preparation)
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


def _unsafe_search_reason(query: str, *, previous_query: str) -> str | None:
    normalized = " ".join(query.casefold().split())
    previous = " ".join(previous_query.casefold().split())
    if normalized == previous:
        return "agent search repeated the previous query"
    if len(query) > 500 or len(query.split()) > 60:
        return "agent search produced an overlong query"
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
        return "agent search produced a metadata keyword list"
    return None
