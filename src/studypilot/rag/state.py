from __future__ import annotations

from typing import TypedDict

from studypilot.rag.schemas import (
    AgentDecisionTrace,
    Evidence,
    EvidenceAnalysis,
    EvidenceConsistencyReview,
    EvidenceJudgment,
    GroundedAnswerDraft,
    PrimarySubject,
    RAGResult,
    TemporalAssessment,
    TemporalRequirement,
)


class RAGState(TypedDict, total=False):
    question: str
    retrieval_context: str | None
    primary_subject: PrimarySubject | None
    include_decision_trace: bool
    current_query: str
    used_queries: list[str]
    retrieval_attempts: int
    answer_attempts: int
    judgment_revisions: int
    retrieved_evidence: list[Evidence]
    temporal_requirement: TemporalRequirement
    evidence_analysis: EvidenceAnalysis
    evidence_judgment: EvidenceJudgment
    consistency_review: EvidenceConsistencyReview
    temporal_assessment: TemporalAssessment
    answer_draft: GroundedAnswerDraft
    citation_error: str | None
    fatal_error_code: str | None
    fatal_error_detail: str | None
    decision_trace: list[AgentDecisionTrace]
    result: RAGResult
