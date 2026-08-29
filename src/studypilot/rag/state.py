from __future__ import annotations

from typing import TypedDict

from studypilot.rag.schemas import (
    Evidence,
    EvidenceAssessment,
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
    current_query: str
    used_queries: list[str]
    retrieval_attempts: int
    answer_attempts: int
    retrieved_evidence: list[Evidence]
    temporal_requirement: TemporalRequirement
    evidence_assessment: EvidenceAssessment
    temporal_assessment: TemporalAssessment
    answer_draft: GroundedAnswerDraft
    citation_error: str | None
    fatal_error_code: str | None
    fatal_error_detail: str | None
    rewrite_rejected: str | None
    result: RAGResult
