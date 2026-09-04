from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PrimarySubject = Literal["machine_learning", "programming", "mathematics", "chemistry"]


def _normalize_optional_search_query(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError("search query must not be blank")
    return normalized


class TemporalSensitivity(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    LOW = "low"
    HIGH = "high"
    VERSION_SPECIFIC = "version_specific"
    DATE_SPECIFIC = "date_specific"


class TemporalStatus(StrEnum):
    VALID = "valid"
    UNKNOWN_ACCEPTABLE = "unknown_acceptable"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"
    NOT_APPLICABLE = "not_applicable"


class RAGStatus(StrEnum):
    GROUNDED = "grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"


class EvidenceSupportStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONFLICTING = "conflicting"


class EvidenceDecision(StrEnum):
    ANSWER = "answer"
    SEARCH_MORE = "search_more"
    REFUSE = "refuse"
    SOURCE_CONFLICT = "source_conflict"


class EvidenceRefusalReason(StrEnum):
    NO_RESULTS = "no_results"
    INSUFFICIENT_RELEVANCE = "insufficient_relevance"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"


class ConsistencyVerdict(StrEnum):
    PASS = "pass"
    REVISE = "revise"


class ErrorCode(StrEnum):
    NO_RESULTS = "NO_RESULTS"
    INSUFFICIENT_RELEVANCE = "INSUFFICIENT_RELEVANCE"
    INSUFFICIENT_COVERAGE = "INSUFFICIENT_COVERAGE"
    TEMPORAL_EVIDENCE_UNAVAILABLE = "TEMPORAL_EVIDENCE_UNAVAILABLE"
    SOURCE_CONFLICT = "SOURCE_CONFLICT"
    RETRIEVAL_UNAVAILABLE = "RETRIEVAL_UNAVAILABLE"
    INVALID_MODEL_OUTPUT = "INVALID_MODEL_OUTPUT"
    INVALID_CITATION = "INVALID_CITATION"


class RAGRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    retrieval_context: str | None = Field(default=None, min_length=1, max_length=4000)
    primary_subject: PrimarySubject | None = None
    include_decision_trace: bool = False

    @field_validator("question", "retrieval_context")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("text must not be blank")
        return normalized


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alias: str
    rank: int = Field(ge=1)
    chunk_id: str
    document_id: str
    title: str | None
    section_path: list[str]
    content_type: str
    text: str
    token_count: int = Field(gt=0)
    primary_subject: str
    source_name: str
    source_url: str | None = None
    dataset_revision: str | None = None
    dataset_downloaded_at: datetime | None = None
    reranker_score: float | None = None


class SearchKnowledgeResult(BaseModel):
    query: str
    primary_subject: PrimarySubject | None
    evidence: list[Evidence]
    result_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_count(self) -> SearchKnowledgeResult:
        if self.result_count != len(self.evidence):
            raise ValueError("result_count must match evidence length")
        return self


class TemporalRequirement(BaseModel):
    sensitivity: TemporalSensitivity
    required_after: date | None = None
    required_before: date | None = None
    required_version: str | None = None
    reason: str


class AtomicEvidenceClaim(BaseModel):
    claim_id: str = Field(pattern=r"^Q[1-4]$")
    requirement: str = Field(min_length=1)
    source_span: str = Field(min_length=1)
    support_status: EvidenceSupportStatus
    evidence_ids: list[str]
    missing_information: list[str]
    reason: str


class EvidenceAnalysis(BaseModel):
    claims: list[AtomicEvidenceClaim] = Field(min_length=1, max_length=4)
    summary: str


class EvidenceJudgment(BaseModel):
    decision: EvidenceDecision
    refusal_reason: EvidenceRefusalReason | None
    selected_evidence_ids: list[str]
    missing_information: list[str]
    search_query: str | None = Field(default=None, min_length=1, max_length=4000)
    reason: str

    @field_validator("search_query")
    @classmethod
    def normalize_search_query(cls, value: str | None) -> str | None:
        return _normalize_optional_search_query(value)

    @model_validator(mode="after")
    def validate_refusal_reason(self) -> EvidenceJudgment:
        if self.decision is EvidenceDecision.REFUSE and self.refusal_reason is None:
            raise ValueError("refuse decisions require a refusal_reason")
        if self.decision is not EvidenceDecision.REFUSE and self.refusal_reason is not None:
            raise ValueError("only refuse decisions may include a refusal_reason")
        return self


class EvidenceConsistencyReview(BaseModel):
    verdict: ConsistencyVerdict
    issues: list[str]
    reason: str


class TemporalAssessment(BaseModel):
    status: TemporalStatus
    valid_evidence_ids: list[str]
    stale_evidence_ids: list[str]
    unknown_freshness_ids: list[str]
    conflicting_evidence_ids: list[str]
    freshness_notes: list[str]
    search_query: str | None = Field(default=None, min_length=1, max_length=4000)
    reason: str

    @field_validator("search_query")
    @classmethod
    def normalize_search_query(cls, value: str | None) -> str | None:
        return _normalize_optional_search_query(value)


class GroundedAnswerDraft(BaseModel):
    answer: str = Field(min_length=1)
    citation_aliases: list[str] = Field(min_length=1)


class Citation(BaseModel):
    alias: str
    chunk_id: str
    document_id: str
    title: str | None
    section_path: list[str]


class AgentDecisionTrace(BaseModel):
    agent: Literal[
        "evidence_analyst",
        "evidence_judge",
        "consistency_critic",
        "temporal_agent",
    ]
    retrieval_attempt: int = Field(ge=1)
    judgment_revision: int = Field(ge=0)
    decision: str = Field(min_length=1)
    evidence_ids: list[str]
    notes: list[str]
    summary: str


class RAGResult(BaseModel):
    status: RAGStatus
    answer: str | None
    citations: list[Citation]
    temporal_status: TemporalStatus
    freshness_notes: list[str]
    original_query: str
    final_query: str
    used_queries: list[str]
    retrieval_attempts: int = Field(ge=0)
    answer_attempts: int = Field(ge=0)
    missing_information: list[str]
    error_code: ErrorCode | None
    decision_trace: list[AgentDecisionTrace] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status_payload(self) -> RAGResult:
        if self.status is RAGStatus.GROUNDED:
            if not self.answer or not self.citations:
                raise ValueError("grounded results require an answer and citations")
            if self.error_code is not None:
                raise ValueError("grounded results cannot include an error code")
        elif self.answer is not None or self.citations:
            raise ValueError("non-grounded results cannot include an answer or citations")
        return self
