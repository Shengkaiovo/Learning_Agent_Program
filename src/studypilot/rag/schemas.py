from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PrimarySubject = Literal["machine_learning", "programming", "mathematics", "chemistry"]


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
    published_at: date | None = None
    source_updated_at: date | None = None
    software_name: str | None = None
    software_version: str | None = None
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


class EvidenceAssessment(BaseModel):
    relevant: bool
    sufficient: bool
    selected_evidence_ids: list[str]
    missing_information: list[str]
    reason: str


class TemporalAssessment(BaseModel):
    status: TemporalStatus
    valid_evidence_ids: list[str]
    stale_evidence_ids: list[str]
    unknown_freshness_ids: list[str]
    conflicting_evidence_ids: list[str]
    freshness_notes: list[str]
    reason: str


class RewrittenQuery(BaseModel):
    # Keep parsing permissive enough that deterministic graph guards can classify
    # overlong model output as a safe stopped rewrite instead of a pipeline failure.
    query: str = Field(min_length=1, max_length=4000)
    reason: str

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("rewritten query must not be blank")
        return normalized


class GroundedAnswerDraft(BaseModel):
    answer: str = Field(min_length=1)
    citation_aliases: list[str] = Field(min_length=1)


class Citation(BaseModel):
    alias: str
    chunk_id: str
    document_id: str
    title: str | None
    section_path: list[str]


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
