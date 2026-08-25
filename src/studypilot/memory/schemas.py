from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MemoryScope(StrEnum):
    SESSION = "session"
    LONG_TERM = "long_term"


class MemoryType(StrEnum):
    PROFILE = "profile"
    PREFERENCE = "preference"
    LEARNING_GOAL = "learning_goal"
    SELF_REPORTED_GAP = "self_reported_gap"
    LEARNING_EVENT = "learning_event"
    SESSION_SUMMARY = "session_summary"


class MemoryStatus(StrEnum):
    INDEX_PENDING = "index_pending"
    ACTIVE = "active"
    NEEDS_REVIEW = "needs_review"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    DELETED = "deleted"
    INDEX_FAILED = "index_failed"


class CandidateStatus(StrEnum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    EXPIRED = "expired"


class MemoryOperationType(StrEnum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"


class MemoryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=8, max_length=500)
    memory_types: list[MemoryType] = Field(default_factory=list, max_length=3)
    scope: MemoryScope = MemoryScope.LONG_TERM
    subject: str | None = Field(default=None, max_length=100)
    topic: str | None = Field(default=None, max_length=100)
    limit: int = Field(default=5, ge=1, le=8)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        return " ".join(value.split())


class MemoryWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=3, max_length=2000)
    memory_scope: MemoryScope
    memory_type: MemoryType
    subject: str | None = Field(default=None, max_length=100)
    topic: str | None = Field(default=None, max_length=100)
    scene: str | None = Field(default="learning", max_length=100)
    source: str = Field(min_length=3, max_length=50)
    confidence: float = Field(ge=0, le=1)
    importance: float = Field(default=0.5, ge=0, le=1)
    expires_at: datetime | None = None
    attributes: dict[str, object] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def normalize_content(cls, value: str) -> str:
        return " ".join(value.split())


class MemoryCandidatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_type: MemoryType
    proposed_content: str = Field(min_length=3, max_length=1000)
    evidence_quote: str = Field(min_length=1, max_length=1000)
    confidence: float = Field(ge=0, le=1)
    requires_confirmation: bool
    reason: str = Field(min_length=3, max_length=500)


class MemoryCandidateBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[MemoryCandidatePayload] = Field(default_factory=list, max_length=3)


class PendingMemoryCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    memory_type: MemoryType
    proposed_content: str
    evidence_quote: str
    reason: str
    expires_at: datetime


class MemoryHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_id: str
    content: str
    memory_scope: MemoryScope
    memory_type: MemoryType
    score: float | None = None
    subject: str | None = None
    topic: str | None = None
    source: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None


class SessionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_topic: str | None = None
    user_goal: str | None = None
    user_preferences: list[str] = Field(default_factory=list, max_length=5)
    discussed_points: list[str] = Field(default_factory=list, max_length=10)
    open_questions: list[str] = Field(default_factory=list, max_length=5)
    user_corrections: list[str] = Field(default_factory=list, max_length=5)
    pending_memory_confirmations: list[str] = Field(default_factory=list, max_length=3)
    important_references: list[str] = Field(default_factory=list, max_length=10)


class MemorySearchResult(BaseModel):
    queries: list[str]
    memories: list[MemoryHit]
    cache_hit: bool = False

    @model_validator(mode="after")
    def validate_unique_memories(self) -> MemorySearchResult:
        ids = [item.memory_id for item in self.memories]
        if len(ids) != len(set(ids)):
            raise ValueError("memory search result contains duplicate IDs")
        return self
