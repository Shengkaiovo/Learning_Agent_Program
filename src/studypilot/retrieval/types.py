from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class RetrievalMode(StrEnum):
    """Candidate-retrieval strategies exposed by the CLI."""

    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class VectorHit:
    """One semantic candidate returned by Milvus."""

    chunk_id: str
    score: float


@dataclass(frozen=True)
class LexicalHit:
    """One PostgreSQL full-text candidate."""

    chunk_id: str
    score: float


@dataclass(frozen=True)
class FusedHit:
    """One candidate after reciprocal-rank fusion."""

    chunk_id: str
    fusion_score: float
    dense_score: float | None
    lexical_score: float | None


@dataclass(frozen=True)
class ChunkRecord:
    """Authoritative PostgreSQL text and metadata for one chunk."""

    chunk_id: str
    document_id: str
    title: str | None
    section_path: tuple[str, ...]
    content_type: str
    chunk_text: str
    token_count: int
    domain: str
    primary_subject: str
    source_name: str
    dataset_revision: str | None = None
    dataset_downloaded_at: datetime | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked, source-traceable retrieval result."""

    rank: int
    score: float
    chunk_id: str
    document_id: str
    title: str | None
    section_path: tuple[str, ...]
    content_type: str
    chunk_text: str
    token_count: int
    domain: str
    primary_subject: str
    source_name: str
    dataset_revision: str | None = None
    dataset_downloaded_at: datetime | None = None
    source_url: str | None = None
    dense_score: float | None = None
    lexical_score: float | None = None
    fusion_score: float | None = None
    reranker_score: float | None = None
