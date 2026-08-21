from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SourceRecord:
    """One immutable row from a pinned UltraTextbooks parquet shard."""

    source_name: str
    source_shard: str
    source_row_index: int
    text: str


@dataclass(frozen=True)
class SelectedDocument:
    """One quality-filtered document selected for the stage 1 corpus."""

    document_id: str
    source: SourceRecord
    title: str | None
    raw_sha256: str
    subject_code: str
    domain: str = "stem"
    quality_attributes: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkDraft:
    """One exact source span ready to persist as a knowledge chunk."""

    chunk_id: str
    document_id: str
    chunk_index: int
    section_path: tuple[str, ...]
    content_type: str
    text: str
    start_char: int
    end_char: int
    token_count: int
    sha256: str
    attributes: dict[str, object] = field(default_factory=dict)
