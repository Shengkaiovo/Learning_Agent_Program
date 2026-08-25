from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from studypilot.db.models import DatasetVersion, KnowledgeChunk, KnowledgeDocument, Subject
from studypilot.retrieval.types import ChunkRecord


class PostgresChunkRepository:
    """Batch-load authoritative PostgreSQL chunk text and provenance."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        with Session(self._engine) as session:
            rows = session.execute(
                select(
                    KnowledgeChunk.chunk_id,
                    KnowledgeChunk.document_id,
                    KnowledgeDocument.title,
                    KnowledgeChunk.section_path,
                    KnowledgeChunk.content_type,
                    KnowledgeChunk.chunk_text,
                    KnowledgeChunk.token_count,
                    Subject.domain,
                    Subject.subject_code,
                    KnowledgeDocument.source_name,
                    DatasetVersion.revision,
                    DatasetVersion.downloaded_at,
                    DatasetVersion.upstream_url,
                )
                .join(
                    KnowledgeDocument,
                    KnowledgeDocument.document_id == KnowledgeChunk.document_id,
                )
                .join(Subject, Subject.subject_id == KnowledgeChunk.primary_subject_id)
                .join(
                    DatasetVersion,
                    DatasetVersion.dataset_version_id == KnowledgeDocument.dataset_version_id,
                )
                .where(
                    KnowledgeChunk.chunk_id.in_(chunk_ids),
                    KnowledgeChunk.index_status == "indexed",
                    KnowledgeDocument.quality_status == "accepted",
                )
            ).all()
        return {
            row.chunk_id: ChunkRecord(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                title=row.title,
                section_path=tuple(row.section_path),
                content_type=row.content_type,
                chunk_text=row.chunk_text,
                token_count=row.token_count,
                domain=row.domain,
                primary_subject=row.subject_code,
                source_name=row.source_name,
                dataset_revision=row.revision,
                dataset_downloaded_at=row.downloaded_at,
                source_url=row.upstream_url,
            )
            for row in rows
        }
