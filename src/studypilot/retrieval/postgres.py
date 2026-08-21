from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from studypilot.db.models import DatasetVersion, KnowledgeChunk, KnowledgeDocument, Subject
from studypilot.retrieval.types import ChunkRecord, LexicalHit


class PostgresChunkRepository:
    """Search and batch-load authoritative PostgreSQL chunk data."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def lexical_search(
        self,
        question: str,
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[LexicalHit]:
        """Search accepted indexed chunks using PostgreSQL full-text ranking."""

        if limit <= 0:
            raise ValueError("limit must be positive")
        query = func.websearch_to_tsquery("english", question)
        rank = func.ts_rank_cd(KnowledgeChunk.search_vector, query).label("score")
        statement = (
            select(KnowledgeChunk.chunk_id, rank)
            .join(
                KnowledgeDocument,
                KnowledgeDocument.document_id == KnowledgeChunk.document_id,
            )
            .join(Subject, Subject.subject_id == KnowledgeChunk.primary_subject_id)
            .where(
                KnowledgeChunk.search_vector.op("@@")(query),
                KnowledgeChunk.index_status == "indexed",
                KnowledgeDocument.quality_status == "accepted",
            )
            .order_by(rank.desc(), KnowledgeChunk.chunk_id)
            .limit(limit)
        )
        if domain is not None:
            statement = statement.where(Subject.domain == domain)
        if primary_subject is not None:
            statement = statement.where(Subject.subject_code == primary_subject)
        with Session(self._engine) as session:
            rows = session.execute(statement).all()
        return [LexicalHit(chunk_id=row.chunk_id, score=float(row.score)) for row in rows]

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
