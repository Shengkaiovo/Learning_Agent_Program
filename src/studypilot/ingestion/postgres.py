from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from sqlalchemy import Engine, Table, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from studypilot.db.models import DatasetVersion, KnowledgeChunk, KnowledgeDocument, Subject
from studypilot.ingestion.chunking import (
    CHUNKER_VERSION,
    HuggingFaceTokenCounter,
    TokenCounter,
    chunk_document,
    validate_chunks,
)
from studypilot.ingestion.selection import (
    DATASET_VERSION_ID,
    ULTRATEXTBOOKS_DATASET,
    ULTRATEXTBOOKS_REVISION,
    SelectionReport,
    select_documents,
)
from studypilot.ingestion.types import SelectedDocument


@dataclass(frozen=True)
class PostgresIngestionReport:
    dataset_version_id: str
    selected_documents: int
    persisted_documents: int
    persisted_chunks: int
    chunks_by_type: dict[str, int]
    chunks_by_subject: dict[str, int]
    selection: SelectionReport


def _upsert_dataset_version(session: Session, dataset_root: Path) -> None:
    parquet_files = sorted((dataset_root / "parquet").glob("train-*-of-00013.parquet"))
    values = {
        "dataset_version_id": DATASET_VERSION_ID,
        "dataset_name": ULTRATEXTBOOKS_DATASET,
        "revision": ULTRATEXTBOOKS_REVISION,
        "license": "CC-BY-SA-4.0",
        "upstream_url": "https://huggingface.co/datasets/Locutusque/UltraTextbooks-2.0",
        "local_path": str(dataset_root.resolve()),
        "total_files": len(parquet_files),
        "total_rows": 3_220_278,
        "total_bytes": sum(path.stat().st_size for path in parquet_files),
        "status": "processing",
        "downloaded_at": datetime(2026, 8, 18, tzinfo=UTC),
    }
    statement = insert(DatasetVersion).values(values)
    statement = statement.on_conflict_do_update(
        constraint="uq_dataset_revision",
        set_={key: value for key, value in values.items() if key != "dataset_version_id"},
    )
    session.execute(statement)


def _subject_ids(session: Session) -> dict[str, int]:
    return {
        subject_code: subject_id
        for subject_code, subject_id in session.execute(
            select(Subject.subject_code, Subject.subject_id)
        )
    }


def _document_values(document: SelectedDocument) -> dict[str, object]:
    return {
        "document_id": document.document_id,
        "dataset_version_id": DATASET_VERSION_ID,
        "source_name": document.source.source_name,
        "source_shard": document.source.source_shard,
        "source_row_index": document.source.source_row_index,
        "title": document.title,
        "raw_text": document.source.text,
        "raw_text_sha256": document.raw_sha256,
        "quality_status": "accepted",
        "rejection_reason": None,
        "parse_status": "parsed",
        "metadata": document.quality_attributes,
    }


def _chunk_values(
    document: SelectedDocument,
    subject_id: int,
    counter: TokenCounter,
) -> list[dict[str, object]]:
    chunks = chunk_document(document, counter)
    validate_chunks(document.source.text, chunks, max_tokens=350)
    return [
        {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "section_path": list(chunk.section_path),
            "topic": None,
            "content_type": chunk.content_type,
            "chunk_text": chunk.text,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "token_count": chunk.token_count,
            "primary_subject_id": subject_id,
            "chunk_sha256": chunk.sha256,
            "chunker_version": CHUNKER_VERSION,
            "index_status": "pending",
            "index_error": None,
            "indexed_at": None,
            "metadata": chunk.attributes,
        }
        for chunk in chunks
    ]


def _persist_batch(
    session: Session,
    documents: list[dict[str, object]],
    chunks: list[dict[str, object]],
) -> None:
    if documents:
        document_table = cast(Table, KnowledgeDocument.__table__)
        document_statement = insert(document_table).values(documents)
        document_statement = document_statement.on_conflict_do_update(
            index_elements=[document_table.c.document_id],
            set_={
                "title": document_statement.excluded.title,
                "raw_text": document_statement.excluded.raw_text,
                "raw_text_sha256": document_statement.excluded.raw_text_sha256,
                "quality_status": document_statement.excluded.quality_status,
                "parse_status": document_statement.excluded.parse_status,
                "metadata": document_statement.excluded.metadata,
                "updated_at": datetime.now(UTC),
            },
        )
        session.execute(document_statement)

    if chunks:
        chunk_table = cast(Table, KnowledgeChunk.__table__)
        chunk_statement = insert(chunk_table).values(chunks)
        chunk_statement = chunk_statement.on_conflict_do_update(
            index_elements=[chunk_table.c.chunk_id],
            set_={
                "section_path": chunk_statement.excluded.section_path,
                "content_type": chunk_statement.excluded.content_type,
                "chunk_text": chunk_statement.excluded.chunk_text,
                "token_count": chunk_statement.excluded.token_count,
                "primary_subject_id": chunk_statement.excluded.primary_subject_id,
                "metadata": chunk_statement.excluded.metadata,
                "updated_at": datetime.now(UTC),
            },
        )
        session.execute(chunk_statement)


def write_manifest(path: Path, documents: list[SelectedDocument]) -> None:
    """Write a raw-text-free manifest that can be audited without publishing the corpus."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            row = {
                "document_id": document.document_id,
                "source_name": document.source.source_name,
                "source_shard": document.source.source_shard,
                "source_row_index": document.source.source_row_index,
                "title": document.title,
                "raw_sha256": document.raw_sha256,
                "domain": document.domain,
                "primary_subject": document.subject_code,
            }
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def ingest_postgres(
    engine: Engine,
    dataset_root: Path,
    *,
    target_documents: int = 5000,
    manifest_path: Path | None = None,
    counter: TokenCounter | None = None,
    batch_size: int = 25,
) -> PostgresIngestionReport:
    """Select, chunk, validate, and idempotently persist the stage 1 textbook corpus."""

    parquet_root = dataset_root / "parquet"
    if len(list(parquet_root.glob("train-*-of-00013.parquet"))) != 13:
        raise ValueError("expected 13 verified UltraTextbooks parquet shards")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    selected, selection_report = select_documents(
        parquet_root,
        target_documents=target_documents,
    )
    if len(selected) != target_documents:
        raise ValueError(
            f"selection produced {len(selected)} documents; expected {target_documents}"
        )
    if manifest_path is not None:
        write_manifest(manifest_path, selected)

    token_counter = counter or HuggingFaceTokenCounter()
    chunks_by_type: dict[str, int] = {}
    chunks_by_subject: dict[str, int] = {}
    persisted_chunks = 0

    with Session(engine) as session:
        _upsert_dataset_version(session, dataset_root)
        subject_ids = _subject_ids(session)
        session.commit()

        for offset in range(0, len(selected), batch_size):
            batch = selected[offset : offset + batch_size]
            document_rows: list[dict[str, object]] = []
            chunk_rows: list[dict[str, object]] = []
            for document in batch:
                subject_id = subject_ids[document.subject_code]
                document_rows.append(_document_values(document))
                document_chunks = _chunk_values(document, subject_id, token_counter)
                chunk_rows.extend(document_chunks)
                persisted_chunks += len(document_chunks)
                chunks_by_subject[document.subject_code] = chunks_by_subject.get(
                    document.subject_code, 0
                ) + len(document_chunks)
                for chunk in document_chunks:
                    content_type = str(chunk["content_type"])
                    chunks_by_type[content_type] = chunks_by_type.get(content_type, 0) + 1
            _persist_batch(session, document_rows, chunk_rows)
            session.commit()

        session.execute(
            update(DatasetVersion)
            .where(DatasetVersion.dataset_version_id == DATASET_VERSION_ID)
            .values(status="ready")
        )
        session.commit()

    return PostgresIngestionReport(
        dataset_version_id=DATASET_VERSION_ID,
        selected_documents=len(selected),
        persisted_documents=len(selected),
        persisted_chunks=persisted_chunks,
        chunks_by_type=dict(sorted(chunks_by_type.items())),
        chunks_by_subject=dict(sorted(chunks_by_subject.items())),
        selection=selection_report,
    )


def write_ingestion_report(path: Path, report: PostgresIngestionReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
