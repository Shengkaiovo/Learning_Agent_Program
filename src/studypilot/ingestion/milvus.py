from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pymilvus import DataType, MilvusClient  # type: ignore[import-untyped]
from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from studypilot.db.models import KnowledgeChunk, KnowledgeDocument, Subject

COLLECTION_NAME = "knowledge_chunk_vectors"
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIMENSIONS = 1024
LOCAL_EMBEDDING_MODEL = Path("data/models/bge-m3")


class Embedder(Protocol):
    dimensions: int

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local BGE-M3 dense embedder with normalized float vectors."""

    dimensions = EMBEDDING_DIMENSIONS

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        local_model = LOCAL_EMBEDDING_MODEL / "pytorch_model.bin"
        resolved_model = str(LOCAL_EMBEDDING_MODEL) if local_model.is_file() else model_name
        self._model = SentenceTransformer(resolved_model)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=len(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.astype("float32", copy=False).tolist() for vector in vectors]


def _ensure_lite_parent(uri: str) -> None:
    if not uri.startswith(("http://", "https://")):
        Path(uri).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def ensure_collection(client: MilvusClient) -> None:
    """Create the fixed five-field knowledge collection when absent."""

    if client.has_collection(collection_name=COLLECTION_NAME):
        return
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(
        field_name="chunk_id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=64,
    )
    schema.add_field(
        field_name="embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=EMBEDDING_DIMENSIONS,
    )
    schema.add_field(
        field_name="document_id",
        datatype=DataType.VARCHAR,
        max_length=64,
    )
    schema.add_field(field_name="domain", datatype=DataType.VARCHAR, max_length=50)
    schema.add_field(
        field_name="primary_subject",
        datatype=DataType.VARCHAR,
        max_length=100,
    )
    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="FLAT",
        metric_type="COSINE",
    )
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )


def embedding_text(
    *,
    title: str | None,
    section_path: Sequence[str],
    chunk_text: str,
) -> str:
    """Add structural context for embedding without changing stored source text."""

    parts: list[str] = []
    if title:
        parts.append(f"Title: {title}")
    if section_path:
        parts.append(f"Section: {' > '.join(section_path)}")
    parts.append(chunk_text.strip())
    return "\n\n".join(parts)


def index_pending_chunks(
    engine: Engine,
    *,
    milvus_uri: str,
    embedder: Embedder | None = None,
    batch_size: int = 16,
    max_chunks: int | None = None,
) -> int:
    """Embed pending PostgreSQL chunks and idempotently upsert them into Milvus."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    _ensure_lite_parent(milvus_uri)
    model = embedder or SentenceTransformerEmbedder()
    if model.dimensions != EMBEDDING_DIMENSIONS:
        raise ValueError("embedder dimension does not match collection schema")

    client = MilvusClient(uri=milvus_uri)
    indexed = 0
    try:
        ensure_collection(client)
        with Session(engine) as session:
            while max_chunks is None or indexed < max_chunks:
                current_limit = batch_size
                if max_chunks is not None:
                    current_limit = min(current_limit, max_chunks - indexed)
                rows = session.execute(
                    select(
                        KnowledgeChunk.chunk_id,
                        KnowledgeChunk.document_id,
                        KnowledgeChunk.section_path,
                        KnowledgeChunk.chunk_text,
                        KnowledgeDocument.title,
                        Subject.domain,
                        Subject.subject_code,
                    )
                    .join(
                        KnowledgeDocument,
                        KnowledgeDocument.document_id == KnowledgeChunk.document_id,
                    )
                    .join(Subject, Subject.subject_id == KnowledgeChunk.primary_subject_id)
                    .where(KnowledgeChunk.index_status.in_(("pending", "failed")))
                    .order_by(KnowledgeChunk.token_count, KnowledgeChunk.chunk_id)
                    .limit(current_limit)
                ).all()
                if not rows:
                    break

                texts = [
                    embedding_text(
                        title=row.title,
                        section_path=row.section_path,
                        chunk_text=row.chunk_text,
                    )
                    for row in rows
                ]
                chunk_ids = [row.chunk_id for row in rows]
                try:
                    vectors = model.encode(texts)
                    if len(vectors) != len(rows) or any(
                        len(vector) != EMBEDDING_DIMENSIONS for vector in vectors
                    ):
                        raise ValueError("embedder returned invalid vector dimensions")
                    entities = [
                        {
                            "chunk_id": row.chunk_id,
                            "embedding": vector,
                            "document_id": row.document_id,
                            "domain": row.domain,
                            "primary_subject": row.subject_code,
                        }
                        for row, vector in zip(rows, vectors, strict=True)
                    ]
                    client.upsert(collection_name=COLLECTION_NAME, data=entities)
                    session.execute(
                        update(KnowledgeChunk)
                        .where(KnowledgeChunk.chunk_id.in_(chunk_ids))
                        .values(
                            index_status="indexed", index_error=None, indexed_at=datetime.now(UTC)
                        )
                    )
                    session.commit()
                    indexed += len(rows)
                except Exception as error:
                    session.rollback()
                    session.execute(
                        update(KnowledgeChunk)
                        .where(KnowledgeChunk.chunk_id.in_(chunk_ids))
                        .values(
                            index_status="failed",
                            index_error=f"{type(error).__name__}",
                        )
                    )
                    session.commit()
                    raise
    finally:
        client.close()
    return indexed
