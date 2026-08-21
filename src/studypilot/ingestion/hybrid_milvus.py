from __future__ import annotations

from typing import Any, cast

from pymilvus import DataType, Function, FunctionType, MilvusClient  # type: ignore[import-untyped]
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from studypilot.db.models import KnowledgeChunk, KnowledgeDocument, Subject
from studypilot.ingestion.milvus import (
    COLLECTION_NAME,
    EMBEDDING_DIMENSIONS,
    embedding_text,
)

HYBRID_COLLECTION_NAME = "knowledge_chunk_hybrid"
SEARCH_TEXT_MAX_BYTES = 4096


def ensure_hybrid_collection(client: MilvusClient) -> None:
    """Create the dense plus built-in BM25 collection when absent."""

    if client.has_collection(collection_name=HYBRID_COLLECTION_NAME):
        return
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(
        field_name="chunk_id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=64,
    )
    schema.add_field(
        field_name="dense_embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=EMBEDDING_DIMENSIONS,
    )
    schema.add_field(
        field_name="sparse_embedding",
        datatype=DataType.SPARSE_FLOAT_VECTOR,
    )
    schema.add_field(
        field_name="search_text",
        datatype=DataType.VARCHAR,
        max_length=SEARCH_TEXT_MAX_BYTES,
        enable_analyzer=True,
        analyzer_params={
            "tokenizer": "standard",
            "filter": ["lowercase", {"type": "stemmer", "language": "english"}],
        },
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
    schema.add_function(
        Function(
            name="search_text_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["search_text"],
            output_field_names=["sparse_embedding"],
        )
    )
    indexes = MilvusClient.prepare_index_params()
    indexes.add_index(
        field_name="dense_embedding",
        index_type="FLAT",
        metric_type="COSINE",
    )
    indexes.add_index(
        field_name="sparse_embedding",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )
    client.create_collection(
        collection_name=HYBRID_COLLECTION_NAME,
        schema=schema,
        index_params=indexes,
    )


def _fetch_search_rows(
    engine: Engine,
    *,
    after_chunk_id: str,
    limit: int,
) -> list[Any]:
    with Session(engine) as session:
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
            .where(
                KnowledgeChunk.chunk_id > after_chunk_id,
                KnowledgeChunk.index_status == "indexed",
                KnowledgeDocument.quality_status == "accepted",
            )
            .order_by(KnowledgeChunk.chunk_id)
            .limit(limit)
        ).all()
    return list(rows)


def migrate_dense_to_hybrid(
    engine: Engine,
    *,
    milvus_uri: str,
    batch_size: int = 256,
    max_chunks: int | None = None,
) -> int:
    """Reuse existing dense vectors and add text-derived BM25 vectors idempotently."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_chunks is not None and max_chunks <= 0:
        raise ValueError("max_chunks must be positive")

    client = MilvusClient(uri=milvus_uri)
    migrated = 0
    try:
        if not client.has_collection(collection_name=COLLECTION_NAME):
            raise ValueError(f"source collection does not exist: {COLLECTION_NAME}")
        ensure_hybrid_collection(client)
        client.load_collection(collection_name=COLLECTION_NAME)
        client.load_collection(collection_name=HYBRID_COLLECTION_NAME)
        after_chunk_id = ""
        examined = 0
        while max_chunks is None or examined < max_chunks:
            current_limit = batch_size
            if max_chunks is not None:
                current_limit = min(current_limit, max_chunks - examined)
            rows = _fetch_search_rows(
                engine,
                after_chunk_id=after_chunk_id,
                limit=current_limit,
            )
            if not rows:
                break
            after_chunk_id = str(rows[-1].chunk_id)
            examined += len(rows)
            chunk_ids = [str(row.chunk_id) for row in rows]
            raw_vectors = client.get(
                collection_name=COLLECTION_NAME,
                ids=chunk_ids,
                output_fields=["chunk_id", "embedding"],
            )
            vectors = {
                str(item.get("chunk_id", item.get("id"))): item["embedding"]
                for item in cast(list[dict[str, Any]], raw_vectors)
            }
            missing_vectors = set(chunk_ids) - vectors.keys()
            if missing_vectors:
                missing = min(missing_vectors)
                raise ValueError(f"source dense vector is missing for chunk {missing}")
            existing = client.get(
                collection_name=HYBRID_COLLECTION_NAME,
                ids=chunk_ids,
                output_fields=["chunk_id"],
            )
            existing_ids = {
                str(item.get("chunk_id", item.get("id")))
                for item in cast(list[dict[str, Any]], existing)
            }
            entities: list[dict[str, object]] = []
            for row in rows:
                chunk_id = str(row.chunk_id)
                if chunk_id in existing_ids:
                    continue
                search_text = embedding_text(
                    title=row.title,
                    section_path=row.section_path,
                    chunk_text=row.chunk_text,
                )
                if len(search_text.encode("utf-8")) > SEARCH_TEXT_MAX_BYTES:
                    raise ValueError(f"search_text exceeds Milvus limit for chunk {chunk_id}")
                entities.append(
                    {
                        "chunk_id": chunk_id,
                        "dense_embedding": vectors[chunk_id],
                        "search_text": search_text,
                        "document_id": row.document_id,
                        "domain": row.domain,
                        "primary_subject": row.subject_code,
                    }
                )
            if entities:
                client.upsert(collection_name=HYBRID_COLLECTION_NAME, data=entities)
                migrated += len(entities)
        client.flush(collection_name=HYBRID_COLLECTION_NAME)
    finally:
        client.close()
    return migrated
