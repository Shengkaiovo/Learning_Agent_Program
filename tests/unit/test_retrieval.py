from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import pytest

from studypilot.retrieval.reranker import reranker_text
from studypilot.retrieval.service import RetrievalService
from studypilot.retrieval.types import (
    ChunkRecord,
    FusedHit,
    LexicalHit,
    RetrievalMode,
    VectorHit,
)
from studypilot.retrieval.vector import MilvusHybridSearcher, build_filter


class FakeEmbedder:
    dimensions = 3

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        assert texts == ["gradient descent"]
        return [[1.0, 0.0, 0.0]]


class FakeSearcher:
    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[VectorHit]:
        assert query_vector == [1.0, 0.0, 0.0]
        assert limit == 20
        assert domain == "stem"
        assert primary_subject == "machine_learning"
        return [
            VectorHit("a", 0.99),
            VectorHit("b", 0.98),
            VectorHit("c", 0.97),
            VectorHit("missing", 0.96),
        ]

    def search_bm25(
        self,
        question: str,
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[LexicalHit]:
        return []

    def search_hybrid(
        self,
        question: str,
        query_vector: Sequence[float],
        *,
        per_retriever_limit: int,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[FusedHit]:
        dense = self.search_dense(
            query_vector,
            limit=per_retriever_limit,
            domain=domain,
            primary_subject=primary_subject,
        )
        return [FusedHit(hit.chunk_id, hit.score, hit.score, None) for hit in dense[:limit]]


class FakeRepository:
    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        assert chunk_ids == ["a", "b", "c", "missing"]
        return {
            "a": _record("a", "doc-1"),
            "b": _record("b", "doc-1"),
            "c": _record("c", "doc-2"),
        }


def _record(chunk_id: str, document_id: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=document_id,
        title="Gradient Descent",
        section_path=("Optimization",),
        content_type="prose",
        chunk_text=f"text {chunk_id}",
        token_count=2,
        domain="stem",
        primary_subject="machine_learning",
        source_name="source",
    )


def test_retrieval_joins_authoritative_text_and_diversifies_documents() -> None:
    service = RetrievalService(
        embedder=FakeEmbedder(),
        vector_searcher=FakeSearcher(),
        chunk_repository=FakeRepository(),
        retriever_candidates=20,
        rerank_candidates=10,
        max_chunks_per_document=1,
    )

    results = service.retrieve(
        "gradient descent",
        top_k=2,
        domain="stem",
        primary_subject="machine_learning",
    )

    assert [result.chunk_id for result in results] == ["a", "c"]
    assert [result.rank for result in results] == [1, 2]
    assert results[0].chunk_text == "text a"


class FakeReranker:
    def score(self, question: str, records: Sequence[ChunkRecord]) -> list[float]:
        assert question == "gradient descent"
        return [0.1 if record.chunk_id == "a" else 0.9 for record in records]


def test_reranker_reorders_fused_candidates() -> None:
    service = RetrievalService(
        embedder=FakeEmbedder(),
        vector_searcher=FakeSearcher(),
        chunk_repository=FakeRepository(),
        reranker=FakeReranker(),
        retriever_candidates=20,
        rerank_candidates=10,
        max_chunks_per_document=2,
    )

    results = service.retrieve(
        "gradient descent",
        top_k=2,
        domain="stem",
        primary_subject="machine_learning",
        mode=RetrievalMode.HYBRID,
    )

    assert [result.chunk_id for result in results] == ["b", "c"]
    assert [result.reranker_score for result in results] == [0.9, 0.9]
    assert results[0].fusion_score is not None


class RecordingRepository:
    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        self.requests.append(list(chunk_ids))
        return {
            "a": _record("a", "doc-1"),
            "b": _record("b", "doc-1"),
            "c": _record("c", "doc-2"),
        }


def test_existing_candidates_are_deduplicated_and_reranked_for_original_question() -> None:
    repository = RecordingRepository()
    service = RetrievalService(
        embedder=FakeEmbedder(),
        vector_searcher=FakeSearcher(),
        chunk_repository=repository,
        reranker=FakeReranker(),
        max_chunks_per_document=1,
    )

    results = service.rerank_existing(
        "gradient descent",
        ["a", "b", "a", "c"],
        top_k=2,
    )

    assert repository.requests == [["a", "b", "c"]]
    assert [result.chunk_id for result in results] == ["b", "c"]
    assert [result.rank for result in results] == [1, 2]
    assert [result.reranker_score for result in results] == [0.9, 0.9]


def test_reranker_text_includes_structure_and_source_text() -> None:
    text = reranker_text(_record("a", "doc-1"))

    assert text == "Title: Gradient Descent\n\nSection: Optimization\n\ntext a"


def test_filter_expression_is_validated() -> None:
    assert build_filter(domain="stem", primary_subject="machine_learning") == (
        'domain == "stem" and primary_subject == "machine_learning"'
    )
    with pytest.raises(ValueError, match="unsupported domain"):
        build_filter(domain="invalid", primary_subject=None)
    with pytest.raises(ValueError, match="invalid format"):
        build_filter(domain=None, primary_subject='x" or true')


class FakeMilvusClient:
    def __init__(self) -> None:
        self.loaded = False
        self.closed = False
        self.search_kwargs: dict[str, object] = {}

    def load_collection(self, **kwargs: object) -> None:
        assert kwargs.get("collection_name") == "knowledge_chunk_hybrid"
        self.loaded = True

    def search(self, **kwargs: object) -> list[list[dict[str, object]]]:
        assert self.loaded
        self.search_kwargs = kwargs
        return [[{"chunk_id": "chunk-1", "distance": 0.875}]]

    def hybrid_search(self, **kwargs: object) -> list[list[dict[str, object]]]:
        assert self.loaded
        self.search_kwargs = kwargs
        return [[{"chunk_id": "chunk-hybrid", "distance": 0.032}]]

    def close(self) -> None:
        self.closed = True


def test_native_dense_search_loads_hybrid_collection_and_parses_hits() -> None:
    client = FakeMilvusClient()
    searcher = MilvusHybridSearcher("data/milvus/test.db", client_factory=lambda **_: client)

    hits = searcher.search_dense(
        [1.0, 0.0],
        limit=5,
        domain="stem",
        primary_subject="machine_learning",
    )

    assert hits == [VectorHit("chunk-1", 0.875)]
    assert client.search_kwargs["filter"] == (
        'domain == "stem" and primary_subject == "machine_learning"'
    )
    assert client.search_kwargs["anns_field"] == "dense_embedding"
    assert client.search_kwargs["output_fields"] == ["chunk_id"]
    assert client.closed


def test_native_bm25_search_uses_sparse_field() -> None:
    client = FakeMilvusClient()
    searcher = MilvusHybridSearcher("data/milvus/test.db", client_factory=lambda **_: client)

    hits = searcher.search_bm25("gradient descent", limit=5, domain="stem")

    assert hits == [LexicalHit("chunk-1", 0.875)]
    assert client.search_kwargs["data"] == ["gradient descent"]
    assert client.search_kwargs["anns_field"] == "sparse_embedding"
    assert client.search_kwargs["search_params"] == {
        "metric_type": "BM25",
        "params": {},
    }
    assert client.closed


def test_native_hybrid_search_uses_two_requests_and_rrf() -> None:
    client = FakeMilvusClient()
    searcher = MilvusHybridSearcher("data/milvus/test.db", client_factory=lambda **_: client)

    hits = searcher.search_hybrid(
        "gradient descent",
        [1.0, 0.0],
        per_retriever_limit=20,
        limit=10,
        domain="stem",
        primary_subject="machine_learning",
    )

    assert hits == [FusedHit("chunk-hybrid", 0.032, None, None)]
    requests = cast(list[object], client.search_kwargs["reqs"])
    ranker = cast(Any, client.search_kwargs["ranker"])
    assert len(requests) == 2
    assert ranker.dict() == {
        "strategy": "rrf",
        "params": {"k": 60},
    }
    assert client.search_kwargs["limit"] == 10
    assert client.closed
