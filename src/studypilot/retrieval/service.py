from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from studypilot.ingestion.milvus import Embedder
from studypilot.retrieval.types import (
    ChunkRecord,
    FusedHit,
    LexicalHit,
    RetrievalMode,
    RetrievedChunk,
    VectorHit,
)

DEFAULT_RETRIEVER_CANDIDATES = 20
MAX_RETRIEVER_CANDIDATES = 100
DEFAULT_RERANK_CANDIDATES = 10
MAX_RERANK_CANDIDATES = 50


class HybridSearcher(Protocol):
    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[VectorHit]: ...

    def search_bm25(
        self,
        question: str,
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[LexicalHit]: ...

    def search_hybrid(
        self,
        question: str,
        query_vector: Sequence[float],
        *,
        per_retriever_limit: int,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[FusedHit]: ...


class ChunkRepository(Protocol):
    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]: ...


class Reranker(Protocol):
    def score(self, question: str, records: Sequence[ChunkRecord]) -> list[float]: ...


class RetrievalService:
    """Retrieve, fuse, optionally rerank, and join candidates to authoritative text."""

    def __init__(
        self,
        *,
        embedder: Embedder | None,
        vector_searcher: HybridSearcher,
        chunk_repository: ChunkRepository,
        reranker: Reranker | None = None,
        retriever_candidates: int = DEFAULT_RETRIEVER_CANDIDATES,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        max_chunks_per_document: int = 2,
    ) -> None:
        if retriever_candidates < 1 or rerank_candidates < 1 or max_chunks_per_document < 1:
            raise ValueError("retrieval limits must be positive")
        self._embedder = embedder
        self._vector_searcher = vector_searcher
        self._chunk_repository = chunk_repository
        self._reranker = reranker
        self._retriever_candidates = min(MAX_RETRIEVER_CANDIDATES, retriever_candidates)
        self._rerank_candidates = min(MAX_RERANK_CANDIDATES, rerank_candidates)
        self._max_chunks_per_document = max_chunks_per_document

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 8,
        domain: str | None = None,
        primary_subject: str | None = None,
        mode: RetrievalMode = RetrievalMode.HYBRID,
    ) -> list[RetrievedChunk]:
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question must not be empty")
        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")

        candidate_limit = max(top_k, self._retriever_candidates)
        rerank_limit = max(top_k, self._rerank_candidates)
        if mode is RetrievalMode.DENSE:
            dense_hits = self._vector_searcher.search_dense(
                self._query_vector(normalized_question),
                limit=candidate_limit,
                domain=domain,
                primary_subject=primary_subject,
            )
            candidates = [FusedHit(hit.chunk_id, hit.score, hit.score, None) for hit in dense_hits]
        elif mode is RetrievalMode.LEXICAL:
            lexical_hits = self._vector_searcher.search_bm25(
                normalized_question,
                limit=candidate_limit,
                domain=domain,
                primary_subject=primary_subject,
            )
            candidates = [
                FusedHit(hit.chunk_id, hit.score, None, hit.score) for hit in lexical_hits
            ]
        else:
            candidates = self._vector_searcher.search_hybrid(
                normalized_question,
                self._query_vector(normalized_question),
                per_retriever_limit=candidate_limit,
                limit=rerank_limit,
                domain=domain,
                primary_subject=primary_subject,
            )
        if self._reranker is not None and mode is not RetrievalMode.HYBRID:
            candidates = candidates[:rerank_limit]
        records = self._chunk_repository.fetch([hit.chunk_id for hit in candidates])
        ranked = self._rerank(normalized_question, candidates, records)

        results: list[RetrievedChunk] = []
        document_counts: dict[str, int] = {}
        for hit, reranker_score in ranked:
            record = records.get(hit.chunk_id)
            if record is None:
                continue
            count = document_counts.get(record.document_id, 0)
            if count >= self._max_chunks_per_document:
                continue
            document_counts[record.document_id] = count + 1
            base_score = self._base_score(mode, hit)
            results.append(
                RetrievedChunk(
                    rank=len(results) + 1,
                    score=reranker_score if reranker_score is not None else base_score,
                    chunk_id=record.chunk_id,
                    document_id=record.document_id,
                    title=record.title,
                    section_path=record.section_path,
                    content_type=record.content_type,
                    chunk_text=record.chunk_text,
                    token_count=record.token_count,
                    domain=record.domain,
                    primary_subject=record.primary_subject,
                    source_name=record.source_name,
                    dataset_revision=record.dataset_revision,
                    dataset_downloaded_at=record.dataset_downloaded_at,
                    source_url=record.source_url,
                    dense_score=hit.dense_score,
                    lexical_score=hit.lexical_score,
                    fusion_score=hit.fusion_score if mode is RetrievalMode.HYBRID else None,
                    reranker_score=reranker_score,
                )
            )
            if len(results) == top_k:
                break
        return results

    def rerank_existing(
        self,
        question: str,
        chunk_ids: Sequence[str],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Deduplicate and rerank previously retrieved chunks for the original question."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question must not be empty")
        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")
        unique_ids = list(dict.fromkeys(chunk_ids))
        records_by_id = self._chunk_repository.fetch(unique_ids)
        records = [records_by_id[chunk_id] for chunk_id in unique_ids if chunk_id in records_by_id]
        ranked: list[tuple[ChunkRecord, float | None, int]]
        if self._reranker is None:
            ranked = [(record, None, index) for index, record in enumerate(records)]
        else:
            scores = self._reranker.score(normalized_question, records)
            if len(scores) != len(records):
                raise ValueError("reranker must return one score per candidate")
            ranked = [
                (record, score, index)
                for index, (record, score) in enumerate(zip(records, scores, strict=True))
            ]
            ranked.sort(
                key=lambda item: (
                    -(item[1] if item[1] is not None else 0.0),
                    item[2],
                    item[0].chunk_id,
                )
            )

        results: list[RetrievedChunk] = []
        document_counts: dict[str, int] = {}
        for record, reranker_score, original_index in ranked:
            count = document_counts.get(record.document_id, 0)
            if count >= self._max_chunks_per_document:
                continue
            document_counts[record.document_id] = count + 1
            fallback_score = 1.0 / (original_index + 1)
            results.append(
                RetrievedChunk(
                    rank=len(results) + 1,
                    score=reranker_score if reranker_score is not None else fallback_score,
                    chunk_id=record.chunk_id,
                    document_id=record.document_id,
                    title=record.title,
                    section_path=record.section_path,
                    content_type=record.content_type,
                    chunk_text=record.chunk_text,
                    token_count=record.token_count,
                    domain=record.domain,
                    primary_subject=record.primary_subject,
                    source_name=record.source_name,
                    dataset_revision=record.dataset_revision,
                    dataset_downloaded_at=record.dataset_downloaded_at,
                    source_url=record.source_url,
                    reranker_score=reranker_score,
                )
            )
            if len(results) == top_k:
                break
        return results

    def _query_vector(self, question: str) -> list[float]:
        if self._embedder is None:
            raise ValueError("dense retrieval embedder is not configured")
        vectors = self._embedder.encode([question])
        if len(vectors) != 1:
            raise ValueError("embedder must return exactly one query vector")
        return vectors[0]

    def _rerank(
        self,
        question: str,
        candidates: Sequence[FusedHit],
        records: dict[str, ChunkRecord],
    ) -> list[tuple[FusedHit, float | None]]:
        available = [hit for hit in candidates if hit.chunk_id in records]
        if self._reranker is None:
            return [(hit, None) for hit in available]
        ordered_records = [records[hit.chunk_id] for hit in available]
        scores = self._reranker.score(question, ordered_records)
        if len(scores) != len(available):
            raise ValueError("reranker must return one score per candidate")
        scored = list(zip(available, scores, strict=True))
        scored.sort(
            key=lambda item: (-item[1], -item[0].fusion_score, item[0].chunk_id),
        )
        return [(hit, score) for hit, score in scored]

    @staticmethod
    def _base_score(mode: RetrievalMode, hit: FusedHit) -> float:
        if mode is RetrievalMode.DENSE:
            assert hit.dense_score is not None
            return hit.dense_score
        if mode is RetrievalMode.LEXICAL:
            assert hit.lexical_score is not None
            return hit.lexical_score
        return hit.fusion_score
