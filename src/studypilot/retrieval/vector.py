from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

from pymilvus import (  # type: ignore[import-untyped]
    AnnSearchRequest,
    MilvusClient,
    RRFRanker,
)

from studypilot.ingestion.hybrid_milvus import HYBRID_COLLECTION_NAME
from studypilot.ingestion.milvus import COLLECTION_NAME
from studypilot.retrieval.types import FusedHit, LexicalHit, VectorHit

ALLOWED_DOMAINS = frozenset({"stem", "humanities", "social_science", "other"})
_FILTER_VALUE = re.compile(r"^[a-z][a-z0-9_]{0,99}$")


class SearchClient(Protocol):
    def load_collection(self, **kwargs: object) -> None: ...

    def search(self, **kwargs: object) -> list[list[dict[str, object]]]: ...

    def hybrid_search(self, **kwargs: object) -> list[list[dict[str, object]]]: ...

    def close(self) -> None: ...


SearchClientFactory = Callable[..., SearchClient]
DEFAULT_SEARCH_CLIENT_FACTORY = cast(SearchClientFactory, MilvusClient)


def build_filter(*, domain: str | None, primary_subject: str | None) -> str:
    """Build a safe Milvus scalar expression from validated vocabulary values."""

    clauses: list[str] = []
    if domain is not None:
        if domain not in ALLOWED_DOMAINS:
            raise ValueError(f"unsupported domain: {domain}")
        clauses.append(f"domain == {json.dumps(domain)}")
    if primary_subject is not None:
        if not _FILTER_VALUE.fullmatch(primary_subject):
            raise ValueError("primary_subject has an invalid format")
        clauses.append(f"primary_subject == {json.dumps(primary_subject)}")
    return " and ".join(clauses)


class MilvusVectorSearcher:
    """Exact COSINE search against the local knowledge collection."""

    def __init__(
        self,
        milvus_uri: str,
        *,
        client_factory: SearchClientFactory = DEFAULT_SEARCH_CLIENT_FACTORY,
    ) -> None:
        self._milvus_uri = milvus_uri
        self._client_factory = client_factory

    def search(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[VectorHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        expression = build_filter(domain=domain, primary_subject=primary_subject)
        client = self._client_factory(uri=self._milvus_uri)
        try:
            client.load_collection(collection_name=COLLECTION_NAME)
            raw_results = client.search(
                collection_name=COLLECTION_NAME,
                data=[list(query_vector)],
                anns_field="embedding",
                filter=expression,
                limit=limit,
                output_fields=["chunk_id"],
                search_params={"metric_type": "COSINE", "params": {}},
            )
        finally:
            client.close()

        if not raw_results:
            return []
        hits: list[VectorHit] = []
        for raw_hit in raw_results[0]:
            hit = cast(dict[str, Any], raw_hit)
            chunk_id = hit.get("chunk_id", hit.get("id"))
            if chunk_id is None:
                entity = cast(dict[str, Any], hit.get("entity", {}))
                chunk_id = entity.get("chunk_id")
            if chunk_id is None:
                raise ValueError("Milvus search hit is missing the chunk primary key")
            score = float(hit["distance"])
            hits.append(VectorHit(chunk_id=str(chunk_id), score=score))
        return hits


class MilvusHybridSearcher:
    """Native Dense, BM25, and RRF search over the hybrid knowledge collection."""

    def __init__(
        self,
        milvus_uri: str,
        *,
        client_factory: SearchClientFactory = DEFAULT_SEARCH_CLIENT_FACTORY,
        rrf_rank_constant: int = 60,
    ) -> None:
        if rrf_rank_constant <= 0:
            raise ValueError("rrf_rank_constant must be positive")
        self._milvus_uri = milvus_uri
        self._client_factory = client_factory
        self._rrf_rank_constant = rrf_rank_constant

    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[VectorHit]:
        expression = build_filter(domain=domain, primary_subject=primary_subject)
        raw_results = self._search(
            data=[list(query_vector)],
            anns_field="dense_embedding",
            metric_type="COSINE",
            limit=limit,
            expression=expression,
        )
        return [VectorHit(chunk_id=chunk_id, score=score) for chunk_id, score in raw_results]

    def search_bm25(
        self,
        question: str,
        *,
        limit: int,
        domain: str | None = None,
        primary_subject: str | None = None,
    ) -> list[LexicalHit]:
        expression = build_filter(domain=domain, primary_subject=primary_subject)
        raw_results = self._search(
            data=[question],
            anns_field="sparse_embedding",
            metric_type="BM25",
            limit=limit,
            expression=expression,
        )
        return [LexicalHit(chunk_id=chunk_id, score=score) for chunk_id, score in raw_results]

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
        if per_retriever_limit <= 0 or limit <= 0:
            raise ValueError("search limits must be positive")
        expression = build_filter(domain=domain, primary_subject=primary_subject)
        dense_request = AnnSearchRequest(
            data=[list(query_vector)],
            anns_field="dense_embedding",
            param={"metric_type": "COSINE", "params": {}},
            limit=per_retriever_limit,
            filter=expression,
        )
        bm25_request = AnnSearchRequest(
            data=[question],
            anns_field="sparse_embedding",
            param={"metric_type": "BM25", "params": {}},
            limit=per_retriever_limit,
            filter=expression,
        )
        client = self._client_factory(uri=self._milvus_uri)
        try:
            client.load_collection(collection_name=HYBRID_COLLECTION_NAME)
            raw_results = client.hybrid_search(
                collection_name=HYBRID_COLLECTION_NAME,
                reqs=[dense_request, bm25_request],
                ranker=RRFRanker(k=self._rrf_rank_constant),
                limit=limit,
                output_fields=["chunk_id"],
            )
        finally:
            client.close()
        return [
            FusedHit(
                chunk_id=chunk_id,
                fusion_score=score,
                dense_score=None,
                lexical_score=None,
            )
            for chunk_id, score in _parse_hits(raw_results)
        ]

    def _search(
        self,
        *,
        data: list[object],
        anns_field: str,
        metric_type: str,
        limit: int,
        expression: str,
    ) -> list[tuple[str, float]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        client = self._client_factory(uri=self._milvus_uri)
        try:
            client.load_collection(collection_name=HYBRID_COLLECTION_NAME)
            raw_results = client.search(
                collection_name=HYBRID_COLLECTION_NAME,
                data=data,
                anns_field=anns_field,
                filter=expression,
                limit=limit,
                output_fields=["chunk_id"],
                search_params={"metric_type": metric_type, "params": {}},
            )
        finally:
            client.close()
        return _parse_hits(raw_results)


def _parse_hits(raw_results: list[list[dict[str, object]]]) -> list[tuple[str, float]]:
    if not raw_results:
        return []
    parsed: list[tuple[str, float]] = []
    for raw_hit in raw_results[0]:
        hit = cast(dict[str, Any], raw_hit)
        chunk_id = hit.get("chunk_id", hit.get("id"))
        if chunk_id is None:
            entity = cast(dict[str, Any], hit.get("entity", {}))
            chunk_id = entity.get("chunk_id")
        if chunk_id is None:
            raise ValueError("Milvus search hit is missing the chunk primary key")
        parsed.append((str(chunk_id), float(hit["distance"])))
    return parsed
