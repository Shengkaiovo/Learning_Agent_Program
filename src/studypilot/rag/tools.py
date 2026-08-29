from __future__ import annotations

from typing import Protocol

from studypilot.rag.schemas import Evidence, PrimarySubject, SearchKnowledgeResult
from studypilot.retrieval.service import RetrievalService
from studypilot.retrieval.types import RetrievalMode, RetrievedChunk

FINAL_EVIDENCE_LIMIT = 5


class TextbookKnowledgeSearch(Protocol):
    def invoke(
        self,
        *,
        query: str,
        primary_subject: PrimarySubject | None,
    ) -> SearchKnowledgeResult: ...

    def consolidate(
        self,
        *,
        question: str,
        evidence: list[Evidence],
        primary_subject: PrimarySubject | None,
    ) -> SearchKnowledgeResult: ...


class SearchTextbookKnowledgeTool:
    """Bounded retrieval tool exposed to the Agentic RAG workflow."""

    def __init__(self, service: RetrievalService) -> None:
        self._service = service

    def invoke(
        self,
        *,
        query: str,
        primary_subject: PrimarySubject | None,
    ) -> SearchKnowledgeResult:
        results = self._service.retrieve(
            query,
            top_k=FINAL_EVIDENCE_LIMIT,
            domain="stem",
            primary_subject=primary_subject,
            mode=RetrievalMode.HYBRID,
        )
        evidence = self._to_evidence(results)
        return SearchKnowledgeResult(
            query=query,
            primary_subject=primary_subject,
            evidence=evidence,
            result_count=len(evidence),
        )

    def consolidate(
        self,
        *,
        question: str,
        evidence: list[Evidence],
        primary_subject: PrimarySubject | None,
    ) -> SearchKnowledgeResult:
        results = self._service.rerank_existing(
            question,
            [item.chunk_id for item in evidence],
            top_k=FINAL_EVIDENCE_LIMIT,
        )
        consolidated = self._to_evidence(results)
        return SearchKnowledgeResult(
            query=question,
            primary_subject=primary_subject,
            evidence=consolidated,
            result_count=len(consolidated),
        )

    @staticmethod
    def _to_evidence(results: list[RetrievedChunk]) -> list[Evidence]:
        return [
            Evidence(
                alias=f"C{index}",
                rank=result.rank,
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                title=result.title,
                section_path=list(result.section_path),
                content_type=result.content_type,
                text=result.chunk_text,
                token_count=result.token_count,
                primary_subject=result.primary_subject,
                source_name=result.source_name,
                source_url=result.source_url,
                dataset_revision=result.dataset_revision,
                dataset_downloaded_at=result.dataset_downloaded_at,
                reranker_score=result.reranker_score,
            )
            for index, result in enumerate(results, start=1)
        ]
