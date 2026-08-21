from __future__ import annotations

from typing import Protocol

from studypilot.rag.schemas import Evidence, PrimarySubject, SearchKnowledgeResult
from studypilot.retrieval.service import RetrievalService
from studypilot.retrieval.types import RetrievalMode

FINAL_EVIDENCE_LIMIT = 5


class TextbookKnowledgeSearch(Protocol):
    def invoke(
        self,
        *,
        query: str,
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
        evidence = [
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
        return SearchKnowledgeResult(
            query=query,
            primary_subject=primary_subject,
            evidence=evidence,
            result_count=len(evidence),
        )
