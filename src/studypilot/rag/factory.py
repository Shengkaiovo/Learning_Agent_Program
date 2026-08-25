from __future__ import annotations

from sqlalchemy import Engine

from studypilot.config import Settings
from studypilot.ingestion.milvus import Embedder, SentenceTransformerEmbedder
from studypilot.rag.graph import RAGAgent, build_rag_agent
from studypilot.rag.model import QwenOpenAICompatibleModel, StructuredChatModel
from studypilot.rag.tools import SearchTextbookKnowledgeTool
from studypilot.retrieval.postgres import PostgresChunkRepository
from studypilot.retrieval.reranker import CrossEncoderReranker
from studypilot.retrieval.service import RetrievalService
from studypilot.retrieval.vector import MilvusHybridSearcher


def build_live_rag_agent(
    settings: Settings,
    engine: Engine,
    *,
    model: StructuredChatModel | None = None,
    embedder: Embedder | None = None,
) -> RAGAgent:
    """Construct one live local-retrieval plus Qwen Agentic RAG instance."""

    retrieval = RetrievalService(
        embedder=embedder or SentenceTransformerEmbedder(),
        vector_searcher=MilvusHybridSearcher(settings.milvus_uri),
        chunk_repository=PostgresChunkRepository(engine),
        reranker=CrossEncoderReranker(),
    )
    return build_rag_agent(
        model=model or QwenOpenAICompatibleModel(settings),
        search_tool=SearchTextbookKnowledgeTool(retrieval),
    )
