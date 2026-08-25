from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Sequence
from typing import Any, Literal, Protocol, cast

from studypilot.config import Settings
from studypilot.ingestion.milvus import (
    EMBEDDING_DIMENSIONS,
    Embedder,
    SentenceTransformerEmbedder,
)


class AsyncMemoryBackend(Protocol):
    async def add(
        self,
        content: str,
        *,
        user_id: str,
        agent_id: str,
        run_id: str | None,
        metadata: dict[str, object],
    ) -> str: ...

    async def search(
        self,
        query: str,
        *,
        filters: dict[str, object],
        top_k: int,
        threshold: float,
    ) -> list[tuple[str, float | None]]: ...

    async def update(
        self, memory_id: str, *, content: str, metadata: dict[str, object]
    ) -> None: ...

    async def delete(self, memory_id: str) -> None: ...

    async def history(self, memory_id: str) -> list[dict[str, object]]: ...


class _NormalizedMem0Embedder:
    """Duck-typed Mem0 adapter over the shared normalized project embedder."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._lock = threading.Lock()

    def embed(
        self,
        text: str,
        memory_action: Literal["add", "search", "update"] | None = None,
    ) -> list[float]:
        del memory_action
        with self._lock:
            return self._embedder.encode([text])[0]

    def embed_batch(
        self,
        texts: Sequence[str],
        memory_action: Literal["add", "search", "update"] = "add",
    ) -> list[list[float]]:
        del memory_action
        if not texts:
            return []
        with self._lock:
            return self._embedder.encode(texts)


class Mem0AsyncBackend:
    """Typed, controlled facade over Mem0 OSS AsyncMemory."""

    def __init__(self, memory: Any) -> None:
        self._memory = memory
        self._operation_lock = asyncio.Lock()

    async def _ensure_collection_loaded(self) -> None:
        """Load the Lite collection explicitly for a fresh process.

        Mem0 creates or opens the collection during construction, but Milvus Lite can
        leave an existing collection in the released state. Its first search then
        fails unless the caller loads the collection explicitly.
        """
        vector_store = self._memory.vector_store
        await asyncio.to_thread(
            vector_store.client.load_collection,
            collection_name=vector_store.collection_name,
        )

    async def add(
        self,
        content: str,
        *,
        user_id: str,
        agent_id: str,
        run_id: str | None,
        metadata: dict[str, object],
    ) -> str:
        async with self._operation_lock:
            response = await self._memory.add(
                content,
                user_id=user_id,
                agent_id=agent_id,
                run_id=run_id,
                metadata=metadata,
                infer=False,
            )
        results = cast(dict[str, list[dict[str, object]]], response).get("results", [])
        if len(results) != 1 or not results[0].get("id"):
            raise RuntimeError("Mem0 add did not return exactly one memory ID")
        return str(results[0]["id"])

    async def search(
        self,
        query: str,
        *,
        filters: dict[str, object],
        top_k: int,
        threshold: float,
    ) -> list[tuple[str, float | None]]:
        async with self._operation_lock:
            await self._ensure_collection_loaded()
            response = await self._memory.search(
                query=query,
                filters=filters,
                top_k=top_k,
                threshold=threshold,
                rerank=False,
            )
        results = cast(dict[str, list[dict[str, object]]], response).get("results", [])
        hits: list[tuple[str, float | None]] = []
        for result in results:
            raw_id = result.get("id")
            if raw_id is None:
                continue
            raw_score = result.get("score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) else None
            hits.append((str(raw_id), score))
        return hits

    async def update(self, memory_id: str, *, content: str, metadata: dict[str, object]) -> None:
        async with self._operation_lock:
            await self._ensure_collection_loaded()
            await self._memory.update(memory_id, text=content, metadata=metadata)

    async def delete(self, memory_id: str) -> None:
        async with self._operation_lock:
            await self._ensure_collection_loaded()
            await self._memory.delete(memory_id)

    async def history(self, memory_id: str) -> list[dict[str, object]]:
        async with self._operation_lock:
            await self._ensure_collection_loaded()
            response = await self._memory.history(memory_id)
        return cast(list[dict[str, object]], response)


def build_mem0_backend(settings: Settings, *, embedder: Embedder | None = None) -> Mem0AsyncBackend:
    """Build one telemetry-disabled Mem0 backend without writing into the user's home directory."""

    history_path = settings.memory_history_path.expanduser().resolve()
    history_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["MEM0_DIR"] = str(history_path.parent)
    os.environ["MEM0_TELEMETRY"] = "false"

    from mem0 import AsyncMemory  # type: ignore[import-untyped]
    from mem0.configs.base import MemoryConfig  # type: ignore[import-untyped]

    api_key = settings.llm_api_key
    if api_key is None:
        raise ValueError("DASHSCOPE_API_KEY is required to configure Mem0")
    config = MemoryConfig(
        vector_store={
            "provider": "milvus",
            "config": {
                "url": settings.milvus_uri,
                "collection_name": settings.memory_collection_name,
                "embedding_model_dims": EMBEDDING_DIMENSIONS,
                "metric_type": "COSINE",
            },
        },
        llm={
            "provider": "openai",
            "config": {
                "model": settings.llm_model,
                "api_key": api_key.get_secret_value(),
                "openai_base_url": settings.llm_base_url,
                "temperature": 0.0,
                "max_tokens": 1000,
                "store": None,
            },
        },
        embedder={
            "provider": "openai",
            "config": {
                "model": "unused-local-adapter",
                "api_key": api_key.get_secret_value(),
                "openai_base_url": settings.llm_base_url,
                "embedding_dims": EMBEDDING_DIMENSIONS,
            },
        },
        history_db_path=str(history_path),
        version="v1.1",
    )
    memory = AsyncMemory(config=config)
    memory.embedding_model = _NormalizedMem0Embedder(embedder or SentenceTransformerEmbedder())
    return Mem0AsyncBackend(memory)
