from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import cast

from pydantic import SecretStr

from studypilot.config import Settings
from studypilot.db.models import MemoryRecord
from studypilot.memory.backend import AsyncMemoryBackend, Mem0AsyncBackend
from studypilot.memory.cache import MemoryCacheKey, MemorySearchCache
from studypilot.memory.repository import PostgresMemoryRepository
from studypilot.memory.schemas import MemoryHit, MemoryQuery, MemoryScope, MemoryType
from studypilot.memory.service import MemoryService


def _settings() -> Settings:
    return Settings(
        database_url=SecretStr("postgresql+psycopg://user:password@localhost/db"),
        milvus_uri="data/milvus/test.db",
    )


def _hit(memory_id: str = "memory-1") -> MemoryHit:
    now = datetime(2026, 8, 23, tzinfo=UTC)
    return MemoryHit(
        memory_id=memory_id,
        content="The user prefers Python examples.",
        memory_scope=MemoryScope.LONG_TERM,
        memory_type=MemoryType.PREFERENCE,
        score=0.9,
        source="explicit_user_statement",
        created_at=now,
        updated_at=now,
    )


def test_memory_cache_is_user_scoped_and_invalidated() -> None:
    cache = MemorySearchCache(ttl_seconds=60, max_entries=2)
    key = MemoryCacheKey(
        user_id="user-a",
        agent_id="agent",
        run_id=None,
        query="How does the user prefer explanations?",
        filters=(("status", "active"),),
        limit=5,
        threshold=0.1,
    )
    cache.put(key, [_hit()])

    assert cache.get(key) == [_hit()]
    cache.invalidate_user("user-b")
    assert cache.get(key) == [_hit()]
    cache.invalidate_user("user-a")
    assert cache.get(key) is None


class _FakeBackend:
    def __init__(self) -> None:
        self.filters: dict[str, object] = {}

    async def search(
        self,
        query: str,
        *,
        filters: dict[str, object],
        top_k: int,
        threshold: float,
    ) -> list[tuple[str, float | None]]:
        assert query == "How does the user prefer machine learning explanations?"
        assert top_k == 5
        assert threshold == 0.1
        self.filters = filters
        return [("mem0-1", 0.91)]


class _FakeRepository:
    def fetch_active_by_mem0_ids(
        self,
        *,
        mem0_ids: list[str],
        user_id: str,
        agent_id: str,
        scope: MemoryScope,
        run_id: str | None,
    ) -> dict[str, MemoryRecord]:
        assert mem0_ids == ["mem0-1"]
        assert user_id == "user-a"
        assert agent_id == "studypilot_learning_agent_v1"
        assert scope is MemoryScope.LONG_TERM
        assert run_id is None
        now = datetime(2026, 8, 23, tzinfo=UTC)
        return {
            "mem0-1": MemoryRecord(
                memory_id="memory-1",
                mem0_id="mem0-1",
                user_id="user-a",
                agent_id=agent_id,
                memory_scope="long_term",
                memory_type="preference",
                content="The user prefers Python examples.",
                source="explicit_user_statement",
                status="active",
                confidence=1.0,
                importance=0.8,
                attributes={},
                created_at=now,
                updated_at=now,
            )
        }


def test_memory_search_forces_ownership_filters_and_canonical_join() -> None:
    backend = _FakeBackend()
    service = MemoryService(
        settings=_settings(),
        backend=cast(AsyncMemoryBackend, backend),
        repository=cast(PostgresMemoryRepository, _FakeRepository()),
    )

    result = asyncio.run(
        service.search(
            MemoryQuery(query="How does the user prefer machine learning explanations?"),
            user_id="user-a",
            run_id=None,
        )
    )

    assert [item.memory_id for item in result.memories] == ["memory-1"]
    assert backend.filters == {
        "user_id": "user-a",
        "agent_id": "studypilot_learning_agent_v1",
        "memory_scope": "long_term",
        "status": "active",
    }


class _FakeMilvusClient:
    def __init__(self) -> None:
        self.loaded: list[str] = []

    def load_collection(self, *, collection_name: str) -> None:
        self.loaded.append(collection_name)


class _FakeMem0:
    def __init__(self) -> None:
        client = _FakeMilvusClient()
        self.vector_store = type(
            "VectorStore",
            (),
            {"client": client, "collection_name": "learner_memories"},
        )()

    async def search(self, **kwargs: object) -> dict[str, list[dict[str, object]]]:
        del kwargs
        return {"results": [{"id": "mem0-1", "score": 0.92}]}


def test_mem0_backend_loads_lite_collection_before_search() -> None:
    memory = _FakeMem0()
    backend = Mem0AsyncBackend(memory)

    hits = asyncio.run(
        backend.search(
            "complete sentence query",
            filters={"user_id": "user-a"},
            top_k=5,
            threshold=0.1,
        )
    )

    assert memory.vector_store.client.loaded == ["learner_memories"]
    assert hits == [("mem0-1", 0.92)]
