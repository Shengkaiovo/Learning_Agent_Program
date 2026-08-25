from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic

from studypilot.memory.schemas import MemoryHit


@dataclass(frozen=True)
class MemoryCacheKey:
    user_id: str
    agent_id: str
    run_id: str | None
    query: str
    filters: tuple[tuple[str, str], ...]
    limit: int
    threshold: float


@dataclass
class _CacheEntry:
    expires_at: float
    value: list[MemoryHit]


class MemorySearchCache:
    """Small process-local TTL cache with explicit per-user invalidation."""

    def __init__(self, *, ttl_seconds: int, max_entries: int) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._entries: OrderedDict[MemoryCacheKey, _CacheEntry] = OrderedDict()

    def get(self, key: MemoryCacheKey) -> list[MemoryHit] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= monotonic():
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return [item.model_copy(deep=True) for item in entry.value]

    def put(self, key: MemoryCacheKey, value: list[MemoryHit]) -> None:
        if self._ttl_seconds == 0:
            return
        self._entries[key] = _CacheEntry(
            expires_at=monotonic() + self._ttl_seconds,
            value=[item.model_copy(deep=True) for item in value],
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def invalidate_user(self, user_id: str) -> None:
        keys = [key for key in self._entries if key.user_id == user_id]
        for key in keys:
            del self._entries[key]
