from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from studypilot.config import Settings
from studypilot.memory.backend import AsyncMemoryBackend
from studypilot.memory.cache import MemoryCacheKey, MemorySearchCache
from studypilot.memory.repository import PostgresMemoryRepository, memory_record_to_hit
from studypilot.memory.schemas import (
    MemoryHit,
    MemoryOperationType,
    MemoryQuery,
    MemoryScope,
    MemorySearchResult,
    MemoryStatus,
    MemoryType,
    MemoryWrite,
    PendingMemoryCandidate,
)


class MemoryService:
    """User-scoped canonical memory plus a Mem0/Milvus semantic index."""

    def __init__(
        self,
        *,
        settings: Settings,
        backend: AsyncMemoryBackend,
        repository: PostgresMemoryRepository,
        cache: MemorySearchCache | None = None,
    ) -> None:
        self._settings = settings
        self._backend = backend
        self._repository = repository
        self._cache = cache or MemorySearchCache(
            ttl_seconds=settings.memory_cache_ttl_seconds,
            max_entries=settings.memory_cache_max_entries,
        )

    async def search(
        self,
        query: MemoryQuery,
        *,
        user_id: str,
        run_id: str | None,
    ) -> MemorySearchResult:
        if query.scope is MemoryScope.SESSION and run_id is None:
            raise ValueError("run_id is required for session memory search")
        filters = self._base_filters(query=query, user_id=user_id, run_id=run_id)
        key = MemoryCacheKey(
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            run_id=run_id if query.scope is MemoryScope.SESSION else None,
            query=query.query,
            filters=tuple(sorted((name, str(value)) for name, value in filters.items())),
            limit=query.limit,
            threshold=self._settings.memory_search_threshold,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return MemorySearchResult(queries=[query.query], memories=cached, cache_hit=True)

        memory_types: Sequence[str | None] = (
            [item.value for item in query.memory_types] if query.memory_types else [None]
        )
        searches = [
            self._backend.search(
                query.query,
                filters={**filters, **({"memory_type": item} if item else {})},
                top_k=min(8, max(query.limit, self._settings.memory_search_top_k)),
                threshold=self._settings.memory_search_threshold,
            )
            for item in memory_types
        ]
        search_results = await asyncio.gather(*searches)
        scores: dict[str, float | None] = {}
        ordered_ids: list[str] = []
        for hits in search_results:
            for mem0_id, score in hits:
                if mem0_id not in scores:
                    ordered_ids.append(mem0_id)
                    scores[mem0_id] = score
                elif score is not None:
                    previous = scores[mem0_id]
                    if previous is None or score > previous:
                        scores[mem0_id] = score
        records = await asyncio.to_thread(
            self._repository.fetch_active_by_mem0_ids,
            mem0_ids=ordered_ids,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            scope=query.scope,
            run_id=run_id,
        )
        memories = [
            memory_record_to_hit(records[mem0_id], score=scores[mem0_id])
            for mem0_id in ordered_ids
            if mem0_id in records
        ][: query.limit]
        self._cache.put(key, memories)
        return MemorySearchResult(queries=[query.query], memories=memories)

    async def add(
        self,
        write: MemoryWrite,
        *,
        user_id: str,
        run_id: str | None,
        idempotency_key: str,
    ) -> MemoryHit:
        if write.memory_scope is MemoryScope.SESSION and run_id is None:
            raise ValueError("run_id is required for session memory")
        payload_hash = _payload_hash(write.model_dump(mode="json"))
        operation_id = _operation_id(
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            idempotency_key=idempotency_key,
            operation=MemoryOperationType.ADD,
            payload_hash=payload_hash,
        )
        memory_id = str(uuid5(NAMESPACE_URL, operation_id))
        record = await asyncio.to_thread(
            self._repository.create_pending,
            memory_id=memory_id,
            user_id=user_id,
            run_id=run_id,
            agent_id=self._settings.memory_agent_id,
            write=write,
        )
        should_execute = await asyncio.to_thread(
            self._repository.start_operation,
            operation_id=operation_id,
            user_id=user_id,
            run_id=run_id,
            memory_id=memory_id,
            agent_id=self._settings.memory_agent_id,
            operation_type=MemoryOperationType.ADD,
            payload_hash=payload_hash,
        )
        if not should_execute:
            if record.status != MemoryStatus.ACTIVE.value:
                record = await asyncio.to_thread(
                    self._repository.get_owned,
                    memory_id=memory_id,
                    user_id=user_id,
                    agent_id=self._settings.memory_agent_id,
                )
            return memory_record_to_hit(record, score=None)
        try:
            mem0_id = await self._backend.add(
                write.content,
                user_id=user_id,
                agent_id=self._settings.memory_agent_id,
                run_id=run_id,
                metadata=self._metadata(memory_id=memory_id, write=write),
            )
            record = await asyncio.to_thread(
                self._repository.mark_indexed, memory_id=memory_id, mem0_id=mem0_id
            )
        except Exception as error:
            await asyncio.to_thread(self._repository.mark_index_failed, memory_id=memory_id)
            await asyncio.to_thread(
                self._repository.finish_operation,
                operation_id=operation_id,
                succeeded=False,
                error_detail=type(error).__name__,
            )
            raise
        await asyncio.to_thread(
            self._repository.finish_operation, operation_id=operation_id, succeeded=True
        )
        self._cache.invalidate_user(user_id)
        return memory_record_to_hit(record, score=None)

    async def update(
        self,
        memory_id: str,
        write: MemoryWrite,
        *,
        user_id: str,
        idempotency_key: str,
    ) -> MemoryHit:
        current = await asyncio.to_thread(
            self._repository.get_owned,
            memory_id=memory_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )
        if current.mem0_id is None:
            raise ValueError("memory has no semantic index ID")
        payload_hash = _payload_hash(write.model_dump(mode="json"))
        operation_id = _operation_id(
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            idempotency_key=idempotency_key,
            operation=MemoryOperationType.UPDATE,
            payload_hash=payload_hash,
        )
        should_execute = await asyncio.to_thread(
            self._repository.start_operation,
            operation_id=operation_id,
            user_id=user_id,
            run_id=current.run_id,
            memory_id=memory_id,
            agent_id=self._settings.memory_agent_id,
            operation_type=MemoryOperationType.UPDATE,
            payload_hash=payload_hash,
        )
        if not should_execute:
            return memory_record_to_hit(current, score=None)
        record = await asyncio.to_thread(
            self._repository.prepare_update, memory_id=memory_id, write=write
        )
        try:
            await self._backend.update(
                current.mem0_id,
                content=write.content,
                metadata=self._metadata(memory_id=memory_id, write=write),
            )
            record = await asyncio.to_thread(
                self._repository.mark_indexed, memory_id=memory_id, mem0_id=current.mem0_id
            )
        except Exception as error:
            await asyncio.to_thread(self._repository.mark_index_failed, memory_id=memory_id)
            await asyncio.to_thread(
                self._repository.finish_operation,
                operation_id=operation_id,
                succeeded=False,
                error_detail=type(error).__name__,
            )
            raise
        await asyncio.to_thread(
            self._repository.finish_operation, operation_id=operation_id, succeeded=True
        )
        self._cache.invalidate_user(user_id)
        return memory_record_to_hit(record, score=None)

    async def delete(
        self,
        memory_id: str,
        *,
        user_id: str,
        idempotency_key: str,
    ) -> None:
        current = await asyncio.to_thread(
            self._repository.get_owned,
            memory_id=memory_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )
        payload_hash = _payload_hash({"memory_id": memory_id})
        operation_id = _operation_id(
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            idempotency_key=idempotency_key,
            operation=MemoryOperationType.DELETE,
            payload_hash=payload_hash,
        )
        should_execute = await asyncio.to_thread(
            self._repository.start_operation,
            operation_id=operation_id,
            user_id=user_id,
            run_id=current.run_id,
            memory_id=memory_id,
            agent_id=self._settings.memory_agent_id,
            operation_type=MemoryOperationType.DELETE,
            payload_hash=payload_hash,
        )
        if not should_execute:
            return
        await asyncio.to_thread(self._repository.mark_deleted, memory_id=memory_id)
        try:
            if current.mem0_id is not None:
                await self._backend.delete(current.mem0_id)
        except Exception as error:
            await asyncio.to_thread(
                self._repository.finish_operation,
                operation_id=operation_id,
                succeeded=False,
                error_detail=type(error).__name__,
            )
            raise
        await asyncio.to_thread(
            self._repository.finish_operation, operation_id=operation_id, succeeded=True
        )
        self._cache.invalidate_user(user_id)

    async def list_memories(
        self,
        *,
        user_id: str,
        scope: MemoryScope | None = None,
        include_inactive: bool = False,
    ) -> list[MemoryHit]:
        return await asyncio.to_thread(
            self._repository.list_records,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            scope=scope,
            include_inactive=include_inactive,
        )

    async def update_content(
        self,
        memory_id: str,
        content: str,
        *,
        user_id: str,
        idempotency_key: str,
    ) -> MemoryHit:
        current = await asyncio.to_thread(
            self._repository.get_owned,
            memory_id=memory_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )
        return await self.update(
            memory_id,
            MemoryWrite(
                content=content,
                memory_scope=MemoryScope(current.memory_scope),
                memory_type=MemoryType(current.memory_type),
                subject=current.subject,
                topic=current.topic,
                scene=current.scene,
                source="user_updated",
                confidence=1.0,
                importance=current.importance,
                expires_at=current.expires_at,
                attributes=current.attributes,
            ),
            user_id=user_id,
            idempotency_key=idempotency_key,
        )

    async def history(self, memory_id: str, *, user_id: str) -> list[dict[str, object]]:
        record = await asyncio.to_thread(
            self._repository.get_owned,
            memory_id=memory_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )
        if record.mem0_id is None:
            return []
        return await self._backend.history(record.mem0_id)

    async def confirm_candidate(
        self,
        candidate_id: str,
        *,
        user_id: str,
        corrected_content: str | None = None,
    ) -> MemoryHit:
        candidate, run_id = await asyncio.to_thread(
            self._repository.get_pending_candidate,
            candidate_id=candidate_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )
        content = corrected_content.strip() if corrected_content else candidate.proposed_content
        if not content:
            raise ValueError("corrected memory content must not be blank")
        result = await self.add(
            MemoryWrite(
                content=content,
                memory_scope=MemoryScope.LONG_TERM,
                memory_type=candidate.memory_type,
                source="user_confirmed",
                confidence=1.0,
                importance=0.8,
            ),
            user_id=user_id,
            run_id=run_id,
            idempotency_key=f"candidate:{candidate_id}",
        )
        await asyncio.to_thread(
            self._repository.resolve_candidate,
            candidate_id=candidate_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            status="corrected" if corrected_content else "confirmed",
        )
        return result

    async def reject_candidate(self, candidate_id: str, *, user_id: str) -> None:
        await asyncio.to_thread(
            self._repository.resolve_candidate,
            candidate_id=candidate_id,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
            status="rejected",
        )

    async def pending_candidates(self, *, user_id: str) -> list[PendingMemoryCandidate]:
        return await asyncio.to_thread(
            self._repository.list_pending_candidates,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )

    async def cleanup_expired(self, *, user_id: str | None = None) -> tuple[int, int]:
        records = await asyncio.to_thread(
            self._repository.expire_due,
            user_id=user_id,
            agent_id=self._settings.memory_agent_id,
        )
        failures = 0
        for record in records:
            if record.mem0_id is not None:
                try:
                    await self._backend.delete(record.mem0_id)
                except Exception:
                    failures += 1
            self._cache.invalidate_user(record.user_id)
        return len(records), failures

    def _base_filters(
        self, *, query: MemoryQuery, user_id: str, run_id: str | None
    ) -> dict[str, object]:
        filters: dict[str, object] = {
            "user_id": user_id,
            "agent_id": self._settings.memory_agent_id,
            "memory_scope": query.scope.value,
            "status": MemoryStatus.ACTIVE.value,
        }
        if query.scope is MemoryScope.SESSION:
            filters["run_id"] = run_id
        if query.subject is not None:
            filters["subject"] = query.subject
        if query.topic is not None:
            filters["topic"] = query.topic
        return filters

    @staticmethod
    def _metadata(*, memory_id: str, write: MemoryWrite) -> dict[str, object]:
        metadata: dict[str, object] = {
            "memory_id": memory_id,
            "memory_scope": write.memory_scope.value,
            "memory_type": write.memory_type.value,
            "status": MemoryStatus.ACTIVE.value,
            "source": write.source,
            "confidence": write.confidence,
            "importance": write.importance,
            "updated_at": datetime.now(UTC).isoformat(),
            **write.attributes,
        }
        for name, value in (
            ("subject", write.subject),
            ("topic", write.topic),
            ("scene", write.scene),
        ):
            if value is not None:
                metadata[name] = value
        if write.expires_at is not None:
            metadata["expires_at"] = write.expires_at.isoformat()
        return metadata


def _payload_hash(payload: dict[str, object]) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _operation_id(
    *,
    user_id: str,
    agent_id: str,
    idempotency_key: str,
    operation: MemoryOperationType,
    payload_hash: str,
) -> str:
    raw = "|".join((user_id, agent_id, idempotency_key, operation.value, payload_hash))
    return hashlib.sha256(raw.encode()).hexdigest()
