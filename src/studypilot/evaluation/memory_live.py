from __future__ import annotations

import asyncio
from collections.abc import Sequence
from uuid import uuid4

from studypilot.evaluation.memory import MemoryEvaluationTarget
from studypilot.learning.factory import LiveLearningRuntime
from studypilot.learning.schemas import LearningRequest, LearningResponse
from studypilot.memory.schemas import MemoryHit, PendingMemoryCandidate


class LiveMemoryEvaluationTarget(MemoryEvaluationTarget):
    """Temporary-user adapter over the real Learning Agent runtime."""

    def __init__(self, runtime: LiveLearningRuntime) -> None:
        self._runtime = runtime

    async def create_user(self) -> str:
        return await asyncio.to_thread(self._runtime.identity_repository.create_user)

    async def invoke(self, request: LearningRequest) -> LearningResponse:
        return await self._runtime.agent.ainvoke(request)

    async def list_memories(self, *, user_id: str) -> list[MemoryHit]:
        return await self._runtime.memory_service.list_memories(user_id=user_id)

    async def pending_candidates(self, *, user_id: str) -> list[PendingMemoryCandidate]:
        return await self._runtime.memory_service.pending_candidates(user_id=user_id)

    async def cleanup(self, *, user_ids: Sequence[str], run_ids: Sequence[str]) -> list[str]:
        errors: list[str] = []
        users_with_memory_failures: set[str] = set()
        for user_id in dict.fromkeys(user_ids):
            try:
                memories = await self._runtime.memory_service.list_memories(
                    user_id=user_id,
                    include_inactive=True,
                )
            except Exception as error:
                errors.append(f"list:{user_id}:{type(error).__name__}")
                users_with_memory_failures.add(user_id)
                continue
            for memory in memories:
                try:
                    await self._runtime.memory_service.delete(
                        memory.memory_id,
                        user_id=user_id,
                        idempotency_key=f"memory-eval-cleanup:{uuid4()}",
                    )
                except Exception as error:
                    errors.append(f"memory:{memory.memory_id}:{type(error).__name__}")
                    users_with_memory_failures.add(user_id)
        for run_id in dict.fromkeys(run_ids):
            try:
                await self._runtime.checkpointer.adelete_thread(run_id)
            except Exception as error:
                errors.append(f"checkpoint:{run_id}:{type(error).__name__}")
        for user_id in dict.fromkeys(user_ids):
            if user_id in users_with_memory_failures:
                continue
            try:
                await asyncio.to_thread(self._runtime.identity_repository.delete_user, user_id)
            except Exception as error:
                errors.append(f"user:{user_id}:{type(error).__name__}")
        return errors
