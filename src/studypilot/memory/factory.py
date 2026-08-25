from __future__ import annotations

from sqlalchemy import Engine

from studypilot.config import Settings
from studypilot.memory.backend import build_mem0_backend
from studypilot.memory.repository import PostgresMemoryRepository
from studypilot.memory.service import MemoryService


def build_live_memory_service(settings: Settings, engine: Engine) -> MemoryService:
    return MemoryService(
        settings=settings,
        backend=build_mem0_backend(settings),
        repository=PostgresMemoryRepository(engine),
    )
