from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from time import perf_counter
from typing import Any, Protocol

from pydantic import BaseModel
from pymilvus import MilvusClient  # type: ignore[import-untyped]
from sqlalchemy import Engine, create_engine, text

from studypilot.config import Settings


class HealthStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class ServiceHealth(BaseModel):
    """Safe, serializable result for one infrastructure dependency."""

    service: str
    status: HealthStatus
    latency_ms: float
    detail: str


class MilvusHealthClient(Protocol):
    def list_collections(self, *, timeout: float) -> list[str]: ...

    def close(self) -> None: ...


EngineFactory = Callable[..., Engine]
MilvusFactory = Callable[..., MilvusHealthClient]


def _result(
    service: str,
    started_at: float,
    status: HealthStatus,
    detail: str,
) -> ServiceHealth:
    return ServiceHealth(
        service=service,
        status=status,
        latency_ms=round((perf_counter() - started_at) * 1000, 2),
        detail=detail,
    )


def _safe_failure_detail(error: Exception) -> str:
    """Describe a failure without exposing URLs, usernames, or passwords."""
    return f"connection failed ({type(error).__name__})"


def check_postgres(
    settings: Settings,
    *,
    engine_factory: EngineFactory = create_engine,
) -> ServiceHealth:
    """Check PostgreSQL with a bounded, read-only query."""
    started_at = perf_counter()
    engine: Engine | None = None
    try:
        engine = engine_factory(
            settings.database_url.get_secret_value(),
            connect_args={"connect_timeout": max(1, int(settings.health_timeout_seconds))},
            pool_pre_ping=True,
        )
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return _result("postgresql", started_at, HealthStatus.OK, "reachable")
    except Exception as error:  # Dependency errors vary by driver and operating system.
        return _result(
            "postgresql",
            started_at,
            HealthStatus.ERROR,
            _safe_failure_detail(error),
        )
    finally:
        if engine is not None:
            engine.dispose()


def check_milvus(
    settings: Settings,
    *,
    client_factory: MilvusFactory = MilvusClient,
) -> ServiceHealth:
    """Check Milvus by listing collections with a bounded timeout."""
    started_at = perf_counter()
    client: MilvusHealthClient | None = None
    try:
        client = client_factory(uri=settings.milvus_uri, timeout=settings.health_timeout_seconds)
        client.list_collections(timeout=settings.health_timeout_seconds)
        return _result("milvus", started_at, HealthStatus.OK, "reachable")
    except Exception as error:  # The SDK exposes several transport exception types.
        return _result("milvus", started_at, HealthStatus.ERROR, _safe_failure_detail(error))
    finally:
        if client is not None:
            client.close()


def run_health_checks(settings: Settings) -> Sequence[ServiceHealth]:
    """Run all stage 0 dependency checks in a stable display order."""
    return (check_postgres(settings), check_milvus(settings))


def health_is_ok(results: Sequence[ServiceHealth]) -> bool:
    return all(result.status is HealthStatus.OK for result in results)


def health_payload(results: Sequence[ServiceHealth]) -> dict[str, Any]:
    return {
        "status": "ok" if health_is_ok(results) else "error",
        "services": [result.model_dump(mode="json") for result in results],
    }
