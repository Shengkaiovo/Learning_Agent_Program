from __future__ import annotations

from typing import Any, cast

from pydantic import SecretStr
from sqlalchemy import Engine

from studypilot.config import Settings
from studypilot.health import (
    HealthStatus,
    check_milvus,
    check_postgres,
    health_is_ok,
    health_payload,
)


def _settings() -> Settings:
    return Settings(
        database_url=SecretStr("postgresql+psycopg://private:very-secret@db.example/studypilot"),
        milvus_uri="http://milvus.example:19530",
        health_timeout_seconds=1,
    )


class FakeConnection:
    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, _statement: object) -> None:
        return None


class FakeEngine:
    disposed = False

    def connect(self) -> FakeConnection:
        return FakeConnection()

    def dispose(self) -> None:
        self.disposed = True


class FakeMilvusClient:
    closed = False

    def __init__(self, **_kwargs: object) -> None:
        pass

    def list_collections(self, *, timeout: float) -> list[str]:
        assert timeout == 1
        return []

    def close(self) -> None:
        self.closed = True


def test_postgres_success_disposes_engine() -> None:
    engine = FakeEngine()

    def factory(*_args: object, **_kwargs: object) -> Engine:
        return cast(Engine, engine)

    result = check_postgres(_settings(), engine_factory=factory)

    assert result.status is HealthStatus.OK
    assert engine.disposed is True


def test_postgres_failure_redacts_connection_information() -> None:
    def factory(*_args: object, **_kwargs: object) -> Engine:
        raise RuntimeError("postgresql://private:very-secret@db.example")

    result = check_postgres(_settings(), engine_factory=factory)

    assert result.status is HealthStatus.ERROR
    assert "very-secret" not in result.detail
    assert "db.example" not in result.detail
    assert "RuntimeError" in result.detail


def test_milvus_success_closes_client() -> None:
    client = FakeMilvusClient()

    def factory(**_kwargs: Any) -> FakeMilvusClient:
        return client

    result = check_milvus(_settings(), client_factory=factory)

    assert result.status is HealthStatus.OK
    assert client.closed is True


def test_milvus_failure_is_safe() -> None:
    def factory(**_kwargs: Any) -> FakeMilvusClient:
        raise RuntimeError("http://milvus.example:19530?token=secret")

    result = check_milvus(_settings(), client_factory=factory)

    assert result.status is HealthStatus.ERROR
    assert "secret" not in result.detail
    assert "milvus.example" not in result.detail


def test_health_payload_reports_aggregate_status() -> None:
    result = check_milvus(_settings(), client_factory=FakeMilvusClient)

    assert health_is_ok([result]) is True
    assert health_payload([result])["status"] == "ok"
