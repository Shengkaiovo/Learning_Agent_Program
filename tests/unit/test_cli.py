from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from studypilot.cli import _json_default, app
from studypilot.config import Settings
from studypilot.health import HealthStatus, ServiceHealth
from studypilot.rag.schemas import Citation, RAGResult, RAGStatus, TemporalStatus

runner = CliRunner()


def test_json_default_serializes_datetime_as_iso8601() -> None:
    timestamp = datetime(2026, 8, 20, 12, 30, tzinfo=UTC)

    assert _json_default(timestamp) == "2026-08-20T12:30:00+00:00"


def _settings() -> Settings:
    return Settings(
        database_url=SecretStr("postgresql+psycopg://user:password@localhost/db"),
        milvus_uri="http://localhost:19530",
    )


def test_health_json_success(monkeypatch: pytest.MonkeyPatch) -> None:
    results = [
        ServiceHealth(
            service="postgresql",
            status=HealthStatus.OK,
            latency_ms=1.25,
            detail="reachable",
        ),
        ServiceHealth(
            service="milvus",
            status=HealthStatus.OK,
            latency_ms=2.5,
            detail="reachable",
        ),
    ]
    monkeypatch.setattr("studypilot.cli._load_settings_or_exit", _settings)
    monkeypatch.setattr("studypilot.cli.run_health_checks", lambda _settings: results)

    response = runner.invoke(app, ["health", "--json"])

    assert response.exit_code == 0
    assert json.loads(response.stdout)["status"] == "ok"


def test_health_failure_uses_nonzero_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    results = [
        ServiceHealth(
            service="postgresql",
            status=HealthStatus.ERROR,
            latency_ms=1,
            detail="connection failed (RuntimeError)",
        )
    ]
    monkeypatch.setattr("studypilot.cli._load_settings_or_exit", _settings)
    monkeypatch.setattr("studypilot.cli.run_health_checks", lambda _settings: results)

    response = runner.invoke(app, ["health"])

    assert response.exit_code == 1
    assert "postgresql: error" in response.stdout


def test_memory_commands_are_registered_from_submodule() -> None:
    response = runner.invoke(app, ["memory", "--help"])

    assert response.exit_code == 0
    assert "search" in response.stdout
    assert "cleanup" in response.stdout


def test_rag_stability_command_exposes_bounded_repetitions() -> None:
    response = runner.invoke(app, ["eval", "rag-stability", "--help"])

    assert response.exit_code == 0
    assert "--repetitions" in response.stdout
    assert "Independent runs per frozen" in response.stdout


class _FakeEngine:
    def __init__(self) -> None:
        self.disposed = False

    def dispose(self) -> None:
        self.disposed = True


class _FakeRAGAgent:
    def invoke(self, _request: object) -> RAGResult:
        return RAGResult(
            status=RAGStatus.GROUNDED,
            answer="Bagging can reduce prediction variance. [C1]",
            citations=[
                Citation(
                    alias="C1",
                    chunk_id="chunk-1",
                    document_id="document-1",
                    title="Ensemble Methods",
                    section_path=["Bagging"],
                )
            ],
            temporal_status=TemporalStatus.NOT_APPLICABLE,
            freshness_notes=["The question is time-independent."],
            original_query="Why does bagging reduce variance?",
            final_query="Why does bagging reduce variance?",
            used_queries=["Why does bagging reduce variance?"],
            retrieval_attempts=1,
            answer_attempts=1,
            missing_information=[],
            error_code=None,
        )


def test_rag_ask_json_returns_validated_result(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _FakeEngine()

    @contextmanager
    def managed_engine(_settings: Settings) -> Iterator[_FakeEngine]:
        try:
            yield engine
        finally:
            engine.dispose()

    monkeypatch.setattr("studypilot.cli._load_settings_or_exit", _settings)
    monkeypatch.setattr("studypilot.cli.managed_db_engine", managed_engine)
    monkeypatch.setattr(
        "studypilot.cli.build_live_rag_agent",
        lambda _settings, _engine: _FakeRAGAgent(),
    )

    response = runner.invoke(
        app,
        ["rag", "ask", "Why does bagging reduce variance?", "--json"],
    )

    assert response.exit_code == 0
    payload = json.loads(response.stdout)
    assert payload["status"] == "grounded"
    assert payload["citations"][0]["chunk_id"] == "chunk-1"
    assert engine.disposed is True


def test_rag_ask_rejects_unknown_subject_before_opening_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("studypilot.cli._load_settings_or_exit", _settings)

    response = runner.invoke(
        app,
        ["rag", "ask", "Explain variance.", "--subject", "history"],
    )

    assert response.exit_code == 2
    assert "Invalid RAG request" in response.stderr
