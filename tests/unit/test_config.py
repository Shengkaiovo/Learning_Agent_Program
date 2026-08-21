from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from studypilot.config import Settings


def test_settings_load_valid_values() -> None:
    settings = Settings(
        database_url=SecretStr("postgresql+psycopg://user:password@localhost:5432/studypilot"),
        milvus_uri="http://localhost:19530/",
        health_timeout_seconds=2,
    )

    assert settings.database_url.get_secret_value().startswith("postgresql+psycopg://")
    assert settings.milvus_uri == "http://localhost:19530"
    assert "password" not in repr(settings)
    assert settings.llm_model == "qwen3.7-plus-2026-05-26"
    assert settings.llm_enable_thinking is False


def test_settings_load_official_dashscope_key_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "secret-test-key")

    settings = Settings(
        database_url=SecretStr("postgresql+psycopg://user:password@localhost/db"),
        milvus_uri="data/milvus/test.db",
    )

    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "secret-test-key"
    assert "secret-test-key" not in repr(settings)


def test_settings_reject_missing_required_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("STUDYPILOT_DATABASE_URL", raising=False)
    monkeypatch.delenv("STUDYPILOT_MILVUS_URI", raising=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


@pytest.mark.parametrize("timeout", [0, -1, 31])
def test_settings_reject_invalid_timeout(timeout: float) -> None:
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("postgresql+psycopg://user:password@localhost/studypilot"),
            milvus_uri="http://localhost:19530",
            health_timeout_seconds=timeout,
        )
