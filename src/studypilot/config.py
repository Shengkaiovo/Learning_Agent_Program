from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated infrastructure configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="STUDYPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: SecretStr
    milvus_uri: str
    health_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    llm_provider: str = "aliyun_model_studio"
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DASHSCOPE_API_KEY", "STUDYPILOT_LLM_API_KEY"),
    )
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen3.7-plus-2026-05-26"
    llm_enable_thinking: bool = False
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr) -> SecretStr:
        raw_value = value.get_secret_value()
        if not raw_value.startswith(("postgresql://", "postgresql+psycopg://")):
            raise ValueError("database_url must use PostgreSQL with Psycopg")
        return value

    @field_validator("milvus_uri")
    @classmethod
    def validate_milvus_uri(cls, value: str) -> str:
        if value.startswith(("http://", "https://")):
            return value.rstrip("/")
        path = Path(value).expanduser()
        if path.suffix != ".db":
            raise ValueError("milvus_uri must be an HTTP(S) URI or a local .db file")
        return str(path)

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        if value != "aliyun_model_studio":
            raise ValueError("llm_provider must be aliyun_model_studio")
        return value

    @field_validator("llm_base_url")
    @classmethod
    def validate_llm_base_url(cls, value: str) -> str:
        normalized = value.rstrip("/")
        if not normalized.startswith("https://"):
            raise ValueError("llm_base_url must use HTTPS")
        return normalized

    @field_validator("llm_model")
    @classmethod
    def validate_llm_model(cls, value: str) -> str:
        if not value.startswith("qwen3.7-plus"):
            raise ValueError("llm_model must be a qwen3.7-plus model ID")
        return value


@lru_cache
def get_settings() -> Settings:
    """Return one immutable-by-convention settings instance per process."""
    return Settings()  # type: ignore[call-arg]
