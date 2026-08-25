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
    memory_agent_id: str = Field(
        default="studypilot_learning_agent_v1", min_length=3, max_length=100
    )
    memory_collection_name: str = Field(default="learner_memories", min_length=3, max_length=100)
    memory_history_path: Path = Path("data/memory/mem0_history.db")
    memory_search_top_k: int = Field(default=5, ge=1, le=20)
    memory_search_threshold: float = Field(default=0.1, ge=0, le=1)
    memory_cache_ttl_seconds: int = Field(default=300, ge=0, le=3600)
    memory_cache_max_entries: int = Field(default=512, ge=1, le=10000)
    short_term_max_messages: int = Field(default=12, ge=4, le=100)
    short_term_recent_messages: int = Field(default=6, ge=2, le=50)
    short_term_max_tokens: int = Field(default=6000, ge=1000, le=50000)
    short_term_summary_max_tokens: int = Field(default=1000, ge=200, le=5000)
    learning_agent_timeout_seconds: float = Field(default=600.0, ge=30.0, le=1800.0)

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

    @field_validator("memory_agent_id", "memory_collection_name")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized.replace("_", "").replace("-", "").isalnum():
            raise ValueError(
                "identifier may contain only letters, numbers, underscores, and dashes"
            )
        return normalized


@lru_cache
def get_settings() -> Settings:
    """Return one immutable-by-convention settings instance per process."""
    return Settings()  # type: ignore[call-arg]
