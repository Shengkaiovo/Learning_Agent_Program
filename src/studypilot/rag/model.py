from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast

from openai import OpenAI
from pydantic import BaseModel

from studypilot.config import Settings

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


@dataclass(frozen=True)
class ModelUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: ModelUsage) -> ModelUsage:
        return ModelUsage(
            calls=self.calls + other.calls,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )

    def __sub__(self, other: ModelUsage) -> ModelUsage:
        return ModelUsage(
            calls=self.calls - other.calls,
            prompt_tokens=self.prompt_tokens - other.prompt_tokens,
            completion_tokens=self.completion_tokens - other.completion_tokens,
            total_tokens=self.total_tokens - other.total_tokens,
        )


class ModelUsageProvider(Protocol):
    def usage_snapshot(self) -> ModelUsage: ...


class StructuredChatModel(Protocol):
    """Small provider-neutral model surface required by the RAG graph."""

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredOutput],
        max_output_tokens: int,
    ) -> StructuredOutput: ...


class QwenOpenAICompatibleModel:
    """Alibaba Model Studio Qwen client using the OpenAI-compatible endpoint."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: OpenAI | None = None,
    ) -> None:
        if settings.llm_api_key is None:
            raise ValueError("DASHSCOPE_API_KEY is required for live Qwen calls")
        self._model = settings.llm_model
        self._enable_thinking = settings.llm_enable_thinking
        self._usage = ModelUsage()
        self._client = client or OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredOutput],
        max_output_tokens: int,
    ) -> StructuredOutput:
        schema_name = response_model.__name__
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": response_model.model_json_schema(),
            },
        }
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_completion_tokens=max_output_tokens,
            response_format=cast(Any, response_format),
            extra_body={"enable_thinking": self._enable_thinking},
        )
        usage = response.usage
        if usage is not None:
            self._usage += ModelUsage(
                calls=1,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
        else:
            self._usage += ModelUsage(calls=1)
        content = response.choices[0].message.content
        if not content:
            raise ValueError(f"Qwen returned empty output for {schema_name}")
        try:
            return response_model.model_validate_json(content)
        except ValueError as error:
            preview = json.dumps(content[:200], ensure_ascii=False)
            raise ValueError(f"Qwen returned invalid {schema_name}: {preview}") from error

    def usage_snapshot(self) -> ModelUsage:
        return self._usage
