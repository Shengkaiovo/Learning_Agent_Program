from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict


class ResolvedIntent(BaseModel):
    """Stable extension point for a later intent-recognition module."""

    model_config = ConfigDict(extra="forbid")

    name: str
    confidence: float


class IntentResolver(Protocol):
    async def resolve(self, message: str) -> ResolvedIntent: ...


class PassthroughIntentResolver:
    """Current no-classification implementation; all requests enter the ReAct loop."""

    async def resolve(self, message: str) -> ResolvedIntent:
        if not message.strip():
            raise ValueError("message must not be blank")
        return ResolvedIntent(name="react", confidence=1.0)
