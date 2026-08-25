from __future__ import annotations

from functools import lru_cache
from importlib.resources import files


@lru_cache
def load_learning_prompt(name: str) -> str:
    if not name.endswith(".txt") or "/" in name or "\\" in name:
        raise ValueError("prompt name must be one local .txt filename")
    return files("studypilot.learning.prompts").joinpath(name).read_text(encoding="utf-8").strip()
