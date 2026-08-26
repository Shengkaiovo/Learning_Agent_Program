from __future__ import annotations

from studypilot.resources import load_package_text


def load_prompt(name: str) -> str:
    return load_package_text("studypilot.rag.prompts", name, suffix=".txt")
