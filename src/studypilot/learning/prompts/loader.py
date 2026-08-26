from __future__ import annotations

from studypilot.resources import load_package_text


def load_learning_prompt(name: str) -> str:
    return load_package_text("studypilot.learning.prompts", name, suffix=".txt")
