from __future__ import annotations

from studypilot.execution.schemas import LearningSessionView

_MAX_RAG_QUERY_CHARACTERS = 4000


def build_study_query(session: LearningSessionView, question: str) -> str:
    """Build a self-contained natural-language query for the textbook RAG."""

    normalized = _clip(" ".join(question.split()), 1800)
    parts = [
        f"我正在学习“{_clip(session.item_title, 300)}”。",
        f"本节学习目标是: {_clip(session.learning_objective, 800)}。",
        f"计划提供的教材检索方向是: {_clip(session.resource_query, 500)}。",
    ]
    if session.goal_background:
        parts.append(f"学习者已说明的背景是: {_clip(session.goal_background, 400)}。")
    parts.append(f"请基于教材证据回答这个具体问题: {normalized}")
    query = "".join(parts)
    return query[:_MAX_RAG_QUERY_CHARACTERS]


def _clip(value: str, limit: int) -> str:
    return value if len(value) <= limit else f"{value[: limit - 1]}…"
