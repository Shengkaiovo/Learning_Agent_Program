from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta

from studypilot.planning.catalog import ConceptCatalog
from studypilot.planning.schemas import ScheduledConcept

LEVEL_MULTIPLIERS = {0: 1.0, 1: 1.0, 2: 0.75, 3: 0.5, 4: 0.2}


class InfeasiblePlanError(ValueError):
    """Raised when the requested deadline cannot hold the deterministic plan."""


def topological_concepts(catalog: ConceptCatalog) -> list[str]:
    ids = {concept.concept_id for concept in catalog.concepts}
    incoming = {concept_id: 0 for concept_id in ids}
    children: dict[str, list[str]] = defaultdict(list)
    for edge in catalog.edges:
        if edge.relation_type != "prerequisite":
            continue
        if edge.parent_concept_id not in ids or edge.child_concept_id not in ids:
            raise ValueError("catalog edge references an unknown concept")
        children[edge.parent_concept_id].append(edge.child_concept_id)
        incoming[edge.child_concept_id] += 1
    catalog_order = [concept.concept_id for concept in catalog.concepts]
    ready = [concept_id for concept_id in catalog_order if incoming[concept_id] == 0]
    ordered: list[str] = []
    while ready:
        concept_id = ready.pop(0)
        ordered.append(concept_id)
        for child in children[concept_id]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
                ready.sort(key=catalog_order.index)
    if len(ordered) != len(ids):
        raise ValueError("catalog prerequisite graph contains a cycle")
    return ordered


def build_schedule(
    catalog: ConceptCatalog,
    *,
    levels: dict[str, int],
    start_date: date,
    deadline: date,
    weekly_minutes: int,
    buffer_ratio: float = 0.1,
) -> list[ScheduledConcept]:
    if deadline < start_date:
        raise InfeasiblePlanError("deadline must not be before the plan start date")
    if weekly_minutes <= 0:
        raise ValueError("weekly_minutes must be positive")
    by_id = {concept.concept_id: concept for concept in catalog.concepts}
    ordered = topological_concepts(catalog)
    scheduled: list[ScheduledConcept] = []
    consumed = 0
    for sequence, concept_id in enumerate(ordered, start=1):
        concept = by_id[concept_id]
        level = levels.get(concept_id, 0)
        if level not in LEVEL_MULTIPLIERS:
            raise ValueError(f"invalid self-reported level for {concept_id}")
        minutes = max(15, math.ceil(concept.estimated_minutes * LEVEL_MULTIPLIERS[level] / 5) * 5)
        scheduled_date = start_date + timedelta(days=(consumed * 7) // weekly_minutes)
        scheduled.append(
            ScheduledConcept(
                concept_id=concept_id,
                sequence=sequence,
                title=concept.name,
                estimated_minutes=minutes,
                scheduled_date=scheduled_date,
            )
        )
        consumed += minutes
    required = math.ceil(consumed * (1 + buffer_ratio))
    available_days = (deadline - start_date).days + 1
    available = math.ceil(available_days / 7 * weekly_minutes)
    if required > available:
        weeks = math.ceil(required / weekly_minutes)
        raise InfeasiblePlanError(
            f"计划至少需要约 {required} 分钟(含 {int(buffer_ratio * 100)}% 缓冲), "
            f"当前截止日期仅提供约 {available} 分钟; 建议至少预留 {weeks} 周。"
        )
    return scheduled
