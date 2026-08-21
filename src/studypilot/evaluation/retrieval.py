from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from studypilot.retrieval.types import RetrievedChunk


@dataclass(frozen=True)
class EvidenceCase:
    query_id: str
    question: str
    domain: str | None
    primary_subject: str | None


@dataclass(frozen=True)
class Qrel:
    query_id: str
    chunk_id: str
    relevance: int


@dataclass(frozen=True)
class QueryRun:
    query_id: str
    latency_ms: float
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class SystemReport:
    system: str
    query_count: int
    metrics: dict[str, float]
    latency_ms: dict[str, float]
    runs: tuple[QueryRun, ...]


Retriever = Callable[[EvidenceCase, int], Sequence[RetrievedChunk]]


def load_evidence_cases(path: Path) -> list[EvidenceCase]:
    cases: list[EvidenceCase] = []
    for item in _load_jsonl(path):
        domain = item.get("domain")
        subject = item.get("primary_subject")
        if domain is not None and not isinstance(domain, str):
            raise ValueError("evidence-case domain must be a string or null")
        if subject is not None and not isinstance(subject, str):
            raise ValueError("evidence-case primary_subject must be a string or null")
        cases.append(
            EvidenceCase(
                query_id=_required_str(item, "query_id"),
                question=_required_str(item, "question"),
                domain=domain,
                primary_subject=subject,
            )
        )
    return cases


def load_qrels(path: Path) -> list[Qrel]:
    qrels: list[Qrel] = []
    for item in _load_jsonl(path):
        relevance = item.get("relevance")
        if not isinstance(relevance, int):
            raise ValueError("qrel relevance must be an integer")
        qrels.append(
            Qrel(
                query_id=_required_str(item, "query_id"),
                chunk_id=_required_str(item, "chunk_id"),
                relevance=relevance,
            )
        )
    if any(not 0 <= qrel.relevance <= 3 for qrel in qrels):
        raise ValueError("qrel relevance must be between 0 and 3")
    return qrels


def _required_str(item: dict[str, object], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_number} must contain an object")
            items.append(value)
    return items


def evaluate_system(
    system: str,
    cases: Sequence[EvidenceCase],
    qrels: Sequence[Qrel],
    retriever: Retriever,
    *,
    top_k: int = 10,
) -> SystemReport:
    if top_k < 10:
        raise ValueError("evaluation top_k must be at least 10")
    relevance = _relevance_by_query(qrels)
    missing = [case.query_id for case in cases if case.query_id not in relevance]
    if missing:
        raise ValueError(f"queries are missing qrels: {', '.join(sorted(missing))}")

    runs: list[QueryRun] = []
    per_query: list[dict[str, float]] = []
    for case in cases:
        started = perf_counter()
        results = retriever(case, top_k)
        latency_ms = (perf_counter() - started) * 1000
        chunk_ids = tuple(result.chunk_id for result in results)
        runs.append(QueryRun(case.query_id, latency_ms, chunk_ids))
        per_query.append(_query_metrics(chunk_ids, relevance[case.query_id]))

    metric_names = sorted(per_query[0]) if per_query else []
    metrics = {name: mean(row[name] for row in per_query) for name in metric_names}
    latencies = sorted(run.latency_ms for run in runs)
    return SystemReport(
        system=system,
        query_count=len(cases),
        metrics=metrics,
        latency_ms={
            "mean": mean(latencies) if latencies else 0.0,
            "p50": median(latencies) if latencies else 0.0,
            "p95": _percentile(latencies, 0.95),
        },
        runs=tuple(runs),
    )


def _relevance_by_query(qrels: Sequence[Qrel]) -> dict[str, dict[str, int]]:
    relevance: dict[str, dict[str, int]] = {}
    for qrel in qrels:
        relevance.setdefault(qrel.query_id, {})[qrel.chunk_id] = qrel.relevance
    return relevance


def _query_metrics(retrieved: Sequence[str], relevance: dict[str, int]) -> dict[str, float]:
    relevant = {chunk_id for chunk_id, grade in relevance.items() if grade > 0}
    if not relevant:
        raise ValueError("answerable retrieval cases must have at least one positive qrel")
    metrics: dict[str, float] = {}
    for cutoff in (1, 3, 5, 10):
        prefix = retrieved[:cutoff]
        found = sum(chunk_id in relevant for chunk_id in prefix)
        metrics[f"recall@{cutoff}"] = found / len(relevant)
    top_five = retrieved[:5]
    metrics["precision@5"] = sum(chunk_id in relevant for chunk_id in top_five) / 5
    first_relevant_rank = next(
        (rank for rank, chunk_id in enumerate(retrieved[:10], start=1) if chunk_id in relevant),
        None,
    )
    metrics["mrr@10"] = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
    metrics["ndcg@10"] = _ndcg_at_10(retrieved, relevance)
    return metrics


def _ndcg_at_10(retrieved: Sequence[str], relevance: dict[str, int]) -> float:
    grades = [relevance.get(chunk_id, 0) for chunk_id in retrieved[:10]]
    dcg = _dcg(grades)
    ideal = sorted(relevance.values(), reverse=True)[:10]
    idcg = _dcg(ideal)
    return 0.0 if idcg == 0 else dcg / idcg


def _dcg(grades: Iterable[int]) -> float:
    return float(
        sum((2.0**grade - 1.0) / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))
    )


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    position = (len(values) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def write_reports(path: Path, reports: Sequence[SystemReport]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(report) for report in reports], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
