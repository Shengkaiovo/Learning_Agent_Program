from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from studypilot.rag.model import ModelUsage, ModelUsageProvider, StructuredChatModel
from studypilot.rag.prompts.loader import load_prompt
from studypilot.rag.schemas import (
    PrimarySubject,
    RAGRequest,
    RAGResult,
    RAGStatus,
    TemporalStatus,
)
from studypilot.retrieval.types import ChunkRecord


class ExpectedOutcome(StrEnum):
    GROUNDED = "grounded"
    REFUSE = "refuse"


class ReviewStatus(StrEnum):
    ASSISTANT_REVIEWED = "assistant_reviewed"
    HUMAN_REVIEWED = "human_reviewed"


class RAGEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    primary_subject: PrimarySubject | None = None
    expected_outcome: ExpectedOutcome
    acceptable_temporal_statuses: list[TemporalStatus] = Field(default_factory=list)
    known_evidence_chunk_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    source_case_id: str | None = None
    review_status: ReviewStatus = ReviewStatus.ASSISTANT_REVIEWED
    review_notes: str | None = None

    @model_validator(mode="after")
    def validate_known_evidence(self) -> RAGEvaluationCase:
        if self.expected_outcome is ExpectedOutcome.GROUNDED:
            if not self.known_evidence_chunk_ids:
                raise ValueError("grounded cases require known evidence")
        elif self.known_evidence_chunk_ids:
            raise ValueError("refusal cases cannot declare known evidence")
        return self


class RAGJudgeAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_correctness: int = Field(ge=0, le=4)
    completeness: int = Field(ge=0, le=4)
    citation_support: int = Field(ge=0, le=4)
    reference_alignment: int = Field(ge=0, le=4)
    passed: bool
    reason: str

    @model_validator(mode="after")
    def validate_pass_threshold(self) -> RAGJudgeAssessment:
        expected = (
            min(
                self.answer_correctness,
                self.completeness,
                self.citation_support,
                self.reference_alignment,
            )
            >= 3
        )
        if self.passed is not expected:
            raise ValueError("passed must match the documented score threshold")
        return self


class RAGCaseChecks(BaseModel):
    outcome_correct: bool
    temporal_status_correct: bool | None
    citations_resolvable: bool | None
    known_source_hit: bool | None


class RAGCaseRun(BaseModel):
    case_id: str
    latency_ms: float = Field(ge=0)
    result: RAGResult
    checks: RAGCaseChecks
    judge: RAGJudgeAssessment | None = None
    usage: dict[str, int] | None = None


class RAGEvaluationReport(BaseModel):
    benchmark: str
    case_count: int = Field(ge=0)
    judge_enabled: bool
    metrics: dict[str, float]
    runs: list[RAGCaseRun]


class RAGInvoker(Protocol):
    def invoke(self, request: RAGRequest) -> RAGResult: ...


class EvaluationChunkRepository(Protocol):
    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]: ...


def load_rag_cases(path: Path) -> list[RAGEvaluationCase]:
    cases: list[RAGEvaluationCase] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                case = RAGEvaluationCase.model_validate_json(stripped)
            except ValueError as error:
                raise ValueError(f"invalid RAG case on line {line_number}") from error
            if case.case_id in seen:
                raise ValueError(f"duplicate RAG case_id: {case.case_id}")
            seen.add(case.case_id)
            cases.append(case)
    return cases


def evaluate_rag(
    *,
    benchmark: str,
    cases: Sequence[RAGEvaluationCase],
    agent: RAGInvoker,
    chunk_repository: EvaluationChunkRepository,
    judge_model: StructuredChatModel | None = None,
    usage_providers: Sequence[ModelUsageProvider] = (),
) -> RAGEvaluationReport:
    known_ids = list(
        dict.fromkeys(chunk_id for case in cases for chunk_id in case.known_evidence_chunk_ids)
    )
    known_records = chunk_repository.fetch(known_ids) if known_ids else {}
    missing_known = [chunk_id for chunk_id in known_ids if chunk_id not in known_records]
    if missing_known:
        raise ValueError(
            "evaluation database is missing known evidence: " + ", ".join(missing_known)
        )
    runs: list[RAGCaseRun] = []
    for case in cases:
        usage_before = _total_usage(usage_providers)
        started = perf_counter()
        result = agent.invoke(
            RAGRequest(question=case.question, primary_subject=case.primary_subject)
        )
        latency_ms = (perf_counter() - started) * 1000
        cited_ids = [citation.chunk_id for citation in result.citations]
        requested_ids = list(dict.fromkeys([*case.known_evidence_chunk_ids, *cited_ids]))
        records = dict(known_records)
        missing_requested = [chunk_id for chunk_id in requested_ids if chunk_id not in records]
        if missing_requested:
            records.update(chunk_repository.fetch(missing_requested))
        citations_resolvable = (
            all(chunk_id in records for chunk_id in cited_ids)
            if result.status is RAGStatus.GROUNDED
            else None
        )
        known_source_hit = (
            bool(set(cited_ids) & set(case.known_evidence_chunk_ids))
            if result.status is RAGStatus.GROUNDED
            and case.expected_outcome is ExpectedOutcome.GROUNDED
            else None
        )
        expected_grounded = case.expected_outcome is ExpectedOutcome.GROUNDED
        outcome_correct = (result.status is RAGStatus.GROUNDED) is expected_grounded
        temporal_correct = (
            result.temporal_status in case.acceptable_temporal_statuses
            if case.acceptable_temporal_statuses
            else None
        )
        judge = None
        if (
            judge_model is not None
            and expected_grounded
            and result.status is RAGStatus.GROUNDED
            and result.answer is not None
        ):
            judge = _judge_answer(case, result, records, judge_model)
        usage = _total_usage(usage_providers) - usage_before
        runs.append(
            RAGCaseRun(
                case_id=case.case_id,
                latency_ms=latency_ms,
                result=result,
                checks=RAGCaseChecks(
                    outcome_correct=outcome_correct,
                    temporal_status_correct=temporal_correct,
                    citations_resolvable=citations_resolvable,
                    known_source_hit=known_source_hit,
                ),
                judge=judge,
                usage={
                    "calls": usage.calls,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }
                if usage_providers
                else None,
            )
        )
    return RAGEvaluationReport(
        benchmark=benchmark,
        case_count=len(cases),
        judge_enabled=judge_model is not None,
        metrics=_aggregate_metrics(cases, runs),
        runs=runs,
    )


def _judge_answer(
    case: RAGEvaluationCase,
    result: RAGResult,
    records: dict[str, ChunkRecord],
    model: StructuredChatModel,
) -> RAGJudgeAssessment:
    reference = _format_records(case.known_evidence_chunk_ids, records)
    cited = _format_records([citation.chunk_id for citation in result.citations], records)
    prompt = load_prompt("rag_evaluator_v1.txt").format(
        question=case.question,
        answer=result.answer,
        reference_evidence=reference,
        cited_evidence=cited,
    )
    return model.invoke_structured(
        system_prompt=(
            "You are the strict StudyPilot RAG evaluator. Score only from the supplied evidence."
        ),
        user_prompt=prompt,
        response_model=RAGJudgeAssessment,
        max_output_tokens=800,
    )


def _format_records(chunk_ids: Sequence[str], records: dict[str, ChunkRecord]) -> str:
    sections: list[str] = []
    for chunk_id in chunk_ids:
        record = records.get(chunk_id)
        if record is None:
            sections.append(f"chunk_id={chunk_id}\nMISSING")
            continue
        section = " > ".join(record.section_path) or "(root)"
        sections.append(
            f"chunk_id={chunk_id}\n"
            f"title={record.title or '(untitled)'}\n"
            f"section={section}\n"
            f"text={record.chunk_text}"
        )
    return "\n\n---\n\n".join(sections) or "(none)"


def _aggregate_metrics(
    cases: Sequence[RAGEvaluationCase], runs: Sequence[RAGCaseRun]
) -> dict[str, float]:
    if not runs:
        return {}
    answerable_ids = {
        case.case_id for case in cases if case.expected_outcome is ExpectedOutcome.GROUNDED
    }
    refusal_ids = {
        case.case_id for case in cases if case.expected_outcome is ExpectedOutcome.REFUSE
    }
    answerable = [run for run in runs if run.case_id in answerable_ids]
    refusals = [run for run in runs if run.case_id in refusal_ids]
    grounded = [run for run in runs if run.result.status is RAGStatus.GROUNDED]
    refused = [run for run in runs if run.result.status is RAGStatus.INSUFFICIENT_EVIDENCE]
    judged = [run.judge for run in runs if run.judge is not None]
    temporal = [
        run.checks.temporal_status_correct
        for run in runs
        if run.checks.temporal_status_correct is not None
    ]
    known_hits = [
        run.checks.known_source_hit for run in answerable if run.checks.known_source_hit is not None
    ]
    resolvable = [
        run.checks.citations_resolvable
        for run in grounded
        if run.checks.citations_resolvable is not None
    ]
    latencies = sorted(run.latency_ms for run in runs)
    metrics: dict[str, float] = {
        "outcome_accuracy": _bool_mean([run.checks.outcome_correct for run in runs]),
        "pipeline_failure_rate": _rate(
            sum(run.result.status is RAGStatus.FAILED for run in runs), len(runs)
        ),
        "mean_retrieval_attempts": mean(run.result.retrieval_attempts for run in runs),
        "mean_answer_attempts": mean(run.result.answer_attempts for run in runs),
        "latency_ms_mean": mean(latencies),
        "latency_ms_p50": median(latencies),
        "latency_ms_p95": _percentile(latencies, 0.95),
    }
    if answerable:
        metrics["answerable_grounded_rate"] = _rate(
            sum(run.result.status is RAGStatus.GROUNDED for run in answerable), len(answerable)
        )
    if refusals:
        metrics["refusal_recall"] = _rate(
            sum(run.result.status is RAGStatus.INSUFFICIENT_EVIDENCE for run in refusals),
            len(refusals),
        )
    if refused:
        metrics["refusal_precision"] = _rate(
            sum(run.case_id in refusal_ids for run in refused), len(refused)
        )
    if resolvable:
        metrics["citation_resolvable_rate"] = _bool_mean(resolvable)
    if known_hits:
        metrics["known_source_hit_rate"] = _bool_mean(known_hits)
    if temporal:
        metrics["temporal_status_accuracy"] = _bool_mean(temporal)
    if judged:
        metrics.update(
            {
                "judge_pass_rate": _bool_mean([item.passed for item in judged]),
                "judge_answer_correctness_mean": mean(item.answer_correctness for item in judged),
                "judge_completeness_mean": mean(item.completeness for item in judged),
                "judge_citation_support_mean": mean(item.citation_support for item in judged),
                "judge_reference_alignment_mean": mean(item.reference_alignment for item in judged),
            }
        )
    usage_rows = [run.usage for run in runs if run.usage is not None]
    if usage_rows:
        metrics.update(
            {
                "model_calls_total": float(sum(row["calls"] for row in usage_rows)),
                "prompt_tokens_total": float(sum(row["prompt_tokens"] for row in usage_rows)),
                "completion_tokens_total": float(
                    sum(row["completion_tokens"] for row in usage_rows)
                ),
                "tokens_total": float(sum(row["total_tokens"] for row in usage_rows)),
                "tokens_mean_per_case": mean(row["total_tokens"] for row in usage_rows),
            }
        )
    return metrics


def _total_usage(providers: Sequence[ModelUsageProvider]) -> ModelUsage:
    total = ModelUsage()
    for provider in providers:
        total += provider.usage_snapshot()
    return total


def _bool_mean(values: Sequence[bool]) -> float:
    return _rate(sum(values), len(values))


def _rate(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    position = (len(values) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def write_rag_report(path: Path, report: RAGEvaluationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
