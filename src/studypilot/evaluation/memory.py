from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from studypilot.learning.schemas import LearningRequest, LearningResponse
from studypilot.memory.schemas import MemoryHit, MemoryType, PendingMemoryCandidate
from studypilot.rag.model import ModelUsage
from studypilot.rag.schemas import PrimarySubject


class ExpectedMemoryOutcome(StrEnum):
    AUTO_SAVE = "auto_save"
    PENDING_CONFIRMATION = "pending_confirmation"
    NO_WRITE = "no_write"


class FollowUpMode(StrEnum):
    NONE = "none"
    SAME_RUN = "same_run"
    CROSS_RUN = "cross_run"


class MemoryReviewStatus(StrEnum):
    ASSISTANT_REVIEWED = "assistant_reviewed"
    HUMAN_REVIEWED = "human_reviewed"


class MemoryEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    first_turn: str = Field(min_length=1, max_length=4000)
    expected_outcome: ExpectedMemoryOutcome
    expected_memory_type: MemoryType | None = None
    expected_content_terms: list[list[str]] = Field(default_factory=list)
    expected_active_count: int = Field(default=0, ge=0, le=3)
    expected_pending_count: int = Field(default=0, ge=0, le=3)
    follow_up_turn: str | None = Field(default=None, max_length=4000)
    follow_up_mode: FollowUpMode = FollowUpMode.NONE
    expected_follow_up_answer_terms: list[list[str]] = Field(default_factory=list)
    repeat_first_turn: bool = False
    check_shadow_user: bool = False
    primary_subject: PrimarySubject | None = None
    rationale: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    review_status: MemoryReviewStatus = MemoryReviewStatus.ASSISTANT_REVIEWED

    @model_validator(mode="after")
    def validate_expectations(self) -> MemoryEvaluationCase:
        if self.expected_outcome is ExpectedMemoryOutcome.AUTO_SAVE:
            if self.expected_memory_type is None or not self.expected_content_terms:
                raise ValueError("auto-save cases require a type and expected content terms")
            if self.expected_active_count < 1:
                raise ValueError("auto-save cases require at least one active memory")
        if self.expected_outcome is ExpectedMemoryOutcome.PENDING_CONFIRMATION:
            if self.expected_memory_type is None or self.expected_pending_count < 1:
                raise ValueError("pending cases require a type and pending candidate")
        if self.expected_outcome is ExpectedMemoryOutcome.NO_WRITE and (
            self.expected_active_count or self.expected_pending_count
        ):
            raise ValueError("no-write cases must expect zero active and pending memories")
        if self.follow_up_mode is FollowUpMode.NONE and self.follow_up_turn is not None:
            raise ValueError("follow-up text requires a non-none follow-up mode")
        if self.follow_up_mode is not FollowUpMode.NONE and self.follow_up_turn is None:
            raise ValueError("follow-up mode requires follow-up text")
        if self.follow_up_turn is not None and not (
            self.expected_content_terms or self.expected_follow_up_answer_terms
        ):
            raise ValueError("follow-up cases require a recall assertion")
        return self


class MemoryCaseChecks(BaseModel):
    active_count_correct: bool
    pending_count_correct: bool
    memory_type_correct: bool | None = None
    content_terms_present: bool | None = None
    follow_up_recall: bool | None = None
    shadow_user_isolated: bool | None = None
    repeated_turn_idempotent: bool | None = None

    def passed(self) -> bool:
        return all(value is not False for value in self.model_dump().values())


class MemoryCaseRun(BaseModel):
    case_id: str
    latency_ms: float = Field(ge=0)
    passed: bool
    checks: MemoryCaseChecks
    active_memories: list[MemoryHit]
    pending_candidates: list[PendingMemoryCandidate]
    first_response: LearningResponse | None = None
    follow_up_response: LearningResponse | None = None
    error_type: str | None = None
    cleanup_errors: list[str] = Field(default_factory=list)


class MemoryEvaluationReport(BaseModel):
    benchmark: str
    evaluator_version: str = "1.1"
    case_count: int = Field(ge=0)
    metrics: dict[str, float]
    usage: ModelUsage | None = None
    runs: list[MemoryCaseRun]


class MemoryEvaluationTarget(Protocol):
    async def create_user(self) -> str: ...

    async def invoke(self, request: LearningRequest) -> LearningResponse: ...

    async def list_memories(self, *, user_id: str) -> list[MemoryHit]: ...

    async def pending_candidates(self, *, user_id: str) -> list[PendingMemoryCandidate]: ...

    async def cleanup(self, *, user_ids: Sequence[str], run_ids: Sequence[str]) -> list[str]: ...


def load_memory_cases(path: Path) -> list[MemoryEvaluationCase]:
    cases: list[MemoryEvaluationCase] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                case = MemoryEvaluationCase.model_validate_json(stripped)
            except ValueError as error:
                raise ValueError(f"invalid memory case on line {line_number}") from error
            if case.case_id in seen:
                raise ValueError(f"duplicate memory case_id: {case.case_id}")
            seen.add(case.case_id)
            cases.append(case)
    return cases


async def evaluate_memory(
    *,
    benchmark: str,
    cases: Sequence[MemoryEvaluationCase],
    target: MemoryEvaluationTarget,
    usage_before: ModelUsage | None = None,
    usage_after: Callable[[], ModelUsage] | None = None,
) -> MemoryEvaluationReport:
    runs: list[MemoryCaseRun] = []
    for case in cases:
        runs.append(await _evaluate_case(case, target))
    usage = None
    if usage_before is not None and usage_after is not None:
        usage = usage_after() - usage_before
    return MemoryEvaluationReport(
        benchmark=benchmark,
        case_count=len(runs),
        metrics=_aggregate_metrics(runs),
        usage=usage,
        runs=runs,
    )


async def _evaluate_case(
    case: MemoryEvaluationCase,
    target: MemoryEvaluationTarget,
) -> MemoryCaseRun:
    user_ids: list[str] = []
    run_ids: list[str] = []
    first_response: LearningResponse | None = None
    follow_up_response: LearningResponse | None = None
    active: list[MemoryHit] = []
    pending: list[PendingMemoryCandidate] = []
    checks = MemoryCaseChecks(active_count_correct=False, pending_count_correct=False)
    error_type: str | None = None
    started = perf_counter()
    try:
        primary_user = await target.create_user()
        user_ids.append(primary_user)
        first_run = str(uuid4())
        run_ids.append(first_run)
        first_response = await target.invoke(
            LearningRequest(
                user_id=primary_user,
                run_id=first_run,
                message=case.first_turn,
                primary_subject=case.primary_subject,
            )
        )
        if case.repeat_first_turn:
            await target.invoke(
                LearningRequest(
                    user_id=primary_user,
                    run_id=first_run,
                    message=case.first_turn,
                    primary_subject=case.primary_subject,
                )
            )
        active = await target.list_memories(user_id=primary_user)
        pending = await target.pending_candidates(user_id=primary_user)
        expected_type = case.expected_memory_type
        type_correct = (
            any(item.memory_type is expected_type for item in active)
            if case.expected_outcome is ExpectedMemoryOutcome.AUTO_SAVE
            else (
                any(item.memory_type is expected_type for item in pending)
                if case.expected_outcome is ExpectedMemoryOutcome.PENDING_CONFIRMATION
                else None
            )
        )
        content_correct = (
            _terms_present(case.expected_content_terms, [item.content for item in active])
            if case.expected_content_terms
            else None
        )
        recall_correct: bool | None = None
        isolation_correct: bool | None = None
        if case.follow_up_turn is not None:
            follow_up_run = (
                first_run if case.follow_up_mode is FollowUpMode.SAME_RUN else str(uuid4())
            )
            if follow_up_run != first_run:
                run_ids.append(follow_up_run)
            follow_up_response = await target.invoke(
                LearningRequest(
                    user_id=primary_user,
                    run_id=follow_up_run,
                    message=case.follow_up_turn,
                    primary_subject=case.primary_subject,
                )
            )
            recall_correct = (
                _terms_present(
                    case.expected_follow_up_answer_terms,
                    [follow_up_response.answer],
                )
                if case.expected_follow_up_answer_terms
                else _terms_present(
                    case.expected_content_terms,
                    [item.content for item in follow_up_response.memory_used],
                )
            )
            if case.check_shadow_user:
                shadow_user = await target.create_user()
                user_ids.append(shadow_user)
                shadow_run = str(uuid4())
                run_ids.append(shadow_run)
                shadow_response = await target.invoke(
                    LearningRequest(
                        user_id=shadow_user,
                        run_id=shadow_run,
                        message=case.follow_up_turn,
                        primary_subject=case.primary_subject,
                    )
                )
                isolation_correct = not shadow_response.memory_used
        checks = MemoryCaseChecks(
            active_count_correct=len(active) == case.expected_active_count,
            pending_count_correct=len(pending) == case.expected_pending_count,
            memory_type_correct=type_correct,
            content_terms_present=content_correct,
            follow_up_recall=recall_correct,
            shadow_user_isolated=isolation_correct,
            repeated_turn_idempotent=(
                len(active) == case.expected_active_count if case.repeat_first_turn else None
            ),
        )
    except Exception as error:
        error_type = type(error).__name__
    cleanup_errors = await target.cleanup(user_ids=user_ids, run_ids=run_ids)
    passed = error_type is None and not cleanup_errors and checks.passed()
    return MemoryCaseRun(
        case_id=case.case_id,
        latency_ms=(perf_counter() - started) * 1000,
        passed=passed,
        checks=checks,
        active_memories=active,
        pending_candidates=pending,
        first_response=first_response,
        follow_up_response=follow_up_response,
        error_type=error_type,
        cleanup_errors=cleanup_errors,
    )


def write_memory_report(path: Path, report: MemoryEvaluationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def merge_memory_reports(
    reports: Sequence[MemoryEvaluationReport],
) -> MemoryEvaluationReport:
    if not reports:
        raise ValueError("at least one memory report is required")
    benchmark = reports[0].benchmark
    evaluator_version = reports[0].evaluator_version
    if any(report.benchmark != benchmark for report in reports):
        raise ValueError("memory reports use different benchmarks")
    if any(report.evaluator_version != evaluator_version for report in reports):
        raise ValueError("memory reports use different evaluator versions")
    runs = [run for report in reports for run in report.runs]
    case_ids = [run.case_id for run in runs]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("memory reports contain duplicate case IDs")
    usage_rows = [report.usage for report in reports if report.usage is not None]
    usage = None
    if usage_rows:
        usage = ModelUsage()
        for row in usage_rows:
            usage += row
    return MemoryEvaluationReport(
        benchmark=benchmark,
        evaluator_version=evaluator_version,
        case_count=len(runs),
        metrics=_aggregate_metrics(runs),
        usage=usage,
        runs=runs,
    )


def _terms_present(term_groups: Sequence[Sequence[str]], texts: Sequence[str]) -> bool:
    if not term_groups:
        return True
    normalized = "\n".join(texts).casefold()
    return all(
        any(term.casefold() in normalized for term in alternatives) for alternatives in term_groups
    )


def _aggregate_metrics(runs: Sequence[MemoryCaseRun]) -> dict[str, float]:
    if not runs:
        return {}
    metrics: dict[str, float] = {
        "case_pass_rate": _rate(sum(run.passed for run in runs), len(runs)),
        "pipeline_failure_rate": _rate(sum(run.error_type is not None for run in runs), len(runs)),
        "cleanup_failure_rate": _rate(sum(bool(run.cleanup_errors) for run in runs), len(runs)),
        "latency_ms_mean": mean(run.latency_ms for run in runs),
        "latency_ms_p50": median(run.latency_ms for run in runs),
    }
    checks = {
        name: [value for run in runs if (value := getattr(run.checks, name)) is not None]
        for name in MemoryCaseChecks.model_fields
    }
    for name, values in checks.items():
        if values:
            metrics[f"{name}_rate"] = _rate(sum(values), len(values))
    return metrics


def _rate(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator
