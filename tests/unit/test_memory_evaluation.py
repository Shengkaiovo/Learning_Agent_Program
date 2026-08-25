from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from studypilot.evaluation.memory import (
    evaluate_memory,
    load_memory_cases,
    merge_memory_reports,
)
from studypilot.learning.schemas import LearningRequest, LearningResponse
from studypilot.memory.schemas import (
    MemoryHit,
    MemoryScope,
    MemoryType,
    PendingMemoryCandidate,
)


class _FakeTarget:
    def __init__(self) -> None:
        self._next_user = 0
        self.memories: dict[str, list[MemoryHit]] = {}
        self.pending: dict[str, list[PendingMemoryCandidate]] = {}
        self.cleaned_users: list[str] = []
        self.cleaned_runs: list[str] = []

    async def create_user(self) -> str:
        self._next_user += 1
        user_id = f"00000000-0000-4000-8000-{self._next_user:012d}"
        self.memories[user_id] = []
        self.pending[user_id] = []
        return user_id

    async def invoke(self, request: LearningRequest) -> LearningResponse:
        if "明确偏好" in request.message and not self.memories[request.user_id]:
            now = datetime(2026, 8, 25, tzinfo=UTC)
            self.memories[request.user_id] = [
                MemoryHit(
                    memory_id="10000000-0000-4000-8000-000000000001",
                    content="用户偏好先阅读 Python 代码示例, 再学习理论解释。",
                    memory_scope=MemoryScope.LONG_TERM,
                    memory_type=MemoryType.PREFERENCE,
                    source="explicit_user_statement",
                    created_at=now,
                    updated_at=now,
                )
            ]
        used = self.memories[request.user_id] if "回忆" in request.message else []
        return LearningResponse(
            user_id=request.user_id,
            run_id=request.run_id,
            answer="已处理。",
            memory_used=used,
        )

    async def list_memories(self, *, user_id: str) -> list[MemoryHit]:
        return self.memories[user_id]

    async def pending_candidates(self, *, user_id: str) -> list[PendingMemoryCandidate]:
        return self.pending[user_id]

    async def cleanup(self, *, user_ids: Sequence[str], run_ids: Sequence[str]) -> list[str]:
        self.cleaned_users.extend(user_ids)
        self.cleaned_runs.extend(run_ids)
        return []


def test_memory_cases_are_versioned_and_valid() -> None:
    cases = load_memory_cases(Path("eval/memory/studypilot_memory_v1_cases.jsonl"))

    assert len(cases) == 6
    assert len({case.case_id for case in cases}) == 6
    assert {case.review_status.value for case in cases} == {"assistant_reviewed"}


def test_evaluator_checks_cross_run_recall_isolation_and_cleanup() -> None:
    case = load_memory_cases(Path("eval/memory/studypilot_memory_v1_cases.jsonl"))[0]
    target = _FakeTarget()

    report = asyncio.run(
        evaluate_memory(
            benchmark="memory-test",
            cases=[case],
            target=target,
        )
    )

    run = report.runs[0]
    assert run.passed is True
    assert run.checks.follow_up_recall is True
    assert run.checks.shadow_user_isolated is True
    assert report.metrics["case_pass_rate"] == 1.0
    assert len(target.cleaned_users) == 2
    assert len(target.cleaned_runs) == 3


def test_memory_report_merge_rejects_duplicate_shards() -> None:
    case = load_memory_cases(Path("eval/memory/studypilot_memory_v1_cases.jsonl"))[0]
    target = _FakeTarget()
    report = asyncio.run(evaluate_memory(benchmark="memory-test", cases=[case], target=target))

    try:
        merge_memory_reports([report, report])
    except ValueError as error:
        assert "duplicate case IDs" in str(error)
    else:
        raise AssertionError("duplicate report shards must be rejected")
