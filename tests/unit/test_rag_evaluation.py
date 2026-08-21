from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar, cast

import pytest
from pydantic import BaseModel

from studypilot.evaluation.rag import (
    ExpectedOutcome,
    RAGEvaluationCase,
    RAGJudgeAssessment,
    evaluate_rag,
    load_rag_cases,
)
from studypilot.rag.schemas import (
    Citation,
    ErrorCode,
    RAGRequest,
    RAGResult,
    RAGStatus,
    TemporalStatus,
)
from studypilot.retrieval.types import ChunkRecord

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


def _record(chunk_id: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id="doc-1",
        title="Reference",
        section_path=("Section",),
        content_type="prose",
        chunk_text="A generator yields values lazily and avoids storing the full list.",
        token_count=12,
        domain="stem",
        primary_subject="programming",
        source_name="test",
    )


class _Repository:
    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        return {chunk_id: _record(chunk_id) for chunk_id in chunk_ids}


class _MissingRepository:
    def fetch(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        assert chunk_ids
        return {}


class _Agent:
    def __init__(self, results: list[RAGResult]) -> None:
        self._results = iter(results)

    def invoke(self, request: RAGRequest) -> RAGResult:
        assert request.question
        return next(self._results)


class _Judge:
    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[StructuredOutput],
        max_output_tokens: int,
    ) -> StructuredOutput:
        assert "strict" in system_prompt
        assert "generator" in user_prompt
        assert max_output_tokens == 800
        return cast(
            StructuredOutput,
            RAGJudgeAssessment(
                answer_correctness=4,
                completeness=3,
                citation_support=4,
                reference_alignment=4,
                passed=True,
                reason="The answer is supported by the known and cited passage.",
            ),
        )


def _grounded_result() -> RAGResult:
    return RAGResult(
        status=RAGStatus.GROUNDED,
        answer="Generators yield values lazily [C1].",
        citations=[
            Citation(
                alias="C1",
                chunk_id="known-1",
                document_id="doc-1",
                title="Reference",
                section_path=["Section"],
            )
        ],
        temporal_status=TemporalStatus.NOT_APPLICABLE,
        freshness_notes=[],
        original_query="How do generators save memory?",
        final_query="How do generators save memory?",
        used_queries=["How do generators save memory?"],
        retrieval_attempts=1,
        answer_attempts=1,
        missing_information=[],
        error_code=None,
    )


def _refusal_result() -> RAGResult:
    return RAGResult(
        status=RAGStatus.INSUFFICIENT_EVIDENCE,
        answer=None,
        citations=[],
        temporal_status=TemporalStatus.INSUFFICIENT,
        freshness_notes=["No current release evidence."],
        original_query="What changed today?",
        final_query="current release changes",
        used_queries=["What changed today?", "current release changes"],
        retrieval_attempts=2,
        answer_attempts=0,
        missing_information=["Verified release date."],
        error_code=ErrorCode.TEMPORAL_EVIDENCE_UNAVAILABLE,
    )


def test_evaluate_rag_aggregates_answer_and_refusal_metrics() -> None:
    cases = [
        RAGEvaluationCase(
            case_id="answerable",
            question="How do generators save memory?",
            primary_subject="programming",
            expected_outcome=ExpectedOutcome.GROUNDED,
            acceptable_temporal_statuses=[TemporalStatus.NOT_APPLICABLE],
            known_evidence_chunk_ids=["known-1"],
            rationale="Known source.",
        ),
        RAGEvaluationCase(
            case_id="refusal",
            question="What changed today?",
            primary_subject="programming",
            expected_outcome=ExpectedOutcome.REFUSE,
            acceptable_temporal_statuses=[TemporalStatus.INSUFFICIENT],
            rationale="Needs current evidence.",
        ),
    ]

    report = evaluate_rag(
        benchmark="test",
        cases=cases,
        agent=_Agent([_grounded_result(), _refusal_result()]),
        chunk_repository=_Repository(),
        judge_model=_Judge(),
    )

    assert report.metrics["outcome_accuracy"] == 1.0
    assert report.metrics["answerable_grounded_rate"] == 1.0
    assert report.metrics["refusal_recall"] == 1.0
    assert report.metrics["refusal_precision"] == 1.0
    assert report.metrics["known_source_hit_rate"] == 1.0
    assert report.metrics["citation_resolvable_rate"] == 1.0
    assert report.metrics["temporal_status_accuracy"] == 1.0
    assert report.metrics["judge_pass_rate"] == 1.0


def test_case_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    line = RAGEvaluationCase(
        case_id="duplicate",
        question="Question?",
        expected_outcome=ExpectedOutcome.REFUSE,
        rationale="No evidence.",
    ).model_dump_json()
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate RAG case_id"):
        load_rag_cases(path)


def test_judge_pass_flag_must_match_score_threshold() -> None:
    with pytest.raises(ValueError, match="passed must match"):
        RAGJudgeAssessment(
            answer_correctness=4,
            completeness=2,
            citation_support=4,
            reference_alignment=4,
            passed=True,
            reason="Completeness is below the pass threshold.",
        )


def test_metrics_omit_refusal_rate_when_slice_has_no_refusal_cases() -> None:
    case = RAGEvaluationCase(
        case_id="answerable",
        question="How do generators save memory?",
        primary_subject="programming",
        expected_outcome=ExpectedOutcome.GROUNDED,
        known_evidence_chunk_ids=["known-1"],
        rationale="Known source.",
    )

    report = evaluate_rag(
        benchmark="answerable-only",
        cases=[case],
        agent=_Agent([_grounded_result()]),
        chunk_repository=_Repository(),
    )

    assert "refusal_recall" not in report.metrics


def test_evaluation_fails_before_agent_when_known_source_is_missing() -> None:
    case = RAGEvaluationCase(
        case_id="answerable",
        question="How do generators save memory?",
        primary_subject="programming",
        expected_outcome=ExpectedOutcome.GROUNDED,
        known_evidence_chunk_ids=["missing"],
        rationale="Known source.",
    )

    with pytest.raises(ValueError, match="database is missing known evidence"):
        evaluate_rag(
            benchmark="missing-source",
            cases=[case],
            agent=_Agent([_grounded_result()]),
            chunk_repository=_MissingRepository(),
        )
