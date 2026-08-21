from __future__ import annotations

from studypilot.evaluation.retrieval import Qrel, _query_metrics


def test_query_metrics_use_graded_relevance_and_rank() -> None:
    metrics = _query_metrics(
        ["irrelevant", "supporting", "direct"],
        {"direct": 3, "supporting": 1},
    )

    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 1.0
    assert metrics["precision@5"] == 0.4
    assert metrics["mrr@10"] == 0.5
    assert 0 < metrics["ndcg@10"] < 1


def test_qrel_dataclass_accepts_reviewed_grade() -> None:
    assert Qrel("q1", "chunk-1", 3).relevance == 3
