from __future__ import annotations

from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from studypilot.ingestion.selection import (
    classify_subject,
    extract_title,
    iter_source_records,
    scaled_quotas,
)
from studypilot.ingestion.types import SourceRecord


def test_scaled_quotas_support_tiny_targets() -> None:
    quotas = scaled_quotas(1)

    assert sum(quotas.values()) == 1
    assert quotas["vikp/textbook_quality_programming"] == 1
    assert sum(scaled_quotas(5000).values()) == 5000


def test_iter_source_records_preserves_shard_offsets(tmp_path: Path) -> None:
    path = tmp_path / "train-00000-of-00013.parquet"
    pq.write_table(
        pa.table({"text": ["first", "second"], "source": ["one", "two"]}),
        path,
    )

    rows = list(iter_source_records(tmp_path))

    assert [row.source_row_index for row in rows] == [0, 1]
    assert [row.text for row in rows] == ["first", "second"]


def test_title_and_subject_rules_are_deterministic() -> None:
    record = SourceRecord(
        source_name="vikp/clean_notebooks_filtered",
        source_shard="shard.parquet",
        source_row_index=3,
        text="# Neural Networks\n\nA deep learning explanation.",
    )

    assert extract_title(record.text) == "Neural Networks"
    assert classify_subject(record) == "machine_learning"
