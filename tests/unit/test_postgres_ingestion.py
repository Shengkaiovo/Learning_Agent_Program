from __future__ import annotations

from unittest.mock import Mock

from studypilot.ingestion.postgres import _persist_batch


def test_persist_batch_compiles_metadata_columns_as_table_fields() -> None:
    session = Mock()
    document = {
        "document_id": "d" * 64,
        "dataset_version_id": "v" * 64,
        "source_name": "source",
        "source_shard": "shard",
        "source_row_index": 1,
        "title": "Title",
        "raw_text": "Text",
        "raw_text_sha256": "a" * 64,
        "quality_status": "accepted",
        "rejection_reason": None,
        "parse_status": "parsed",
        "metadata": {},
    }

    _persist_batch(session, [document], [])

    statement = session.execute.call_args.args[0]
    sql = str(statement)
    assert "INSERT INTO knowledge_documents" in sql
    assert "metadata" in sql
    assert "ON CONFLICT" in sql
