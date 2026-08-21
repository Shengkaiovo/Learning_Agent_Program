from __future__ import annotations

import hashlib

from studypilot.ingestion.chunking import RegexTokenCounter, chunk_document, validate_chunks
from studypilot.ingestion.types import SelectedDocument, SourceRecord


def _document(text: str) -> SelectedDocument:
    source = SourceRecord(
        source_name="vikp/textbook_quality_programming",
        source_shard="train-00000-of-00013.parquet",
        source_row_index=1,
        text=text,
    )
    digest = hashlib.sha256(text.encode()).hexdigest()
    return SelectedDocument(
        document_id="d" * 64,
        source=source,
        title="Structures",
        raw_sha256=digest,
        domain="stem",
        subject_code="programming",
        quality_attributes={},
    )


def test_chunker_preserves_offsets_and_structured_blocks() -> None:
    text = (
        "# Structures\n\n"
        "A paragraph that explains the topic in plain language.\n\n"
        "| Name | Value |\n| --- | --- |\n| alpha | 1 |\n\n"
        "```python\nprint('hello')\n```\n\n"
        "Question: Why use a table?\nAnswer: It preserves relationships.\n"
    )
    chunks = chunk_document(_document(text), RegexTokenCounter(), max_tokens=30, overlap_tokens=5)

    validate_chunks(text, chunks, max_tokens=30)
    assert {chunk.content_type for chunk in chunks} >= {"table", "code", "qa"}
    assert all(text[chunk.start_char : chunk.end_char] == chunk.text for chunk in chunks)
    assert all(chunk.section_path == ("Structures",) for chunk in chunks)


def test_oversized_text_is_split_to_token_limit() -> None:
    text = "# Long\n\n" + " ".join(f"token{index}." for index in range(80))
    chunks = chunk_document(_document(text), RegexTokenCounter(), max_tokens=20, overlap_tokens=4)

    validate_chunks(text, chunks, max_tokens=20)
    assert len(chunks) > 1
    assert max(chunk.token_count for chunk in chunks) <= 20


def test_overlap_never_pushes_next_chunk_over_limit() -> None:
    text = "# Limit\n\n" + "one two three four five\n\n" + " ".join(["next"] * 18)

    chunks = chunk_document(_document(text), RegexTokenCounter(), max_tokens=20, overlap_tokens=5)

    validate_chunks(text, chunks, max_tokens=20)
    assert [chunk.token_count for chunk in chunks] == [5, 18]
