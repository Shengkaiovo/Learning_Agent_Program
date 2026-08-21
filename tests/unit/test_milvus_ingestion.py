from __future__ import annotations

from studypilot.ingestion.milvus import embedding_text


def test_embedding_text_adds_context_without_rewriting_chunk() -> None:
    text = embedding_text(
        title="Functions",
        section_path=["Python", "Arguments"],
        chunk_text="  The original chunk.  ",
    )

    assert text == "Title: Functions\n\nSection: Python > Arguments\n\nThe original chunk."
