from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from studypilot.retrieval.types import ChunkRecord

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
LOCAL_RERANKER_MODEL = Path("data/models/bge-reranker-v2-m3")


def reranker_text(record: ChunkRecord) -> str:
    """Add source structure to reranker input while retaining the exact chunk text."""

    parts: list[str] = []
    if record.title:
        parts.append(f"Title: {record.title}")
    if record.section_path:
        parts.append(f"Section: {' > '.join(record.section_path)}")
    parts.append(record.chunk_text.strip())
    return "\n\n".join(parts)


class CrossEncoderReranker:
    """Local multilingual cross-encoder used only on a bounded candidate set."""

    def __init__(self, model_name: str = RERANKER_MODEL, *, batch_size: int = 8) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        from sentence_transformers import CrossEncoder

        local_weights_exist = any(
            (LOCAL_RERANKER_MODEL / filename).is_file()
            for filename in ("model.safetensors", "pytorch_model.bin")
        )
        resolved_model = str(LOCAL_RERANKER_MODEL) if local_weights_exist else model_name
        self._model = CrossEncoder(resolved_model, max_length=512)
        self._batch_size = batch_size

    def score(self, question: str, records: Sequence[ChunkRecord]) -> list[float]:
        if not records:
            return []
        pairs = [(question, reranker_text(record)) for record in records]
        raw_scores = self._model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(score) for score in raw_scores]
