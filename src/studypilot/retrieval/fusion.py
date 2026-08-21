from __future__ import annotations

from collections.abc import Sequence

from studypilot.retrieval.types import FusedHit, LexicalHit, VectorHit


def reciprocal_rank_fusion(
    dense_hits: Sequence[VectorHit],
    lexical_hits: Sequence[LexicalHit],
    *,
    rank_constant: int = 60,
) -> list[FusedHit]:
    """Fuse heterogeneous rankings without treating their raw scores as comparable."""

    if rank_constant <= 0:
        raise ValueError("rank_constant must be positive")

    scores: dict[str, float] = {}
    dense_scores = {hit.chunk_id: hit.score for hit in dense_hits}
    lexical_scores = {hit.chunk_id: hit.score for hit in lexical_hits}
    for rank, dense_hit in enumerate(dense_hits, start=1):
        scores[dense_hit.chunk_id] = scores.get(dense_hit.chunk_id, 0.0) + 1.0 / (
            rank_constant + rank
        )
    for rank, lexical_hit in enumerate(lexical_hits, start=1):
        scores[lexical_hit.chunk_id] = scores.get(lexical_hit.chunk_id, 0.0) + 1.0 / (
            rank_constant + rank
        )

    return [
        FusedHit(
            chunk_id=chunk_id,
            fusion_score=fusion_score,
            dense_score=dense_scores.get(chunk_id),
            lexical_score=lexical_scores.get(chunk_id),
        )
        for chunk_id, fusion_score in sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
