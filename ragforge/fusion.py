"""Rank fusion strategies for combining sparse and dense result lists."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60,
                           weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion (Cormack et al., 2009).

    score(d) = sum_i  w_i / (k + rank_i(d))   with 1-based ranks.

    RRF only uses ranks, so it needs no score calibration between BM25 (unbounded)
    and cosine similarity ([-1, 1]), which is why it is a robust default.
    """
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match rankings")
    fused: dict[int, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights, strict=False):
        for rank, item in enumerate(ranking, start=1):
            fused[item] += w / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
