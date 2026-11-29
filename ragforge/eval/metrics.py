"""Standard IR metrics. ``ranked`` is a list of doc ids, ``relevant`` maps doc id -> graded relevance."""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    rel = {d for d, g in relevant.items() if g > 0}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / len(rel)


def precision_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / k


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if relevant.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum((2 ** relevant.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, dict[str, int]],
                 ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Average metrics over all queries that have judgements."""
    qids = [q for q in qrels if q in run]
    if not qids:
        return {}
    out: dict[str, float] = {}
    for k in ks:
        out[f"nDCG@{k}"] = sum(ndcg_at_k(run[q], qrels[q], k) for q in qids) / len(qids)
        out[f"Recall@{k}"] = sum(recall_at_k(run[q], qrels[q], k) for q in qids) / len(qids)
    out["MRR@10"] = sum(mrr_at_k(run[q], qrels[q], 10) for q in qids) / len(qids)
    return out
