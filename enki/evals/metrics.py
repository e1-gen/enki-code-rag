"""Retrieval metrics: Recall@K, Precision@K, HitRate, MRR, NDCG@K.

Ground truth = repo facts (node ids / fqnames), NOT LLM guesses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast


@dataclass
class MetricResult:
    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    hit_rate_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = field(default_factory=dict)


def _dcg(rel: list[float], k: int) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rel[:k]))


def evaluate_ranking(
    queries: list[dict[str, object]],
    retriever: object,
    ks: tuple[int, ...] = (1, 5, 10, 20),
) -> MetricResult:
    """queries: [{query, ground_truth: [unit_ids...]}]; retriever(query) -> [{unit_id,...}]."""
    result = MetricResult()
    rr_sum = 0.0
    evaluated = 0
    for q in queries:
        truth = {str(t) for t in cast(list[Any], q["ground_truth"])}
        if not truth:
            continue
        evaluated += 1
        hits = retriever(str(q["query"]))  # type: ignore[operator]
        ranked = [str(h["unit_id"]) for h in cast(list[Any], hits)]
        rel = [1.0 if uid in truth else 0.0 for uid in ranked]

        for k in ks:
            top = ranked[:k]
            tp = sum(1 for u in top if u in truth)
            result.hit_rate_at_k[k] = result.hit_rate_at_k.get(k, 0.0) + (1.0 if tp else 0.0)
            result.precision_at_k[k] = result.precision_at_k.get(k, 0.0) + (tp / k if k else 0.0)
            result.recall_at_k[k] = result.recall_at_k.get(k, 0.0) + (tp / len(truth))
            result.ndcg_at_k[k] = result.ndcg_at_k.get(k, 0.0) + (
                _dcg(rel, k) / _dcg([1.0] * min(k, len(truth)), k) if _dcg([1.0] * min(k, len(truth)), k) else 0.0
            )

        for i, uid in enumerate(ranked):
            if uid in truth:
                rr_sum += 1.0 / (i + 1)
                break

    n = evaluated
    if n:
        for k in ks:
            result.hit_rate_at_k[k] /= n
            result.precision_at_k[k] /= n
            result.recall_at_k[k] /= n
            result.ndcg_at_k[k] /= n
        result.mrr = rr_sum / n
    return result