"""Hybrid fusion: Reciprocal Rank Fusion (baseline, config versioned)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievalConfig:
    version: int = 1
    rrf_k: float = 60.0
    channel_limits: dict[str, int] = field(
        default_factory=lambda: {"exact": 10, "bm25": 50, "semantic": 50}
    )
    max_results: int = 20
    semantic_max_distance: float = 1.3  # score gate: exclude far vectors from fusion
    bm25_min_score: float = 1.0  # gate: drop weak OR-token BM25 hits
    channel_weights: dict[str, float] = field(
        default_factory=lambda: {"exact": 1.2, "bm25": 1.0, "semantic": 1.2}
    )


def rrf_fuse(
    ranked_lists: dict[str, list[dict[str, object]]],
    config: RetrievalConfig,
) -> list[dict[str, object]]:
    """Fuse channel results by weighted reciprocal rank. Higher score = better."""
    scores: dict[str, float] = {}
    meta: dict[str, dict[str, object]] = {}
    for channel, items in ranked_lists.items():
        weight = config.channel_weights.get(channel, 1.0)
        for rank, item in enumerate(items):
            unit_id = str(item["unit_id"])
            scores[unit_id] = scores.get(unit_id, 0.0) + weight / (config.rrf_k + rank + 1)
            meta.setdefault(unit_id, item)
            sources = meta[unit_id].get("_sources")
            if not isinstance(sources, list):
                sources = []
                meta[unit_id]["_sources"] = sources
            sources.append(channel)
    fused = [
        {**meta[uid], "score": sc, "_sources": meta[uid].get("_sources", [])}
        for uid, sc in sorted(scores.items(), key=lambda kv: -kv[1])
    ]
    return fused[: config.max_results]