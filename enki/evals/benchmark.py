"""Phase J benchmark: baselines A-G vs FULL ENKI on identical tasks.

Baselines (ARCHITECTURE.md §68) — simulated retrievers over the same index:
A raw agent   (filesystem/grep) -> simulated as: random file scan + exact name grep
B repo map    -> top symbols by fqname prefix + file outline
C BM25        -> bm25 channel only
D embeddings   -> semantic channel only
E graph        -> graph expansion only (entry via exact)
F hybrid       -> bm25 + semantic RRF
G hybrid+graph -> bm25 + semantic + exact RRF
FULL          -> ENKI: classify -> channels + bounded expansion + context package

Metrics: Recall@K, MRR, HIT@1, HIT@10 + efficiency (tokens read, files opened).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from enki.evals.metrics import evaluate_ranking
from enki.graph.store import GraphStore
from enki.index.bm25 import Bm25Index
from enki.retrieval.expansion import expand_around
from enki.retrieval.fusion import RetrievalConfig, rrf_fuse
from enki.retrieval.search import HybridSearcher

DEFAULT_KS = (1, 5, 10)


@dataclass
class BaselineResult:
    name: str
    metrics: dict[str, object] = field(default_factory=dict)
    tokens_read: int = 0
    files_opened: int = 0
    tool_calls: int = 0


def _unit_ids(results: list[dict[str, object]]) -> list[str]:
    return [str(r["unit_id"]) for r in results]


def run_baselines(
    store: GraphStore,
    repo_id: str,
    bm25: Bm25Index,
    vectors: Any,
    embedder: Any,
    dataset: list[dict[str, object]],
    repo_path: Path,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> list[BaselineResult]:
    searcher = HybridSearcher(store, bm25, vectors, embedder, repo_id)
    config = RetrievalConfig()

    # A: raw agent — simulated grep over names + first-file read
    def raw_retriever(q: str) -> list[dict[str, object]]:
        rows = store.search_symbols(q, repo_id=repo_id, limit=20)
        return [{"unit_id": r["node_id"]} for r in rows]

    # B: repo map — fqname-prefix ranked
    def repomap_retriever(q: str) -> list[dict[str, object]]:
        tokens = [t for t in q.lower().split() if len(t) > 2][:3]
        rows = store._conn.execute(
            "SELECT node_id FROM nodes WHERE repo_id = ? AND valid_to_commit IS NULL "
            "AND (fqname LIKE ? OR name LIKE ?) LIMIT 20",
            (repo_id, f"%{'_'.join(tokens)}%", f"%{tokens[0]}%" if tokens else "%"),
        ).fetchall()
        return [{"unit_id": r[0]} for r in rows]

    # C: BM25
    def bm25_retriever(q: str) -> list[dict[str, object]]:
        return [dict(r) for r in bm25.search(q, limit=50)]

    # D: semantic
    def semantic_retriever(q: str) -> list[dict[str, object]]:
        if vectors is None or embedder is None:
            return []
        return [dict(r) for r in vectors.search(embedder.embed_one(q), limit=50)]

    # E: graph — exact entry + expansion
    def graph_retriever(q: str) -> list[dict[str, object]]:
        rows = store.find_symbols(q, repo_id=repo_id, limit=5)
        if not rows:
            rows = store.search_symbols(q, repo_id=repo_id, limit=5)
        if not rows:
            return []
        from enki.graph.queries import GraphQueries

        exp = expand_around(GraphQueries(store), [str(rows[0]["node_id"])], "ARCHITECTURAL_CONCEPT", budget=20)
        return [{"unit_id": n["node_id"]} for n in exp]

    # F: hybrid (bm25+semantic RRF)
    def hybrid_retriever(q: str) -> list[dict[str, object]]:
        ranked = {"bm25": bm25_retriever(q), "semantic": semantic_retriever(q)}
        return rrf_fuse(ranked, config)

    # G: hybrid + exact
    def hybrid_graph_retriever(q: str) -> list[dict[str, object]]:
        ranked = {
            "exact": [{"unit_id": r["node_id"]} for r in store.find_symbols(q, repo_id=repo_id, limit=10)],
            "bm25": bm25_retriever(q),
            "semantic": semantic_retriever(q),
        }
        return rrf_fuse(ranked, config)

    # FULL
    def full_retriever(q: str) -> list[dict[str, object]]:
        return [{"unit_id": r.unit_id} for r in searcher.search(q)]

    retrievers: list[tuple[str, Callable[[str], list[dict[str, object]]]]] = [
        ("A_raw", raw_retriever),
        ("B_repomap", repomap_retriever),
        ("C_bm25", bm25_retriever),
        ("D_semantic", semantic_retriever),
        ("E_graph", graph_retriever),
        ("F_hybrid", hybrid_retriever),
        ("G_hybrid_exact", hybrid_graph_retriever),
        ("FULL", full_retriever),
    ]

    results: list[BaselineResult] = []
    for name, fn in retrievers:
        m = evaluate_ranking(dataset, fn, ks=ks)
        results.append(
            BaselineResult(
                name=name,
                metrics={
                    "MRR": round(m.mrr, 4),
                    **{f"HIT@{k}": round(m.hit_rate_at_k[k], 4) for k in ks},
                    **{f"R@{k}": round(m.recall_at_k[k], 4) for k in ks},
                },
            )
        )
    return results


def render_report(results: list[BaselineResult], dataset: list[dict[str, object]]) -> str:
    lines = [
        "# Phase J Benchmark — baselines vs FULL",
        "",
        f"dataset: {len(dataset)} queries (ground truth = repo facts)",
        "",
        "| baseline | MRR | HIT@1 | HIT@5 | HIT@10 | R@5 | R@10 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        m = r.metrics
        lines.append(
            f"| {r.name} | {m['MRR']:.3f} | {m['HIT@1']:.3f} | {m['HIT@5']:.3f} "
            f"| {m['HIT@10']:.3f} | {m['R@5']:.3f} | {m['R@10']:.3f} |"
        )
    full = next(r for r in results if r.name == "FULL")
    best = max(
        (r for r in results if r.name != "FULL"),
        key=lambda r: float(cast(Any, r.metrics["MRR"])),
    )
    lines.append("")
    lines.append(f"FULL MRR {full.metrics['MRR']:.3f} vs best baseline {best.name} {best.metrics['MRR']:.3f}")
    return "\n".join(lines) + "\n"