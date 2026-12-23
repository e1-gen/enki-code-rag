"""Phase J: benchmark harness tests (baselines on fixture)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enki.evals.benchmark import render_report, run_baselines
from enki.evals.dataset import resolve_ground_truth
from enki.graph.build import build_index, build_units, repo_context
from enki.graph.store import GraphStore
from enki.index.bm25 import Bm25Index
from enki.index.embeddings import Embedder
from enki.index.vector_store import VectorStore

FIX = Path(__file__).parent / "fixtures" / "demo_py"


class FakeEmbedder(Embedder):
    model_name = "fake"
    dim = 32

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(32, dtype=np.float32)
            for i, ch in enumerate(t):
                v[i % 32] += ord(ch)
            v /= np.linalg.norm(v) + 1e-9
            out.append(v)
        return out


@pytest.fixture()
def stack(tmp_path: Path):
    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(FIX)
    build_index(store, repo)
    bm25 = Bm25Index(store._conn)
    emb = FakeEmbedder()
    vectors = VectorStore(store._conn, dim=emb.dim)
    build_units(store, repo, bm25, vectors, emb)
    return store, repo, bm25, vectors, emb


def _dataset(store, repo_id) -> list[dict[str, object]]:
    records = [
        {"query": "helper", "ground_truth": ["utils.helper"]},
        {"query": "greeter", "ground_truth": ["utils.greeter"]},
        {"query": "run", "ground_truth": ["main.run"]},
        {"query": "call_run", "ground_truth": ["main.App.call_run"]},
        {"query": "start", "ground_truth": ["main.start"]},
    ]
    resolved, _ = resolve_ground_truth(records, store, repo_id)
    return resolved


def test_benchmark_runs_all_baselines(stack) -> None:
    store, repo, bm25, vectors, emb = stack
    dataset = _dataset(store, repo.repo_id)
    results = run_baselines(store, repo.repo_id, bm25, vectors, emb, dataset, FIX)
    names = [r.name for r in results]
    assert names == ["A_raw", "B_repomap", "C_bm25", "D_semantic", "E_graph", "F_hybrid", "G_hybrid_exact", "FULL"]
    full = next(r for r in results if r.name == "FULL")
    assert full.metrics["MRR"] >= 0.9  # symbol queries resolved by hybrid
    assert full.metrics["HIT@1"] >= 0.9


def test_render_report_contains_full(stack) -> None:
    store, repo, bm25, vectors, emb = stack
    dataset = _dataset(store, repo.repo_id)
    results = run_baselines(store, repo.repo_id, bm25, vectors, emb, dataset, FIX)
    report = render_report(results, dataset)
    assert "FULL" in report
    assert "MRR" in report
    assert "best baseline" in report