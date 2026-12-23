"""Phase D: graph queries (bounded), expansion, context builder, token budget."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enki.context.builder import ContextBuilder
from enki.context.tokens import estimate_tokens
from enki.core.models import EdgeType
from enki.graph.build import build_index, build_units, repo_context
from enki.graph.queries import GraphQueries
from enki.graph.store import GraphStore
from enki.index.bm25 import Bm25Index
from enki.index.embeddings import Embedder
from enki.index.vector_store import VectorStore
from enki.retrieval.expansion import expand_around
from enki.retrieval.search import HybridSearcher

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
def ctx(tmp_path: Path):
    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(FIX)
    build_index(store, repo)
    bm25 = Bm25Index(store._conn)
    emb = FakeEmbedder()
    vectors = VectorStore(store._conn, dim=emb.dim)
    build_units(store, repo, bm25, vectors, emb)
    searcher = HybridSearcher(store, bm25, vectors, emb, repo.repo_id)
    builder = ContextBuilder(store, searcher, repo.repo_id, str(FIX), repo.branch, repo.commit_sha)
    return store, repo, builder


# -- graph queries ------------------------------------------------------------


def test_neighbors_calls(ctx) -> None:
    store, repo, _ = ctx
    run = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.run")
    nb = GraphQueries(store).neighbors(run.node_id, [EdgeType.CALLS], direction="out")
    assert {n["dst_fqname"] for n in nb} == {"utils.helper"}


def test_path_between_symbols(ctx) -> None:
    store, repo, _ = ctx
    run = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.run")
    helper = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "utils.helper")
    path = GraphQueries(store).path(run.node_id, helper.node_id, max_depth=4)
    assert len(path) == 2  # run -> helper (direct CALLS edge)
    assert path[0]["fqname"] == "main.run"
    assert path[-1]["fqname"] == "utils.helper"
    assert path[1]["via_edge"] == "CALLS"


def test_impact_set(ctx) -> None:
    store, repo, _ = ctx
    helper = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "utils.helper")
    impacted = GraphQueries(store).impact_set(helper.node_id, max_depth=2)
    fqs = {n["fqname"] for n in impacted}
    assert "main.run" in fqs  # run calls helper -> reverse dependency
    assert "main.App.call_run" in fqs  # call_run -> run -> helper (depth 2)


def test_expansion_bounded(ctx) -> None:
    store, repo, _ = ctx
    start = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.App.call_run")
    exp = expand_around(
        GraphQueries(store), [start.node_id], "EXECUTION_FLOW", budget=10
    )
    assert len(exp) <= 10
    fqs = {n["fqname"] for n in exp}
    assert "main.run" in fqs
    assert "utils.helper" in fqs  # depth-2 expansion via CALLS


# -- context builder ----------------------------------------------------------


def test_build_context_package(ctx) -> None:
    _, repo, builder = ctx
    pkg = builder.build("helper", token_budget=800)
    assert pkg.token_budget == 800
    assert pkg.tokens_used <= 800
    assert "ENTRY_POINTS" in pkg.sections
    assert "utils.helper" in pkg.sections["ENTRY_POINTS"]
    assert pkg.repo_commit == repo.commit_sha
    assert pkg.unknowns  # explicit unknowns present


def test_build_context_small_budget(ctx) -> None:
    _, _, builder = ctx
    pkg = builder.build("helper", token_budget=100)
    assert pkg.tokens_used <= 100
    # small budget -> at least entry points packed (T1 first)
    assert "ENTRY_POINTS" in pkg.sections


def test_build_context_no_entries(tmp_path: Path) -> None:
    store = GraphStore(tmp_path / "empty.db")
    from enki.graph.build import RepoContext

    repo = RepoContext(repo_id="x", path=FIX, branch="b", commit_sha="c")
    bm25 = Bm25Index(store._conn)
    searcher = HybridSearcher(store, bm25, None, None, repo.repo_id)
    builder = ContextBuilder(store, searcher, repo.repo_id, str(FIX), "b", "c")
    pkg = builder.build("zzz nonexistent task", token_budget=500)
    assert pkg.unknowns  # honest: unknown task -> unknowns, no hallucinated facts


# -- token estimation ----------------------------------------------------------


def test_token_estimate_never_zero() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("def helper():") > 0
    assert estimate_tokens("a" * 1000) > estimate_tokens("a" * 100)
    assert estimate_tokens("very_long_identifier_name_here_x") >= estimate_tokens("x")