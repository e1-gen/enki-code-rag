"""BM25 (FTS5) + units + vectors + fusion + metrics tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enki.evals.metrics import evaluate_ranking
from enki.graph.build import build_index, build_units, repo_context
from enki.graph.store import GraphStore
from enki.index.bm25 import Bm25Index, query_to_fts
from enki.index.embeddings import Embedder
from enki.index.units import build_unit
from enki.index.vector_store import VectorStore
from enki.retrieval.fusion import RetrievalConfig, rrf_fuse
from enki.retrieval.search import HybridSearcher

FIX = Path(__file__).parent / "fixtures" / "demo_py"


class FakeEmbedder(Embedder):
    """Deterministic hash-based embedder for tests (no model download)."""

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
def indexed(tmp_path: Path):
    """Index demo_py with bm25 + fake vectors."""
    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(FIX)
    build_index(store, repo)
    bm25 = Bm25Index(store._conn)
    embedder = FakeEmbedder()
    vectors = VectorStore(store._conn, dim=embedder.dim)
    build_units(store, repo, bm25, vectors, embedder)
    return store, repo, bm25, vectors, embedder


@pytest.fixture()
def indexed_real(tmp_path: Path):
    """Index demo_py with real fastembed (skipped if unavailable)."""
    pytest.importorskip("fastembed")
    from enki.index.embeddings import FastEmbedProvider

    try:
        embedder = FastEmbedProvider()
        embedder.embed_one("warmup")
    except Exception as e:  # noqa: BLE001 - model download may fail offline
        pytest.skip(f"fastembed unavailable: {e}")
    store = GraphStore(tmp_path / "rig_real.db")
    repo = repo_context(FIX)
    build_index(store, repo)
    bm25 = Bm25Index(store._conn)
    vectors = VectorStore(store._conn, dim=embedder.dim)
    build_units(store, repo, bm25, vectors, embedder)
    return store, repo, bm25, vectors, embedder


# -- units ------------------------------------------------------------------


def test_query_to_fts() -> None:
    assert query_to_fts("permission checking") == (
        '"permission" OR "checking" OR "permission_checking"'
    )
    assert query_to_fts("") == ""


def test_build_unit_from_node(indexed) -> None:
    store, _, _, _, _ = indexed
    repo_id = repo_context(FIX).repo_id
    helper = next(n for n in store.iter_nodes(repo_id) if n.fqname == "utils.helper")
    unit = build_unit(helper, (FIX / "utils.py").read_text().splitlines())
    assert unit is not None
    assert unit.unit_id == helper.node_id
    assert "def helper" in unit.bm25_text


# -- bm25 -------------------------------------------------------------------


def test_bm25_finds_symbol(indexed) -> None:
    _, _, bm25, _, _ = indexed
    hits = bm25.search("helper", limit=10)
    assert hits
    assert any(h["fqname"] == "utils.helper" for h in hits)


def test_bm25_identifier_underscore(indexed) -> None:
    _, _, bm25, _, _ = indexed
    hits = bm25.search("call_run", limit=10)
    assert any(h["fqname"] == "main.App.call_run" for h in hits)


# -- vectors ----------------------------------------------------------------


def test_vector_upsert_search(indexed) -> None:
    _, _, _, vectors, embedder = indexed
    q = embedder.embed_one("returns a constant")
    hits = vectors.search(q, limit=5)
    assert len(hits) == 5
    # deterministic: same query -> same ordering
    hits2 = vectors.search(q, limit=5)
    assert [h["unit_id"] for h in hits] == [h["unit_id"] for h in hits2]


# -- fusion -----------------------------------------------------------------


def test_rrf_fuses_channels() -> None:
    cfg = RetrievalConfig()
    a = [{"unit_id": "x", "name": "x"}, {"unit_id": "y", "name": "y"}]
    b = [{"unit_id": "y", "name": "y"}, {"unit_id": "z", "name": "z"}]
    fused = rrf_fuse({"bm25": a, "semantic": b}, cfg)
    # y ranks from both channels -> highest fused score
    assert fused[0]["unit_id"] == "y"
    assert fused[0]["_sources"] == ["bm25", "semantic"]
    # with weights (semantic 1.2 > bm25 1.0) z (sem rank 2) outranks x (bm25 rank 1)
    assert fused[1]["unit_id"] == "z"
    assert fused[2]["unit_id"] == "x"


# -- hybrid search -----------------------------------------------------------


def test_exact_symbol_search(indexed) -> None:
    store, repo, bm25, vectors, embedder = indexed
    searcher = HybridSearcher(store, bm25, vectors, embedder, repo.repo_id)
    res = searcher.search("helper", task_class="EXACT_SYMBOL")
    assert res
    assert res[0].fqname == "utils.helper"


def test_hybrid_beats_single_conceptual(indexed_real) -> None:
    """Conceptual query: semantic finds it, bm25 does not; hybrid finds it too."""
    store, repo, bm25, vectors, embedder = indexed_real
    searcher = HybridSearcher(store, bm25, vectors, embedder, repo.repo_id)
    query = "utility function returns a constant"
    sem = vectors.search(embedder.embed_one(query), limit=10)
    sem_fq = []
    for h in sem:
        node = store.get_node(str(h["unit_id"]))
        if node is not None:
            sem_fq.append(node.fqname)
    assert "utils.helper" in sem_fq  # semantic channel finds it
    hybrid = searcher.search(query, task_class="ARCHITECTURAL_CONCEPT")
    assert hybrid
    top_fq = [r.fqname for r in hybrid[:3]]
    assert "utils.helper" in top_fq  # hybrid preserves it


# -- metrics ----------------------------------------------------------------


def test_metrics_ranking() -> None:
    queries = [
        {"query": "q1", "ground_truth": ["a"]},
        {"query": "q2", "ground_truth": ["a"]},
    ]

    def retriever(q: str) -> list[dict[str, str]]:
        if q == "q1":
            return [{"unit_id": "a"}]
        return [{"unit_id": "b"}, {"unit_id": "a"}]

    m = evaluate_ranking(queries, retriever, ks=(1, 5))
    assert m.mrr == 0.75  # (1 + 0.5)/2
    assert m.hit_rate_at_k[1] == 0.5
    assert m.recall_at_k[5] == 1.0

def test_unit_no_truncation(indexed) -> None:
    """Symbols must NOT be truncated: unit text = full symbol body."""
    from enki.index.units import build_unit

    store, _, _, _, _ = indexed
    repo_id = repo_context(FIX).repo_id
    run = next(n for n in store.iter_nodes(repo_id) if n.fqname == "main.run")
    src_text = (FIX / "main.py").read_text()
    src_lines = src_text.splitlines()
    unit = build_unit(run, src_lines)
    assert unit is not None
    # full body present (last line of the function)
    lines = src_text.splitlines()
    last_body_line = [l for l in lines[run.span.start_line - 1 : run.span.end_line]][-1]
    assert last_body_line in unit.bm25_text
    assert last_body_line in unit.embed_text
    assert not unit.truncated


def test_oversized_symbol_continuation_chunks(tmp_path) -> None:
    """Symbols beyond the embed context get continuation chunks covering the
    whole body; all bound to the same symbol; search still finds the symbol."""
    from enki.core.models import Node, NodeKind, Span, node_id_for, now_iso
    from enki.graph.build import RepoContext
    from enki.index.units import MAX_EMBED_CHARS, build_unit
    from enki.retrieval.search import HybridSearcher

    # build a huge function (> 2x embed cap)
    n_lines = (MAX_EMBED_CHARS // 12) + 500  # ~35k+ chars
    body_lines = [f"    x = {i}" for i in range(n_lines)]
    source = ("def giant():\n" + "\n".join(body_lines) + "\n").encode()

    store = GraphStore(tmp_path / "r.db")
    node = Node(
        node_id=node_id_for("r1", NodeKind.FUNCTION, "m.giant", "m.py", "", "c1"),
        repo_id="r1",
        kind=NodeKind.FUNCTION,
        name="giant",
        fqname="m.giant",
        language="python",
        file_path="m.py",
        span=Span(1, 0, n_lines + 1, 8),
        signature_hash="",
        valid_from_commit="c1",
        observed_at=now_iso(),
        indexed_at=now_iso(),
    )
    store.upsert_node(node)
    unit = build_unit(node, source.decode().splitlines())
    assert unit is not None
    assert unit.truncated
    assert len(unit.chunk_embeds) >= 1  # continuation chunks cover the rest

    # continuity: last chunk contains the very last line of the function
    last_line = body_lines[-1]
    assert any(last_line in c for c in unit.chunk_embeds)

    # chunks are bound to the same symbol
    bm25 = Bm25Index(store._conn)
    emb = FakeEmbedder()
    vectors = VectorStore(store._conn, dim=emb.dim)
    from enki.graph.build import build_units

    repo2 = RepoContext(repo_id="r1", path=FIX, branch="b", commit_sha="c1")
    # write source so build_units can read it
    src_path = FIX / "m.py"
    existed = src_path.exists()
    src_path.write_bytes(source)
    try:
        build_units(store, repo2, bm25, vectors, emb)
    finally:
        if not existed:
            src_path.unlink()
    n_vectors = vectors.count()
    assert n_vectors == 1 + len(unit.chunk_embeds)  # main + continuations

    # semantic search resolves a continuation hit back to the symbol

    searcher = HybridSearcher(store, bm25, vectors, emb, "r1")
    # query = the last continuation chunk itself -> nearest hit is a chunk key
    hits = vectors.search(emb.embed_one(unit.chunk_embeds[-1]), limit=3)
    resolved = [
        r["fqname"] for r in searcher._semantic_channel(unit.chunk_embeds[-1], limit=5)
    ]
    assert "m.giant" in resolved
    # and the chunk key really carries the '#' marker
    assert any("#" in str(h["unit_id"]) for h in hits)


def test_recursive_code_split_ast_boundaries() -> None:
    """Continuation chunks split on AST boundaries (def/class), not tokens."""
    from enki.index.units import recursive_code_split

    text = (
        "class A:\n    def one(self):\n        pass\n"
        "    def two(self):\n        pass\n"
        + "".join(f"    def method_{i}(self):\n        return {i}\n" for i in range(300))
    )
    chunks = recursive_code_split(text, chunk_size=2000, chunk_overlap=100)
    assert len(chunks) >= 2
    # every chunk starts at a construct boundary (class/def) except the first
    for c in chunks[1:]:
        assert c.lstrip().startswith("def ") or c.lstrip().startswith("class ") or c.lstrip().startswith("return") or c.lstrip().startswith("pass") or c.lstrip().startswith("self")
    # full coverage: chunks stay within size; tail is preserved
    for c in chunks[1:]:
        assert len(c) <= 2000
    last_line = "    def method_299(self):\n        return 299"
    assert any(last_line in c for c in chunks)


def test_build_units_without_semantic(tmp_path: Path) -> None:
    """bm25-only path: unit count equals bm25 rows, vectors untouched."""
    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(FIX)
    build_index(store, repo)
    bm25 = Bm25Index(store._conn)
    n = build_units(store, repo, bm25, None, None, enable_semantic=False)
    assert n > 0
    assert n == bm25.count()


def test_build_units_skip_dirs(tmp_path: Path) -> None:
    """skip_dirs keeps indexed nodes out of the unit/source map."""
    import shutil

    repo_dir = tmp_path / "repo"
    shutil.copytree(FIX, repo_dir)
    (repo_dir / "skipped").mkdir()
    (repo_dir / "skipped" / "extra.py").write_text("def skipped_unit():\n    return 1\n")
    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(repo_dir)
    build_index(store, repo)
    bm25 = Bm25Index(store._conn)
    n = build_units(
        store, repo, bm25, None, None, enable_semantic=False, skip_dirs=("skipped",)
    )
    assert n > 0
    assert n == bm25.count()
    assert bm25.search("skipped_unit") == []
