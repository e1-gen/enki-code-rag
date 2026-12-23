"""End-to-end: index fixture -> RIG in SQLite -> queries -> deterministic rebuild."""

from __future__ import annotations

from pathlib import Path

import pytest

from enki.core.models import EdgeType
from enki.graph.build import build_index, repo_context
from enki.graph.store import GraphStore, schema_version

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def store(tmp_path: Path) -> GraphStore:
    return GraphStore(tmp_path / "rig.db")


def test_index_demo_py(store: GraphStore) -> None:
    repo = repo_context(FIX / "demo_py")
    stats = build_index(store, repo)
    assert stats.errors == 0
    assert stats.files_parsed == 2
    assert stats.symbols >= 11  # run/start/App/3 methods/CONST/helper/greeter/Base/2 methods

    # exact symbol lookup
    rows = store.find_symbols("helper", repo_id=repo.repo_id)
    assert len(rows) == 1
    assert rows[0]["fqname"] == "utils.helper"
    assert rows[0]["valid_from_commit"] == repo.commit_sha

    rows = store.find_symbols("method", repo_id=repo.repo_id)
    assert {r["fqname"] for r in rows} == {"utils.Base.method", "utils.Derived.method"}

    # python CALLS edges are RESOLVED
    calls = store.edges_of_type(EdgeType.CALLS, repo.repo_id)
    assert calls
    assert all(c["provenance_type"] == "RESOLVED" for c in calls)
    assert all(c["method"] == "ts-python-call" for c in calls)

    # run -> helper (cross-file via import)
    run_node = next(
        n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.run"
    )
    callees = store.callees_of(run_node.node_id, repo.repo_id)
    assert {c["dst_fqname"] for c in callees} == {"utils.helper"}

    # start -> run, greeter
    start_node = next(
        n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.start"
    )
    callees = store.callees_of(start_node.node_id, repo.repo_id)
    assert {c["dst_fqname"] for c in callees} == {"main.run", "utils.greeter"}

    # INHERITS Derived -> Base
    inherits = store.edges_of_type(EdgeType.INHERITS, repo.repo_id)
    assert len(inherits) == 1
    assert inherits[0]["src_fqname"] == "utils.Derived"
    assert inherits[0]["dst_fqname"] == "utils.Base"

    # OVERRIDES Derived.method -> Base.method
    overrides = store.edges_of_type(EdgeType.OVERRIDES, repo.repo_id)
    assert len(overrides) == 1
    assert overrides[0]["src_fqname"] == "utils.Derived.method"
    assert overrides[0]["dst_fqname"] == "utils.Base.method"

    # provenance fields complete on every edge
    for c in calls:
        assert c["evidence_file"] and c["extractor"] and c["extractor_version"]
        assert c["commit_sha"] == repo.commit_sha
        assert c["valid_to_commit"] is None


def test_index_demo_cpp(store: GraphStore) -> None:
    repo = repo_context(FIX / "demo_cpp")
    stats = build_index(store, repo)
    assert stats.errors == 0
    assert stats.files_parsed == 2

    rows = store.find_symbols("global_helper", repo_id=repo.repo_id)
    assert len(rows) >= 1

    # lexical call candidates are INFERRED (Phase B honesty)
    calls = store.edges_of_type(EdgeType.CALLS, repo.repo_id)
    assert calls
    for c in calls:
        assert c["provenance_type"] == "INFERRED"
        assert c["method"] == "ts-lexical-call"
        assert c["confidence"] == 0.5

    # Widget::draw -> Widget::size (same-file lexical)
    draw = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "Widget::draw")
    callees = store.callees_of(draw.node_id, repo.repo_id)
    assert {c["dst_fqname"] for c in callees} == {"Widget::size"}

    # INCLUDES main.cpp -> header.h
    includes = store.edges_of_type(EdgeType.INCLUDES, repo.repo_id)
    assert len(includes) == 1
    assert includes[0]["provenance_type"] == "RESOLVED"
    assert includes[0]["dst_fqname"] == "header.h"


def test_rebuild_deterministic_ids(tmp_path: Path) -> None:
    """rebuild --from-scratch must reproduce identical node/edge id sets."""
    repo = repo_context(FIX / "demo_py")
    db1 = tmp_path / "a.db"
    db2 = tmp_path / "b.db"
    s1, s2 = GraphStore(db1), GraphStore(db2)
    build_index(s1, repo)
    build_index(s2, repo)
    assert s1.all_node_ids(repo.repo_id) == s2.all_node_ids(repo.repo_id)
    assert s1.all_edge_ids(repo.repo_id) == s2.all_edge_ids(repo.repo_id)
    s1.close()
    s2.close()


def test_schema_version(store: GraphStore) -> None:
    assert schema_version(store.db_path) >= 1

def test_parallel_index_matches_serial(tmp_path: Path) -> None:
    """Parallel parse produces identical current view to serial parse."""
    repo = repo_context(FIX)
    db1, db2 = tmp_path / "s.db", tmp_path / "p.db"
    s1, s2 = GraphStore(db1), GraphStore(db2)
    build_index(s1, repo)
    build_index(s2, repo, processes=4)
    assert s1.all_node_ids(repo.repo_id) == s2.all_node_ids(repo.repo_id)
    assert s1.all_edge_ids(repo.repo_id) == s2.all_edge_ids(repo.repo_id)
    s1.close()
    s2.close()


def test_store_counts_match_id_sets(store: GraphStore) -> None:
    """count_* and all_*_ids describe the same current view."""
    repo = repo_context(FIX / "demo_py")
    build_index(store, repo)
    assert store.count_nodes(repo.repo_id) == len(store.all_node_ids(repo.repo_id))
    assert store.count_edges(repo.repo_id) == len(store.all_edge_ids(repo.repo_id))


def test_callers_mirror_callees(store: GraphStore) -> None:
    repo = repo_context(FIX / "demo_py")
    build_index(store, repo)
    helper = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "utils.helper")
    callers = store.callers_of(helper.node_id, repo.repo_id)
    assert {c["src_fqname"] for c in callers} == {"main.run"}
    assert all(c["src_file"] for c in callers)
