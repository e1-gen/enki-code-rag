"""Phase F: temporal model (commit ordering, bitemporal queries, staleness)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from enki.core.models import EdgeType, NodeKind
from enki.graph.build import build_index, repo_context
from enki.graph.store import GraphStore
from enki.temporal.model import (
    active_at,
    check_claim_staleness,
    current_view_at,
    ingest_commits,
    is_ancestor_or_equal,
)

FIX = Path(__file__).parent / "fixtures" / "demo_py"


@pytest.fixture()
def store(tmp_path: Path) -> GraphStore:
    s = GraphStore(tmp_path / "rig.db")
    build_index(s, repo_context(FIX))
    return s


def test_commits_ingested(tmp_path: Path) -> None:
    repo = repo_context(FIX)
    conn = sqlite3.connect(tmp_path / "c.db")
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS commits ("
        "repo_id TEXT NOT NULL, branch TEXT NOT NULL, sha TEXT NOT NULL, "
        "author_time TEXT, topo_index INTEGER, PRIMARY KEY (repo_id, branch, sha))"
    )
    n = ingest_commits(conn, str(repo.path), repo.repo_id)
    assert n > 0
    rows = conn.execute("SELECT sha, topo_index FROM commits ORDER BY topo_index LIMIT 3").fetchall()
    assert rows[0][1] == 0  # HEAD is topo 0
    conn.close()


def test_is_ancestor_or_equal(store: GraphStore) -> None:
    conn = store._conn
    repo = repo_context(FIX)
    ingest_commits(conn, str(repo.path), repo.repo_id)
    head = conn.execute("SELECT sha FROM commits ORDER BY topo_index LIMIT 1").fetchone()
    old = conn.execute("SELECT sha FROM commits ORDER BY topo_index DESC LIMIT 1").fetchone()
    assert head is not None and old is not None
    assert is_ancestor_or_equal(conn, repo.repo_id, head[0], head[0])  # equal
    if old[0] == head[0]:
        conn.execute(
            "INSERT INTO commits(repo_id, branch, sha, author_time, topo_index) VALUES (?, 'main', '0000000parent', '2026-01-01T00:00:00Z', 1)",
            (repo.repo_id,),
        )
        old = ("0000000parent",)
    # old commit is an ancestor of head (topo: 0 = newest)
    assert is_ancestor_or_equal(conn, repo.repo_id, old[0], head[0])
    # head is NOT an ancestor of old
    assert not is_ancestor_or_equal(conn, repo.repo_id, head[0], old[0])


def test_active_at_current(store: GraphStore) -> None:
    repo = repo_context(FIX)
    ingest_commits(store._conn, str(repo.path), repo.repo_id)
    helper = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "utils.helper")
    # current-view nodes have valid_to NULL -> active at HEAD
    head = store._conn.execute("SELECT sha FROM commits ORDER BY topo_index LIMIT 1").fetchone()[0]
    assert active_at(store._conn, repo.repo_id, head, "nodes", helper.node_id)
    # active at the node's own valid_from
    assert active_at(store._conn, repo.repo_id, helper.valid_from_commit, "nodes", helper.node_id)


def test_current_view_at_head(store: GraphStore) -> None:
    repo = repo_context(FIX)
    ingest_commits(store._conn, str(repo.path), repo.repo_id)
    head = store._conn.execute("SELECT sha FROM commits ORDER BY topo_index LIMIT 1").fetchone()[0]
    view = current_view_at(store._conn, repo.repo_id, head)
    assert any(n["fqname"] == "utils.helper" for n in view)
    assert len(view) == store.count_nodes(repo.repo_id)  # all current


def test_symbol_history(store: GraphStore) -> None:
    repo = repo_context(FIX)
    rows = store.symbol_history("helper", repo.repo_id)
    assert rows
    assert rows[0]["valid_to_commit"] is None  # current version open
    assert rows[0]["fqname"] == "utils.helper"


def test_staleness_ok(store: GraphStore) -> None:
    repo = repo_context(FIX)
    r = check_claim_staleness(store._conn, repo.repo_id, "helper owns auth", "helper")
    assert r.staleness_kind == "OK"
    assert r.symbol_exists and r.symbol_current


def test_staleness_gone(store: GraphStore) -> None:
    repo = repo_context(FIX)
    r = check_claim_staleness(store._conn, repo.repo_id, "old func used", "definitely_not_there_zz")
    assert r.staleness_kind == "NO_EVIDENCE"
    assert not r.symbol_exists


def test_staleness_does_not_delete(store: GraphStore) -> None:
    """Memory is never deleted: check_claim_staleness only reports, memory stays."""
    repo = repo_context(FIX)
    before = store.count_nodes(repo.repo_id)
    check_claim_staleness(store._conn, repo.repo_id, "x", "zzz_missing")
    assert store.count_nodes(repo.repo_id) == before

def test_staleness_by_fqname(store: GraphStore) -> None:
    """QA F1: fqname matching."""
    repo = repo_context(FIX)
    r = check_claim_staleness(store._conn, repo.repo_id, "claim", "utils.helper")
    assert r.staleness_kind == "OK"
    assert r.symbol_exists


def test_staleness_symbol_gone(store: GraphStore) -> None:
    """QA F4: SYMBOL_GONE when only historical (closed) versions exist."""
    repo = repo_context(FIX)
    helper = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "utils.helper")
    # simulate historical node: close the current one
    store._conn.execute(
        "UPDATE nodes SET valid_to_commit = ? WHERE node_id = ?",
        ("deadbeef", helper.node_id),
    )
    store._conn.commit()
    r = check_claim_staleness(store._conn, repo.repo_id, "claim", "helper")
    assert r.staleness_kind == "SYMBOL_GONE"
    assert r.symbol_exists and not r.symbol_current


def test_staleness_changed(store: GraphStore) -> None:
    """QA F4: SYMBOL_CHANGED when spans differ across versions."""
    repo = repo_context(FIX)
    # add an old version with a different span
    from enki.core.models import Node, Span, node_id_for, now_iso

    old = Node(
        node_id=node_id_for(repo.repo_id, NodeKind.FUNCTION, "utils.helper", "utils.py", "", "oldc0de"),
        repo_id=repo.repo_id,
        kind=NodeKind.FUNCTION,
        name="helper",
        fqname="utils.helper",
        language="python",
        file_path="utils.py",
        span=Span(1, 0, 2, 0),
        signature_hash="",
        valid_from_commit="oldc0de",
        valid_to_commit="newc0de",
        observed_at=now_iso(),
        indexed_at=now_iso(),
    )
    store.upsert_node(old)
    r = check_claim_staleness(store._conn, repo.repo_id, "claim", "helper")
    assert r.staleness_kind == "SYMBOL_CHANGED"


def test_stale_marking_persisted(store: GraphStore) -> None:
    """QA F2: marking persists; memory itself never touched."""
    repo = repo_context(FIX)
    from enki.temporal.model import record_stale_marking

    r = check_claim_staleness(store._conn, repo.repo_id, "old claim", "zzz_missing")
    record_stale_marking(store._conn, repo.repo_id, r, "c0ffee", "2026-09-18T00:00:00Z")
    row = store._conn.execute(
        "SELECT verdict FROM staleness_reports WHERE symbol = 'zzz_missing'"
    ).fetchone()
    assert row is not None and row[0] == "NO_EVIDENCE"


def test_neighbors_at_commit(store: GraphStore) -> None:
    """QA F3: at_commit filtering on traversal."""
    from enki.graph.queries import GraphQueries

    repo = repo_context(FIX)
    run = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.run")
    gq = GraphQueries(store)
    nb_current = gq.neighbors(run.node_id, [EdgeType.CALLS], direction="out")
    assert nb_current  # current view has CALLS edges
    # at some ancient commit no edges existed -> empty (all nodes valid_from=HEAD)
    nb_old = gq.neighbors(
        run.node_id, [EdgeType.CALLS], direction="out", at_commit="0000000"
    )
    assert nb_old == []
