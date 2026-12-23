"""Phase H: incremental update engine tests.

Strategy: build full index at commit A, modify fixture files, apply
incremental update, and verify the current view equals a full rebuild
at the modified state.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from enki.graph.build import build_index, repo_context
from enki.graph.store import GraphStore
from enki.index.bm25 import Bm25Index
from enki.temporal.incremental import IncrementalUpdater, changed_files_between

FIX = Path(__file__).parent / "fixtures" / "demo_py"


def _git_commit(repo: Path, message: str) -> str:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", message],
        capture_output=True, check=True,
    )
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture()
def git_fixture(tmp_path: Path) -> Path:
    """Copy demo_py into a temp git repo with an initial commit."""
    repo = tmp_path / "repo"
    shutil.copytree(FIX, repo)
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q", "repo"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    _git_commit(repo, "init")
    return repo


def test_changed_files_between(git_fixture: Path) -> None:
    (git_fixture / "utils.py").write_text((git_fixture / "utils.py").read_text() + "\n\ndef new_func():\n    return 1\n")
    (git_fixture / "gone.py").write_text("x = 1\n")
    _git_commit(git_fixture, "change utils + add gone")
    old = subprocess.run(
        ["git", "-C", str(git_fixture), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    (git_fixture / "gone.py").unlink()
    new = _git_commit(git_fixture, "delete gone")
    mod, deleted = changed_files_between(git_fixture, old, new)
    assert "utils.py" not in mod  # unchanged between old..new
    assert "gone.py" in deleted


def test_incremental_matches_full_rebuild(git_fixture: Path) -> None:
    """Current view after incremental == current view after full rebuild."""
    old = subprocess.run(
        ["git", "-C", str(git_fixture), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    # 1) modify utils.py (add function) AND main.py (calling file — H1 regression)
    utils = (git_fixture / "utils.py").read_text()
    (git_fixture / "utils.py").write_text(utils + "\n\ndef brand_new_function():\n    return 42\n")
    main = (git_fixture / "main.py").read_text()
    (git_fixture / "main.py").write_text(main + "\n\ndef new_entry():\n    return helper() + brand_new_function()\n")
    _git_commit(git_fixture, "add function")
    new = subprocess.run(
        ["git", "-C", str(git_fixture), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    # full rebuild index at new state (reference)
    from enki.graph.build import build_units

    db_full = git_fixture / ".enki_full" / "rig.db"
    store_full = GraphStore(db_full)
    build_index(store_full, repo_context(git_fixture))
    bm25_full = Bm25Index(store_full._conn)
    build_units(store_full, repo_context(git_fixture), bm25_full, None, None, enable_semantic=False)
    full_fqnames = {n.fqname for n in store_full.iter_nodes(repo_context(git_fixture).repo_id)}

    # incremental index: start from OLD commit state, then update to NEW
    subprocess.run(["git", "-C", str(git_fixture), "checkout", "-q", old], check=True)
    db_inc = git_fixture / ".enki" / "rig.db"
    store_inc = GraphStore(db_inc)
    build_index(store_inc, repo_context(git_fixture))
    bm25_inc = Bm25Index(store_inc._conn)
    build_units(store_inc, repo_context(git_fixture), bm25_inc, None, None, enable_semantic=False)
    subprocess.run(["git", "-C", str(git_fixture), "checkout", "-q", new], check=True)

    updater = IncrementalUpdater(store_inc, repo_context(git_fixture), bm25_inc)
    stats = updater.update(old, new)
    assert stats.changed_files >= 1

    inc_fqnames = {n.fqname for n in store_inc.iter_nodes(repo_context(git_fixture).repo_id)}
    assert "utils.brand_new_function" in inc_fqnames  # new symbol present
    assert "main.new_entry" in inc_fqnames  # modified calling file re-parsed
    assert inc_fqnames == full_fqnames  # identical to full rebuild (semantic current view)

    def edge_pairs(store: GraphStore) -> set[tuple[str, str, str]]:
        rows = store._conn.execute(
            "SELECT s.fqname, d.fqname, e.edge_type FROM edges e "
            "JOIN nodes s ON s.node_id = e.src_node_id "
            "JOIN nodes d ON d.node_id = e.dst_node_id "
            "WHERE e.valid_to_commit IS NULL"
        ).fetchall()
        return {(r[0], r[1], r[2]) for r in rows}

    assert edge_pairs(store_inc) == edge_pairs(store_full)  # identical current view

    # units identical (semantic: same unit texts per node)
    def unit_map(store: GraphStore) -> set[tuple[str, str]]:
        rows = store._conn.execute(
            "SELECT n.fqname, u.text FROM search_units u JOIN nodes n ON n.node_id = u.node_id"
        ).fetchall()
        return {(r[0], r[1]) for r in rows}

    assert unit_map(store_inc) == unit_map(store_full)

    # closed old edge version preserved (history, not deleted)
    closed = store_inc._conn.execute(
        "SELECT COUNT(*) FROM edges WHERE valid_to_commit IS NOT NULL"
    ).fetchone()[0]
    assert closed >= 1  # history kept


def test_incremental_deleted_file(git_fixture: Path) -> None:
    (git_fixture / "extra.py").write_text("from utils import helper\n\ndef extra():\n    return helper()\n")
    _git_commit(git_fixture, "add extra")
    old = subprocess.run(
        ["git", "-C", str(git_fixture), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    (git_fixture / "extra.py").unlink()
    new = _git_commit(git_fixture, "remove extra")

    subprocess.run(["git", "-C", str(git_fixture), "checkout", "-q", old], check=True)
    store = GraphStore(git_fixture / ".enki" / "rig.db")
    build_index(store, repo_context(git_fixture))
    bm25 = Bm25Index(store._conn)
    subprocess.run(["git", "-C", str(git_fixture), "checkout", "-q", new], check=True)
    updater = IncrementalUpdater(store, repo_context(git_fixture), bm25)
    stats = updater.update(old, new)
    assert stats.deleted_files >= 1
    # extra.py nodes closed (history kept), not in current view
    node = store._conn.execute(
        "SELECT node_id FROM nodes WHERE file_path = 'extra.py' AND valid_to_commit IS NULL"
    ).fetchone()
    assert node is None
    closed = store._conn.execute(
        "SELECT COUNT(*) FROM nodes WHERE file_path = 'extra.py' AND valid_to_commit IS NOT NULL"
    ).fetchone()[0]
    assert closed >= 1