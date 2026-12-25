"""Cold-audit regression suite (fast, hermetic, Python 3.10+).

Covers the issues found during the external cold review: 3.10 datetime
compatibility, CLI help/rebuild path, splitter edge cases, docstring body
preservation, graph query bounds, edges-only rebuild parity, package import
resolution, git rename diffs, retrieval metrics, and repository hygiene.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from enki.cli import main as cli_main
from enki.core.models import Node, NodeKind, Span, node_id_for, now_iso
from enki.graph.build import IndexBuilder, build_index, repo_context
from enki.graph.queries import GraphQueries
from enki.graph.store import GraphStore
from enki.index.units import build_unit, recursive_code_split
from enki.parsers.python_extractor import PythonExtractor

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "demo_py"


def _copy_fixture(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(FIX, repo)
    return repo


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(
        repo, "-c", "user.name=t", "-c", "user.email=dev@localhost",
        "commit", "-q", "-m", message,
    )
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def test_python310_datetime_and_pyproject() -> None:
    assert now_iso().endswith("+00:00")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10"' in pyproject
    assert 'python_version = "3.10"' in pyproject
    # Regression: Python 3.11-only datetime.UTC import must not return.
    bad_import = "from datetime import " + "UTC"
    for path in ROOT.joinpath("enki").rglob("*.py"):
        assert bad_import not in path.read_text(encoding="utf-8")


def test_cli_help_for_root_and_all_subcommands() -> None:
    subcommands = [
        "index", "rebuild", "find-symbol", "search", "callers", "callees",
        "stats", "search-code", "eval-retrieval", "build-context",
        "graph-path", "impact", "memory-index", "memory-search",
        "memory-route", "memory-links", "ingest-commits", "history",
        "staleness", "verify-claim", "eval-grounding", "serve-mcp",
        "benchmark", "incremental",
    ]
    for args in (["--help"], *([sub, "--help"] for sub in subcommands)):
        proc = subprocess.run(
            [sys.executable, "-m", "enki", *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"enki {' '.join(args)} failed: {proc.stderr}"


def test_cli_rebuild_from_scratch_no_units(tmp_path: Path) -> None:
    repo = _copy_fixture(tmp_path)
    db = tmp_path / "rig.db"
    rc = cli_main([
        "--repo", str(repo), "--db", str(db),
        "rebuild", "--from-scratch", "--no-units",
    ])
    assert rc == 0
    store = GraphStore(db)
    try:
        repo_id = repo_context(repo).repo_id
        assert store.count_nodes(repo_id) > 0
        assert store.count_edges(repo_id) > 0
    finally:
        store.close()


def test_splitter_no_newlines_and_empty_separators() -> None:
    text = "".join(chr(0x4E00 + i) for i in range(95))
    for seps in ((), ("",)):
        chunks = recursive_code_split(
            text, chunk_size=25, chunk_overlap=5, separators=seps
        )
        assert chunks
        assert all(0 < len(c) <= 25 for c in chunks)
        assert set("".join(chunks)) == set(text)  # nothing truncated


def test_build_unit_multiline_docstring_keeps_body() -> None:
    node = Node(
        node_id=node_id_for("r", NodeKind.FUNCTION, "m.f", "m.py", "", "c"),
        repo_id="r",
        kind=NodeKind.FUNCTION,
        name="f",
        fqname="m.f",
        language="python",
        file_path="m.py",
        span=Span(1, 0, 8, 0),
        signature_hash="",
    )
    source = [
        "def f():",
        '    """multi',
        '    line doc"""',
        "    value = 42",
        "    return value",
    ]
    unit = build_unit(node, source)
    assert unit is not None
    for text in (unit.bm25_text, unit.embed_text):
        assert "multi" in text
        assert "line doc" in text
        assert "value = 42" in text
        assert "return value" in text


def test_graph_path_depth_self_and_empty_edge_filter(tmp_path: Path) -> None:
    repo_dir = _copy_fixture(tmp_path)
    repo = repo_context(repo_dir)
    store = GraphStore(tmp_path / "rig.db")
    build_index(store, repo)
    run = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "main.run")
    helper = next(n for n in store.iter_nodes(repo.repo_id) if n.fqname == "utils.helper")
    q = GraphQueries(store)
    assert q.path(run.node_id, helper.node_id, max_depth=0) == []
    assert len(q.path(run.node_id, helper.node_id, max_depth=2)) == 2
    self_path = q.path(run.node_id, run.node_id)
    assert len(self_path) == 1 and self_path[0]["fqname"] == "main.run"
    assert q.neighbors(run.node_id, edge_types=[])
    store.close()


def test_edges_only_rebuild_parity(tmp_path: Path) -> None:
    repo_dir = _copy_fixture(tmp_path)
    repo = repo_context(repo_dir)
    full = GraphStore(tmp_path / "full.db")
    build_index(full, repo)

    staged = GraphStore(tmp_path / "staged.db")
    builder = IndexBuilder(staged, repo)
    builder.build_nodes()
    staged._conn.commit()
    IndexBuilder(staged, repo).build_edges_parallel(processes=1)

    assert staged.all_edge_ids(repo.repo_id) == full.all_edge_ids(repo.repo_id)
    full.close()

    # edges-only on an empty DB must still persist nodes + edges consistently
    empty = GraphStore(tmp_path / "empty.db")
    IndexBuilder(empty, repo).build_edges_parallel(processes=1)
    assert empty.count_nodes(repo.repo_id) > 0
    assert empty.all_edge_ids(repo.repo_id) == staged.all_edge_ids(repo.repo_id)
    empty.close()
    staged.close()


def test_package_import_resolution_and_self_calls(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    pkg = repo_dir / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("def thing():\n    return 1\n", encoding="utf-8")
    (pkg / "helper.py").write_text("def assist():\n    return 2\n", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "from pkg import thing\n"
        "from .helper import assist\n"
        "class A:\n"
        "    def m(self):\n"
        "        return self.n()\n"
        "    def n(self):\n"
        "        return thing() + assist()\n",
        encoding="utf-8",
    )
    extracted = PythonExtractor().extract("pkg/mod.py", (pkg / "mod.py").read_bytes())
    assert any(
        i.module == "pkg.py" and not i.is_local and "thing" in i.names
        for i in extracted.imports
    )
    assert any(i.module == "pkg/helper.py" and i.is_local for i in extracted.imports)
    assert any(c.callee_name == "n" and c.resolved_fqname == "pkg.mod.A.n" for c in extracted.calls)

    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(repo_dir)
    build_index(store, repo)
    edges = store._conn.execute(
        "SELECT s.fqname AS src, d.fqname AS dst, e.edge_type, e.provenance_type "
        "FROM edges e JOIN nodes s ON s.node_id = e.src_node_id "
        "JOIN nodes d ON d.node_id = e.dst_node_id "
        "WHERE e.valid_to_commit IS NULL"
    ).fetchall()
    imports = {(r["src"], r["dst"]) for r in edges if r["edge_type"] == "IMPORTS"}
    assert ("pkg/mod.py", "pkg/__init__.py") in imports
    assert ("pkg/mod.py", "pkg/helper.py") in imports
    assert any(
        r["src"] == "pkg.mod.A.m" and r["dst"] == "pkg.mod.A.n"
        and r["provenance_type"] == "RESOLVED"
        for r in edges
        if r["edge_type"] == "CALLS"
    )
    store.close()


def test_changed_files_between_rename(tmp_path: Path) -> None:
    from enki.temporal.incremental import changed_files_between

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dev@localhost")
    _git(repo, "config", "user.name", "t")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    old = _commit(repo, "add a")
    _git(repo, "mv", "a.py", "b.py")
    new = _commit(repo, "rename a to b")
    modified, deleted = changed_files_between(repo, old, new)
    assert modified == ["b.py"]
    assert deleted == ["a.py"]


def test_dataset_and_metrics_edge_cases(tmp_path: Path) -> None:
    from enki.evals.dataset import resolve_ground_truth
    from enki.evals.metrics import evaluate_ranking

    repo_dir = _copy_fixture(tmp_path)
    repo = repo_context(repo_dir)
    store = GraphStore(tmp_path / "rig.db")
    build_index(store, repo)
    phantom = "a" * 40
    records = [
        {"query": "q1", "ground_truth": ["main.run", phantom]},
        {"query": "q2", "ground_truth": []},
    ]
    resolved, unresolved = resolve_ground_truth(records, store, repo.repo_id)
    assert len(resolved) == 1
    assert phantom in unresolved

    def retriever(query: str) -> list[dict[str, object]]:
        return [{"unit_id": resolved[0]["ground_truth"][0]}]  # type: ignore[index]

    metrics = evaluate_ranking(resolved, retriever, ks=(1,))
    assert metrics.hit_rate_at_k[1] == pytest.approx(1.0)
    assert metrics.recall_at_k[1] == pytest.approx(1.0)
    assert metrics.mrr == pytest.approx(1.0)
    store.close()


# SHA-256 hashes of normalized banned tokens and n-grams (no literals stored).
FORBIDDEN_MARKER_HASHES = frozenset(
    {
        "daf77695c90bdb91eee89d68c1c4810021268d994dbb4f927a9733fbd21a1a67",
        "cddd8294571f6cec2627da5ec7a4a6cf1c11a3f438796d534b326ed9bbc44bb4",
        "531968b3909a62d1212344a368f48ffdebf56e40740b4082d87e2640eb7461b9",
        "bcc6186c31bf4f80b960ea81faa23625f1b6b8e1604e1de9cec340f8888444b1",
        "ddc6839907d45ab6ce4f6cfc8f4e1937544a55e4e60d9c77b1eb336924e6d592",
        "0ebc6cdecbb58b302f2769692eef1e71cb3e53fd9de9d51b0f2d0bed111359e4",
        "a6c05632c95f08fd8b49b917790d54f2ca426ad9b389c3de759b691079664351",
        "99eb572482c36276bbc20463848ae074876c13ae52a2cd625c5d98edb1646949",
        "5ffbd8c421127cea634fe7281a0525e7ce240eb53e6f1f73e25b5afc667f1d6f",
        "48612313190bf21c3a72820dc8eed27e1caa541c9b62193e55e66baf174ff9a9",
    }
)


def _forbidden_hits(
    text: str,
    forbidden_hashes: frozenset[str] | set[str] = FORBIDDEN_MARKER_HASHES,
) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    hits: set[str] = set()
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            digest = hashlib.sha256(" ".join(tokens[i:i + n]).encode("utf-8")).hexdigest()
            if digest in forbidden_hashes:
                hits.add(digest)
    return hits


def test_repository_hygiene_no_internal_markers() -> None:
    # Positive control: a runtime synthetic marker must fail by its SHA-256 digest.
    synthetic = "marker" + secrets.token_hex(12)
    synthetic_hashes = frozenset({hashlib.sha256(synthetic.encode("utf-8")).hexdigest()})
    assert _forbidden_hits(f"prefix {synthetic} suffix", synthetic_hashes)
    assert not _forbidden_hits(f"prefix {secrets.token_hex(12)} suffix", synthetic_hashes)

    ip_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    skip_dirs = {
        ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        ".venv", "venv", "build", "dist",
    }
    scanned: set[Path] = set()
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative_parts = path.relative_to(ROOT).parts
        if any(part in skip_dirs or part.endswith(".egg-info") for part in relative_parts):
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        assert not _forbidden_hits(content), f"{path}: forbidden marker hash hit"
        assert not ip_re.search(content), f"{path}: raw IP address leaked"
        scanned.add(path.resolve())
    assert Path(__file__).resolve() in scanned
