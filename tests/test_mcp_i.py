"""Phase I: MCP server contract tests.

Tools are tested via direct callable lookup on the server instance, plus
a real stdio JSON-RPC handshake smoke (initialize + tools/list).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from enki.mcp_server.server import create_server

FIX = Path(__file__).parent / "fixtures" / "demo_py"

EXPECTED_TOOLS = {
    "open_project", "get_project_state", "get_project_rules",
    "search_code", "lexical_search", "find_symbol", "find_file",
    "get_symbol", "find_callers", "find_callees", "get_file_outline",
    "get_neighbors", "get_dependencies", "get_reverse_dependencies",
    "trace_path", "impact_analysis",
    "route_memory", "search_memory",
    "get_symbol_history",
    "verify_claim", "check_staleness",
    "build_context", "understand_task",
}


@pytest.fixture(scope="session")
def indexed_repo(tmp_path_factory) -> Path:
    """Copy demo_py to tmp and index it so MCP _store_for finds .enki/rig.db."""
    import shutil

    from enki.graph.build import build_index, repo_context
    from enki.graph.store import GraphStore

    repo = tmp_path_factory.mktemp("mcp_repo")
    shutil.copytree(FIX, repo, dirs_exist_ok=True)
    store = GraphStore(repo / ".enki" / "rig.db")
    build_index(store, repo_context(repo))
    store.close()
    return repo


@pytest.fixture()
def server():
    return create_server()


def _tool_fn(server, name):
    fn = server._tool_manager._tools.get(name)
    assert fn is not None, f"tool {name} not registered"
    return fn.fn if hasattr(fn, "fn") else fn


def test_all_tools_registered(server) -> None:
    names = set(server._tool_manager._tools)
    missing = EXPECTED_TOOLS - names
    assert not missing, f"missing tools: {missing}"


def test_open_project(server, indexed_repo) -> None:
    fn = _tool_fn(server, "open_project")
    res = fn(str(indexed_repo))
    assert res["nodes"] > 0
    assert res["edges"] > 0


def test_open_project_not_indexed(server, tmp_path: Path) -> None:
    fn = _tool_fn(server, "open_project")
    with pytest.raises(ValueError) as e:
        fn(str(tmp_path / "nonexistent"))
    assert "NOT_INDEXED" in str(e.value)


def test_find_symbol_and_get_symbol(server, indexed_repo) -> None:
    fn = _tool_fn(server, "find_symbol")
    rows = fn("helper", str(indexed_repo))
    assert rows
    assert any(r["fqname"] == "utils.helper" for r in rows)
    g = _tool_fn(server, "get_symbol")("zzz_missing_symbol", str(indexed_repo))
    assert "NO_EVIDENCE" in str(g.get("error", ""))


def test_find_callers_callees(server, indexed_repo) -> None:
    fn = _tool_fn(server, "find_callers")
    callers = fn("utils.helper", str(indexed_repo))
    assert any(c["src_fqname"] == "main.run" for c in callers)
    callees = _tool_fn(server, "find_callees")("main.run", str(indexed_repo))
    assert any(c["dst_fqname"] == "utils.helper" for c in callees)


def test_hybrid_search(server, indexed_repo) -> None:
    fn = _tool_fn(server, "search_code")
    res = fn("helper", str(indexed_repo), 5)
    assert res
    assert res[0]["fqname"] == "utils.helper"


def test_get_neighbors_and_impact(server, indexed_repo) -> None:
    fn = _tool_fn(server, "get_neighbors")
    nb = fn("utils.helper", str(indexed_repo), ["CALLS"], "in", 2)
    assert any(n["fqname"] == "main.run" for n in nb)
    imp = _tool_fn(server, "impact_analysis")("utils.helper", str(indexed_repo), 2)
    assert imp["impact_count"] >= 2
    assert any(i["fqname"] == "main.App.call_run" for i in imp["impacted"])


def test_trace_path(server, indexed_repo) -> None:
    fn = _tool_fn(server, "trace_path")
    path = fn("main.run", "utils.helper", str(indexed_repo), 4)
    assert path[0]["fqname"] == "main.run"
    assert path[-1]["fqname"] == "utils.helper"


def test_verify_claim_tool(server, indexed_repo) -> None:
    fn = _tool_fn(server, "verify_claim")
    ok = fn("main.run calls utils.helper", str(indexed_repo))
    assert ok["status"] == "VERIFIED"
    bad = fn("QuantumTeleporter calls NanoCryptoEngine", str(indexed_repo))
    assert bad["status"] != "VERIFIED"
    assert bad["did_you_mean"] or bad["missing"]


def test_build_context_and_understand_task(server, indexed_repo) -> None:
    fn = _tool_fn(server, "understand_task")
    pkg = fn("helper", str(indexed_repo), 800)
    assert pkg["used"] <= pkg["budget"]
    assert "ENTRY_POINTS" in pkg["sections"]
    assert pkg["unknowns"]


def test_memory_tools(server, tmp_path, monkeypatch) -> None:
    from enki.memory.routing import MemoryIndex

    mem_dir = tmp_path / "memory"
    (mem_dir / "feedback").mkdir(parents=True)
    (mem_dir / "feedback" / "feedback_routing.md").write_text(
        "---\nname: routing rule\ntype: feedback\n---\n"
        "enki phase mcp memory routing rule\n",
        encoding="utf-8",
    )
    db = tmp_path / "memory.db"
    idx = MemoryIndex(db)
    idx.rebuild(mem_dir)
    idx.close()
    monkeypatch.setenv("ENKI_MEMORY_DB", str(db))

    fn = _tool_fn(server, "route_memory")
    res = fn("enki phase mcp", 3)
    assert isinstance(res, list) and res
    assert any("feedback_routing" in str(r.get("rel_path", "")) for r in res)
    sm = _tool_fn(server, "search_memory")
    hits = sm("enki phase", 5)
    assert isinstance(hits, list) and hits


def test_staleness_tool(server, indexed_repo) -> None:
    fn = _tool_fn(server, "check_staleness")
    ok = fn("helper", str(indexed_repo))
    assert ok["verdict"] in ("OK", "SYMBOL_CHANGED")
    missing = fn("zzz_not_there", str(indexed_repo))
    assert missing["verdict"] in ("NO_EVIDENCE", "SYMBOL_GONE")


def test_stdio_handshake() -> None:
    """Real MCP stdio smoke: initialize + tools/list."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "enki.mcp_server.server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=str(Path(__file__).parent.parent),
    )
    try:
        # initialize
        req = {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {}, "clientInfo": {"name": "test", "version": "0"},
            },
        }
        proc.stdin.write(json.dumps(req).encode() + b"\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        resp = json.loads(line)
        assert resp.get("id") == 1
        assert "result" in resp

        # tools/list
        req2 = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        proc.stdin.write(json.dumps(req2).encode() + b"\n")
        proc.stdin.flush()
        line2 = proc.stdout.readline()
        resp2 = json.loads(line2)
        tools = {t["name"] for t in resp2["result"]["tools"]}
        assert "understand_task" in tools
        assert "search_code" in tools
        assert "verify_claim" in tools
    finally:
        proc.kill()