"""MCP server. understand_task = high-level entry; primitives below.

Errors: NOT_INDEXED / STALE_INDEX / AMBIGUOUS / NO_EVIDENCE / BUDGET_EXCEEDED.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from enki.graph.build import repo_context
from enki.graph.queries import GraphQueries
from enki.graph.store import GraphStore


def _store_for(repo_path: str) -> tuple[GraphStore, str]:
    """Open store for repo; raises with NOT_INDEXED-style message if missing."""
    repo = repo_context(repo_path)
    db = Path(repo.path) / ".enki" / "rig.db"
    if not db.exists():
        raise ValueError(f"NOT_INDEXED: run `enki --repo {repo.path} index` first")
    store = GraphStore(db)
    return store, repo.repo_id


def _lazy_retrieval(args: dict[str, Any]) -> tuple[GraphStore, str, Any, Any]:
    from enki.index.bm25 import Bm25Index
    from enki.index.embeddings import FastEmbedProvider
    from enki.index.vector_store import VectorStore
    from enki.retrieval.search import HybridSearcher

    store, repo_id = _store_for(str(args.get("repo", ".")))
    bm25 = Bm25Index(store._conn)
    vectors = embedder = None
    try:
        embedder = FastEmbedProvider()
        vectors = VectorStore(store._conn, dim=embedder.dim)
        if vectors.count() == 0:
            vectors = embedder = None
    except Exception:  # noqa: BLE001
        vectors = embedder = None
    searcher = HybridSearcher(store, bm25, vectors, embedder, repo_id)
    return store, repo_id, searcher, bm25


def create_server() -> MCPServer:
    mcp = MCPServer("enki")

    # ---------------- PROJECT ----------------

    @mcp.tool()
    def open_project(repo: str = ".") -> dict[str, object]:
        """Open a repository: returns state (commit, counts) or NOT_INDEXED."""
        store, repo_id = _store_for(repo)
        ctx = repo_context(repo)
        return {
            "repo": str(ctx.path),
            "branch": ctx.branch,
            "commit": ctx.commit_sha,
            "nodes": store.count_nodes(repo_id),
            "edges": store.count_edges(repo_id),
        }

    @mcp.tool()
    def get_project_state(repo: str = ".") -> dict[str, object]:
        return open_project(repo)

    @mcp.tool()
    def get_project_rules(repo: str = ".") -> dict[str, object]:
        """Project constitution (repo CLAUDE.md/AGENTS.md) if present."""
        path = Path(repo_context(repo).path)
        rules: dict[str, str] = {}
        for name in ("CLAUDE.md", "AGENTS.md"):
            f = path / name
            if f.exists():
                rules[name] = f.read_text(encoding="utf-8", errors="replace")[:8000]
        return {"files": list(rules), "rules": rules}

    # ---------------- SEARCH ----------------

    @mcp.tool()
    def search_code(query: str, repo: str = ".", k: int = 10) -> list[dict[str, object]]:
        """Hybrid code search (exact + BM25 + semantic, RRF fusion)."""
        store, _, searcher, _ = _lazy_retrieval({"repo": repo})
        try:
            return [
                {
                    "unit_id": r.unit_id,
                    "fqname": r.fqname,
                    "kind": r.kind,
                    "file": r.file_path,
                    "score": round(r.score, 4),
                    "sources": r.sources,
                }
                for r in searcher.search(query)[:k]
            ]
        finally:
            store.close()

    @mcp.tool()
    def lexical_search(query: str, repo: str = ".", k: int = 10) -> list[dict[str, object]]:
        store, _, _, bm25 = _lazy_retrieval({"repo": repo})
        try:
            return bm25.search(query, limit=k)
        finally:
            store.close()

    @mcp.tool()
    def find_symbol(name: str, repo: str = ".") -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            rows = store.find_symbols(name, repo_id=repo_id)
            if not rows:
                rows = store.find_by_fqname(name, repo_id=repo_id)
            return rows
        finally:
            store.close()

    @mcp.tool()
    def find_file(path: str, repo: str = ".") -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            rows = store._conn.execute(
                "SELECT node_id, fqname, kind, file_path FROM nodes "
                "WHERE repo_id = ? AND kind = 'FILE' AND file_path LIKE ? LIMIT 20",
                (repo_id, f"%{path}%"),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            store.close()

    # ---------------- STRUCTURE ----------------

    @mcp.tool()
    def get_symbol(name: str, repo: str = ".") -> dict[str, object]:
        rows = find_symbol(name, repo)
        if not rows:
            return {"error": f"NO_EVIDENCE: {name!r} not found in current view"}
        return dict(rows[0])

    @mcp.tool()
    def find_callers(symbol: str, repo: str = ".") -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            rows = store.find_symbols(symbol, repo_id=repo_id) or store.find_by_fqname(symbol, repo_id=repo_id)
            if not rows:
                return [{"error": f"NO_EVIDENCE: {symbol!r} not found"}]
            return store.callers_of(str(rows[0]["node_id"]), repo_id)
        finally:
            store.close()

    @mcp.tool()
    def find_callees(symbol: str, repo: str = ".") -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            rows = store.find_symbols(symbol, repo_id=repo_id) or store.find_by_fqname(symbol, repo_id=repo_id)
            if not rows:
                return [{"error": f"NO_EVIDENCE: {symbol!r} not found"}]
            return store.callees_of(str(rows[0]["node_id"]), repo_id)
        finally:
            store.close()

    @mcp.tool()
    def get_file_outline(path: str, repo: str = ".") -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            rows = store._conn.execute(
                "SELECT node_id, name, fqname, kind, span FROM nodes "
                "WHERE repo_id = ? AND file_path = ? AND kind != 'FILE' "
                "AND valid_to_commit IS NULL ORDER BY json_extract(span, '$.start_line') LIMIT 100",
                (repo_id, path),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            store.close()

    # ---------------- GRAPH ----------------

    @mcp.tool()
    def get_neighbors(
        symbol: str, repo: str = ".", edge_types: list[str] | None = None,
        direction: str = "out", depth: int = 1,
    ) -> list[dict[str, object]]:
        """Bounded graph neighbors (edge types filterable)."""
        from enki.core.models import EdgeType

        store, repo_id = _store_for(repo)
        try:
            rows = store.find_symbols(symbol, repo_id=repo_id) or store.find_by_fqname(symbol, repo_id=repo_id)
            if not rows:
                return [{"error": f"NO_EVIDENCE: {symbol!r} not found"}]
            ets = [EdgeType(e) for e in edge_types] if edge_types else None
            return GraphQueries(store).reachable(
                str(rows[0]["node_id"]), edge_types=ets, direction=direction, max_depth=depth
            )
        finally:
            store.close()

    @mcp.tool()
    def get_dependencies(symbol: str, repo: str = ".") -> list[dict[str, object]]:
        return get_neighbors(symbol, repo, ["CALLS", "IMPORTS", "INCLUDES", "DEPENDS_ON"], "out", 1)

    @mcp.tool()
    def get_reverse_dependencies(symbol: str, repo: str = ".") -> list[dict[str, object]]:
        return get_neighbors(symbol, repo, ["CALLS", "IMPORTS", "INCLUDES", "DEPENDS_ON"], "in", 1)

    @mcp.tool()
    def trace_path(symbol_a: str, symbol_b: str, repo: str = ".", depth: int = 6) -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            a = store.find_symbols(symbol_a, repo_id=repo_id) or store.find_by_fqname(symbol_a, repo_id=repo_id)
            b = store.find_symbols(symbol_b, repo_id=repo_id) or store.find_by_fqname(symbol_b, repo_id=repo_id)
            if not a or not b:
                return [{"error": "NO_EVIDENCE: one of the symbols not found"}]
            return GraphQueries(store).path(str(a[0]["node_id"]), str(b[0]["node_id"]), max_depth=depth)
        finally:
            store.close()

    # ---------------- IMPACT ----------------

    @mcp.tool()
    def impact_analysis(symbol: str, repo: str = ".", depth: int = 2) -> dict[str, object]:
        store, repo_id = _store_for(repo)
        try:
            rows = store.find_symbols(symbol, repo_id=repo_id) or store.find_by_fqname(symbol, repo_id=repo_id)
            if not rows:
                return {"error": f"NO_EVIDENCE: {symbol!r} not found"}
            impacted = GraphQueries(store).impact_set(str(rows[0]["node_id"]), max_depth=depth)
            return {
                "symbol": symbol,
                "impact_count": len(impacted),
                "impacted": impacted,
                "note": "bounded analysis; not exhaustive (evidence incomplete by design)",
            }
        finally:
            store.close()

    # ---------------- MEMORY ----------------

    @mcp.tool()
    def route_memory(topic: str, k: int = 5) -> list[dict[str, object]]:
        from enki.memory.routing import MemoryIndex

        idx = MemoryIndex()
        try:
            return idx.route(topic, limit=k)
        finally:
            idx.close()

    @mcp.tool()
    def search_memory(query: str, k: int = 10) -> list[dict[str, object]]:
        from enki.memory.routing import MemoryIndex

        idx = MemoryIndex()
        try:
            return idx.search(query, limit=k)
        finally:
            idx.close()

    # ---------------- HISTORY ----------------

    @mcp.tool()
    def get_symbol_history(name: str, repo: str = ".") -> list[dict[str, object]]:
        store, repo_id = _store_for(repo)
        try:
            return store.symbol_history(name, repo_id)
        finally:
            store.close()

    # ---------------- GROUNDING ----------------

    @mcp.tool()
    def verify_claim(claim: str, repo: str = ".") -> dict[str, object]:
        from enki.grounding.verify import ClaimVerifier

        store, repo_id = _store_for(repo)
        try:
            ev = ClaimVerifier(store, repo_id).verify(claim)
            return {
                "claim": claim,
                "status": ev.status,
                "evidence": ev.findings,
                "missing": ev.reasons,
                "did_you_mean": ev.candidates,
                "checked": ev.checked,
            }
        finally:
            store.close()

    @mcp.tool()
    def check_staleness(symbol: str, repo: str = ".") -> dict[str, object]:
        from enki.temporal.model import check_claim_staleness

        store, repo_id = _store_for(repo)
        try:
            r = check_claim_staleness(store._conn, repo_id, "mcp-staleness-check", symbol)
            return {
                "symbol": symbol,
                "exists": r.symbol_exists,
                "current": r.symbol_current,
                "verdict": r.staleness_kind,
                "note": "memory is never deleted; mark stale and link to current state",
            }
        finally:
            store.close()

    # ---------------- CONTEXT ----------------

    @mcp.tool()
    def build_context(task: str, repo: str = ".", budget: int = 1500) -> dict[str, object]:
        from enki.context.builder import ContextBuilder

        store, repo_id, searcher, _ = _lazy_retrieval({"repo": repo})
        try:
            ctx = repo_context(repo)
            builder = ContextBuilder(store, searcher, repo_id, str(ctx.path), ctx.branch, ctx.commit_sha)
            pkg = builder.build(task, token_budget=budget)
            return {
                "task": task,
                "budget": pkg.token_budget,
                "used": pkg.tokens_used,
                "sections": pkg.sections,
                "unknowns": pkg.unknowns,
            }
        finally:
            store.close()

    @mcp.tool()
    def understand_task(task: str, repo: str = ".", budget: int = 1500) -> dict[str, object]:
        """High-level entry: context package + evidence + unknowns."""
        return build_context(task, repo, budget)

    return mcp


def main() -> None:
    server = create_server()
    server.run()


if __name__ == "__main__":
    main()