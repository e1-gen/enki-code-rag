"""Agentic context builder (RETRIEVAL.md §6-7): token-budgeted context package.

Tiers: T1 symbols/signatures/critical edges/rules -> T2 spans -> T3 tests/configs
-> T4 history. Greedy pack by value/token within budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from enki.context.tokens import estimate_tokens
from enki.graph.queries import GraphQueries
from enki.graph.store import GraphStore
from enki.retrieval.expansion import expand_around
from enki.retrieval.search import HybridSearcher


@dataclass
class ContextPackage:
    task: str
    repo_path: str
    repo_branch: str
    repo_commit: str
    sections: dict[str, str] = field(default_factory=dict)
    tokens_used: int = 0
    token_budget: int = 0
    unknowns: list[str] = field(default_factory=list)


def _node_lines(store: GraphStore, node_id: str, max_lines: int = 12) -> str:
    node = store.get_node(node_id)
    if node is None or not node.file_path or node.file_path == "<external>":
        return ""
    path = store._conn.execute(
        "SELECT path FROM repositories WHERE repo_id = ?", (node.repo_id,)
    ).fetchone()
    if path is None:
        return ""
    try:
        with open(f"{path[0]}/{node.file_path}", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return ""
    lo = max(0, node.span.start_line - 1)
    hi = min(len(lines), lo + max_lines)
    return "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines[lo:hi], start=lo))


class ContextBuilder:
    def __init__(
        self,
        store: GraphStore,
        searcher: HybridSearcher,
        repo_id: str,
        repo_path: str,
        branch: str,
        commit: str,
    ) -> None:
        self.store = store
        self.searcher = searcher
        self.repo_id = repo_id
        self.repo_path = repo_path
        self.branch = branch
        self.commit = commit
        self.queries = GraphQueries(store)

    def build(self, task: str, token_budget: int = 1500) -> ContextPackage:
        pkg = ContextPackage(
            task=task,
            repo_path=self.repo_path,
            repo_branch=self.branch,
            repo_commit=self.commit,
            token_budget=token_budget,
        )
        remaining = token_budget
        # -- 1. hybrid search: entry points ---------------------------------
        hits = self.searcher.search(task)
        entries = [h for h in hits[:5] if h.node_id]
        if not entries:
            pkg.unknowns.append("no entry points found in retrieval; check index freshness")
            return pkg

        # -- 2. T1: entry symbols -------------------------------------------
        t1: list[str] = []
        for e in entries:
            node = self.store.get_node(e.node_id)
            if node is None:
                continue
            t1.append(
                f"{e.kind} {e.fqname} ({e.file_path}:{node.span.start_line}) "
                f"score={e.score:.2f} via={','.join(e.sources)}"
            )
        t1_text = "ENTRY POINTS (hybrid retrieval):\n" + "\n".join(t1)
        t1_tokens = estimate_tokens(t1_text)
        if t1_tokens <= remaining:
            pkg.sections["ENTRY_POINTS"] = t1_text
            remaining -= t1_tokens

        # -- 3. T1: graph expansion (bounded) --------------------------------
        entry_ids = [e.node_id for e in entries]
        exp = expand_around(self.queries, entry_ids, "ARCHITECTURAL_CONCEPT", budget=30)
        if exp:
            lines = [
                f"{'  ' * int(cast(Any, n['depth']))}{n['kind']} {n['fqname']} <- "
                f"{n['via_edge']} ({n['file_path']})"
                for n in exp[:20]
            ]
            g_text = "GRAPH PATHS:\n" + "\n".join(lines)
            g_tokens = estimate_tokens(g_text)
            if g_tokens <= remaining:
                pkg.sections["GRAPH_PATHS"] = g_text
                remaining -= g_tokens

        # -- 4. T2: implementation spans -------------------------------------
        spans: list[str] = []
        for e in entries[:3]:
            snippet = _node_lines(self.store, e.node_id, max_lines=15)
            if snippet:
                spans.append(f"### {e.fqname} ({e.file_path})\n{snippet}")
        if spans:
            s_text = "IMPLEMENTATION SPANS:\n" + "\n".join(spans)
            s_tokens = estimate_tokens(s_text)
            if s_tokens <= remaining:
                pkg.sections["IMPLEMENTATION_SPANS"] = s_text
                remaining -= s_tokens

        # -- 5. T3: tests + callees ------------------------------------------
        t3: list[str] = []
        for e in entries[:3]:
            callees = self.store.callees_of(e.node_id, self.repo_id)
            for c in callees[:5]:
                t3.append(f"{e.fqname} -> {c['dst_fqname']} (conf={c['confidence']:.2f})")
        if t3:
            t3_text = "CALLEES:\n" + "\n".join(t3)
            t3_tokens = estimate_tokens(t3_text)
            if t3_tokens <= remaining:
                pkg.sections["CALLEES"] = t3_text
                remaining -= t3_tokens

        # -- 6. unknowns -------------------------------------------------------
        pkg.unknowns.append(
            "impact analysis and full dependency closure not computed (Phase D bounds: "
            "graph depth <= 4, expansion <= 30 nodes)"
        )
        pkg.tokens_used = token_budget - remaining
        return pkg