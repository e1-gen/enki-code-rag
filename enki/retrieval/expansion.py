"""Bounded graph expansion (RETRIEVAL.md §4). Ranks by edge type, depth, confidence."""

from __future__ import annotations

from typing import Any, cast

from enki.core.models import EdgeType
from enki.graph.queries import GraphQueries

# per query class: edge types + max depth (RETRIEVAL.md §4 defaults)
_CLASS_POLICY: dict[str, dict[str, object]] = {
    "EXACT_SYMBOL": {"edge_types": [EdgeType.CALLS, EdgeType.CONTAINS], "max_depth": 2},
    "ARCHITECTURAL_CONCEPT": {
        "edge_types": [EdgeType.CALLS, EdgeType.IMPORTS, EdgeType.INHERITS],
        "max_depth": 2,
    },
    "EXECUTION_FLOW": {"edge_types": [EdgeType.CALLS], "max_depth": 4},
    "DEPENDENCY": {
        "edge_types": [EdgeType.CALLS, EdgeType.IMPORTS, EdgeType.INCLUDES, EdgeType.DEPENDS_ON],
        "max_depth": 3,
    },
    "IMPACT_ANALYSIS": {"edge_types": [], "max_depth": 2},  # all edges
    "TEST_LOCATION": {"edge_types": [EdgeType.TESTS, EdgeType.CALLS], "max_depth": 2},
    "BUG_LOCATION": {"edge_types": [EdgeType.CALLS, EdgeType.CONTAINS], "max_depth": 2},
    "BUILD_SYSTEM": {"edge_types": [EdgeType.DEPENDS_ON, EdgeType.IMPORTS], "max_depth": 2},
    "UNKNOWN": {"edge_types": [EdgeType.CALLS, EdgeType.CONTAINS], "max_depth": 2},
}

# edge relevance weight for ranking (higher = more relevant to include first)
_EDGE_WEIGHT = {
    EdgeType.CALLS: 1.0,
    EdgeType.CONTAINS: 0.9,
    EdgeType.OVERRIDES: 0.9,
    EdgeType.INHERITS: 0.8,
    EdgeType.IMPLEMENTS: 0.8,
    EdgeType.IMPORTS: 0.7,
    EdgeType.INCLUDES: 0.7,
    EdgeType.DEPENDS_ON: 0.6,
    EdgeType.REFERENCES: 0.5,
    EdgeType.USES: 0.5,
    EdgeType.READS: 0.4,
    EdgeType.WRITES: 0.4,
}


def expansion_policy(task_class: str) -> tuple[list[EdgeType], int]:
    p = _CLASS_POLICY.get(task_class, _CLASS_POLICY["UNKNOWN"])
    ets = p["edge_types"]
    depth = p["max_depth"]
    return list(ets) if isinstance(ets, list) else [], int(depth) if isinstance(depth, int) else 2


def expand_around(
    queries: GraphQueries,
    entry_node_ids: list[str],
    task_class: str,
    budget: int = 40,
) -> list[dict[str, object]]:
    """Bounded expansion from entry nodes; ranked by (depth asc, edge weight desc).

    Returns [{node_id, fqname, kind, file_path, via_edge, depth}].
    """
    edge_types, max_depth = expansion_policy(task_class)
    if edge_types:
        edge_types = sorted(edge_types, key=lambda e: -_EDGE_WEIGHT.get(e, 0.5))
    seen: set[str] = set(entry_node_ids)
    out: list[dict[str, object]] = []
    for eid in entry_node_ids:
        nodes = queries.reachable(
            eid,
            edge_types=edge_types or None,
            direction="out",
            max_depth=max_depth,
            max_nodes=budget,
        )
        for n in nodes:
            if n["node_id"] in seen:
                continue
            seen.add(str(n["node_id"]))
            depth = n["depth"]
            n["_rank"] = int(depth if isinstance(depth, int) else 0) * 10 - _EDGE_WEIGHT.get(
                EdgeType(str(n["via_edge"])), 0.5
            ) * 10
            out.append(n)
        if len(out) >= budget:
            break
    out.sort(key=lambda x: float(cast(Any, x.get("_rank", 0.0))))
    for n in out:
        n.pop("_rank", None)
    return out[:budget]