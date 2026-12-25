"""Bounded graph queries on the RIG (current view). All traversals are bounded."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from enki.core.models import EdgeType
from enki.graph.store import GraphStore

_EDGE_BY_DIR = {
    "out": {
        EdgeType.CALLS, EdgeType.IMPORTS, EdgeType.INCLUDES, EdgeType.INHERITS,
        EdgeType.OVERRIDES, EdgeType.DEFINES, EdgeType.CONTAINS, EdgeType.REFERENCES,
        EdgeType.DEPENDS_ON, EdgeType.USES, EdgeType.IMPLEMENTS,
    },
    "in": {
        EdgeType.CALLS, EdgeType.IMPORTS, EdgeType.INCLUDES, EdgeType.INHERITS,
        EdgeType.OVERRIDES, EdgeType.REFERENCES, EdgeType.DEPENDS_ON,
    },
}


class GraphQueries:
    """SQLite-backed bounded traversals over current view (valid_to_commit IS NULL)."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store

    # -- direct neighbors -----------------------------------------------------

    def neighbors(
        self,
        node_id: str,
        edge_types: Iterable[EdgeType] | None = None,
        direction: str = "out",
        limit: int = 50,
        at_commit: str | None = None,
    ) -> list[dict[str, object]]:
        ets = list(edge_types) if edge_types else list(_EDGE_BY_DIR.get(direction, _EDGE_BY_DIR["out"]))
        placeholders = ",".join("?" * len(ets))
        if direction == "out":
            sql = (
                f"SELECT e.*, d.fqname AS dst_fqname, d.name AS dst_name, d.kind AS dst_kind, "
                f"d.file_path AS dst_file "
                f"FROM edges e JOIN nodes d ON d.node_id = e.dst_node_id "
                f"WHERE e.src_node_id = ? AND e.edge_type IN ({placeholders}) "
                f"AND e.valid_to_commit IS NULL LIMIT ?"
            )
        else:
            sql = (
                f"SELECT e.*, s.fqname AS dst_fqname, s.name AS dst_name, s.kind AS dst_kind, "
                f"s.file_path AS dst_file "
                f"FROM edges e JOIN nodes s ON s.node_id = e.src_node_id "
                f"WHERE e.dst_node_id = ? AND e.edge_type IN ({placeholders}) "
                f"AND e.valid_to_commit IS NULL LIMIT ?"
            )
        rows = self.store._conn.execute(sql, [node_id, *[e.value for e in ets], limit]).fetchall()
        out = [dict(r) for r in rows]
        if at_commit is not None:
            from enki.temporal.model import active_at

            out = [
                r
                for r in out
                if active_at(
                    self.store._conn, str(r.get("repo_id", "")), at_commit, "edges", str(r["edge_id"])
                )
            ]
        return out

    # -- bounded BFS ------------------------------------------------------------

    def _bfs(
        self,
        entry: str,
        edge_types: list[EdgeType],
        direction: str,
        max_depth: int,
        max_nodes: int,
    ) -> list[tuple[str, str, int, str]]:
        """BFS over edge table. Returns [(node_id, via_edge, depth, edge_id)]."""
        visited: set[str] = {entry}
        out: list[tuple[str, str, int, str]] = []
        queue: deque[tuple[str, int]] = deque([(entry, 0)])
        ets = edge_types or list(_EDGE_BY_DIR[direction])
        placeholders = ",".join("?" * len(ets))
        col = "src_node_id" if direction == "out" else "dst_node_id"
        other = "dst_node_id" if direction == "out" else "src_node_id"
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            rows = self.store._conn.execute(
                f"SELECT e.{other} AS nid, e.edge_type, e.edge_id FROM edges e "
                f"WHERE e.{col} = ? AND e.edge_type IN ({placeholders}) "
                f"AND e.valid_to_commit IS NULL LIMIT 200",
                [cur, *[e.value for e in ets]],
            ).fetchall()
            for r in rows:
                nid = r[0]
                if nid in visited:
                    continue
                visited.add(nid)
                out.append((nid, r[1], depth + 1, r[2]))
                if len(out) >= max_nodes:
                    return out
                queue.append((nid, depth + 1))
        return out

    def reachable(
        self,
        node_id: str,
        edge_types: Iterable[EdgeType] | None = None,
        direction: str = "out",
        max_depth: int = 2,
        max_nodes: int = 50,
        at_commit: str | None = None,
    ) -> list[dict[str, object]]:
        found = self._bfs(node_id, list(edge_types) if edge_types else [], direction, max_depth, max_nodes)
        if at_commit is not None:

            repo_id = self._repo_of(node_id)
            found = [
                (nid, via, depth, eid)
                for nid, via, depth, eid in found
                if self._edge_active_at(eid, repo_id, at_commit)
            ]
        by_id = {n.node_id: n for n in self.store.iter_nodes(self._repo_of(node_id))} if found else {}
        out: list[dict[str, object]] = []
        for nid, via, depth, _eid in found:
            n = by_id.get(nid)
            out.append(
                {
                    "node_id": nid,
                    "fqname": n.fqname if n else "?",
                    "kind": n.kind.value if n else "?",
                    "file_path": n.file_path if n else "",
                    "via_edge": via,
                    "depth": depth,
                }
            )
        return out

    def _edge_active_at(self, edge_id: str, repo_id: str, commit: str) -> bool:
        from enki.temporal.model import active_at

        return active_at(self.store._conn, repo_id, commit, "edges", edge_id)

    def _repo_of(self, node_id: str) -> str:
        row = self.store._conn.execute(
            "SELECT repo_id FROM nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        return row[0] if row else ""

    # -- path -------------------------------------------------------------------

    def path(
        self,
        a: str,
        b: str,
        edge_types: Iterable[EdgeType] | None = None,
        max_depth: int = 6,
    ) -> list[dict[str, object]]:
        """Shortest path a->b via depth-bounded BFS parent tracking."""
        ets = list(edge_types) if edge_types is not None else list(_EDGE_BY_DIR["out"])
        if not ets:
            ets = list(_EDGE_BY_DIR["out"])
        parent: dict[str, tuple[str, str]] = {}
        queue: deque[tuple[str, int]] = deque([(a, 0)])
        visited: set[str] = {a}
        if a != b:
            placeholders = ",".join("?" * len(ets))
            while queue:
                cur, depth = queue.popleft()
                if cur == b or depth >= max_depth:
                    continue
                rows = self.store._conn.execute(
                    f"SELECT e.dst_node_id AS nid, e.edge_type FROM edges e "
                    f"WHERE e.src_node_id = ? AND e.edge_type IN ({placeholders}) "
                    f"AND e.valid_to_commit IS NULL LIMIT 300",
                    [cur, *[e.value for e in ets]],
                ).fetchall()
                for r in rows:
                    nid = r[0]
                    if nid in visited:
                        continue
                    visited.add(nid)
                    parent[nid] = (cur, r[1])
                    if len(visited) > 2000:
                        return []
                    queue.append((nid, depth + 1))
        if b not in parent and a != b:
            return []
        path: list[dict[str, object]] = []
        cur = b
        while cur != a:
            prev, via = parent[cur]
            path.append({"node_id": cur, "via_edge": via})
            cur = prev
        path.append({"node_id": a, "via_edge": ""})
        path.reverse()
        # decorate with fqnames
        ids = [p["node_id"] for p in path]
        placeholders = ",".join("?" * len(ids))
        rows = self.store._conn.execute(
            f"SELECT node_id, fqname, kind, file_path FROM nodes WHERE node_id IN ({placeholders})",
            ids,
        ).fetchall()
        names = {r[0]: (r[1], r[2], r[3]) for r in rows}
        for p in path:
            n = names.get(str(p["node_id"]))
            p["fqname"], p["kind"], p["file_path"] = n if n else ("?", "?", "")
        return path

    # -- impact -------------------------------------------------------------------

    def impact_set(
        self,
        node_id: str,
        max_depth: int = 2,
        max_nodes: int = 60,
    ) -> list[dict[str, object]]:
        """Reverse reachability (who depends on / calls / inherits node) + direct deps."""
        impacted = self._bfs(node_id, [], "in", max_depth, max_nodes)
        deps = self._bfs(node_id, [], "out", 1, 30)
        found = impacted + deps
        by_id = {n.node_id: n for n in self.store.iter_nodes(self._repo_of(node_id))} if found else {}
        out: list[dict[str, object]] = []
        for nid, via, depth, _eid in found:
            n = by_id.get(nid)
            out.append(
                {
                    "node_id": nid,
                    "fqname": n.fqname if n else "?",
                    "kind": n.kind.value if n else "?",
                    "file_path": n.file_path if n else "",
                    "via_edge": via,
                    "depth": depth,
                }
            )
        return out