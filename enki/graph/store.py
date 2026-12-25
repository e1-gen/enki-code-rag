"""GraphStore: SQLite (WAL) persistence for RIG. Interface hides storage."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from enki.core.models import (
    Edge,
    EdgeType,
    Node,
    NodeKind,
    Span,
)
from enki.graph.schema import create_schema


class GraphStore:
    """SQLite-backed store. All derived data; drop+rebuild is safe."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        create_schema(self._conn)

    def close(self) -> None:
        self._conn.close()

    # -- repositories --------------------------------------------------------

    def upsert_repository(self, repo_id: str, path: str, branch: str, indexed_at: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO repositories (repo_id, path, default_branch, indexed_at) "
            "VALUES (?, ?, ?, ?)",
            (repo_id, path, branch, indexed_at),
        )
        self._conn.commit()

    # -- nodes ---------------------------------------------------------------

    def upsert_node(self, node: Node) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO nodes "
            "(node_id, repo_id, kind, name, fqname, language, file_path, span, signature_hash, "
            " attrs, valid_from_commit, valid_to_commit, observed_at, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                node.node_id,
                node.repo_id,
                node.kind.value,
                node.name,
                node.fqname,
                node.language,
                node.file_path,
                json.dumps(node.span.to_json()),
                node.signature_hash,
                json.dumps(node.attrs) if node.attrs else None,
                node.valid_from_commit,
                node.valid_to_commit,
                node.observed_at,
                node.indexed_at,
            ),
        )

    def node_exists(self, node_id: str) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM nodes WHERE node_id = ?", (node_id,)
        ).fetchone() is not None

    def get_node(self, node_id: str) -> Node | None:
        row = self._conn.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        return self._row_to_node(row) if row else None

    def iter_nodes(self, repo_id: str, include_closed: bool = False) -> Iterator[Node]:
        sql = "SELECT * FROM nodes WHERE repo_id = ?"
        if not include_closed:
            sql += " AND valid_to_commit IS NULL"
        for row in self._conn.execute(sql, (repo_id,)):
            yield self._row_to_node(row)

    def count_nodes(self, repo_id: str) -> int:
        return self._count_rows("nodes", repo_id)

    # -- edges ---------------------------------------------------------------

    def upsert_edge(self, edge: Edge) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO edges "
            "(edge_id, src_node_id, dst_node_id, edge_type, repo_id, branch, commit_sha, "
            " evidence_file, evidence_span, extractor, extractor_version, method, "
            " provenance_type, confidence, valid_from_commit, valid_to_commit, observed_at, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                edge.edge_id,
                edge.src_node_id,
                edge.dst_node_id,
                edge.edge_type.value,
                edge.provenance.repo_id,
                edge.provenance.branch,
                edge.provenance.commit_sha,
                edge.provenance.evidence_file,
                json.dumps(edge.provenance.evidence_span.to_json()),
                edge.provenance.extractor,
                edge.provenance.extractor_version,
                edge.provenance.method,
                edge.provenance.provenance_type.value,
                edge.provenance.confidence,
                edge.valid_from_commit,
                edge.valid_to_commit,
                edge.observed_at,
                edge.indexed_at,
            ),
        )

    def count_edges(self, repo_id: str) -> int:
        return self._count_rows("edges", repo_id)

    # -- queries (current view only; temporal in Phase F) ---------------------

    def find_symbols(
        self, name: str, repo_id: str | None = None, limit: int = 50
    ) -> list[dict[str, object]]:
        """Exact-name lookup across current view (valid_to_commit IS NULL)."""
        sql = (
            "SELECT n.node_id, n.name, n.fqname, n.kind, n.language, n.file_path, "
            "       n.span, n.signature_hash, n.valid_from_commit "
            "FROM nodes n WHERE n.name = ? AND n.valid_to_commit IS NULL "
            "AND n.kind IN ('FUNCTION','METHOD','CLASS','STRUCT','CONSTANT','VARIABLE','TYPE','ENUM')"
        )
        params: list[object] = [name]
        if repo_id:
            sql += " AND n.repo_id = ?"
            params.append(repo_id)
        sql += " ORDER BY n.fqname LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def find_by_fqname(self, fqname: str, repo_id: str | None = None, limit: int = 50) -> list[dict[str, object]]:
        sql = (
            "SELECT n.node_id, n.name, n.fqname, n.kind, n.language, n.file_path, "
            "       n.span, n.signature_hash, n.valid_from_commit "
            "FROM nodes n WHERE n.fqname = ? AND n.valid_to_commit IS NULL"
        )
        params: list[object] = [fqname]
        if repo_id:
            sql += " AND n.repo_id = ?"
            params.append(repo_id)
        sql += " LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def search_symbols(self, query: str, repo_id: str | None = None, limit: int = 50) -> list[dict[str, object]]:
        """Prefix/substring fqname search (lexical; BM25 comes in Phase C)."""
        sql = (
            "SELECT n.node_id, n.name, n.fqname, n.kind, n.language, n.file_path, "
            "       n.span, n.signature_hash, n.valid_from_commit "
            "FROM nodes n WHERE n.valid_to_commit IS NULL "
            "AND (n.fqname LIKE ? OR n.name LIKE ?) "
            "AND n.kind IN ('FUNCTION','METHOD','CLASS','STRUCT','CONSTANT','VARIABLE','TYPE','ENUM')"
        )
        params: list[object] = [f"%{query}%", f"%{query}%"]
        if repo_id:
            sql += " AND n.repo_id = ?"
            params.append(repo_id)
        sql += " ORDER BY n.name = ? DESC, n.fqname LIMIT ?"
        params.extend([query, limit])
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def callers_of(self, node_id: str, repo_id: str) -> list[dict[str, object]]:
        return self._call_neighbors(node_id, repo_id, incoming=True)

    def callees_of(self, node_id: str, repo_id: str) -> list[dict[str, object]]:
        return self._call_neighbors(node_id, repo_id, incoming=False)

    def edges_of_type(self, edge_type: EdgeType, repo_id: str, limit: int | None = None) -> list[dict[str, object]]:
        sql = (
            "SELECT e.*, s.fqname AS src_fqname, s.name AS src_name, "
            "       d.fqname AS dst_fqname, d.name AS dst_name, d.kind AS dst_kind "
            "FROM edges e JOIN nodes s ON s.node_id = e.src_node_id "
            "JOIN nodes d ON d.node_id = e.dst_node_id "
            "WHERE e.edge_type = ? AND e.repo_id = ? AND e.valid_to_commit IS NULL "
        )
        params: list[object] = [edge_type.value, repo_id]
        if limit is not None:
            sql += "LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def all_edge_ids(self, repo_id: str) -> set[str]:
        return self._id_set("edge_id", "edges", repo_id)

    def symbol_history(self, name: str, repo_id: str, limit: int = 20) -> list[dict[str, object]]:
        """All versions (validity intervals) of a symbol by name."""
        rows = self._conn.execute(
            "SELECT n.node_id, n.name, n.fqname, n.kind, n.file_path, n.span, "
            "       n.valid_from_commit, n.valid_to_commit, n.observed_at "
            "FROM nodes n WHERE n.name = ? AND n.repo_id = ? "
            "ORDER BY n.valid_from_commit LIMIT ?",
            (name, repo_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def all_node_ids(self, repo_id: str) -> set[str]:
        return self._id_set("node_id", "nodes", repo_id)

    # -- helpers ---------------------------------------------------------------

    _COUNTABLE_TABLES = frozenset({"nodes", "edges"})
    _ID_COLUMNS = frozenset({("node_id", "nodes"), ("edge_id", "edges")})

    def _count_rows(self, table: str, repo_id: str) -> int:
        if table not in self._COUNTABLE_TABLES:
            raise ValueError(f"unknown table: {table!r}")
        row = self._conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE repo_id = ?", (repo_id,)
        ).fetchone()
        return int(row[0])

    def _id_set(self, column: str, table: str, repo_id: str) -> set[str]:
        if (column, table) not in self._ID_COLUMNS:
            raise ValueError(f"unknown id column: {table}.{column}")
        rows = self._conn.execute(
            f"SELECT {column} FROM {table} WHERE repo_id = ?", (repo_id,)
        ).fetchall()
        return {r[0] for r in rows}

    def _call_neighbors(
        self, node_id: str, repo_id: str, *, incoming: bool
    ) -> list[dict[str, object]]:
        """CALLS edges touching node_id; incoming=callers, else callees."""
        alias = "s" if incoming else "d"
        role = "src" if incoming else "dst"
        endpoint = "dst" if incoming else "src"
        rows = self._conn.execute(
            f"SELECT e.*, {alias}.fqname AS {role}_fqname, "
            f"       {alias}.file_path AS {role}_file "
            f"FROM edges e JOIN nodes {alias} ON {alias}.node_id = e.{role}_node_id "
            f"WHERE e.{endpoint}_node_id = ? AND e.repo_id = ? "
            "AND e.edge_type = 'CALLS' AND e.valid_to_commit IS NULL",
            (node_id, repo_id),
        ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> Node:
        span = json.loads(row["span"]) if row["span"] else None
        return Node(
            node_id=row["node_id"],
            repo_id=row["repo_id"],
            kind=NodeKind(row["kind"]),
            name=row["name"],
            fqname=row["fqname"],
            language=row["language"],
            file_path=row["file_path"] or "",
            span=Span(**span) if span else Span(0, 0, 0, 0),
            signature_hash=row["signature_hash"] or "",
            attrs=json.loads(row["attrs"]) if row["attrs"] else {},
            valid_from_commit=row["valid_from_commit"] or "",
            valid_to_commit=row["valid_to_commit"],
            observed_at=row["observed_at"] or "",
            indexed_at=row["indexed_at"] or "",
        )


def schema_version(db_path: str | Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute("SELECT version FROM schema_meta").fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()