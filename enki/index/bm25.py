"""BM25 lexical index: SQLite FTS5 over search units (incremental, local-first)."""

from __future__ import annotations

import re
import sqlite3

from enki.index.units import SearchUnit

FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS search_units USING fts5(
  unit_id UNINDEXED, node_id UNINDEXED, name, fqname, language UNINDEXED,
  file_path UNINDEXED, kind UNINDEXED, text,
  tokenize = "unicode61 remove_diacritics 2 tokenchars '_$'"
);
"""

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


def query_to_fts(query: str) -> str:
    """'daily digest' -> '"daily" OR "digest" OR "daily_digest"' (snake-case joined)."""
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""
    parts = [f'"{t}"' for t in tokens[:16]]
    # snake/camel-case joins: "daily digest" should match "daily_digest"
    for i in range(len(tokens) - 1):
        joined = "_".join(tokens[i : i + 2])
        parts.append(f'"{joined}"')
    return " OR ".join(parts)


class Bm25Index:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        conn.executescript(FTS_DDL)

    def upsert(self, unit: SearchUnit) -> None:
        # FTS5 REPLACE matches by rowid, not unit_id -> explicit delete+insert
        self._conn.execute("DELETE FROM search_units WHERE unit_id = ?", (unit.unit_id,))
        self.insert(unit)

    def insert(self, unit: SearchUnit) -> None:
        self._conn.execute(
            "INSERT INTO search_units "
            "(unit_id, node_id, name, fqname, language, file_path, kind, text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            unit.to_row(),
        )

    def delete(self, unit_id: str) -> None:
        self._conn.execute("DELETE FROM search_units WHERE unit_id = ?", (unit_id,))

    def search(self, query: str, limit: int = 50) -> list[dict[str, object]]:
        fts = query_to_fts(query)
        if not fts:
            return []
        rows = self._conn.execute(
            "SELECT unit_id, node_id, name, fqname, language, file_path, kind, "
            "       bm25(search_units, 1.0, 0.9, 1.0, 0.6, 0.4, 0.8, 1.0) AS score "
            "FROM search_units WHERE search_units MATCH ? "
            "ORDER BY score LIMIT ?",
            (fts, limit),
        ).fetchall()
        return [
            {
                "unit_id": r[0], "node_id": r[1], "name": r[2], "fqname": r[3],
                "language": r[4], "file_path": r[5], "kind": r[6], "score": -r[7],
            }
            for r in rows
        ]

    def reset(self) -> None:
        """Drop all rows (bulk rebuild); FTS5 per-row DELETE is O(N) each."""
        self._conn.execute("DELETE FROM search_units")

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM search_units").fetchone()[0])