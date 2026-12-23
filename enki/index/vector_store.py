"""VectorStore: sqlite-vec (local-first) behind a small interface.

Scale implementation (Qdrant) lands later behind the same interface.
"""

from __future__ import annotations

import re
import sqlite3

import numpy as np
import sqlite_vec  # type: ignore[import-untyped]
from numpy.typing import NDArray

VEC_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS unit_vectors USING vec0(
  unit_id TEXT PRIMARY KEY, embedding FLOAT[{dim}]
);
"""


class VectorStore:
    def __init__(self, conn: sqlite3.Connection, dim: int) -> None:
        self._conn = conn
        self._dim = dim
        self._table_ready = False
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        if dim > 0:
            self._ensure_table(dim)
            self._table_ready = True

    def _ensure_table(self, dim: int) -> None:
        """Recreate vec0 table if dim changed — NEVER drop a non-empty table."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='unit_vectors'"
        ).fetchone()
        if row is None:
            self._conn.executescript(VEC_DDL.format(dim=dim))
            return
        m = re.search(r"embedding FLOAT\[(\d+)\]", row[0])
        if m and int(m.group(1)) != dim:
            n = self._conn.execute("SELECT COUNT(*) FROM unit_vectors").fetchone()[0]
            if n:
                raise RuntimeError(
                    f"vec dim mismatch: table has {m.group(1)}d with {n} rows, asked {dim}d. "
                    f"Delete the table manually to re-embed with a different model."
                )
            self._conn.execute("DROP TABLE unit_vectors")
            self._conn.executescript(VEC_DDL.format(dim=dim))

    @property
    def dim(self) -> int:
        return self._dim

    def upsert(self, unit_id: str, vector: NDArray[np.float32]) -> None:
        if not self._table_ready:
            self._ensure_table(int(vector.shape[0]))
            self._table_ready = True
        # vec0 (sqlite-vec 0.1.9) has no INSERT OR REPLACE support -> delete+insert
        self._conn.execute("DELETE FROM unit_vectors WHERE unit_id = ?", (unit_id,))
        self._conn.execute(
            "INSERT INTO unit_vectors (unit_id, embedding) VALUES (?, ?)",
            (unit_id, np.asarray(vector, dtype=np.float32).tobytes()),
        )

    def delete(self, unit_id: str) -> None:
        self._conn.execute("DELETE FROM unit_vectors WHERE unit_id = ?", (unit_id,))

    def search(self, vector: NDArray[np.float32], limit: int = 50) -> list[dict[str, object]]:
        if not self._table_ready:
            return []
        rows = self._conn.execute(
            "SELECT unit_id, distance FROM unit_vectors "
            "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (np.asarray(vector, dtype=np.float32).tobytes(), int(limit)),
        ).fetchall()
        return [{"unit_id": r[0], "distance": float(r[1])} for r in rows]

    def count(self) -> int:
        if not self._table_ready:
            return 0
        return int(self._conn.execute("SELECT COUNT(*) FROM unit_vectors").fetchone()[0])

    def all_ids(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT unit_id FROM unit_vectors").fetchall()}

    def get(self, unit_id: str) -> NDArray[np.float32] | None:
        row = self._conn.execute(
            "SELECT embedding FROM unit_vectors WHERE unit_id = ?", (unit_id,)
        ).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32)


class VectorIndex:
    """Pair of VectorStore + unit_id<->node_id map (unit_id == node_id in Phase C)."""

    def __init__(self, store: VectorStore) -> None:
        self._store = store

    @property
    def store(self) -> VectorStore:
        return self._store

    def search(self, vector: NDArray[np.float32], limit: int = 50) -> list[dict[str, object]]:
        return self._store.search(vector, limit)