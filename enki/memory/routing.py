"""Memory routing + search over derived memory index (canonical = markdown)."""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path

MEMORY_DB_DEFAULT = Path.home() / ".enki" / "memory.db"


def memory_db_default() -> Path:
    """Default DB path; ENKI_MEMORY_DB allows hermetic/test overrides."""
    override = os.environ.get("ENKI_MEMORY_DB")
    return Path(override).expanduser() if override else MEMORY_DB_DEFAULT


class MemoryIndex:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path).expanduser() if db_path else memory_db_default()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        from enki.memory.scanner import MEMORY_DDL

        self._conn.executescript(MEMORY_DDL)

    def close(self) -> None:
        self._conn.close()

    def count_docs(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM memory_docs").fetchone()[0])

    def search(self, query: str, limit: int = 10) -> list[dict[str, object]]:
        """BM25 over title+body (tokenchars _$, snake/camel joins like code search)."""
        from enki.index.bm25 import query_to_fts

        fts = query_to_fts(query)
        if not fts:
            return []
        rows = self._conn.execute(
            "SELECT d.doc_id, d.abs_path, d.rel_path, d.memory_type, d.title, "
            "       bm25(memory_fts, 1.0, 0.8) AS score "
            "FROM memory_fts f JOIN memory_docs d ON d.doc_id = f.doc_id "
            "WHERE memory_fts MATCH ? ORDER BY score LIMIT ?",
            (fts, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def route(self, topic: str, limit: int = 5) -> list[dict[str, object]]:
        """Canonical routing: rg-like scan over doc bodies, then BM25 merge.

        Emulates `rg -l -i topic memory/*.md`; ranks by (match count, type priority).
        """
        terms = [t for t in re.split(r"[^A-Za-z0-9_$]+", topic.lower()) if t]
        if not terms:
            return []
        docs = self._conn.execute("SELECT * FROM memory_docs").fetchall()
        scored: list[tuple[float, sqlite3.Row]] = []
        priority = {"feedback": 3.0, "project": 2.0, "ref": 2.0, "master": 1.5, "log": 1.0, "other": 0.5}
        for d in docs:
            text = f"{d['title']} {d['body']}".lower()
            hits = sum(text.count(t) for t in terms)
            if hits:
                scored.append((hits * priority.get(d["memory_type"], 1.0), d))
        scored.sort(key=lambda x: -x[0])
        return [
            {
                "doc_id": d["doc_id"],
                "abs_path": d["abs_path"],
                "rel_path": d["rel_path"],
                "memory_type": d["memory_type"],
                "title": d["title"],
                "score": sc,
            }
            for sc, d in scored[:limit]
        ]

    def get(self, doc_id: str) -> dict[str, object] | None:
        row = self._conn.execute(
            "SELECT * FROM memory_docs WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return dict(row) if row else None

    def links_from(self, doc_id: str) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT * FROM memory_links WHERE src_doc_id = ?", (doc_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def rebuild(self, memory_dir: Path, extra_dirs: list[Path] | None = None) -> dict[str, int]:
        from enki.memory.scanner import scan_memory_dir

        self._conn.execute("DELETE FROM memory_fts")
        self._conn.execute("DELETE FROM memory_links")
        self._conn.execute("DELETE FROM memory_docs")
        self._conn.commit()
        indexed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return scan_memory_dir(memory_dir, self._conn, indexed_at, extra_dirs)