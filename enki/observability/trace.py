"""Retrieval session tracing (observability). traces.db, no secrets."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

TRACES_DDL = """
CREATE TABLE IF NOT EXISTS traces (
  session_id TEXT NOT NULL,
  ts TEXT NOT NULL,
  query TEXT NOT NULL,
  task_class TEXT NOT NULL,
  config_version TEXT NOT NULL,
  channel_hits TEXT NOT NULL,
  fusion TEXT NOT NULL,
  latency_ms REAL NOT NULL,
  top_results TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces (session_id);
"""


class TraceStore:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path.home() / ".enki" / "traces.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.executescript(TRACES_DDL)

    def close(self) -> None:
        self._conn.close()

    def record(
        self,
        query: str,
        task_class: str,
        config_version: str,
        channel_hits: dict[str, int],
        fusion: list[dict[str, object]],
        latency_ms: float,
        session_id: str | None = None,
    ) -> str:
        sid = session_id or uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO traces (session_id, ts, query, task_class, config_version, "
            " channel_hits, fusion, latency_ms, top_results) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sid,
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                query,
                task_class,
                config_version,
                json.dumps(channel_hits),
                json.dumps([{k: v for k, v in r.items() if k != "_sources"} for r in fusion[:5]]),
                latency_ms,
                json.dumps([str(r["unit_id"]) for r in fusion[:10]]),
            ),
        )
        self._conn.commit()
        return sid

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0])