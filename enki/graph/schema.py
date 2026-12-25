"""RIG schema DDL (SQLite WAL). Derived store — always rebuildable."""

import sqlite3
from datetime import datetime, timezone

SCHEMA_VERSION = 1

DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (
  version INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repositories (
  repo_id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  remote TEXT,
  default_branch TEXT,
  indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS commits (
  repo_id TEXT NOT NULL,
  branch TEXT NOT NULL,
  sha TEXT NOT NULL,
  author_time TEXT,
  topo_index INTEGER,
  PRIMARY KEY (repo_id, branch, sha)
);

CREATE TABLE IF NOT EXISTS nodes (
  node_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  name TEXT NOT NULL,
  fqname TEXT NOT NULL,
  language TEXT NOT NULL,
  file_path TEXT,
  span TEXT,
  signature_hash TEXT NOT NULL DEFAULT '',
  attrs TEXT,
  valid_from_commit TEXT NOT NULL,
  valid_to_commit TEXT,
  observed_at TEXT,
  indexed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_nodes_kind ON nodes (kind, valid_to_commit);
CREATE INDEX IF NOT EXISTS idx_nodes_file ON nodes (file_path, valid_to_commit);
CREATE INDEX IF NOT EXISTS idx_nodes_fqname ON nodes (fqname);
CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes (name);

CREATE TABLE IF NOT EXISTS edges (
  edge_id TEXT PRIMARY KEY,
  src_node_id TEXT NOT NULL,
  dst_node_id TEXT NOT NULL,
  edge_type TEXT NOT NULL,
  repo_id TEXT NOT NULL,
  branch TEXT NOT NULL,
  commit_sha TEXT NOT NULL,
  evidence_file TEXT NOT NULL,
  evidence_span TEXT NOT NULL,
  extractor TEXT NOT NULL,
  extractor_version TEXT NOT NULL,
  method TEXT NOT NULL,
  provenance_type TEXT NOT NULL,
  confidence REAL NOT NULL,
  valid_from_commit TEXT NOT NULL,
  valid_to_commit TEXT,
  observed_at TEXT,
  indexed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges (src_node_id, edge_type, valid_to_commit);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges (dst_node_id, edge_type, valid_to_commit);
CREATE INDEX IF NOT EXISTS idx_edges_type ON edges (edge_type, valid_to_commit);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)
    conn.execute(
        "INSERT OR IGNORE INTO schema_meta (version, created_at) VALUES (?, ?)",
        (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()