"""Temporal model: bitemporal facts, commit ordering, staleness detection.

Phase B-C stored valid_from_commit/valid_to_commit on nodes and edges.
Phase F adds: commit graph ingestion (topo_index), at_commit query
variants, and staleness check for memory docs vs current code.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class CommitFact:
    sha: str
    branch: str
    topo_index: int
    author_time: str


def ingest_commits(conn: sqlite3.Connection, repo_path: str, repo_id: str) -> int:
    """Load first-parent commit chain with topo ordering into commits table.

    Returns number of commits ingested.
    """
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "-C", repo_path, "rev-list", "--topo-order", "--first-parent", "HEAD"],
            capture_output=True, text=True, timeout=60, check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, TimeoutError):
        return 0
    shas = [s for s in proc.stdout.splitlines() if s]
    if not shas:
        return 0
    branch = "HEAD"
    try:
        branch = subprocess.run(
            ["git", "-C", repo_path, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip() or "HEAD"
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, TimeoutError):
        pass
    author_times: dict[str, str] = {}
    try:
        fmt = subprocess.run(
            ["git", "-C", repo_path, "log", "--first-parent", "--format=%H %ct", "-n", "5000"],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout
        for line in fmt.splitlines():
            parts = line.split(" ")
            if len(parts) == 2:
                author_times[parts[0]] = parts[1]
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, TimeoutError):
        pass
    topo = {sha: i for i, sha in enumerate(shas)}
    conn.executemany(
        "INSERT OR REPLACE INTO commits (repo_id, branch, sha, author_time, topo_index) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (repo_id, branch, sha, author_times.get(sha, ""), topo[sha])
            for sha in shas
        ],
    )
    conn.commit()
    return len(shas)


def is_ancestor_or_equal(conn: sqlite3.Connection, repo_id: str, a: str, b: str) -> bool:
    """True if commit a is an ancestor of (or equal to) b on the first-parent chain."""
    if a == b:
        return True
    row = conn.execute(
        "SELECT topo_index FROM commits WHERE repo_id = ? AND sha = ?",
        (repo_id, a),
    ).fetchone()
    row_b = conn.execute(
        "SELECT topo_index FROM commits WHERE repo_id = ? AND sha = ?",
        (repo_id, b),
    ).fetchone()
    if row is None or row_b is None:
        return False
    return int(row[0]) >= int(row_b[0])  # topo: 0 = newest


def active_at(conn: sqlite3.Connection, repo_id: str, commit: str, table: str, row_id: str) -> bool:
    """True if a node/edge with valid_from/to was active at the given commit."""
    col = "node_id" if table == "nodes" else "edge_id"
    row = conn.execute(
        f"SELECT valid_from_commit, valid_to_commit FROM {table} WHERE {col} = ? AND repo_id = ?",
        (row_id, repo_id),
    ).fetchone()
    if row is None:
        return False
    valid_from, valid_to = row[0], row[1]
    if not is_ancestor_or_equal(conn, repo_id, valid_from, commit):
        return False
    return not (valid_to is not None and is_ancestor_or_equal(conn, repo_id, commit, valid_to))


def current_view_at(conn: sqlite3.Connection, repo_id: str, commit: str) -> list[sqlite3.Row]:
    """Nodes whose validity interval contains commit (bitemporal query)."""
    rows = conn.execute(
        "SELECT n.* FROM nodes n WHERE n.repo_id = ?", (repo_id,)
    ).fetchall()
    return [r for r in rows if active_at(conn, repo_id, commit, "nodes", r["node_id"])]


# ---------------------------------------------------------------------------
# Staleness: memory claims vs current code
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StalenessReport:
    claim: str
    symbol: str
    symbol_exists: bool
    symbol_current: bool  # exists at HEAD
    staleness_kind: str  # "SYMBOL_GONE" | "SYMBOL_CHANGED" | "OK" | "NO_EVIDENCE"


STALENESS_DDL = """
CREATE TABLE IF NOT EXISTS staleness_reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  repo_id TEXT NOT NULL,
  claim TEXT NOT NULL,
  symbol TEXT NOT NULL,
  verdict TEXT NOT NULL,
  checked_commit TEXT NOT NULL,
  checked_at TEXT NOT NULL
);
"""


def _has_changed_versions(conn: sqlite3.Connection, repo_id: str, name: str, fqname: str) -> bool:
    rows = conn.execute(
        "SELECT span, valid_to_commit FROM nodes WHERE repo_id = ? AND fqname = ? "
        "ORDER BY valid_from_commit",
        (repo_id, fqname),
    ).fetchall()
    spans = {str(r[0]) for r in rows}
    return len(spans) > 1


def record_stale_marking(
    conn: sqlite3.Connection,
    repo_id: str,
    report: StalenessReport,
    checked_commit: str,
    checked_at: str,
) -> None:
    """Persist the staleness verdict. Memory itself is NEVER modified/deleted."""
    conn.executescript(STALENESS_DDL)
    conn.execute(
        "INSERT INTO staleness_reports (repo_id, claim, symbol, verdict, checked_commit, checked_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (repo_id, report.claim, report.symbol, report.staleness_kind, checked_commit, checked_at),
    )
    conn.commit()


def check_claim_staleness(
    conn: sqlite3.Connection,
    repo_id: str,
    claim: str,
    symbol_name: str,
) -> StalenessReport:
    """Check whether a memory claim referencing symbol_name still matches current code.

    Rule: memory asserting about a symbol is STALE if the
    symbol vanished from the current view; never delete the memory, mark it.
    """
    rows = conn.execute(
        "SELECT n.name, n.fqname, n.valid_to_commit, n.span FROM nodes n "
        "WHERE n.repo_id = ? AND (n.name = ? OR n.fqname = ?) "
        "AND n.valid_to_commit IS NULL LIMIT 5",
        (repo_id, symbol_name, symbol_name),
    ).fetchall()
    if not rows:
        # symbol might exist historically -> check closed versions
        hist = conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE repo_id = ? AND (name = ? OR fqname = ?)",
            (repo_id, symbol_name, symbol_name),
        ).fetchone()
        if hist and hist[0]:
            return StalenessReport(claim, symbol_name, True, False, "SYMBOL_GONE")
        return StalenessReport(claim, symbol_name, False, False, "NO_EVIDENCE")
    # SYMBOL_CHANGED: multiple historical versions with different spans exist
    if _has_changed_versions(conn, repo_id, symbol_name, rows[0]["fqname"]):
        return StalenessReport(claim, symbol_name, True, True, "SYMBOL_CHANGED")
    return StalenessReport(claim, symbol_name, True, True, "OK")