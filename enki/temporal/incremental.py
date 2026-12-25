"""Incremental update engine.

git diff old..new -> changed files -> reparse only those -> symbol diff ->
edge invalidation (valid_to_commit) -> edge reconstruction -> FTS/vector
update -> staleness check. Cost ~ change size, not repo size.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enki.core.models import Node, now_iso
from enki.graph.build import IndexBuilder, RepoContext, _extractor_for
from enki.graph.store import GraphStore
from enki.index.units import build_unit, is_unit_kind


@dataclass
class IncrementalStats:
    changed_files: int = 0
    deleted_files: int = 0
    reindexed_units: int = 0
    closed_edges: int = 0
    new_edges: int = 0
    closed_nodes: int = 0


def changed_files_between(repo_path: str | Path, old_sha: str, new_sha: str) -> tuple[list[str], list[str]]:
    """(modified_or_added, deleted) repo-relative paths between two commits."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_path), "diff", "--name-status", "-z", old_sha, new_sha],
            capture_output=True, text=True, timeout=60, check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, TimeoutError):
        return [], []
    out = proc.stdout
    # --name-status -z: "M\0path\0A\0path2\0D\0path3\0" (rename: "R100\0old\0new\0")
    tokens = out.split("\0")
    modified: list[str] = []
    deleted: list[str] = []
    i = 0
    while i < len(tokens) - 1:
        status = tokens[i]
        if not status:
            i += 1
            continue
        code = status[0]
        if code in ("R", "C"):
            if i + 2 >= len(tokens):
                break
            old_path = tokens[i + 1]
            new_path = tokens[i + 2]
            i += 3
            if code == "R":
                deleted.append(old_path)
            modified.append(new_path)
            continue
        path = tokens[i + 1]
        i += 2
        if not path:
            continue
        if code == "D":
            deleted.append(path)
        elif code in ("M", "A", "T", "U"):
            modified.append(path)
    return modified, deleted


class IncrementalUpdater:
    """Applies changes on top of an existing index (bitemporal invalidation)."""

    def __init__(self, store: GraphStore, repo: RepoContext, bm25: Any, vectors: Any = None, embedder: Any = None) -> None:
        self.store = store
        self.repo = repo
        self.bm25 = bm25
        self.vectors = vectors
        self.embedder = embedder
        self.now = now_iso()

    # -- step 1: reparse changed files ---------------------------------------

    def _reparse_file(self, rel: str, source: bytes) -> list[Node]:
        ext = _extractor_for(Path(rel))
        if ext is None:
            return []
        builder = IndexBuilder(self.store, self.repo)
        builder._now = self.now
        ef = ext.extract(rel, source)
        return builder._nodes_for_file(rel, ef)

    # -- step 2: symbol diff + node invalidation ------------------------------

    def _close_removed_nodes(self, rel: str, new_nodes: list[Node], commit_sha: str) -> int:
        """Close (valid_to_commit) current-view nodes of this file that no longer exist."""
        new_ids = {n.node_id for n in new_nodes}
        rows = self.store._conn.execute(
            "SELECT node_id FROM nodes WHERE file_path = ? AND repo_id = ? "
            "AND valid_to_commit IS NULL",
            (rel, self.repo.repo_id),
        ).fetchall()
        closed = 0
        for (nid,) in rows:
            if nid not in new_ids:
                self.store._conn.execute(
                    "UPDATE nodes SET valid_to_commit = ? WHERE node_id = ?",
                    (commit_sha, nid),
                )
                closed += 1
        return closed

    def _global_node_index(self) -> dict[str, Node]:
        """fqname -> Node for all current-view symbol nodes (for cross-file edges)."""
        from enki.graph.store import GraphStore

        rows = self.store._conn.execute(
            "SELECT * FROM nodes WHERE repo_id = ? AND valid_to_commit IS NULL",
            (self.repo.repo_id,),
        ).fetchall()
        idx: dict[str, Node] = {}
        for r in rows:
            node = GraphStore._row_to_node(r)
            if node.kind.value in (
                "FUNCTION", "METHOD", "CLASS", "STRUCT", "CONSTANT", "VARIABLE", "TYPE",
            ) or node.kind.value == "FILE":
                idx[node.fqname] = node
        return idx

    # -- step 3: edges ---------------------------------------------------------

    def _rebuild_edges_for_file(self, rel: str, source: bytes) -> int:
        """Close old edges of this file, re-extract and rebuild them."""
        # close edges whose evidence_file is this file
        cur = self.store._conn.execute(
            "SELECT edge_id FROM edges WHERE evidence_file = ? AND repo_id = ? "
            "AND valid_to_commit IS NULL",
            (rel, self.repo.repo_id),
        ).fetchall()
        for (eid,) in cur:
            self.store._conn.execute(
                "UPDATE edges SET valid_to_commit = ? WHERE edge_id = ?",
                (self.repo.commit_sha, eid),
            )
        closed = len(cur)

        builder = IndexBuilder(self.store, self.repo, global_index=self._global_node_index())
        builder._now = self.now
        ext = _extractor_for(Path(rel))
        if ext is None:
            return closed
        ef = ext.extract(rel, source)
        builder._extracted[rel] = ef
        builder._file_nodes[rel] = builder._nodes_for_file(rel, ef)
        for n in builder._file_nodes[rel]:
            self.store.upsert_node(n)  # refresh (id deterministic -> replace)
        builder.build_edges()  # rebuilds edges for this file against full node context
        self.store._conn.commit()
        return closed

    # -- step 4: units (bm25 + vectors) ---------------------------------------

    def _delete_file_vectors(self, rel: str) -> None:
        """Delete base + continuation vectors for every known version of a file."""
        if self.vectors is None:
            return
        node_ids = [
            str(r[0])
            for r in self.store._conn.execute(
                "SELECT node_id FROM nodes WHERE file_path = ? AND repo_id = ?",
                (rel, self.repo.repo_id),
            ).fetchall()
        ]
        if not node_ids:
            return
        node_set = set(node_ids)
        prefixes = tuple(f"{nid}#" for nid in node_ids)
        if hasattr(self.vectors, "all_ids") and hasattr(self.vectors, "delete"):
            stale = [
                uid
                for uid in self.vectors.all_ids()
                if uid in node_set or (prefixes and str(uid).startswith(prefixes))
            ]
            for uid in stale:
                self.vectors.delete(uid)
        else:
            for nid in node_ids:
                self.vectors.delete(nid)

    def _update_units_for_file(self, rel: str, source: bytes) -> int:

        # remove old units for this file
        self.store._conn.execute(
            "DELETE FROM search_units WHERE file_path = ?", (rel,)
        )
        self._delete_file_vectors(rel)
        count = 0
        ext = _extractor_for(Path(rel))
        if ext is None:
            return 0
        builder_nodes = self._reparse_file(rel, source)
        for n in builder_nodes:
            if not is_unit_kind(n.kind) or n.file_path == "<external>":
                continue
            unit = build_unit(n, source.decode("utf-8", errors="replace").splitlines())
            if unit is None:
                continue
            self.bm25.upsert(unit)
            if self.vectors is not None and self.embedder is not None:
                self.vectors.upsert(unit.unit_id, self.embedder.embed_one(unit.embed_text))
                for j, chunk in enumerate(unit.chunk_embeds, start=1):
                    self.vectors.upsert(
                        f"{unit.unit_id}#{j}", self.embedder.embed_one(chunk)
                    )
            count += 1
        return count

    # -- main -----------------------------------------------------------------

    def update(self, old_sha: str, new_sha: str) -> IncrementalStats:
        stats = IncrementalStats()
        modified, deleted = changed_files_between(self.repo.path, old_sha, new_sha)
        stats.changed_files = len(modified)
        stats.deleted_files = len(deleted)

        for rel in deleted:
            self._close_removed_nodes(rel, [], new_sha)
            self.store._conn.execute("DELETE FROM search_units WHERE file_path = ?", (rel,))
            self._delete_file_vectors(rel)
            # close edges from/to deleted file nodes
            node_ids = [
                r[0]
                for r in self.store._conn.execute(
                    "SELECT node_id FROM nodes WHERE file_path = ? AND repo_id = ?",
                    (rel, self.repo.repo_id),
                ).fetchall()
            ]
            for nid in node_ids:
                self.store._conn.execute(
                    "UPDATE edges SET valid_to_commit = ? WHERE src_node_id = ? "
                    "AND valid_to_commit IS NULL",
                    (new_sha, nid),
                )
                self.store._conn.execute(
                    "UPDATE edges SET valid_to_commit = ? WHERE dst_node_id = ? "
                    "AND valid_to_commit IS NULL",
                    (new_sha, nid),
                )

        for rel in modified:
            path = self.repo.path / rel
            try:
                source = path.read_bytes()
            except OSError:
                continue
            stats.closed_nodes += self._close_removed_nodes(rel, self._reparse_file(rel, source), new_sha)
            stats.closed_edges += self._rebuild_edges_for_file(rel, source)
            stats.reindexed_units += self._update_units_for_file(rel, source)

        self.store._conn.commit()
        return stats