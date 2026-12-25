"""Index pipeline: repo -> files -> extractors -> RIG (deterministic ids)."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enki.core.models import (
    CallIR,
    Edge,
    EdgeType,
    ExtractedFile,
    ImportIR,
    Node,
    NodeKind,
    Provenance,
    ProvenanceType,
    Span,
    edge_id_for,
    node_id_for,
    now_iso,
    repo_id_for,
)
from enki.graph.store import GraphStore
from enki.parsers.base import EXTRACTOR_VERSION
from enki.parsers.cpp_extractor import CppExtractor
from enki.parsers.python_extractor import PythonExtractor

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "venv", ".venv", "__pycache__",
    ".mypy_cache", ".ruff_cache", ".pytest_cache", "dist", "build", "out",
    ".enki", ".atlas", ".idea", ".vscode", "site-packages", "eggs",
}
SKIP_FILES = {".DS_Store", "*.pyc"}

_MAX_FILE_BYTES = 5 * 1024 * 1024  # guard: skip pathological files (Phase B)


@dataclass
class RepoContext:
    repo_id: str
    path: Path
    branch: str
    commit_sha: str


@dataclass
class IndexStats:
    files_scanned: int = 0
    files_parsed: int = 0
    symbols: int = 0
    edges: int = 0
    errors: int = 0


def _git_head(repo_path: Path) -> tuple[str, str]:
    """(branch, commit_sha) — 'WORKING_TREE' fallback for non-git dirs."""
    try:
        branch = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip() or "HEAD"
        sha = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        if sha:
            return branch, sha
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, TimeoutError):
        return "WORKING_TREE", "WORKING_TREE"
    return "WORKING_TREE", "WORKING_TREE"


def repo_context(repo_path: str | Path) -> RepoContext:
    path = Path(repo_path).resolve()
    branch, sha = _git_head(path)
    return RepoContext(
        repo_id=repo_id_for(str(path)),
        path=path,
        branch=branch,
        commit_sha=sha,
    )


def iter_source_files(repo: RepoContext, extra_skip: tuple[str, ...] = ()) -> Iterable[Path]:
    skip = SKIP_DIRS | set(extra_skip)
    for dirpath, dirnames, filenames in os.walk(repo.path):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        for fname in sorted(filenames):
            if fname.endswith(".pyc") or fname == ".DS_Store":
                continue
            yield Path(dirpath) / fname


def _extractor_for(path: Path) -> PythonExtractor | CppExtractor | None:
    name = path.name
    if name.endswith(".py"):
        return PythonExtractor()
    if name.lower().endswith((".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")):
        return CppExtractor()
    return None


# --- parallel extraction (multiprocessing) --------------------------------

_WORKER_EXTRACTORS: dict[str, PythonExtractor | CppExtractor] = {}


def _init_worker() -> None:
    _WORKER_EXTRACTORS["python"] = PythonExtractor()
    _WORKER_EXTRACTORS["cpp"] = CppExtractor()


def _worker_lang(path: Path) -> str:
    name = path.name
    if name.endswith(".py"):
        return "python"
    if name.lower().endswith((".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")):
        return "cpp"
    return ""


def _extract_worker_task(payload: tuple[str, str]) -> tuple[str, ExtractedFile | None, int]:
    """(rel, abs_path) -> (rel, ExtractedFile|None, error_count). Pickle-safe."""
    rel, abs_path = payload
    lang = _worker_lang(Path(abs_path))
    ext = _WORKER_EXTRACTORS.get(lang)
    if ext is None:
        return rel, None, 0
    try:
        if os.path.getsize(abs_path) > _MAX_FILE_BYTES:
            return rel, None, 1
        with open(abs_path, "rb") as fh:
            source = fh.read()
        return rel, ext.extract(rel, source), 0
    except (OSError, UnicodeDecodeError, ValueError):  # parse failures counted
        return rel, None, 1


class IndexBuilder:
    """Two-phase build: (1) nodes, (2) edges — deterministic, rebuildable."""

    def __init__(
        self,
        store: GraphStore,
        repo: RepoContext,
        global_index: dict[str, Node] | None = None,
        extra_skip: tuple[str, ...] = (),
    ) -> None:
        self.store = store
        self.repo = repo
        self._extra_skip = extra_skip
        self.stats = IndexStats()
        self._now = now_iso()
        # node_id -> fqname for edge resolution (file-level), per file
        self._file_nodes: dict[str, list[Node]] = {}
        self._file_fqname_index: dict[str, dict[str, Node]] = {}
        self._file_name_index: dict[str, dict[str, list[Node]]] = {}
        self._extracted: dict[str, ExtractedFile] = {}
        self._global_index = global_index or {}  # fqname -> Node (other files, from DB)

    # -- provenance ----------------------------------------------------------

    def _provenance(
        self,
        file_rel: str,
        span: Span,
        method: str,
        ptype: ProvenanceType,
        confidence: float,
        extractor_name: str,
    ) -> Provenance:
        return Provenance(
            repo_id=self.repo.repo_id,
            branch=self.repo.branch,
            commit_sha=self.repo.commit_sha,
            evidence_file=file_rel,
            evidence_span=span,
            extractor=extractor_name,
            extractor_version=EXTRACTOR_VERSION,
            method=method,
            provenance_type=ptype,
            confidence=confidence,
        )

    def build_nodes_parallel(self, processes: int = 8) -> None:
        """Parallel parse (multiprocessing), single-process DB write."""
        import multiprocessing

        files: list[tuple[str, str]] = []
        for path in iter_source_files(self.repo, getattr(self, "_extra_skip", ())):
            if _worker_lang(path):
                files.append((str(path.relative_to(self.repo.path)), str(path)))
        self.stats.files_scanned = len(files)
        with multiprocessing.Pool(processes, initializer=_init_worker) as pool:
            for rel, ef, err in pool.imap_unordered(_extract_worker_task, files, chunksize=100):
                self.stats.errors += err
                if ef is None:
                    continue
                self.stats.files_parsed += 1
                self._extracted[rel] = ef
                nodes = self._nodes_for_file(rel, ef)
                self._file_nodes[rel] = nodes
                for n in nodes:
                    self.store.upsert_node(n)
                    self.stats.symbols += 1
                if self.stats.files_parsed % 300 == 0:
                    self.store._conn.commit()  # visible progress + bounded WAL
                if self.stats.files_parsed % 2000 == 0:
                    print(
                        f"parsed={self.stats.files_parsed} symbols={self.stats.symbols} "
                        f"errors={self.stats.errors} last={rel}",
                        flush=True,
                    )
        self.store.upsert_repository(
            self.repo.repo_id, str(self.repo.path), self.repo.branch, self._now
        )

    def build_edges_parallel(self, processes: int = 8) -> None:
        """Re-extract files (no DB writes) to rebuild edges at scale."""
        import multiprocessing

        files: list[tuple[str, str]] = []
        for path in iter_source_files(self.repo, getattr(self, "_extra_skip", ())):
            if _worker_lang(path):
                files.append((str(path.relative_to(self.repo.path)), str(path)))
        self.stats.files_scanned = len(files)
        with multiprocessing.Pool(processes, initializer=_init_worker) as pool:
            for rel, ef, err in pool.imap_unordered(_extract_worker_task, files, chunksize=100):
                self.stats.errors += err
                if ef is None:
                    continue
                self.stats.files_parsed += 1
                self._extracted[rel] = ef
                self._file_nodes[rel] = self._nodes_for_file(rel, ef)
        self._all_node_ids = {
            n.node_id for nodes in self._file_nodes.values() for n in nodes
        }
        if self.store.count_nodes(self.repo.repo_id) == 0:
            # edges-only on an empty DB must still leave a consistent store
            for nodes in self._file_nodes.values():
                for n in nodes:
                    self.store.upsert_node(n)
        self._edge_buffer: list[tuple[object, ...]] = []
        self._node_buffer: list[Node] = []
        print(
            f"extract done: files={self.stats.files_parsed} nodes={len(self._all_node_ids)} "
            f"-> building edges",
            flush=True,
        )
        self.build_edges()
        self._flush_buffers(commit=True)

    def _node(self, kind: NodeKind, name: str, fqname: str, language: str,
              file_rel: str, span: Span, signature_hash: str,
              attrs: dict[str, object] | None = None, parent_fqname: str = "",
              id_commit: str | None = None) -> Node:
        id_base = id_commit if id_commit is not None else self.repo.commit_sha
        return Node(
            node_id=node_id_for(
                self.repo.repo_id, kind, fqname, file_rel, signature_hash,
                id_base,
            ),
            repo_id=self.repo.repo_id,
            kind=kind,
            name=name,
            fqname=fqname,
            language=language,
            file_path=file_rel,
            span=span,
            signature_hash=signature_hash,
            attrs=attrs or {},
            valid_from_commit=self.repo.commit_sha,
            valid_to_commit=None,
            observed_at=self._now,
            indexed_at=self._now,
        )

    # -- phase 1: nodes -------------------------------------------------------

    def build_nodes(self) -> None:
        for path in iter_source_files(self.repo, getattr(self, "_extra_skip", ())):
            ext = _extractor_for(path)
            if ext is None:
                continue
            rel = str(path.relative_to(self.repo.path))
            self.stats.files_scanned += 1
            try:
                size = path.stat().st_size
                if size > _MAX_FILE_BYTES:
                    self.stats.errors += 1
                    continue
                source = path.read_bytes()
                extracted = ext.extract(rel, source)
            except (OSError, ValueError, UnicodeDecodeError):  # parse failures are counted, not fatal
                self.stats.errors += 1
                continue
            self.stats.files_parsed += 1
            self._extracted[rel] = extracted
            nodes = self._nodes_for_file(rel, extracted)
            self._file_nodes[rel] = nodes
            for n in nodes:
                self.store.upsert_node(n)
                self.stats.symbols += 1
        self.store.upsert_repository(
            self.repo.repo_id, str(self.repo.path), self.repo.branch, self._now
        )

    def _nodes_for_file(self, file_rel: str, ef: ExtractedFile) -> list[Node]:
        nodes = [
            self._node(
                kind=s.kind, name=s.name, fqname=s.fqname, language=ef.language,
                file_rel=file_rel, span=s.span, signature_hash=s.signature_hash,
                attrs=s.attrs, parent_fqname=s.parent_fqname,
            )
            for s in ef.symbols
        ]
        # Every parsed file gets a FILE node, even if it has no symbols.
        nodes.append(
            self._node(
                kind=NodeKind.FILE, name=file_rel, fqname=file_rel,
                language=ef.language, file_rel=file_rel,
                span=Span(1, 0, 1, 0), signature_hash="",
            )
        )
        return nodes

    # -- phase 2: edges -------------------------------------------------------

    def build_edges(self) -> None:
        _done = 0
        for file_rel, ef in self._extracted.items():
            _done += 1
            if _done % 1000 == 0:
                print(
                    f"edges phase: files={_done} edges={self.stats.edges} "
                    f"buffer={len(getattr(self, '_edge_buffer', []))} now={file_rel}",
                    flush=True,
                )
            file_node = self._file_node(file_rel)
            for s in ef.symbols:
                n = self._find_node(file_rel, s.fqname, s.kind)
                if n is None:
                    continue
                if file_node is not None:
                    self._add_edge(
                        file_node, n, EdgeType.DEFINES, file_rel, s.span,
                        method="ts-defines", ptype=ProvenanceType.EXTRACTED, conf=1.0,
                        extractor=ef.language,
                    )
                if s.parent_fqname:
                    parent = self._find_node(file_rel, s.parent_fqname, None)
                    if parent is not None and parent.kind in (
                        NodeKind.CLASS, NodeKind.STRUCT, NodeKind.TYPE, NodeKind.NAMESPACE
                    ):
                        self._add_edge(
                            parent, n, EdgeType.CONTAINS, file_rel, s.span,
                            method="ts-contains", ptype=ProvenanceType.EXTRACTED, conf=1.0,
                            extractor=ef.language,
                        )
                if s.attrs.get("bases"):
                    for base in s.attrs["bases"]:
                        base_node = (
                            self._find_node_by_name(file_rel, base, NodeKind.CLASS)
                            or self._find_node_global(base)
                        )
                        if base_node is not None:
                            self._add_edge(
                                n, base_node, EdgeType.INHERITS, file_rel, s.span,
                                method="ts-bases", ptype=ProvenanceType.RESOLVED, conf=0.9,
                                extractor=ef.language,
                            )
            # imports
            for imp in ef.imports:
                self._build_import_edge(file_rel, ef.language, imp)
            # includes
            for target, is_local, span in ef.includes:
                self._build_include_edge(file_rel, target, is_local, span)
            # calls
            for call in ef.calls:
                self._build_call_edge(file_rel, ef.language, call)

        # OVERRIDES: same-file class method overriding base class method (RESOLVED)
        if getattr(self, "_edge_buffer", None) is not None and self._edge_buffer:
            self._flush_buffers()
        self._build_overrides()

    def _build_import_edge(self, file_rel: str, language: str, imp: ImportIR) -> None:
        src = self._file_node(file_rel)
        if src is None:
            return
        if imp.module.endswith(".py"):
            candidates = [imp.module]
            if imp.module.endswith("/__init__.py"):
                pkg = imp.module[: -len("/__init__.py")]
                candidates.append(f"{pkg}.py")
            else:
                candidates.append(imp.module[:-3] + "/__init__.py")
            for candidate in candidates:
                dst = self._file_node(candidate) or self._global_file_node(candidate)
                if dst is not None:
                    self._add_edge(
                        src, dst, EdgeType.IMPORTS, file_rel, imp.span,
                        method="ts-import", ptype=ProvenanceType.RESOLVED, conf=0.95,
                        extractor=language,
                    )
                    return
        stub = self._node(
            kind=NodeKind.MODULE, name=imp.module, fqname=imp.module,
            language=language, file_rel="<external>", span=Span(0, 0, 0, 0),
            signature_hash="", id_commit="external",
        )
        if getattr(self, "_all_node_ids", None) is not None:
            self._all_node_ids.add(stub.node_id)
        if not self.store.node_exists(stub.node_id):
            if getattr(self, "_node_buffer", None) is not None:
                self._node_buffer.append(stub)
                if len(self._node_buffer) >= 20000:
                    self._flush_buffers()
            else:
                self.store.upsert_node(stub)
        self._add_edge(
            src, stub, EdgeType.IMPORTS, file_rel, imp.span,
            method="ts-import", ptype=ProvenanceType.EXTRACTED, conf=0.7,
            extractor=language,
        )

    def _build_include_edge(self, file_rel: str, target: str, is_local: bool, span: Span) -> None:
        src = self._file_node(file_rel)
        if src is None:
            return
        if is_local:
            # resolve relative to including file's dir
            base = file_rel.rsplit("/", 1)[0] if "/" in file_rel else ""
            candidate = f"{base}/{target}" if base else target
            dst = self._file_node(candidate)
            if dst is None:
                dst = self._file_node(f"src/{candidate}")
            if dst is not None:
                self._add_edge(
                    src, dst, EdgeType.INCLUDES, file_rel, span,
                    method="ts-include", ptype=ProvenanceType.RESOLVED, conf=0.9,
                    extractor="cpp",
                )
                return
        stub = self._node(
            kind=NodeKind.MODULE, name=target, fqname=target,
            language="cpp", file_rel="<external>", span=Span(0, 0, 0, 0),
            signature_hash="", id_commit="external",
        )
        if getattr(self, "_all_node_ids", None) is not None:
            self._all_node_ids.add(stub.node_id)
        if not self.store.node_exists(stub.node_id):
            if getattr(self, "_node_buffer", None) is not None:
                self._node_buffer.append(stub)
                if len(self._node_buffer) >= 20000:
                    self._flush_buffers()
            else:
                self.store.upsert_node(stub)
        self._add_edge(
            src, stub, EdgeType.INCLUDES, file_rel, span,
            method="ts-include", ptype=ProvenanceType.EXTRACTED, conf=0.7,
            extractor="cpp",
        )

    def _build_call_edge(self, file_rel: str, language: str, call: CallIR) -> None:
        src = self._find_node(file_rel, call.container_fqname, None) if call.container_fqname else None
        if src is None:
            # calls outside any function (module-level code) -> file node as src
            src = self._file_node(file_rel)
            if src is None:
                return
        dst = None
        method = "ts-python-call" if language == "python" else "ts-lexical-call"
        if call.resolved_fqname:
            dst = self._find_node_global(call.resolved_fqname)
            if dst is None and "." in call.resolved_fqname:
                # module-scope match: utils.helper -> helper within utils
                dst = self._find_node_global(call.resolved_fqname.rsplit(".", 1)[1])
        if dst is None:
            return  # no evidence -> no fact
        ptype = ProvenanceType.RESOLVED if language == "python" else ProvenanceType.INFERRED
        conf = call.confidence_hint if call.confidence_hint > 0 else (0.85 if language == "python" else 0.5)
        self._add_edge(
            src, dst, EdgeType.CALLS, file_rel, call.span,
            method=method, ptype=ptype, conf=conf, extractor=language,
        )

    def _build_overrides(self) -> None:
        """Method in derived class overrides same-name method in base.

        O(INHERITS + methods) via preloaded class->base map (scale-safe).
        """
        inherits: dict[str, str] = {}
        for e in self.store.edges_of_type(EdgeType.INHERITS, self.repo.repo_id):
            inherits[str(e["src_fqname"])] = str(e["dst_fqname"])
        for nodes in self._file_nodes.values():
            for n in nodes:
                if n.kind not in (NodeKind.METHOD, NodeKind.FUNCTION):
                    continue
                if not n.file_path or n.file_path == "<external>":
                    continue
                sep = "::" if "::" in n.fqname else "."
                parent_class = n.fqname.rsplit(sep, 1)[0]
                base_class = inherits.get(parent_class)
                if base_class is None:
                    continue
                base_node = self._find_node_global(f"{base_class}{sep}{n.name}")
                if base_node is not None and base_node.node_id != n.node_id:
                    self._add_edge(
                        n, base_node, EdgeType.OVERRIDES, n.file_path, n.span,
                        method="ts-overrides", ptype=ProvenanceType.RESOLVED, conf=0.9,
                        extractor=n.language,
                    )

    def _add_edge(
        self,
        src: Node,
        dst: Node,
        etype: EdgeType,
        evidence_file: str,
        span: Span,
        method: str,
        ptype: ProvenanceType,
        conf: float,
        extractor: str,
    ) -> None:
        if getattr(self, "_all_node_ids", None) is not None:
            if src.node_id not in self._all_node_ids or dst.node_id not in self._all_node_ids:
                return
        elif not (self.store.node_exists(src.node_id) and self.store.node_exists(dst.node_id)):
            return
        prov = self._provenance(evidence_file, span, method, ptype, conf, extractor)
        edge = Edge(
            edge_id=edge_id_for(src.node_id, dst.node_id, etype, method, evidence_file, span),
            src_node_id=src.node_id,
            dst_node_id=dst.node_id,
            edge_type=etype,
            provenance=prov,
            valid_from_commit=self.repo.commit_sha,
            valid_to_commit=None,
            observed_at=self._now,
            indexed_at=self._now,
        )
        self.stats.edges += 1
        if getattr(self, "_edge_buffer", None) is not None:
            self._edge_buffer.append(
                (
                    edge.edge_id, edge.src_node_id, edge.dst_node_id, edge.edge_type.value,
                    edge.provenance.repo_id, edge.provenance.branch, edge.provenance.commit_sha,
                    edge.provenance.evidence_file,
                    json.dumps(edge.provenance.evidence_span.to_json()),
                    edge.provenance.extractor, edge.provenance.extractor_version,
                    edge.provenance.method, edge.provenance.provenance_type.value,
                    edge.provenance.confidence, edge.valid_from_commit,
                    edge.valid_to_commit, edge.observed_at, edge.indexed_at,
                )
            )
            if len(self._edge_buffer) >= 20000:
                self._flush_buffers()
        else:
            self.store.upsert_edge(edge)

    def _flush_buffers(self, commit: bool = False) -> None:
        self._flush_count = getattr(self, "_flush_count", 0) + 1
        commit = commit or self._flush_count % 10 == 0
        if getattr(self, "_node_buffer", None) and self._node_buffer:
            self.store._conn.executemany(
                "INSERT OR REPLACE INTO nodes "
                "(node_id, repo_id, kind, name, fqname, language, file_path, span, signature_hash, "
                " attrs, valid_from_commit, valid_to_commit, observed_at, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        n.node_id, n.repo_id, n.kind.value, n.name, n.fqname, n.language,
                        n.file_path, json.dumps(n.span.to_json()), n.signature_hash,
                        json.dumps(n.attrs) if n.attrs else None, n.valid_from_commit,
                        n.valid_to_commit, n.observed_at, n.indexed_at,
                    )
                    for n in self._node_buffer
                ],
            )
            self._node_buffer = []
        if getattr(self, "_edge_buffer", None) and self._edge_buffer:
            self.store._conn.executemany(
                "INSERT OR REPLACE INTO edges "
                "(edge_id, src_node_id, dst_node_id, edge_type, repo_id, branch, commit_sha, "
                " evidence_file, evidence_span, extractor, extractor_version, method, "
                " provenance_type, confidence, valid_from_commit, valid_to_commit, observed_at, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                self._edge_buffer,
            )
            self._edge_buffer = []
        if commit:
            self.store._conn.commit()

    # -- lookups ---------------------------------------------------------------

    def _file_node(self, file_rel: str) -> Node | None:
        for n in self._file_nodes.get(file_rel, []):
            if n.kind == NodeKind.FILE:
                return n
        return None

    def _file_index(self, file_rel: str) -> dict[str, Node]:
        idx = self._file_fqname_index.get(file_rel)
        if idx is None:
            idx = {n.fqname: n for n in self._file_nodes.get(file_rel, [])}
            self._file_fqname_index[file_rel] = idx
        return idx

    def _find_node(self, file_rel: str, fqname: str, kind: NodeKind | None) -> Node | None:
        n = self._file_index(file_rel).get(fqname)
        if n is not None and (kind is None or n.kind == kind):
            return n
        return None

    def _find_node_by_name(self, file_rel: str, name: str, kind: NodeKind | None) -> Node | None:
        idx = self._file_name_index.get(file_rel)
        if idx is None:
            idx = {}
            for n in self._file_nodes.get(file_rel, []):
                idx.setdefault(n.name, []).append(n)
            self._file_name_index[file_rel] = idx
        for n in idx.get(name, []):
            if kind is None or n.kind == kind:
                return n
        return None

    def _global_file_node(self, file_rel: str) -> Node | None:
        n = self._global_index.get(file_rel)
        if n is not None and n.kind == NodeKind.FILE:
            return n
        return None

    def _find_node_global(self, fqname: str) -> Node | None:
        n = self._global_index.get(fqname)
        if n is not None:
            return n
        for nodes in self._file_nodes.values():
            for n2 in nodes:
                if n2.fqname == fqname and n2.kind in (
                    NodeKind.FUNCTION, NodeKind.METHOD, NodeKind.CLASS,
                    NodeKind.STRUCT, NodeKind.CONSTANT, NodeKind.VARIABLE,
                ):
                    return n2
        return None


def build_index(
    store: GraphStore,
    repo: RepoContext,
    skip_dirs: tuple[str, ...] = (),
    processes: int = 1,
) -> IndexStats:
    builder = IndexBuilder(store, repo, extra_skip=skip_dirs)
    if processes > 1:
        builder.build_nodes_parallel(processes)
    else:
        builder.build_nodes()
    builder.build_edges()
    store._conn.commit()
    return builder.stats


def build_units(
    store: GraphStore,
    repo: RepoContext,
    bm25: Any,
    vectors: Any,
    embedder: Any,
    enable_semantic: bool = True,
    skip_dirs: tuple[str, ...] = (),
) -> int:
    """Phase C: search units from symbol nodes -> FTS5 (+vectors). Returns unit count."""
    sources = _load_unit_sources(repo, skip_dirs)
    bm25.reset()
    units = _collect_units(store, repo.repo_id, sources, bm25)
    store._conn.commit()
    if enable_semantic and embedder is not None:
        _embed_units(store, vectors, embedder, units)
    store._conn.commit()
    return len(units)


def _load_unit_sources(repo: RepoContext, skip_dirs: tuple[str, ...]) -> dict[str, list[str]]:
    """Read every source file once; decoding per node would be O(N^2)."""
    sources: dict[str, list[str]] = {}
    for path in iter_source_files(repo, skip_dirs):
        if _extractor_for(path) is None:
            continue
        rel = str(path.relative_to(repo.path))
        try:
            sources[rel] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
    print(f"units phase: loaded {len(sources)} source files", flush=True)
    return sources


def _collect_units(
    store: GraphStore, repo_id: str, sources: dict[str, list[str]], bm25: Any
) -> list[Any]:
    """Symbol nodes with source available -> SearchUnit -> FTS5."""
    from enki.index.units import build_unit, is_unit_kind

    units: list[Any] = []
    for node in store.iter_nodes(repo_id):
        if not is_unit_kind(node.kind) or not node.file_path or node.file_path == "<external>":
            continue
        src = sources.get(node.file_path)
        if src is None:
            continue
        unit = build_unit(node, src)
        if unit is None:
            continue
        units.append(unit)
        bm25.insert(unit)
        if len(units) % 100000 == 0:
            print(f"units phase: bm25 {len(units)} units", flush=True)
    print(f"units phase: bm25 done, {len(units)} units", flush=True)
    return units


def _embed_units(store: GraphStore, vectors: Any, embedder: Any, units: list[Any]) -> None:
    """Embed unit bodies in batches, then continuation chunks, with sanity gates."""
    import numpy as np

    store._conn.execute(
        "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('embed_model', ?)",
        (embedder.model_name,),
    )
    store._conn.commit()

    EMBED_BATCH = 5000
    chunk_rows: list[tuple[Any, int, str]] = []
    for i in range(0, len(units), EMBED_BATCH):
        batch = units[i : i + EMBED_BATCH]
        _embed_symbol_batch(vectors, embedder, batch)
        chunk_rows.extend(_chunk_texts(batch))
        if len(chunk_rows) >= EMBED_BATCH:
            _embed_chunk_rows(vectors, embedder, chunk_rows)
            chunk_rows = []
        if i and (i // EMBED_BATCH) % 100 == 0:
            _embed_sanity_check(store, vectors, embedder, batch, np)
        print(f"embedded={i + len(batch)}/{len(units)}", flush=True)
    if chunk_rows:
        _embed_chunk_rows(vectors, embedder, chunk_rows)
    _embed_end_sanity(store, vectors, embedder, units, np)
    # record real dim AFTER embedding (embedder.dim is lazy)
    store._conn.execute(
        "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('embed_dim', ?)",
        (str(embedder.dim or vectors.dim),),
    )
    # drop vectors for symbols that no longer exist after a rebuild/update
    if hasattr(vectors, "all_ids") and hasattr(vectors, "delete"):
        expected = {u.unit_id for u in units}
        expected.update(
            f"{u.unit_id}#{j}" for u in units for j in range(1, len(u.chunk_embeds) + 1)
        )
        for stale_id in vectors.all_ids() - expected:
            vectors.delete(stale_id)


def _embed_symbol_batch(vectors: Any, embedder: Any, batch: list[Any]) -> None:
    vecs = embedder.embed([u.embed_text for u in batch])
    for unit, vec in zip(batch, vecs):
        vectors.upsert(unit.unit_id, vec)


def _chunk_texts(batch: list[Any]) -> list[tuple[Any, int, str]]:
    return [
        (unit, j, text)
        for unit in batch
        for j, text in enumerate(unit.chunk_embeds, start=1)
    ]


def _embed_chunk_rows(vectors: Any, embedder: Any, rows: list[tuple[Any, int, str]]) -> None:
    vecs = embedder.embed([text for _, _, text in rows])
    for (unit, j, _), vec in zip(rows, vecs):
        vectors.upsert(f"{unit.unit_id}#{j}", vec)


def _embed_sanity_check(store: Any, vectors: Any, embedder: Any, batch: list[Any], np: Any) -> None:
    """Mid-run: re-embed one random already-stored row, compare cos (feedback rule)."""
    import random

    unit = random.choice(batch)
    stored = vectors.get(unit.unit_id)
    if stored is None:
        return
    vec = embedder.embed_one(unit.embed_text)
    cos = float(np.dot(stored, vec) / (np.linalg.norm(stored) * np.linalg.norm(vec)))
    print(f"[sanity] {unit.fqname} cos={cos:.3f}", flush=True)
    if cos < 0.95:
        raise RuntimeError(f"EMBED SANITY FAILED cos={cos:.3f} for {unit.fqname}")


def _embed_end_sanity(store: Any, vectors: Any, embedder: Any, units: list[Any], np: Any) -> None:
    """End-of-run: stratified sample of 100 rows; >5% below cos 0.9 -> abort."""
    import random

    sample = random.sample(units, min(100, len(units)))
    bad = 0
    for unit in sample:
        stored = vectors.get(unit.unit_id)
        if stored is None:
            bad += 1
            continue
        vec = embedder.embed_one(unit.embed_text)
        cos = float(np.dot(stored, vec) / (np.linalg.norm(stored) * np.linalg.norm(vec)))
        if cos < 0.9:
            bad += 1
    print(f"[sanity-end] sampled={len(sample)} bad={bad}", flush=True)
    if bad > 0.05 * len(sample):
        raise RuntimeError(f"EMBED END SANITY FAILED bad={bad}/{len(sample)}")


def default_db_path(repo_path: str | Path) -> Path:
    return Path(repo_path) / ".enki" / "rig.db"