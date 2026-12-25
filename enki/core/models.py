"""Canonical IR types, provenance model, deterministic ids.

NO EVIDENCE -> NO FACT: every Node/Edge carries provenance + temporal fields.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class NodeKind(str, Enum):
    REPOSITORY = "REPOSITORY"
    BRANCH = "BRANCH"
    COMMIT = "COMMIT"
    DIRECTORY = "DIRECTORY"
    FILE = "FILE"
    MODULE = "MODULE"
    NAMESPACE = "NAMESPACE"
    PACKAGE = "PACKAGE"
    CLASS = "CLASS"
    STRUCT = "STRUCT"
    INTERFACE = "INTERFACE"
    TRAIT = "TRAIT"
    FUNCTION = "FUNCTION"
    METHOD = "METHOD"
    CONSTRUCTOR = "CONSTRUCTOR"
    DESTRUCTOR = "DESTRUCTOR"
    VARIABLE = "VARIABLE"
    CONSTANT = "CONSTANT"
    TYPE = "TYPE"
    ENUM = "ENUM"
    MACRO = "MACRO"
    TEMPLATE = "TEMPLATE"
    BUILD_TARGET = "BUILD_TARGET"
    CONFIG = "CONFIG"
    DATABASE_TABLE = "DATABASE_TABLE"
    DATABASE_COLUMN = "DATABASE_COLUMN"
    ROUTE = "ROUTE"
    API_ENDPOINT = "API_ENDPOINT"
    IPC_INTERFACE = "IPC_INTERFACE"
    GENERATED_ARTIFACT = "GENERATED_ARTIFACT"
    TEST = "TEST"
    DOCUMENTATION = "DOCUMENTATION"


class EdgeType(str, Enum):
    CONTAINS = "CONTAINS"
    DEFINES = "DEFINES"
    DECLARES = "DECLARES"
    IMPORTS = "IMPORTS"
    INCLUDES = "INCLUDES"
    CALLS = "CALLS"
    REFERENCES = "REFERENCES"
    INHERITS = "INHERITS"
    IMPLEMENTS = "IMPLEMENTS"
    OVERRIDES = "OVERRIDES"
    DEPENDS_ON = "DEPENDS_ON"
    USES = "USES"
    READS = "READS"
    WRITES = "WRITES"
    CONFIGURES = "CONFIGURES"
    BUILDS = "BUILDS"
    GENERATES = "GENERATES"
    GENERATED_BY = "GENERATED_BY"
    TESTS = "TESTS"
    TESTED_BY = "TESTED_BY"
    OWNS = "OWNS"
    ROUTES_TO = "ROUTES_TO"
    SERIALIZES = "SERIALIZES"
    DESERIALIZES = "DESERIALIZES"
    CHANGED_BY = "CHANGED_BY"
    DOCUMENTED_BY = "DOCUMENTED_BY"
    GOVERNED_BY = "GOVERNED_BY"
    SUPERSEDES = "SUPERSEDES"
    DESCRIBES = "DESCRIBES"
    CONSTRAINS = "CONSTRAINS"
    VALID_FOR = "VALID_FOR"


class ProvenanceType(str, Enum):
    EXTRACTED = "EXTRACTED"
    RESOLVED = "RESOLVED"
    INFERRED = "INFERRED"
    GIT_DERIVED = "GIT_DERIVED"
    DOC_DERIVED = "DOC_DERIVED"
    MEMORY_DERIVED = "MEMORY_DERIVED"


@dataclass(frozen=True)
class Span:
    start_line: int
    start_col: int
    end_line: int
    end_col: int

    def to_json(self) -> dict[str, int]:
        return {
            "start_line": self.start_line,
            "start_col": self.start_col,
            "end_line": self.end_line,
            "end_col": self.end_col,
        }


@dataclass(frozen=True)
class Provenance:
    repo_id: str
    branch: str
    commit_sha: str
    evidence_file: str
    evidence_span: Span
    extractor: str
    extractor_version: str
    method: str
    provenance_type: ProvenanceType
    confidence: float


@dataclass(frozen=True)
class Node:
    node_id: str
    repo_id: str
    kind: NodeKind
    name: str
    fqname: str
    language: str
    file_path: str
    span: Span
    signature_hash: str
    attrs: dict[str, Any] = field(default_factory=dict)
    valid_from_commit: str = ""
    valid_to_commit: str | None = None
    observed_at: str = ""
    indexed_at: str = ""


@dataclass(frozen=True)
class Edge:
    edge_id: str
    src_node_id: str
    dst_node_id: str
    edge_type: EdgeType
    provenance: Provenance
    valid_from_commit: str = ""
    valid_to_commit: str | None = None
    observed_at: str = ""
    indexed_at: str = ""


def repo_id_for(path: str) -> str:
    """Deterministic repo identity from canonical absolute path."""
    return sha1_hex("repo|" + path.rstrip("/"))


def node_id_for(
    repo_id: str,
    kind: NodeKind,
    fqname: str,
    file_path: str,
    signature_hash: str,
    valid_from_commit: str,
) -> str:
    return sha1_hex(f"{repo_id}|{kind.value}|{fqname}|{file_path}|{signature_hash}|{valid_from_commit}")


def edge_id_for(
    src: str,
    dst: str,
    edge_type: EdgeType,
    method: str,
    evidence_file: str,
    evidence_span: Span,
) -> str:
    span_s = f"{evidence_span.start_line}:{evidence_span.start_col}-{evidence_span.end_line}:{evidence_span.end_col}"
    return sha1_hex(f"{src}|{dst}|{edge_type.value}|{method}|{evidence_file}|{span_s}")


# ---------------------------------------------------------------------------
# Extractor IR (per-file, language-agnostic)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolIR:
    name: str
    kind: NodeKind
    fqname: str
    span: Span
    signature_hash: str
    parent_fqname: str  # enclosing container (class/namespace), "" if top-level
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImportIR:
    module: str  # resolved local file path (relative to repo root) or module stub name
    is_local: bool
    names: tuple[str, ...]  # imported names (from-imports)
    span: Span


@dataclass(frozen=True)
class CallIR:
    callee_name: str
    span: Span
    container_fqname: str  # enclosing function/method
    confidence_hint: float
    resolved_fqname: str | None = None  # deterministic resolution hint (build looks it up)


@dataclass(frozen=True)
class ExtractedFile:
    file_path: str  # repo-relative
    language: str
    symbols: tuple[SymbolIR, ...] = ()
    imports: tuple[ImportIR, ...] = ()
    calls: tuple[CallIR, ...] = ()
    includes: tuple[tuple[str, bool, Span], ...] = ()  # (target, is_local, span) C/C++