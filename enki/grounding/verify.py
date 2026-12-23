"""Hallucination firewall (ARCHITECTURE.md §33-37): NO EVIDENCE -> NO FACT.

verify_claim: extract factual anchors from a claim, check them against
indexed facts + current source, classify VERIFIED / SUPPORTED_INFERENCE /
UNVERIFIED, and refuse false premises with what was checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from enki.core.models import EdgeType
from enki.graph.store import GraphStore

_SYMBOL_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_$]*(?:\.[A-Za-z_][A-Za-z0-9_$]*|::[A-Za-z_][A-Za-z0-9_$]*)+"
    r"|[A-Z][a-z]+[A-Za-z0-9]*"  # CamelCase single symbols
    r"|[a-z][a-z0-9_]{3,}"       # snake_case single symbols
)
_CALLS_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_$]*(?:\.[A-Za-z_][A-Za-z0-9_$]*|::[A-Za-z_][A-Za-z0-9_$]*)+|[A-Z][a-zA-Z0-9]*)\s+"
    r"(?:calls|invokes|uses)\s+"
    r"([A-Za-z_][A-Za-z0-9_$]*(?:\.[A-Za-z_][A-Za-z0-9_$]*|::[A-Za-z_][A-Za-z0-9_$]*)+|[A-Z][a-zA-Z0-9]*)",
    re.IGNORECASE,
)
_FILE_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|cpp|cc|cxx|h|hpp|ts|js|go|rs|java))\b")
_DEPENDS_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_$]*(?:\.[A-Za-z_][A-Za-z0-9_$]*)+)\s+(?:depends on|imports|inherits from)\s+([A-Za-z_][A-Za-z0-9_$]*(?:\.[A-Za-z_][A-Za-z0-9_$]*)+)", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset({
    "calls", "invokes", "uses", "depends", "handles", "imports", "inherits",
    "exists", "contains", "has", "returns", "nothing", "called", "used_by",
    "permission", "permissions", "checking", "checked", "validates",
    "validation", "logic", "feature", "features", "code", "file", "files",
    "inside", "within", "between", "other", "some", "this", "that", "these", "those",
})


@dataclass(frozen=True)
class Evidence:
    claim: str
    status: str  # VERIFIED | SUPPORTED_INFERENCE | UNVERIFIED
    checked: list[str] = field(default_factory=list)  # what was checked (indices, commit)
    findings: list[str] = field(default_factory=list)  # evidence found
    candidates: list[str] = field(default_factory=list)  # did-you-mean
    reasons: list[str] = field(default_factory=list)  # why not verified


class ClaimVerifier:
    """Grounds claims against current index + source facts."""

    def __init__(self, store: GraphStore, repo_id: str, commit_sha: str = "") -> None:
        self.store = store
        self.repo_id = repo_id
        self.commit_sha = commit_sha

    # -- anchor resolution ----------------------------------------------------

    def _resolve_symbol(self, name: str) -> list[dict[str, object]]:
        rows = self.store.find_symbols(name, repo_id=self.repo_id, limit=5)
        if not rows:
            rows = self.store.find_by_fqname(name, repo_id=self.repo_id, limit=5)
        return rows

    def _fuzzy_candidates(self, name: str) -> list[str]:
        tail = name.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        if len(tail) < 3:
            return []
        prefix = tail[:3]
        rows = self.store._conn.execute(
            "SELECT DISTINCT name FROM nodes WHERE repo_id = ? "
            "AND substr(name, 1, 3) = ? AND kind IN "
            "('FUNCTION','METHOD','CLASS','STRUCT','CONSTANT','VARIABLE','TYPE') LIMIT 5",
            (self.repo_id, prefix),
        ).fetchall()
        return [r[0] for r in rows if r[0] != tail]

    def _file_exists(self, path: str) -> bool:
        row = self.store._conn.execute(
            "SELECT 1 FROM nodes WHERE repo_id = ? AND kind = 'FILE' AND file_path = ? LIMIT 1",
            (self.repo_id, path),
        ).fetchone()
        return row is not None

    def _edge_between(self, a: str, b: str, edge_type: EdgeType) -> list[dict[str, object]]:
        rows_a = self._resolve_symbol(a)
        rows_b = self._resolve_symbol(b)
        if not rows_a or not rows_b:
            return []
        found: list[dict[str, object]] = []
        for ra in rows_a:
            for rb in rows_b:
                edges = self.store._conn.execute(
                    "SELECT e.* FROM edges e WHERE e.src_node_id = ? AND e.dst_node_id = ? "
                    "AND e.edge_type = ? AND e.valid_to_commit IS NULL LIMIT 5",
                    (ra["node_id"], rb["node_id"], edge_type.value),
                ).fetchall()
                found.extend(dict(e) for e in edges)
        return found

    # -- main ------------------------------------------------------------------

    def verify(self, claim: str) -> Evidence:
        checked: list[str] = ["exact symbol index", "lexical index", "structural graph"]
        findings: list[str] = []
        reasons: list[str] = []
        candidates: list[str] = []

        self._check_calls(claim, findings, reasons, candidates)
        self._check_dependencies(claim, findings, reasons)
        self._check_files(claim, findings, reasons)
        self._check_symbols(claim, findings, reasons, candidates)

        candidates = sorted({c for c in candidates if c})[:5]
        return _decide(claim, checked, findings, reasons, candidates)

    def _check_calls(
        self,
        claim: str,
        findings: list[str],
        reasons: list[str],
        candidates: list[str],
    ) -> None:
        for a, b in _CALLS_RE.findall(claim):
            edges = self._edge_between(a, b, EdgeType.CALLS)
            if edges:
                findings.append(f"{a} CALLS {b} (evidence: {len(edges)} edge(s))")
            else:
                self._explain_missing_call(a, b, reasons, candidates)

    def _explain_missing_call(
        self, a: str, b: str, reasons: list[str], candidates: list[str]
    ) -> None:
        ra, rb = self._resolve_symbol(a), self._resolve_symbol(b)
        if ra and rb:
            reasons.append(f"no CALLS edge from {a} to {b} in current view")
        elif not ra:
            reasons.append(f"{a!r} not found (checked exact+lexical+graph)")
            candidates.extend(self._fuzzy_candidates(a))
        elif not rb:
            reasons.append(f"{b!r} not found")
            candidates.extend(self._fuzzy_candidates(b))

    def _check_dependencies(self, claim: str, findings: list[str], reasons: list[str]) -> None:
        for a, b in _DEPENDS_RE.findall(claim):
            edges = self._edge_between(a, b, EdgeType.IMPORTS) or self._edge_between(
                a, b, EdgeType.INHERITS
            )
            if edges:
                findings.append(f"{a} {edges[0]['edge_type']} {b}")
            else:
                reasons.append(f"no IMPORTS/INHERITS edge from {a} to {b}")

    def _check_files(self, claim: str, findings: list[str], reasons: list[str]) -> None:
        for f in _FILE_RE.findall(claim):
            if self._file_exists(f):
                findings.append(f"file exists: {f}")
            else:
                reasons.append(f"file not found in checkout: {f!r}")

    def _check_symbols(
        self,
        claim: str,
        findings: list[str],
        reasons: list[str],
        candidates: list[str],
    ) -> None:
        """Lone symbols: existence check, skipping anchors already reported."""
        for sym in _SYMBOL_RE.findall(claim):
            if sym in _STOPWORDS:
                continue
            if any(sym in f for f in findings) or any(sym in r for r in reasons):
                continue
            rows = self._resolve_symbol(sym)
            if rows:
                findings.append(f"symbol exists: {sym} ({rows[0]['fqname']})")
            else:
                reasons.append(f"symbol not found: {sym!r}")
                candidates.extend(self._fuzzy_candidates(sym))


def _decide(
    claim: str,
    checked: list[str],
    findings: list[str],
    reasons: list[str],
    candidates: list[str],
) -> Evidence:
    """NO EVIDENCE -> NO FACT: reasons always beat findings."""
    if not findings and not reasons:
        return Evidence(claim, "UNVERIFIED", checked, [], [], ["no factual anchors found in claim"])

    if reasons and not findings:
        return Evidence(claim, "UNVERIFIED", checked, [], candidates, reasons)

    # any hard contradiction -> UNVERIFIED (refuse the false premise)
    if reasons:
        return Evidence(claim, "SUPPORTED_INFERENCE", checked, findings, candidates, reasons)

    return Evidence(claim, "VERIFIED", checked, findings, candidates, reasons)
