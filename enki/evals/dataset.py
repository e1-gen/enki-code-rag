"""Retrieval dataset harness: JSONL {query, ground_truth: [unit_ids], class}.

Ground truth built from repo facts (indexed symbols), never from LLM guesses.
"""

from __future__ import annotations

import json
from pathlib import Path

from enki.graph.store import GraphStore


def _is_unit_kind(kind: str) -> bool:
    return kind in {
        "FUNCTION", "METHOD", "CLASS", "STRUCT", "CONSTANT", "VARIABLE", "TYPE", "ENUM",
    }


def symbol_units(store: GraphStore, repo_id: str) -> dict[str, dict[str, object]]:
    """node_id -> {name, fqname, kind, file_path} for symbol nodes."""
    out: dict[str, dict[str, object]] = {}
    for n in store.iter_nodes(repo_id):
        if _is_unit_kind(n.kind.value):
            out[n.node_id] = {
                "name": n.name, "fqname": n.fqname, "kind": n.kind.value,
                "file_path": n.file_path,
            }
    return out


def build_dataset_from_repo(
    store: GraphStore,
    repo_id: str,
    out_path: Path,
    n_symbol_queries: int = 30,
) -> int:
    """Generate ground-truth queries from indexed facts (symbol-name queries)."""
    units = symbol_units(store, repo_id)
    records: list[dict[str, object]] = []
    for uid, u in sorted(units.items(), key=lambda kv: str(kv[1]["fqname"]))[:n_symbol_queries]:
        records.append(
            {
                "query": str(u["name"]),
                "ground_truth": [uid],
                "class": "EXACT_SYMBOL",
                "src": "repo-fact",
            }
        )
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    return len(records)


def load_dataset(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def resolve_ground_truth(
    records: list[dict[str, object]],
    store: GraphStore,
    repo_id: str,
) -> tuple[list[dict[str, object]], list[str]]:
    """Resolve ground_truth entries: node_id as-is, fqname -> node_id.

    Returns (resolved_records, unresolved_fqnames). Records without any
    resolvable ground truth are dropped (no evidence -> no fact).
    """
    units = symbol_units(store, repo_id)
    by_fq: dict[str, str] = {str(u["fqname"]): uid for uid, u in units.items()}
    out: list[dict[str, object]] = []
    unresolved: list[str] = []
    for rec in records:
        resolved: list[str] = []
        gts = rec.get("ground_truth")
        if not isinstance(gts, list):
            continue
        for t in gts:
            t = str(t)
            if len(t) == 40 and all(c in "0123456789abcdef" for c in t):
                if t in units:
                    resolved.append(t)
                else:
                    unresolved.append(t)
            elif t in by_fq:
                resolved.append(by_fq[t])
            else:
                unresolved.append(t)
        if resolved:
            out.append({**rec, "ground_truth": resolved})
    return out, unresolved