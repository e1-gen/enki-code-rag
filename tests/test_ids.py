"""Deterministic id tests: same input -> same ids; rebuild -> identical sets."""

from __future__ import annotations

from enki.core.models import (
    EdgeType,
    NodeKind,
    Span,
    edge_id_for,
    node_id_for,
    repo_id_for,
)


def test_repo_id_deterministic() -> None:
    a = repo_id_for("/tmp/repo")
    b = repo_id_for("/tmp/repo")
    c = repo_id_for("/tmp/repo2")
    assert a == b
    assert a != c


def test_node_id_deterministic_and_sensitive() -> None:
    base = {
        "repo_id": "r",
        "kind": NodeKind.FUNCTION,
        "fqname": "m.f",
        "file_path": "m.py",
        "signature_hash": "",
        "valid_from_commit": "c1",
    }
    a = node_id_for(**base)
    b = node_id_for(**base)
    assert a == b
    changed = dict(base, valid_from_commit="c2")
    assert a != node_id_for(**changed)
    renamed = dict(base, fqname="m.g")
    assert a != node_id_for(**renamed)


def test_edge_id_deterministic() -> None:
    span = Span(1, 2, 3, 4)
    a = edge_id_for("s", "d", EdgeType.CALLS, "m", "f.py", span)
    b = edge_id_for("s", "d", EdgeType.CALLS, "m", "f.py", span)
    assert a == b
    assert a != edge_id_for("s", "d2", EdgeType.CALLS, "m", "f.py", span)
    assert a != edge_id_for("s", "d", EdgeType.CALLS, "m2", "f.py", span)
    assert a != edge_id_for("s", "d", EdgeType.INHERITS, "m", "f.py", span)