"""Memory integration tests: scanner, secrets redaction, links, routing, search."""

from __future__ import annotations

from pathlib import Path

import pytest

from enki.memory.routing import MemoryIndex
from enki.memory.scanner import doc_id_for, parse_frontmatter, redact_secrets


@pytest.fixture()
def memory_dir(tmp_path: Path) -> Path:
    d = tmp_path / "memory"
    (d / "feedback").mkdir(parents=True)
    (d / "project").mkdir(parents=True)
    (d / "ref").mkdir(parents=True)
    (d / "feedback" / "feedback_no_secrets.md").write_text(
        "---\nname: test rule\ntype: feedback\n---\n"
        "always verify evidence before claiming facts\n"
        "api_key = sk-abcdef1234567890\n"  # secret value must be redacted
        "never delete without asking\n"
    )
    (d / "project" / "project_demo.md").write_text(
        "---\nname: demo\ntype: project\n---\n"
        "demo project handles permission checking\n"
        "see [feedback_no_secrets](feedback/feedback_no_secrets.md)\n"
    )
    (d / "ref" / "ref_hosts.md").write_text(
        "---\nname: hosts\ntype: ref\n---\n"
        "server at 198.51.100.42 hosts e1-gen repos\n"
        "password: hunter2\n"
    )
    (d / "CLAUDE.md").write_text("# Master\nproducts list\n")
    return d


def test_parse_frontmatter() -> None:
    fm, body = parse_frontmatter("---\nname: x\ntype: feedback\n---\nbody text")
    assert fm == {"name": "x", "type": "feedback"}
    assert body == "body text"


def test_redact_secrets() -> None:
    safe, n = redact_secrets(
        "token = abc123\napi_key: xyz\npassword=hunter2\nnormal text"
        "\nTG: " + "123456789" + ":AAH28q" + "X" * 29 + ""
        "\nX-Auth-Key: 21d4a918fdeb1234567890abcdef"
        "\nVast.ai API key: 084c3a36fedcba0987654321"
    )
    assert n >= 6
    assert "[REDACTED]" in safe
    assert "hunter2" not in safe
    assert "AAH28q" not in safe
    assert "21d4a918" not in safe
    assert "084c3a36" not in safe
    assert "normal text" in safe


def test_scan_and_index(memory_dir: Path) -> None:
    idx = MemoryIndex(memory_dir / "memory.db")
    stats = idx.rebuild(memory_dir)
    assert stats["docs"] == 4
    assert stats["links"] >= 1
    assert idx.count_docs() == 4

    # secret values must not appear in the derived index
    conn = idx._conn
    bodies = " ".join(r[0] for r in conn.execute("SELECT body FROM memory_docs").fetchall())
    assert "hunter2" not in bodies
    assert "sk-abcdef1234567890" not in bodies
    assert "[REDACTED]" in bodies


def test_search_bm25(memory_dir: Path) -> None:
    idx = MemoryIndex(memory_dir / "memory.db")
    idx.rebuild(memory_dir)
    hits = idx.search("permission checking", limit=5)
    assert hits
    assert any("project_demo" in h["rel_path"] for h in hits)


def test_route_topics(memory_dir: Path) -> None:
    idx = MemoryIndex(memory_dir / "memory.db")
    idx.rebuild(memory_dir)
    hits = idx.route("permission checking", limit=5)
    assert hits
    assert hits[0]["memory_type"] == "project"
    hits2 = idx.route("hosts server", limit=5)
    assert any(h["memory_type"] == "ref" for h in hits2)


def test_links_references(memory_dir: Path) -> None:
    idx = MemoryIndex(memory_dir / "memory.db")
    idx.rebuild(memory_dir)
    proj = doc_id_for(str(memory_dir / "project" / "project_demo.md"))
    links = idx.links_from(proj)
    assert links
    assert links[0]["edge_type"] == "REFERENCES"
    assert "feedback_no_secrets" in links[0]["dst"]


def test_rebuild_idempotent(memory_dir: Path) -> None:
    idx = MemoryIndex(memory_dir / "memory.db")
    idx.rebuild(memory_dir)
    n1 = idx.count_docs()
    idx.rebuild(memory_dir)
    assert idx.count_docs() == n1 == 4