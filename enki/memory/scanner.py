"""Filesystem memory scanner: canonical markdown -> derived memory index.

CANONICAL SOURCES ARE THE .md FILES. This DB is derived, always rebuildable,
never a source of truth. Secrets are detected and excluded (never indexed).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

MEMORY_DDL = """
CREATE TABLE IF NOT EXISTS memory_docs (
  doc_id TEXT PRIMARY KEY,
  abs_path TEXT NOT NULL,
  rel_path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  memory_type TEXT NOT NULL,
  frontmatter TEXT,
  title TEXT NOT NULL,
  body TEXT NOT NULL,
  indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_links (
  link_id TEXT PRIMARY KEY,
  src_doc_id TEXT NOT NULL,
  dst TEXT NOT NULL,          -- doc_id | repo_id | fqname | commit sha
  dst_kind TEXT NOT NULL,     -- DOC | REPO | SYMBOL | COMMIT
  edge_type TEXT NOT NULL,    -- DESCRIBES | CONSTRAINS | GOVERNED_BY | DOCUMENTED_BY | SUPERSEDES | REFERENCES
  evidence TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
  doc_id UNINDEXED, title, body, tokenize = "unicode61 remove_diacritics 2 tokenchars '_$'"
);
"""

# secret patterns: values must NOT enter the derived index
_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(token|api[_-]?key|secret|password|passwd|private[_-]?key|credential|oauth)\b\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"ghp_[A-Za-z0-9]{36}"),
    re.compile(r"(https?://)[^/\s]+:[^@\s]+@"),  # token-in-url
    # telegram bot tokens: <digits>:<token>
    re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b"),
    # label with space: "API key:", "X-Auth-Key:"
    re.compile(r"\b(?:api|auth|x-auth)[ -]+(?:key|token|secret)\b\s*[:=]\s*[`'\"\[]?\s*[A-Za-z0-9_.\-]{12,}", re.IGNORECASE),
    # generic long credential-like values after key/token/secret labels
    re.compile(r"\b(?:key|token|secret|auth)\b\s*[:=]\s*[`'\"\[]?\s*[A-Za-z0-9_.\-]{16,}", re.IGNORECASE),
]

_MEMORY_TYPE_RE = re.compile(r"^(feedback|project|ref)_")

# link targets in markdown: [name](file.md)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+\.md)\)")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def doc_id_for(abs_path: str) -> str:
    return hashlib.sha1(f"memory|{abs_path}".encode()).hexdigest()


@dataclass(frozen=True)
class MemoryDoc:
    doc_id: str
    abs_path: str
    rel_path: str
    sha256: str
    memory_type: str
    frontmatter: dict[str, str]
    title: str
    body: str


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = {}
            for line in text[3:end].splitlines():
                if ":" in line:
                    k, _, v = line.partition(":")
                    fm[k.strip()] = v.strip()
            return fm, text[end + 4 :].lstrip("\n")
    return {}, text


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace secret values with [REDACTED]; returns (safe_text, count)."""
    safe = text
    count = 0
    for pat in _SECRET_PATTERNS:
        safe, n = pat.subn("[REDACTED]", safe)
        count += n
    return safe, count


def _memory_type_of(rel_path: str, frontmatter: dict[str, str]) -> str:
    ftype = frontmatter.get("type", "")
    if ftype in ("feedback", "project", "ref"):
        return ftype
    m = _MEMORY_TYPE_RE.match(Path(rel_path).name)
    if m:
        return m.group(1)
    name = Path(rel_path).name.lower()
    if name == "claude.md":
        return "master"
    if name in ("project_log.md", "worklog.md"):
        return "log"
    return "other"


def extract_md_links(body: str, base_dir: Path, abs_path: str) -> list[tuple[str, str, str]]:
    """(target_abs_or_rel, kind, evidence) — markdown links to .md files."""
    out: list[tuple[str, str, str]] = []
    for m in _MD_LINK_RE.finditer(body):
        target = m.group(2)
        if target.startswith("http"):
            continue
        t = Path(target)
        if t.suffix != ".md":
            continue
        if t.is_absolute():
            resolved = t
        else:
            resolved = (base_dir / target).resolve()
        if resolved.exists():
            out.append((str(resolved), "DOC", f"line:{body[: m.start()].count(chr(10)) + 1}"))
    return out


def scan_memory_dir(
    memory_dir: Path,
    conn: sqlite3.Connection,
    indexed_at: str,
    extra_dirs: list[Path] | None = None,
) -> dict[str, int]:
    """Scan markdown files -> memory_docs + memory_links + memory_fts.

    Returns counts: {docs, links, secret_hits, errors}.
    """
    stats = {"docs": 0, "links": 0, "secret_hits": 0, "errors": 0}
    files: list[Path] = []
    seen: set[Path] = set()
    dirs: list[Path] = [memory_dir]
    if extra_dirs:
        dirs.extend(extra_dirs)
    for d in dirs:
        if d.exists():
            for p in sorted(d.rglob("*.md")):
                if ".git" in p.parts:
                    continue
                resolved = p.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                files.append(p)
    for path in files:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            stats["errors"] += 1
            continue
        safe, secrets = redact_secrets(raw)
        stats["secret_hits"] += secrets
        frontmatter, body = parse_frontmatter(safe)
        try:
            rel = str(path.relative_to(memory_dir))
        except ValueError:
            rel = str(path)
        doc = MemoryDoc(
            doc_id=doc_id_for(str(path)),
            abs_path=str(path),
            rel_path=rel,
            sha256=sha256_hex(raw.encode()),
            memory_type=_memory_type_of(rel, frontmatter),
            frontmatter=frontmatter,
            title=frontmatter.get("name", path.stem),
            body=body,
        )
        conn.execute(
            "INSERT OR REPLACE INTO memory_docs "
            "(doc_id, abs_path, rel_path, sha256, memory_type, frontmatter, title, body, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (doc.doc_id, doc.abs_path, doc.rel_path, doc.sha256, doc.memory_type,
             __import__("json").dumps(frontmatter), doc.title, doc.body, indexed_at),
        )
        conn.execute("DELETE FROM memory_fts WHERE doc_id = ?", (doc.doc_id,))
        conn.execute(
            "INSERT INTO memory_fts (doc_id, title, body) VALUES (?, ?, ?)",
            (doc.doc_id, doc.title, doc.body[:20000]),
        )
        for target, kind, evidence in extract_md_links(body, memory_dir, doc.abs_path):
            link_id = hashlib.sha1(f"{doc.doc_id}|{target}|{kind}|{evidence}".encode()).hexdigest()
            conn.execute(
                "INSERT OR REPLACE INTO memory_links "
                "(link_id, src_doc_id, dst, dst_kind, edge_type, evidence) VALUES (?, ?, ?, ?, 'REFERENCES', ?)",
                (link_id, doc.doc_id, target, kind, evidence),
            )
            stats["links"] += 1
        stats["docs"] += 1
    conn.commit()
    return stats