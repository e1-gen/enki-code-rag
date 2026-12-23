"""Search units: IR-granularity indexing units (symbol = unit, unit -> node_id).

Unit text (BM25): name + signature line + docstring + body preview.
Unit embed text (semantic): full body text (capped) — conceptual queries.
"""

from __future__ import annotations

from dataclasses import dataclass

from enki.core.models import Node, NodeKind


@dataclass(frozen=True)
class SearchUnit:
    unit_id: str  # == symbol node_id (1:1)
    node_id: str
    name: str
    fqname: str
    language: str
    file_path: str
    kind: str
    bm25_text: str
    embed_text: str
    truncated: bool = False  # True only if embed text hit the model context cap
    chunk_embeds: tuple[str, ...] = ()  # continuation chunks for oversized symbols

    def to_row(self) -> tuple[str, ...]:
        return (
            self.unit_id, self.node_id, self.name, self.fqname, self.language,
            self.file_path, self.kind, self.bm25_text,
        )


_SYMBOL_KINDS = {
    NodeKind.FUNCTION, NodeKind.METHOD, NodeKind.CLASS, NodeKind.STRUCT,
    NodeKind.CONSTANT, NodeKind.VARIABLE, NodeKind.TYPE, NodeKind.ENUM,
}

# NO symbol truncation: unit text = FULL symbol body.
# Only the embedder's hard token limit may cap the *embed* text (documented,
# flagged via truncated flag); BM25 text is always complete.
MAX_EMBED_CHARS = 30000  # BGE-M3 context ~8192 tokens; 30k chars is a safe cap
_MAX_BODY_LINES = 10**9  # placeholder kept for API compat (unused)
_MAX_BODY_CHARS = 10**9

# AST-boundary separators (LangChain RecursiveCharacterTextSplitter style for
# code): split points are code constructs, not tokens
_CODE_SEPARATORS = (
    "\nclass ",
    "\nasync def ",
    "\ndef ",
    "\n    async def ",
    "\n    def ",
    "\nfunction ",
    "\n    function ",
    "\n\n",
    "\n",
    " ",
    "",
)


def recursive_code_split(
    text: str,
    chunk_size: int = MAX_EMBED_CHARS,
    chunk_overlap: int = 300,
    separators: tuple[str, ...] = _CODE_SEPARATORS,
) -> list[str]:
    """LangChain-style recursive splitter on AST boundaries (semantic chunks).

    Splits at \nclass/\ndef/\nfunction... first; falls back to coarser
    separators only when a single construct still exceeds chunk_size.
    """
    if len(text) <= chunk_size:
        return [text]

    def _split(text: str, seps: tuple[str, ...]) -> list[str]:
        if not text:
            return []
        if len(text) <= chunk_size:
            return [text]
        if not seps:
            # hard fallback: char-level
            out: list[str] = []
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                out.append(text[start:end])
                start = end - chunk_overlap
            return out
        sep = seps[0]
        parts = text.split(sep) if sep else list(text)
        if len(parts) == 1:
            return _split(text, seps[1:])
        chunks: list[str] = []
        current = ""
        for part in parts:
            piece = (current + sep + part) if current and sep else part
            if len(piece) <= chunk_size:
                current = piece
            else:
                if current:
                    chunks.append(current)
                    # overlap: tail of the previous chunk
                    overlap_start = max(0, len(current) - chunk_overlap)
                    current = current[overlap_start:]
                sub = _split(part, seps[1:]) if len(part) > chunk_size else part
                for s in sub:
                    if current and len(current) + len(sep) + len(s) <= chunk_size:
                        current = current + sep + s
                    else:
                        if current:
                            chunks.append(current)
                        current = s
        if current:
            chunks.append(current)
        return chunks

    return _split(text, separators)


def is_unit_kind(kind: NodeKind) -> bool:
    return kind in _SYMBOL_KINDS


def build_unit(node: Node, source_lines: list[str]) -> SearchUnit | None:
    """Build SearchUnit from a symbol node + pre-decoded source file lines.

    Callers MUST pass already-decoded lines (decoding per node is O(N^2) on
    big files).
    """
    if not is_unit_kind(node.kind):
        return None
    if not node.file_path or node.file_path == "<external>":
        return None
    lo = max(0, node.span.start_line - 1)
    hi = min(len(source_lines), node.span.end_line)
    lines = source_lines[lo:hi]
    if not lines:
        return None

    header = lines[0].strip()
    docstring: list[str] = []
    body: list[str] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not docstring and s.startswith(('"""', "'''", '"', "'")):
            docstring.append(s.strip('"\''))
            continue
        if docstring and s.endswith('"""') or (docstring and s.endswith("'''")):
            docstring.append(s.strip('"\''))
            break
        body.append(ln)

    # FULL symbol text — never truncated (BM25 + embed share the same body)
    bm25_parts = [node.name, node.fqname, header, " ".join(docstring), "\n".join(body)]
    bm25_text = "\n".join(p for p in bm25_parts if p)

    embed_parts = [node.name, header, " ".join(docstring), "\n".join(body)]
    full_embed = "\n".join(p for p in embed_parts if p)

    # oversized symbol: first chunk + continuation chunks covering the ENTIRE
    # body — as many as needed, all bound to the same symbol node_id;
    # continuations are semantic chunks split on AST boundaries (recursive
    # code splitter, LangChain-style)
    if len(full_embed) <= MAX_EMBED_CHARS:
        embed_text = full_embed
        truncated = False
        chunk_embeds: tuple[str, ...] = ()
    else:
        embed_text = full_embed[:MAX_EMBED_CHARS]
        truncated = True
        chunk_embeds = _split_continuations(node.name, full_embed, MAX_EMBED_CHARS)

    return SearchUnit(
        unit_id=node.node_id,
        node_id=node.node_id,
        name=node.name,
        fqname=node.fqname,
        language=node.language,
        file_path=node.file_path,
        kind=node.kind.value,
        bm25_text=bm25_text,
        embed_text=embed_text,
        truncated=truncated,
        chunk_embeds=chunk_embeds,
    )


def _split_continuations(name: str, full_embed: str, max_chars: int) -> tuple[str, ...]:
    """Continuation chunks via recursive code splitter (AST boundaries)."""
    rest = full_embed[max_chars:]
    chunks = recursive_code_split(rest, chunk_size=max_chars, chunk_overlap=300)
    return tuple(f"{name}\n[continuation]\n" + c for c in chunks if c.strip())