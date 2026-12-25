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


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Char-level split with guaranteed forward progress and bounded chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    overlap = max(0, min(chunk_overlap, chunk_size - 1))
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        out.append(text[start:end])
        if end >= n:
            break
        start = end - overlap
    return out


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
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if len(text) <= chunk_size:
        return [text]

    def _split(text: str, seps: tuple[str, ...]) -> list[str]:
        if not text:
            return []
        if len(text) <= chunk_size:
            return [text]
        if not seps:
            return _hard_split(text, chunk_size, chunk_overlap)
        sep = seps[0]
        if sep == "":
            return _hard_split(text, chunk_size, chunk_overlap)
        parts = text.split(sep)
        if len(parts) == 1:
            return _split(text, seps[1:])
        chunks: list[str] = []
        current = ""
        for part in parts:
            piece = (current + sep + part) if current else part
            if len(piece) <= chunk_size:
                current = piece
            else:
                if current:
                    chunks.append(current)
                    # overlap: tail of the previous chunk
                    overlap_start = max(0, len(current) - chunk_overlap)
                    current = current[overlap_start:]
                sub = _split(part, seps[1:]) if len(part) > chunk_size else [part]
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
    docstring: str = ""
    body: list[str] = []

    # Extract a leading docstring after the signature line, keeping all body
    # lines that follow it (multi-line docstrings used to drop the tail).
    j = 1
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j < len(lines):
        first = lines[j].strip()
        quote = next((q for q in ('"""', "'''", '"', "'") if first.startswith(q)), None)
        if quote is not None:
            content = first[len(quote):]
            if quote in content:
                docstring = content.split(quote, 1)[0].strip()
                body = lines[1:j] + lines[j + 1:]
            elif len(quote) == 1:
                body = lines[1:]
            else:
                parts = [content]
                k = j + 1
                found = False
                while k < len(lines):
                    line = lines[k]
                    if quote in line:
                        parts.append(line.split(quote, 1)[0])
                        k += 1
                        found = True
                        break
                    parts.append(line)
                    k += 1
                if found:
                    docstring = "\n".join(parts).strip()
                    body = lines[1:j] + lines[k:]
                else:
                    body = lines[1:]
        else:
            body = lines[1:]
    else:
        body = lines[1:]

    # FULL symbol text — never truncated (BM25 + embed share the same body)
    bm25_parts = [node.name, node.fqname, header, docstring, "\n".join(body)]
    bm25_text = "\n".join(p for p in bm25_parts if p)

    embed_parts = [node.name, header, docstring, "\n".join(body)]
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
    prefix = f"{name}\n[continuation]\n"
    budget = max(1, max_chars - len(prefix))
    overlap = min(300, max(0, budget - 1))
    chunks = recursive_code_split(rest, chunk_size=budget, chunk_overlap=overlap)
    return tuple(prefix + c for c in chunks if c.strip())