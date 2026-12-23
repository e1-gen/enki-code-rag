"""Token estimation: structural heuristic calibrated for code (no external tokenizer).

Identifiers split into sub-words (camel/snake) count extra; code chars ~ 1 token / 3.5.
"""

from __future__ import annotations

import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_SUBWORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def estimate_tokens(text: str) -> int:
    """Heuristic token count for code/text (never-under bias: *1.1 safety)."""
    if not text:
        return 0
    chars = len(text)
    idents = _IDENT.findall(text)
    ident_chars = sum(len(i) for i in idents)
    # long identifiers are token-heavy: ~1 token per subword, 2+ tokens if > 24 chars
    ident_tokens = sum(
        (len(_SUBWORD.findall(i)) if len(i) <= 24 else len(_SUBWORD.findall(i)) + len(i) // 24)
        for i in idents
    )
    non_ident_chars = chars - ident_chars
    base = non_ident_chars / 3.5 + ident_tokens * 1.0
    return int(base * 1.1) + 1  # safety floor


def estimate_lines_tokens(text: str, lines_per_token: float = 0.35) -> int:
    return int(len(text.splitlines()) / lines_per_token) + 1