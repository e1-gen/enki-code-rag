"""Query classification (rule-based, Phase C). Versioned: query_classifier_version."""

from __future__ import annotations

import re

QUERY_CLASSIFIER_VERSION = "rule-v1"

# EXACT_SYMBOL: identifier-ish queries (snake_case, CamelCase, ::, dots)
_SYMBOL_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_$]*(\.[A-Za-z_][A-Za-z0-9_$]*|::[A-Za-z_][A-Za-z0-9_$]*)*$"
)
_CAMEL_RE = re.compile(r"^[A-Z][a-zA-Z0-9]*([A-Z][a-zA-Z0-9]*)+$")

# TEST_LOCATION: queries asking for tests
_TEST_RE = re.compile(r"\b(test|tests|testing|coverage)\b", re.IGNORECASE)
# BUG_LOCATION: bug/why/fail/error
_BUG_RE = re.compile(r"\b(bug|why|fail|error|crash|broken|wrong|exception)\b", re.IGNORECASE)
# BUILD_SYSTEM: build/target/deps
_BUILD_RE = re.compile(r"\b(build|target|dependency|deps|compile)\b", re.IGNORECASE)
# EXECUTION_FLOW: flow/path/call chain/from X to Y
_FLOW_RE = re.compile(r"\b(flow|path|trace|call chain|calls?|execution)\b", re.IGNORECASE)

# Long single-identifier phrases are symbols; multi-word are concepts
_WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def classify(query: str) -> str:
    q = query.strip()
    if not q:
        return "UNKNOWN"
    if _SYMBOL_RE.match(q) or _CAMEL_RE.match(q):
        return "EXACT_SYMBOL"
    words = _WORD_RE.findall(q)
    if _TEST_RE.search(q):
        return "TEST_LOCATION"
    if _BUG_RE.search(q):
        return "BUG_LOCATION"
    if _BUILD_RE.search(q):
        return "BUILD_SYSTEM"
    if _FLOW_RE.search(q):
        return "EXECUTION_FLOW"
    if len(words) >= 2:
        return "ARCHITECTURAL_CONCEPT"
    return "UNKNOWN"


# class -> channels (channel set from retrieval config)
CLASS_CHANNELS: dict[str, tuple[str, ...]] = {
    "EXACT_SYMBOL": ("exact", "bm25"),
    "TEST_LOCATION": ("bm25", "semantic"),
    "BUG_LOCATION": ("bm25", "semantic"),
    "BUILD_SYSTEM": ("bm25", "semantic"),
    "EXECUTION_FLOW": ("bm25", "semantic", "graph"),
    "ARCHITECTURAL_CONCEPT": ("semantic", "bm25"),
    "UNKNOWN": ("bm25", "semantic"),
}