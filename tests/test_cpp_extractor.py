"""C++ extractor tests: defs, includes, lexical call candidates (INFERRED)."""

from __future__ import annotations

from pathlib import Path

from enki.parsers.cpp_extractor import CppExtractor

FIX = Path(__file__).parent / "fixtures" / "demo_cpp"


def _extract(name: str):
    src = (FIX / name).read_bytes()
    return CppExtractor().extract(name, src)


def test_cpp_defs() -> None:
    ef = _extract("main.cpp")
    fqnames = {s.fqname: s.kind.value for s in ef.symbols}
    assert fqnames["main"] == "FUNCTION"
    assert fqnames["global_helper"] == "FUNCTION"
    assert fqnames["Widget::size"] == "METHOD"
    assert fqnames["Widget::draw"] == "METHOD"


def test_cpp_header_defs() -> None:
    ef = _extract("header.h")
    fqnames = {s.fqname for s in ef.symbols}
    # declarations (no body) are NOT definitions in Phase B -> only the class itself
    assert "Widget" in fqnames
    assert "Widget::size" not in fqnames


def test_cpp_include_local() -> None:
    ef = _extract("main.cpp")
    local = [i for i in ef.includes if i[1]]
    assert ("header.h", True) in [(i[0], i[1]) for i in ef.includes]
    assert len(local) == 1


def test_cpp_lexical_calls() -> None:
    ef = _extract("main.cpp")
    calls = {c.callee_name: c for c in ef.calls}
    # lexical candidates present
    assert "global_helper" in calls
    assert "draw" in calls
    # inside Widget::draw -> size()
    draw_call = next(c for c in ef.calls if c.container_fqname == "Widget::draw")
    assert draw_call.callee_name == "size"
    assert draw_call.confidence_hint == 0.5