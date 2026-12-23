"""Python extractor tests against fixture ground truth."""

from __future__ import annotations

from pathlib import Path

from enki.parsers.python_extractor import PythonExtractor

FIX = Path(__file__).parent / "fixtures" / "demo_py"


def _extract(name: str):
    src = (FIX / name).read_bytes()
    return PythonExtractor().extract(name, src)


def test_main_symbols() -> None:
    ef = _extract("main.py")
    fqnames = {s.fqname for s in ef.symbols}
    assert "main.run" in fqnames
    assert "main.start" in fqnames
    assert "main.App" in fqnames
    assert "main.App.__init__" in fqnames
    assert "main.App.greet" in fqnames
    assert "main.App.call_run" in fqnames
    kinds = {s.fqname: s.kind.value for s in ef.symbols}
    assert kinds["main.run"] == "FUNCTION"
    assert kinds["main.App.greet"] == "METHOD"
    assert kinds["main.App"] == "CLASS"


def test_utils_symbols_and_kinds() -> None:
    ef = _extract("utils.py")
    fqnames = {s.fqname: s.kind.value for s in ef.symbols}
    assert fqnames["utils.CONST"] == "CONSTANT"
    assert fqnames["utils.helper"] == "FUNCTION"
    assert fqnames["utils.Base.method"] == "METHOD"
    assert fqnames["utils.Derived.method"] == "METHOD"
    derived = next(s for s in ef.symbols if s.fqname == "utils.Derived")
    assert derived.attrs.get("bases") == ["Base"]


def test_imports_local() -> None:
    ef = _extract("main.py")
    modules = {i.module: set(i.names) for i in ef.imports}
    # from utils import ... -> candidate utils.py (exists -> build creates edge)
    assert modules.get("utils.py") == {"helper", "greeter"}
    # import math -> candidate math.py (does not exist -> external stub in build)
    assert modules.get("math.py") == {"math"}


def test_python_calls_resolved() -> None:
    ef = _extract("main.py")
    by_caller: dict[str, list] = {}
    for c in ef.calls:
        by_caller.setdefault(c.container_fqname, []).append(c)
    resolved = {c.callee_name: c.resolved_fqname for c in ef.calls if c.resolved_fqname}
    assert resolved.get("helper") == "utils.helper"
    assert resolved.get("greeter") == "utils.greeter"
    assert resolved.get("run") == "main.run"
    # builtins excluded
    names = {c.callee_name for c in ef.calls}
    assert "len" not in names and "print" not in names