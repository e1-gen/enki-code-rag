"""Python extractor: tree-sitter-python -> normalized IR.

Defs: function/class/method/module-constants; imports (incl. relative); calls
resolved by name within file or via local from-imports (RESOLVED in build).
"""

from __future__ import annotations

import hashlib
import re

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from enki.core.models import (
    CallIR,
    ExtractedFile,
    ImportIR,
    NodeKind,
    Span,
    SymbolIR,
)
from enki.parsers.base import Extractor

_PY_LANG = Language(tree_sitter_python.language())

_PYTHON_BUILTINS: frozenset[str] = frozenset(
    ["abs", "all", "any", "ascii", "bin", "bool", "breakpoint", "bytearray", "bytes", "callable", "chr", "classmethod", "compile", "complex", "delattr", "dict", "dir", "divmod", "enumerate", "eval", "exec", "filter", "float", "format", "frozenset", "getattr", "globals", "hasattr", "hash", "help", "hex", "id", "input", "int", "isinstance", "issubclass", "iter", "len", "list", "locals", "map", "max", "memoryview", "min", "next", "object", "oct", "open", "ord", "pow", "print", "property", "range", "repr", "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super", "tuple", "type", "vars", "zip", "__import__", "Exception", "ValueError", "TypeError", "KeyError", "RuntimeError", "AssertionError", "NotImplementedError", "AttributeError", "StopIteration", "NotImplemented", "Ellipsis", "True", "False", "None", "self", "cls"]
)

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _span(node: Node) -> Span:
    return Span(
        node.start_point.row + 1,
        node.start_point.column,
        node.end_point.row + 1,
        node.end_point.column,
    )


def _text(node: Node) -> str:
    text = node.text
    return text.decode("utf-8", errors="replace") if text else "" 


def _sig_hash(node: Node) -> str:
    params = node.child_by_field_name("parameters")
    if params is None or params.text is None:
        return ""
    return hashlib.sha1(params.text).hexdigest()[:16]


class PythonExtractor(Extractor):
    language_name = "python"
    extractor_name = "tree-sitter-python"
    file_extensions = (".py",)

    def __init__(self) -> None:
        self._parser = Parser(_PY_LANG)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def module_path(file_path: str) -> str:
        """'pkg/mod.py' -> 'pkg.mod'"""
        no_ext = file_path.removesuffix(".py")
        parts = [p for p in no_ext.split("/") if p and p != "__init__"]
        if not parts:
            parts = ["__init__"]
        return ".".join(parts)

    # -- extraction ---------------------------------------------------------

    def extract(self, file_path: str, source: bytes) -> ExtractedFile:
        tree = self._parser.parse(source)
        root = tree.root_node

        symbols: list[SymbolIR] = []
        imports: list[ImportIR] = []
        calls: list[CallIR] = []
        module = self.module_path(file_path)

        # local scope map: name -> fqname (functions, classes, their methods, constants)
        local_scope: dict[str, str] = {}
        # imported name -> (module_file_rel, name_in_module)
        import_map: dict[str, tuple[str, str]] = {}

        for child in root.named_children:
            t = child.type
            if t == "function_definition":
                self._collect_function(child, module, "", symbols, local_scope)
            elif t == "class_definition":
                self._collect_class(child, module, "", symbols, local_scope)
            elif t in ("import_statement", "import_from_statement"):
                self._collect_imports(child, file_path, imports, import_map)
            elif t == "expression_statement":
                self._collect_module_assignment(child, module, symbols, local_scope)

        self._collect_calls(root, module, local_scope, import_map, calls)

        return ExtractedFile(
            file_path=file_path,
            language="python",
            symbols=tuple(symbols),
            imports=tuple(imports),
            calls=tuple(calls),
        )

    def _collect_function(
        self,
        node: Node,
        module: str,
        parent_fqname: str,
        symbols: list[SymbolIR],
        local_scope: dict[str, str],
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node)
        fqname = f"{parent_fqname}.{name}" if parent_fqname else f"{module}.{name}"
        kind = NodeKind.METHOD if parent_fqname else NodeKind.FUNCTION
        symbols.append(
            SymbolIR(
                name=name,
                kind=kind,
                fqname=fqname,
                span=_span(node),
                signature_hash=_sig_hash(node),
                parent_fqname=parent_fqname,
            )
        )
        local_scope[name] = fqname

    def _collect_class(
        self,
        node: Node,
        module: str,
        parent_fqname: str,
        symbols: list[SymbolIR],
        local_scope: dict[str, str],
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node)
        fqname = f"{parent_fqname}.{name}" if parent_fqname else f"{module}.{name}"
        bases = node.child_by_field_name("superclasses")
        attrs: dict[str, object] = {}
        if bases is not None:
            base_names = [
                _text(b).split(".")[-1] for b in bases.named_children if b.type in ("identifier", "attribute")
            ]
            if base_names:
                attrs["bases"] = base_names
        symbols.append(
            SymbolIR(
                name=name,
                kind=NodeKind.CLASS,
                fqname=fqname,
                span=_span(node),
                signature_hash="",
                parent_fqname=parent_fqname,
                attrs=attrs,
            )
        )
        local_scope[name] = fqname
        for child in node.named_children:
            if child.type == "block":
                for stmt in child.named_children:
                    if stmt.type == "function_definition":
                        self._collect_function(stmt, module, fqname, symbols, local_scope)

    def _collect_module_assignment(
        self,
        node: Node,
        module: str,
        symbols: list[SymbolIR],
        local_scope: dict[str, str],
    ) -> None:
        assign = next((c for c in node.named_children if c.type == "assignment"), None)
        if assign is None:
            return
        left = assign.child_by_field_name("left")
        if left is None or left.type != "identifier":
            return
        name = _text(left)
        if not _IDENT.match(name):
            return
        kind = NodeKind.CONSTANT if name.isupper() else NodeKind.VARIABLE
        fqname = f"{module}.{name}"
        symbols.append(
            SymbolIR(
                name=name,
                kind=kind,
                fqname=fqname,
                span=_span(node),
                signature_hash="",
                parent_fqname="",
            )
        )
        local_scope[name] = fqname

    def _collect_imports(
        self,
        node: Node,
        file_path: str,
        imports: list[ImportIR],
        import_map: dict[str, tuple[str, str]],
    ) -> None:
        if node.type == "import_statement":
            for child in node.named_children:
                if child.type == "dotted_name":
                    mod = _text(child)
                    name_tuple = (mod.split(".")[-1],)
                    self._register_import(
                        mod, name_tuple, child, file_path, imports, import_map, is_from=False
                    )
                elif child.type == "aliased_import":
                    dotted = next((c for c in child.named_children if c.type == "dotted_name"), None)
                    if dotted is not None:
                        names = tuple(
                            _text(a) for a in child.named_children if a.type == "identifier"
                        )
                        self._register_import(
                            _text(dotted), names, child, file_path, imports, import_map, is_from=False
                        )
        elif node.type == "import_from_statement":
            module_node = node.child_by_field_name("module_name")

            mod = ""
            if module_node is not None and module_node.type == "dotted_name":
                mod = _text(module_node)
            elif module_node is not None and module_node.type == "relative_import":
                dots = _text(module_node)
                mod = dots  # ".", "..", ".sub" etc.
            elif module_node is not None:
                mod = _text(module_node)
            names_list: list[str] = []
            skip_id = module_node.id if module_node is not None else None
            for child in node.named_children:
                if child.id == skip_id:
                    continue
                if child.type == "dotted_name":
                    names_list.append(_text(child))
                elif child.type == "aliased_import":
                    first = next(
                        (x for x in child.named_children if x.type in ("dotted_name", "identifier")), None
                    )
                    if first is not None:
                        names_list.append(_text(first))
                elif child.type == "wildcard_import":
                    names_list.append("*")
            self._register_import(
                mod, tuple(names_list), node, file_path, imports, import_map, is_from=True
            )

    def _register_import(
        self,
        module: str,
        names: tuple[str, ...],
        node: Node,
        file_path: str,
        imports: list[ImportIR],
        import_map: dict[str, tuple[str, str]],
        is_from: bool,
    ) -> None:
        local_file, is_local = self._resolve_import_target(module, file_path)
        target = local_file if is_local else module.replace(".", "/") + ".py"
        imports.append(
            ImportIR(
                module=target,
                is_local=is_local,
                names=names,
                span=_span(node),
            )
        )
        if is_from:
            for n in names:
                if n != "*":
                    import_map[n] = (target, n)
        else:
            # `import utils` -> utils.helper(...) attribute calls
            last = module.split(".")[-1]
            import_map[last] = (target, "")
            import_map[module] = (target, "")
            # `import utils as u` -> u.helper(...)
            if len(names) == 1 and names[0] != last:
                import_map[names[0]] = (target, "")

    @staticmethod
    def _resolve_import_target(module: str, file_path: str) -> tuple[str, bool]:
        """Resolve import module to a candidate local repo-relative file path.

        Absolute imports are candidates — build verifies file existence before
        creating edges and also checks package `__init__.py` alternatives.
        """
        is_local = module.startswith(".")
        if is_local:
            depth = len(module) - len(module.lstrip("."))
            mod = module.lstrip(".")
            parts = [p for p in file_path.split("/")[:-1] if p]
            up = depth - 1
            if up > 0:
                parts = parts[:-up] if up <= len(parts) else []
            mod_parts = [p for p in mod.split(".") if p]
            rel = "/".join(parts + mod_parts)
            if not mod_parts:
                # `from . import name` -> package __init__ candidate
                return (f"{rel}/__init__.py" if rel else "__init__.py"), True
            return f"{rel}.py", True
        rel = "/".join(p for p in module.split(".") if p)
        return (f"{rel}.py" if rel else "__init__.py"), False

    def _collect_calls(
        self,
        root: Node,
        module: str,
        local_scope: dict[str, str],
        import_map: dict[str, tuple[str, str]],
        calls: list[CallIR],
    ) -> None:
        """Iterative DFS via TreeCursor (no repeated list materialization)."""
        cursor = root.walk()
        down = True
        while True:
            node = cursor.node
            if down and node is not None and node.type == "call":
                self._collect_call(node, module, local_scope, import_map, calls)
            if down and cursor.goto_first_child():
                continue
            down = cursor.goto_next_sibling()
            if not down and not cursor.goto_parent():
                break

    def _find_container(self, node: Node, module: str) -> str:
        """Enclosing function/method fqname (or class fqname if not in function)."""
        cur: Node | None = node.parent
        while cur is not None:
            if cur.type == "function_definition":
                name_node = cur.child_by_field_name("name")
                if name_node is None:
                    return ""
                name = _text(name_node)
                # find enclosing class
                cls = self._find_enclosing_class(cur)
                if cls:
                    return f"{module}.{cls}.{name}"
                return f"{module}.{name}"
            if cur.type == "class_definition":
                name_node = cur.child_by_field_name("name")
                if name_node is not None:
                    return f"{module}.{_text(name_node)}"
            cur = cur.parent
        return ""

    @staticmethod
    def _find_enclosing_class(node: Node) -> str:
        cur: Node | None = node.parent
        while cur is not None:
            if cur.type == "class_definition":
                name_node = cur.child_by_field_name("name")
                return _text(name_node) if name_node is not None else ""
            cur = cur.parent
        return ""

    def _collect_call(
        self,
        node: Node,
        module: str,
        local_scope: dict[str, str],
        import_map: dict[str, tuple[str, str]],
        calls: list[CallIR],
    ) -> None:
        func = node.child_by_field_name("function")
        if func is None:
            return
        container = self._find_container(node, module)
        if func.type == "identifier":
            name = _text(func)
            if name in _PYTHON_BUILTINS:
                return
            resolved = self._resolve_name(name, container, local_scope, import_map)
            calls.append(
                CallIR(
                    callee_name=name,
                    span=_span(node),
                    container_fqname=container,
                    confidence_hint=resolved.confidence,
                    resolved_fqname=resolved.fqname,
                )
            )
        elif func.type == "attribute":
            obj = func.child_by_field_name("object")
            attr = func.child_by_field_name("attribute")
            if obj is None or attr is None:
                return
            obj_name = _text(obj) if obj.type == "identifier" else ""
            attr_name = _text(attr)
            if obj_name in ("self", "cls") and container:
                cls_part = container.rsplit(".", 1)[0] if "." in container else container
                method_fq = f"{cls_part}.{attr_name}"
                if method_fq in local_scope.values():
                    calls.append(
                        CallIR(
                            callee_name=attr_name,
                            span=_span(node),
                            container_fqname=container,
                            confidence_hint=0.95,
                            resolved_fqname=method_fq,
                        )
                    )
            elif obj_name in local_scope:
                # ClassStatic.method() or module.func()
                class_fq = local_scope[obj_name]
                class_method = f"{class_fq}.{attr_name}"
                if class_method in local_scope.values():
                    calls.append(
                        CallIR(
                            callee_name=attr_name,
                            span=_span(node),
                            container_fqname=container,
                            confidence_hint=0.9,
                            resolved_fqname=class_method,
                        )
                    )
                else:
                    resolved = self._resolve_name(attr_name, container, local_scope, import_map)
                    calls.append(
                        CallIR(
                            callee_name=attr_name,
                            span=_span(node),
                            container_fqname=container,
                            confidence_hint=resolved.confidence,
                            resolved_fqname=resolved.fqname,
                        )
                    )
            elif obj_name in import_map:
                target_file, name_in = import_map[obj_name]
                if name_in == "":
                    hint = self._fqname_for(target_file, attr_name)
                    calls.append(
                        CallIR(
                            callee_name=attr_name,
                            span=_span(node),
                            container_fqname=container,
                            confidence_hint=0.8,
                            resolved_fqname=hint,
                        )
                    )

    @staticmethod
    def _fqname_for(file_rel: str, name: str) -> str:
        if file_rel.endswith(".py"):
            m = PythonExtractor.module_path(file_rel)
            return f"{m}.{name}"
        return f"{file_rel}.{name}"

    def _resolve_name(
        self,
        name: str,
        container: str,
        local_scope: dict[str, str],
        import_map: dict[str, tuple[str, str]],
    ) -> _Resolved:
        """Best-effort deterministic resolution -> fqname + confidence."""
        # 1. method of the same class
        if container:
            cls_part = container.rsplit(".", 1)[0]
            method_fq = f"{cls_part}.{name}"
            if any(m == method_fq for m in local_scope.values()) or method_fq in local_scope.values():
                pass
            if method_fq in local_scope.values():
                return _Resolved(method_fq, 0.95)
        # 2. same-file scope
        if name in local_scope:
            return _Resolved(local_scope[name], 0.95)
        # 3. imported local name
        if name in import_map:
            target_file, name_in = import_map[name]
            if target_file.endswith(".py"):
                return _Resolved(self._fqname_for(target_file, name_in or name), 0.85)
        return _Resolved(None, 0.0)


class _Resolved:
    __slots__ = ("confidence", "fqname")

    def __init__(self, fqname: str | None, confidence: float) -> None:
        self.fqname = fqname
        self.confidence = confidence