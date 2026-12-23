"""C/C++ extractor: tree-sitter-cpp -> normalized IR.

Phase B: structure/defs/includes; CALLS are LEXICAL CANDIDATES only
(provenance INFERRED, method ts-lexical-call). Precise calls: Phase B+ (SCIP).
"""

from __future__ import annotations

import hashlib

import tree_sitter_cpp
from tree_sitter import Language, Node, Parser

from enki.core.models import CallIR, ExtractedFile, NodeKind, Span, SymbolIR
from enki.parsers.base import Extractor

_CPP_LANG = Language(tree_sitter_cpp.language())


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


class CppExtractor(Extractor):
    language_name = "cpp"
    extractor_name = "tree-sitter-cpp"
    file_extensions = (".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")

    def __init__(self) -> None:
        self._parser = Parser(_CPP_LANG)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _scope_prefix(parent_fqname: str, ns_stack: tuple[str, ...]) -> str:
        prefix = "::".join(ns_stack)
        if parent_fqname:
            return parent_fqname
        return prefix

    # -- extraction ---------------------------------------------------------

    def extract(self, file_path: str, source: bytes) -> ExtractedFile:
        tree = self._parser.parse(source)
        root = tree.root_node

        symbols: list[SymbolIR] = []
        includes: list[tuple[str, bool, Span]] = []
        # name -> fqname for same-file lexical resolution
        file_scope: dict[str, str] = {}

        for child in root.named_children:
            t = child.type
            if t == "preproc_include":
                self._collect_include(child, file_path, includes)
            elif t == "function_definition":
                self._collect_function(child, "", (), symbols, file_scope)
            elif t in ("class_specifier", "struct_specifier", "union_specifier"):
                self._collect_class(child, "", (), symbols, file_scope)
            elif t == "namespace_definition":
                self._collect_namespace(child, (), symbols, file_scope)

        calls_out: list[CallIR] = []
        self._collect_lexical_calls(root, file_scope, symbols, calls_out)
        return ExtractedFile(
            file_path=file_path,
            language="cpp",
            symbols=tuple(symbols),
            calls=tuple(calls_out),
            includes=tuple(includes),
        )

    def _collect_include(self, node: Node, file_path: str, includes: list[tuple[str, bool, Span]]) -> None:
        path = node.child_by_field_name("path")
        if path is None:
            return
        raw = _text(path).strip("\"'<>")
        is_local = path.type == "string_literal"
        includes.append((raw, is_local, _span(node)))

    def _collect_namespace(
        self,
        node: Node,
        ns_stack: tuple[str, ...],
        symbols: list[SymbolIR],
        file_scope: dict[str, str],
    ) -> None:
        name_node = node.child_by_field_name("name")
        name = _text(name_node) if name_node is not None else ""
        ns = ns_stack + ((name,) if name else ("<anon>",))
        ns_fq = "::".join(ns)
        body = node.child_by_field_name("body")
        if body is None:
            return
        for child in body.named_children:
            t = child.type
            if t == "function_definition":
                self._collect_function(child, ns_fq, ns, symbols, file_scope)
            elif t in ("class_specifier", "struct_specifier"):
                self._collect_class(child, ns_fq, ns, symbols, file_scope)
            elif t == "namespace_definition":
                self._collect_namespace(child, ns, symbols, file_scope)

    def _collect_class(
        self,
        node: Node,
        parent_fqname: str,
        ns_stack: tuple[str, ...],
        symbols: list[SymbolIR],
        file_scope: dict[str, str],
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node)
        fqname = f"{parent_fqname}::{name}" if parent_fqname else f"{'::'.join(ns_stack)}::{name}" if ns_stack else name
        kind = NodeKind.CLASS if node.type == "class_specifier" else (
            NodeKind.STRUCT if node.type == "struct_specifier" else NodeKind.TYPE
        )
        attrs: dict[str, object] = {}
        bases = node.child_by_field_name("bases")
        if bases is not None:
            base_names = []
            for b in bases.named_children:
                t = b.child_by_field_name("type")
                if t is not None:
                    base_names.append(_text(t))
            if base_names:
                attrs["bases"] = base_names
        symbols.append(
            SymbolIR(
                name=name,
                kind=kind,
                fqname=fqname,
                span=_span(node),
                signature_hash="",
                parent_fqname=parent_fqname,
                attrs=attrs,
            )
        )
        file_scope[name] = fqname
        body = node.child_by_field_name("body")
        if body is None:
            return
        for child in body.named_children:
            if child.type == "function_definition":
                self._collect_function(child, fqname, ns_stack, symbols, file_scope)
            elif child.type == "field_declaration":
                self._collect_field(child, fqname, symbols, file_scope)

    def _collect_function(
        self,
        node: Node,
        parent_fqname: str,
        ns_stack: tuple[str, ...],
        symbols: list[SymbolIR],
        file_scope: dict[str, str],
    ) -> None:
        decl = node.child_by_field_name("declarator")
        name = ""
        parent = parent_fqname
        if decl is not None and decl.type == "function_declarator":
            dname = decl.child_by_field_name("declarator")
            if dname is not None and dname.type == "identifier" or dname is not None and dname.type == "field_identifier":
                name = _text(dname)
            elif dname is not None and dname.type == "qualified_identifier":
                # Widget::size -> parent=Widget, name=size
                parts = _text(dname).split("::")
                if len(parts) >= 2:
                    name = parts[-1]
                    parent = "::".join(parts[:-1])
                else:
                    name = parts[0]
        if not name:
            return
        fqname = f"{parent}::{name}" if parent else f"{'::'.join(ns_stack)}::{name}" if ns_stack else name
        kind = NodeKind.METHOD if parent else NodeKind.FUNCTION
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
        file_scope[name] = fqname
        file_scope[fqname] = fqname

    def _collect_field(
        self,
        node: Node,
        parent_fqname: str,
        symbols: list[SymbolIR],
        file_scope: dict[str, str],
    ) -> None:
        decl = node.child_by_field_name("declarator")
        if decl is None or decl.type != "field_identifier":
            return
        name = _text(decl)
        fqname = f"{parent_fqname}::{name}"
        symbols.append(
            SymbolIR(
                name=name,
                kind=NodeKind.VARIABLE,
                fqname=fqname,
                span=_span(node),
                signature_hash="",
                parent_fqname=parent_fqname,
            )
        )
        file_scope[name] = fqname

    def _collect_lexical_calls(
        self,
        root: Node,
        file_scope: dict[str, str],
        symbols: list[SymbolIR],
        calls: list[CallIR],
    ) -> None:
        """Lexical candidates: any identifier(...) -> resolve by name in same file."""
        call_nodes: list[Node] = []
        cursor = root.walk()
        down = True
        while True:
            node = cursor.node
            if down and node is not None and node.type == "call_expression":
                call_nodes.append(node)
            if down and cursor.goto_first_child():
                continue
            down = cursor.goto_next_sibling()
            if not down and not cursor.goto_parent():
                break

        for call in call_nodes:
            func = call.child_by_field_name("function")
            if func is None:
                continue
            if func.type == "identifier":
                name = _text(func)
            elif func.type == "field_expression":
                field = func.child_by_field_name("field")
                name = _text(field) if field is not None else ""
            elif func.type == "qualified_identifier":
                name = _text(func)
            else:
                continue
            if not name:
                continue
            container = self._find_container(call, symbols)
            resolved = file_scope.get(name)
            calls.append(
                CallIR(
                    callee_name=name,
                    span=_span(call),
                    container_fqname=container,
                    confidence_hint=0.5 if resolved else 0.0,
                    resolved_fqname=resolved,
                )
            )

    @staticmethod
    def _find_container(node: Node, symbols: list[SymbolIR]) -> str:
        cur = node.parent
        while cur is not None:
            if cur.type == "function_definition":
                for s in symbols:
                    if s.span.start_line == cur.start_point.row + 1:
                        return s.fqname
                return ""
            if cur.type == "class_specifier":
                name_node = cur.child_by_field_name("name")
                if name_node is not None:
                    return _text(name_node)
            cur = cur.parent
        return ""