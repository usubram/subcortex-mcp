"""Deterministic code slicer: symbols with line ranges, and slices snapped to whole definitions.

No model is involved. Three backends, best first:

    tree-sitter   optional extra (`pip install subcortex-mcp[slicer]`): Python, JavaScript,
                  TypeScript/TSX, Go, Rust, Java, C, C++ and Bash; tolerant of syntax errors
    ast           stdlib, Python only, files that parse cleanly
    none          any other file: no symbols, line ranges are used as given

Results are cached by content hash, so the slicer keeps no state that can go stale.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import os
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

TREE_SITTER = "tree-sitter"
AST = "ast"
NONE = "none"

# extension → (language, grammar module, function returning the language pointer)
_GRAMMARS: dict[str, tuple[str, str, str]] = {
    ".py": ("python", "tree_sitter_python", "language"),
    ".pyi": ("python", "tree_sitter_python", "language"),
    ".js": ("javascript", "tree_sitter_javascript", "language"),
    ".mjs": ("javascript", "tree_sitter_javascript", "language"),
    ".cjs": ("javascript", "tree_sitter_javascript", "language"),
    ".jsx": ("javascript", "tree_sitter_javascript", "language"),
    ".ts": ("typescript", "tree_sitter_typescript", "language_typescript"),
    ".mts": ("typescript", "tree_sitter_typescript", "language_typescript"),
    ".cts": ("typescript", "tree_sitter_typescript", "language_typescript"),
    ".tsx": ("tsx", "tree_sitter_typescript", "language_tsx"),
    ".go": ("go", "tree_sitter_go", "language"),
    ".rs": ("rust", "tree_sitter_rust", "language"),
    ".java": ("java", "tree_sitter_java", "language"),
    ".c": ("c", "tree_sitter_c", "language"),
    ".h": ("c", "tree_sitter_c", "language"),
    ".cc": ("cpp", "tree_sitter_cpp", "language"),
    ".cpp": ("cpp", "tree_sitter_cpp", "language"),
    ".cxx": ("cpp", "tree_sitter_cpp", "language"),
    ".hpp": ("cpp", "tree_sitter_cpp", "language"),
    ".hh": ("cpp", "tree_sitter_cpp", "language"),
    ".hxx": ("cpp", "tree_sitter_cpp", "language"),
    ".sh": ("bash", "tree_sitter_bash", "language"),
    ".bash": ("bash", "tree_sitter_bash", "language"),
}

_JS_DEFS = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "method_definition": "method",
    "variable_declarator": "function",  # only when its value is a function or class
}
_C_DEFS = {
    "function_definition": "function",
    "struct_specifier": "struct",
    "union_specifier": "struct",
    "enum_specifier": "enum",
    "type_definition": "type",
}
# language → definition node type → symbol kind
_DEFS: dict[str, dict[str, str]] = {
    "python": {"class_definition": "class", "function_definition": "function"},
    "javascript": _JS_DEFS,
    "typescript": {
        **_JS_DEFS,
        "abstract_class_declaration": "class",
        "interface_declaration": "interface",
        "type_alias_declaration": "type",
        "enum_declaration": "enum",
        "internal_module": "namespace",
    },
    "go": {"function_declaration": "function", "method_declaration": "method", "type_spec": "type"},
    "rust": {
        "function_item": "function",
        "struct_item": "struct",
        "enum_item": "enum",
        "trait_item": "trait",
        "impl_item": "impl",
        "mod_item": "module",
        "macro_definition": "macro",
    },
    "java": {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "record_declaration": "class",
        "method_declaration": "method",
        "constructor_declaration": "method",
    },
    "c": _C_DEFS,
    "cpp": {**_C_DEFS, "class_specifier": "class", "namespace_definition": "namespace"},
    "bash": {"function_definition": "function"},
}
_DEFS["tsx"] = _DEFS["typescript"]

# Wrappers whose range belongs to the definition they wrap (decorators, `export`).
_WRAPPERS = {"decorated_definition", "export_statement"}
_FN_VALUES = {"arrow_function", "function_expression", "function", "generator_function", "class"}
_NAME_LEAVES = {
    "identifier", "field_identifier", "type_identifier", "qualified_identifier",
    "operator_name", "destructor_name", "property_identifier", "name",
}
_FUNCTION_KINDS = {"function", "method"}


@dataclass(slots=True)
class Symbol:
    name: str
    kind: str
    line_start: int
    line_end: int
    depth: int = 0
    qualname: str = ""
    signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Outline:
    language: str | None
    backend: str
    lines: int
    has_errors: bool = False
    symbols: list[Symbol] = field(default_factory=list)


# -- tree-sitter backend (optional) -----------------------------------------------------

_ts_lock = threading.Lock()
_ts_parsers: dict[str, Any] = {}
_ts_missing: set[str] = set()


def _ts_parser(language: str, module: str, func: str) -> Any | None:
    with _ts_lock:
        if language in _ts_parsers:
            return _ts_parsers[language]
        if language in _ts_missing or os.environ.get("SUBCORTEX_SLICER") == AST:
            return None
        try:
            ts = importlib.import_module("tree_sitter")
            grammar = importlib.import_module(module)
            parser = ts.Parser(ts.Language(getattr(grammar, func)()))
        except Exception:  # not installed, or an ABI the installed tree-sitter cannot load
            _ts_missing.add(language)
            return None
        _ts_parsers[language] = parser
        return parser


def _ts_name(node: Any, language: str) -> str | None:
    if language == "rust" and node.type == "impl_item":
        typ = node.child_by_field_name("type")
        trait = node.child_by_field_name("trait")
        if typ is None:
            return None
        return f"{trait.text.decode()} for {typ.text.decode()}" if trait is not None else typ.text.decode()
    named = node.child_by_field_name("name")
    if named is not None:
        return named.text.decode("utf-8", "replace")
    # C/C++: the name sits at the bottom of a chain of declarators.
    cur = node.child_by_field_name("declarator")
    for _ in range(12):
        if cur is None:
            return None
        if cur.type in _NAME_LEAVES:
            return cur.text.decode("utf-8", "replace")
        nxt = cur.child_by_field_name("declarator")
        if nxt is None:
            nxt = next((c for c in cur.named_children if c.type in _NAME_LEAVES), None)
        cur = nxt
    return None


def _ts_is_definition(node: Any, language: str) -> str | None:
    kind = _DEFS[language].get(node.type)
    if kind is None:
        return None
    if node.type == "variable_declarator":
        value = node.child_by_field_name("value")
        if value is None or value.type not in _FN_VALUES:
            return None
        return "class" if value.type == "class" else "function"
    if node.type in {"struct_specifier", "union_specifier", "enum_specifier", "class_specifier"}:
        if node.child_by_field_name("body") is None:  # a use of the type, not its definition
            return None
    if language == "python" and node.type == "function_definition":
        parent = node.parent
        if parent is not None and parent.type == "decorated_definition":
            parent = parent.parent
        if parent is not None and parent.type == "block" and parent.parent is not None \
                and parent.parent.type == "class_definition":
            return "method"
    return kind


def _ts_outline(text: str, language: str, parser: Any) -> Outline:
    data = text.encode("utf-8")
    tree = parser.parse(data)
    lines = text.splitlines()
    symbols: list[Symbol] = []

    def end_line(node: Any) -> int:
        row, col = node.end_point
        return row if (col == 0 and row > node.start_point[0]) else row + 1

    stack: list[tuple[Any, list[str]]] = [(tree.root_node, [])]
    # Iterative walk keeps deeply nested files clear of the recursion limit.
    while stack:
        node, scope = stack.pop()
        kind = _ts_is_definition(node, language)
        child_scope = scope
        if kind is not None:
            name = _ts_name(node, language)
            if name:
                span = node
                while span.parent is not None and span.parent.type in _WRAPPERS:
                    span = span.parent
                if node.type == "variable_declarator" and node.parent is not None \
                        and node.parent.named_child_count == 1:
                    span = node.parent
                    while span.parent is not None and span.parent.type in _WRAPPERS:
                        span = span.parent
                start = span.start_point[0] + 1
                head = lines[node.start_point[0]].strip() if node.start_point[0] < len(lines) else ""
                symbols.append(
                    Symbol(
                        name=name,
                        kind=kind,
                        line_start=start,
                        line_end=max(start, end_line(span)),
                        depth=len(scope),
                        qualname=".".join([*scope, name]),
                        signature=head[:160],
                    )
                )
                child_scope = [*scope, name]
        for child in reversed(node.children):
            stack.append((child, child_scope))
    symbols.sort(key=lambda s: (s.line_start, s.depth))
    return Outline(language=language, backend=TREE_SITTER, lines=len(lines),
                   has_errors=bool(tree.root_node.has_error), symbols=symbols)


# -- stdlib ast backend (Python) --------------------------------------------------------


def _ast_outline(text: str) -> Outline | None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    lines = text.splitlines()
    symbols: list[Symbol] = []

    def visit(body: Iterable[ast.stmt], scope: list[str], in_class: bool) -> None:
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                if isinstance(node, ast.ClassDef):
                    kind = "class"
                else:
                    kind = "method" if in_class else "function"
                head = lines[node.lineno - 1].strip() if node.lineno - 1 < len(lines) else ""
                symbols.append(
                    Symbol(
                        name=node.name,
                        kind=kind,
                        line_start=start,
                        line_end=node.end_lineno or node.lineno,
                        depth=len(scope),
                        qualname=".".join([*scope, node.name]),
                        signature=head[:160],
                    )
                )
                visit(node.body, [*scope, node.name], isinstance(node, ast.ClassDef))

    visit(tree.body, [], False)
    symbols.sort(key=lambda s: (s.line_start, s.depth))
    return Outline(language="python", backend=AST, lines=len(lines), symbols=symbols)


# -- public API -------------------------------------------------------------------------

_CACHE_MAX = 256
_cache: OrderedDict[tuple[str, str], Outline] = OrderedDict()
_cache_lock = threading.Lock()


def language_for(path: str | Path) -> str | None:
    entry = _GRAMMARS.get(Path(path).suffix.lower())
    return entry[0] if entry else None


def outline_text(path: str | Path, text: str) -> Outline:
    """Symbols of `text`, parsed as the language its path's extension names."""
    entry = _GRAMMARS.get(Path(path).suffix.lower())
    language = entry[0] if entry else None
    key = (language or "", hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest())
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit

    result: Outline | None = None
    if entry is not None:
        parser = _ts_parser(*entry)
        if parser is not None:
            result = _ts_outline(text, language, parser)
        elif language == "python":
            result = _ast_outline(text)
    if result is None:
        result = Outline(language=language, backend=NONE, lines=len(text.splitlines()))

    with _cache_lock:
        _cache[key] = result
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return result


def availability() -> dict[str, Any]:
    """Which backend each supported language would use right now."""
    langs: dict[str, str] = {}
    for language, module, func in sorted(set(_GRAMMARS.values())):
        if _ts_parser(language, module, func) is not None:
            langs[language] = TREE_SITTER
        else:
            langs[language] = AST if language == "python" else NONE
    return {
        "tree_sitter_installed": importlib.util.find_spec("tree_sitter") is not None,
        "languages": langs,
        "install_hint": None if all(v == TREE_SITTER for v in langs.values())
        else "pip install 'subcortex-mcp[slicer]' for tree-sitter slicing of every listed language",
    }


def enclosing_range(
    symbols: list[Symbol], start: int, end: int, *, max_lines: int = 400
) -> tuple[int, int, list[str]]:
    """Grow [start, end] so that no function or method is cut in half.

    Each endpoint moves to the innermost definition containing it; a definition the range only
    partly covers is then included whole, repeating until stable. A definition that contains
    the whole range is not pulled in (a slice of one method does not grow to its class). Growth
    that would pass `max_lines` is not applied. Returns (start, end, qualnames pulled in).
    """
    if end < start or not symbols:
        return start, end, []
    lo, hi = start, end
    pulled: list[str] = []

    def innermost(line: int) -> Symbol | None:
        best = None
        for s in symbols:
            if s.line_start <= line <= s.line_end and (best is None or s.depth >= best.depth):
                best = s
        return best

    # An endpoint inside a function or method takes in the whole of it. An endpoint whose
    # innermost definition is a class or other container is left alone here; the closure below
    # pulls the container in only if the range runs past it.
    for line in (start, end):
        s = innermost(line)
        if s is not None and s.kind in _FUNCTION_KINDS and (s.line_start < lo or s.line_end > hi):
            lo, hi = min(lo, s.line_start), max(hi, s.line_end)
            pulled.append(s.qualname)
    changed = True
    while changed:
        changed = False
        for s in symbols:
            overlaps = s.line_start <= hi and s.line_end >= lo
            inside = lo <= s.line_start and s.line_end <= hi
            contains = s.line_start <= lo and hi <= s.line_end
            if overlaps and not inside and not contains:
                lo, hi = min(lo, s.line_start), max(hi, s.line_end)
                pulled.append(s.qualname)
                changed = True
    if hi - lo + 1 > max(max_lines, end - start + 1):
        return start, end, []
    return lo, hi, list(dict.fromkeys(pulled))


def snap_chunk_specs(chunks: list[Any], *, max_file_bytes: int, max_lines: int = 400) -> tuple[list[dict[str, Any]] | None, list[str]]:
    """File specs with every line-range chunk grown to whole definitions.

    Takes the chunks of an already sandbox-checked load and returns specs (absolute resolved
    paths) to load again, or None when nothing changed. Chunks without a range, open-ended
    ranges and files over `max_file_bytes` are kept as they are.
    """
    specs: list[dict[str, Any]] = []
    notes: list[str] = []
    changed = False
    for c in chunks:
        spec: dict[str, Any] = {"path": c.resolved_path, "start_line": c.start_line, "end_line": c.end_line}
        specs.append(spec)
        if c.start_line is None or c.end_line is None or language_for(c.resolved_path) is None:
            continue
        try:
            if os.path.getsize(c.resolved_path) > max_file_bytes:
                continue
            text = Path(c.resolved_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lo, hi, pulled = enclosing_range(outline_text(c.resolved_path, text).symbols,
                                         c.start_line, c.end_line, max_lines=max_lines)
        if (lo, hi) != (c.start_line, c.end_line):
            spec["start_line"], spec["end_line"] = lo, hi
            changed = True
            notes.append(
                f"Expanded {c.display_path}:{c.start_line}-{c.end_line} to {lo}-{hi} so "
                f"{', '.join(pulled[:4])}{' …' if len(pulled) > 4 else ''} "
                f"{'is' if len(pulled) == 1 else 'are'} whole (snap_to_symbols)."
            )
    return (specs if changed else None), notes
