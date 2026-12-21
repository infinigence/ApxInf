#!/usr/bin/env python3
"""Verify that PyO3 bindings in Rust and the `.pyi` type stub stay in sync.

Checks:
- Exported classes, class members (methods/staticmethods/classmethods/properties),
  module functions, and constants.
- Parameter names, order, default presence, and all Python parameter kinds
  (positional-only `/`, positional-or-keyword, `*args`, keyword-only `*`, `**kwargs`).
- High-confidence parameter and return type annotations (primitives, `Option<T>`,
  `Vec<T>`/`&[T]`, `BTreeMap`/`HashMap`/`PyDict`, tuples, NumPy `ndarray` dtypes,
  and exported `#[pyclass]` types).

Dynamic boundary:
- Rust `PyObject`, `PyAny`, `PyList`, and unrecognized opaque Rust types normalize
  to `any` and are not rejected when `.pyi` supplies a narrower annotation.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RS = REPO_ROOT / "crates/apxinf-py/src/lib.rs"
DEFAULT_PYI = REPO_ROOT / "crates/apxinf-py/apxinf_py.pyi"

TypeSpec = tuple[Any, ...]

_RUST_INTS = frozenset(
    {"usize", "isize", "u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32", "i64", "i128"}
)
_RUST_FLOATS = frozenset({"f32", "f64"})
_RUST_NDARRAY_DTYPES = {
    "f32": "float32",
    "f64": "float64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "bool": "bool",
}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # "pos_only" | "pos_or_kw" | "var_pos" | "kw_only" | "var_kw"
    has_default: bool = False
    type_spec: TypeSpec | None = None


@dataclass(frozen=True)
class CallableSpec:
    name: str
    kind: str  # "method" | "staticmethod" | "classmethod" | "property" | "function"
    params: tuple[ParamSpec, ...] = ()
    return_type: TypeSpec | None = None


@dataclass
class ClassSpec:
    name: str
    members: dict[str, CallableSpec] = field(default_factory=dict)


@dataclass
class ModuleSurface:
    classes: dict[str, ClassSpec] = field(default_factory=dict)
    functions: dict[str, CallableSpec] = field(default_factory=dict)
    constants: set[str] = field(default_factory=set)


def strip_rust_comments(text: str) -> str:
    """Replace Rust line and nested block comments with spaces while keeping string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                elif text[i] == "\n":
                    out.append("\n")
                    i += 1
                else:
                    out.append(" ")
                    i += 1
            continue
        # Raw string literal `r"..."`, `r#"..."#`, `br"..."`
        if ch in ("r", "b") and (
            (ch == "r" and i + 1 < n and text[i + 1] in ('"', "#"))
            or (ch == "b" and i + 2 < n and text[i + 1] == "r" and text[i + 2] in ('"', "#"))
        ):
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                j += 1
                while j < n:
                    if text[j] == '"' and text[j + 1 : j + 1 + hashes] == "#" * hashes:
                        j += 1 + hashes
                        break
                    j += 1
                out.append(text[i:j])
                i = j
                continue
        # Standard string literal `"..."` / `b"..."`
        if ch == '"' or (ch == "b" and i + 1 < n and text[i + 1] == '"'):
            j = i + (2 if ch == "b" else 1)
            while j < n:
                if text[j] == "\\":
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(text[i:j])
            i = j
            continue
        # Char literal (distinguish `'x'` / `'\''` from lifetimes `'py`)
        if ch == "'":
            if i + 2 < n and text[i + 1] == "\\":
                end = text.find("'", i + 3)
                if end != -1 and end - i <= 8:
                    out.append(text[i : end + 1])
                    i = end + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'":
                out.append(text[i : i + 3])
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter (skipping strings/chars)."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "'":
            if i + 2 < n and text[i + 1] == "\\":
                end = text.find("'", i + 3)
                if end != -1 and end - i <= 8:
                    i = end + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'":
                i += 3
                continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"unmatched {open_ch!r} starting at offset {open_idx}")


def split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split by `sep` outside quotes and nested `()[]{}<>`."""
    parts: list[str] = []
    buf: list[str] = []
    depth_paren = depth_brack = depth_brace = depth_angle = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            buf.append(text[i:j])
            i = j
            continue
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            if i > 0 and text[i - 1] == "-":  # `->` return arrow
                pass
            elif depth_angle > 0:
                depth_angle -= 1
        if (
            ch == sep
            and depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
            and depth_angle == 0
        ):
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _eval_cfg_without_test(expr: str) -> bool | None:
    """Evaluate a Rust `cfg(...)` predicate with `test = False` (3-valued Kleene logic).

    Returns `False` ONLY when the item can never be compiled outside `cfg(test)`.
    """
    s = expr.strip()
    if s == "test":
        return False
    m = re.match(r"^(not|all|any)\s*\(", s)
    if m:
        open_idx = m.end() - 1
        close_idx = find_matching_delim(s, open_idx, "(", ")")
        if close_idx == len(s) - 1:
            op = m.group(1)
            inner = s[m.end() : close_idx]
            args = split_top_level(inner)
            vals = [_eval_cfg_without_test(arg) for arg in args]
            if op == "not":
                if len(vals) != 1 or vals[0] is None:
                    return None
                return not vals[0]
            if op == "all":
                if any(v is False for v in vals):
                    return False
                if all(v is True for v in vals):
                    return True
                return None
            if op == "any":
                if any(v is True for v in vals):
                    return True
                if all(v is False for v in vals):
                    return False
                return None
    return None


def strip_cfg_test_items(text: str) -> str:
    """Remove items strictly gated on `test` (`#[cfg(test)]`, `#[cfg(all(test, ...))]`).

    Items guarded by `#[cfg(not(test))]`, `#[cfg(any(test, ...))]`, etc. are preserved.
    """
    chars = list(text)
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Skip raw strings, normal strings, and char literals so embedded `#[cfg(test)]` is ignored.
        if ch in ("r", "b") and (
            (ch == "r" and i + 1 < n and text[i + 1] in ('"', "#"))
            or (ch == "b" and i + 2 < n and text[i + 1] == "r" and text[i + 2] in ('"', "#"))
        ):
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                j += 1
                while j < n:
                    if text[j] == '"' and text[j + 1 : j + 1 + hashes] == "#" * hashes:
                        j += 1 + hashes
                        break
                    j += 1
                i = j
                continue
        if ch == '"' or (ch == "b" and i + 1 < n and text[i + 1] == '"'):
            j = i + (2 if ch == "b" else 1)
            while j < n:
                if text[j] == "\\":
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            i = j
            continue
        if ch == "'":
            if i + 2 < n and text[i + 1] == "\\":
                end = text.find("'", i + 3)
                if end != -1 and end - i <= 8:
                    i = end + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'":
                i += 3
                continue

        if text[i : i + 2] == "#[":
            attr_end = find_matching_delim(text, i + 1, "[", "]")
            attr = text[i + 2 : attr_end].strip()
            cfg_m = re.match(r"^cfg\s*\(", attr)
            if cfg_m:
                open_paren = cfg_m.end() - 1
                close_paren = find_matching_delim(attr, open_paren, "(", ")")
                if close_paren == len(attr) - 1:
                    inner = attr[cfg_m.end() : close_paren]
                    if _eval_cfg_without_test(inner) is False:
                        start = i
                        j = attr_end + 1
                        while j < n:
                            while j < n and text[j].isspace():
                                j += 1
                            if text[j : j + 2] == "#[":
                                j = find_matching_delim(text, j + 1, "[", "]") + 1
                                continue
                            break
                        while j < n:
                            if text[j] == '"':
                                j += 1
                                while j < n:
                                    if text[j] == "\\":
                                        j += 2
                                    elif text[j] == '"':
                                        j += 1
                                        break
                                    else:
                                        j += 1
                                continue
                            if text[j] == ";":
                                j += 1
                                break
                            if text[j] == "{":
                                j = find_matching_delim(text, j, "{", "}") + 1
                                break
                            j += 1
                        for k in range(start, j):
                            if chars[k] != "\n":
                                chars[k] = " "
                        i = j
                        continue
            i = attr_end + 1
            continue
        i += 1
    return "".join(chars)


def read_attributes(text: str, pos: int) -> tuple[list[str], int]:
    """Read consecutive `#[...]` attributes starting at `pos`."""
    attrs: list[str] = []
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if text[pos : pos + 2] == "#[":
            end = find_matching_delim(text, pos + 1, "[", "]")
            attrs.append(text[pos + 2 : end])
            pos = end + 1
        else:
            break
    return attrs, pos


def parse_pyo3_attr(attrs: list[str]) -> tuple[str | None, str | None]:
    """Return `(override_name, signature_inner)` from `#[pyo3(...)]` attributes."""
    override_name: str | None = None
    signature_inner: str | None = None
    for attr in attrs:
        stripped = attr.strip()
        if not stripped.startswith("pyo3"):
            continue
        paren = stripped.find("(")
        if paren == -1:
            continue
        end = find_matching_delim(stripped, paren, "(", ")")
        inner = stripped[paren + 1 : end]
        for entry in split_top_level(inner):
            name_m = re.match(r'^name\s*=\s*"([^"]+)"$', entry)
            if name_m:
                override_name = name_m.group(1)
                continue
            sig_m = re.match(r"^signature\s*=\s*\((.*)\)$", entry, flags=re.S)
            if sig_m:
                signature_inner = sig_m.group(1)
    return override_name, signature_inner


def _strip_rust_type_wrappers(raw: str) -> str:
    s = " ".join(raw.split()).strip()
    while True:
        if s.startswith("&"):
            s = s[1:].strip()
            s = re.sub(r"^'[A-Za-z_][A-Za-z0-9_]*\s+", "", s)
            if s.startswith("mut "):
                s = s[4:].strip()
            continue
        if s.startswith("mut "):
            s = s[4:].strip()
            continue
        break
    return s


def _unwrap_generic(s: str, wrapper: str) -> list[str] | None:
    prefix = f"{wrapper}<"
    if not s.startswith(prefix):
        return None
    open_idx = len(wrapper)
    close_idx = find_matching_delim(s, open_idx, "<", ">")
    if close_idx != len(s) - 1:
        return None
    return split_top_level(s[open_idx + 1 : close_idx])


def normalize_rust_type(
    raw: str | None,
    *,
    current_cls: str | None = None,
    class_map: dict[str, str] | None = None,
) -> TypeSpec:
    if raw is None:
        return ("prim", "None")
    s = _strip_rust_type_wrappers(raw)
    if not s or s == "()":
        return ("prim", "None")

    for wrapper in ("PyResult", "Py", "PyRef", "PyRefMut"):
        args = _unwrap_generic(s, wrapper)
        if args:
            return normalize_rust_type(args[-1], current_cls=current_cls, class_map=class_map)
    for wrapper in ("Bound", "Borrowed"):
        args = _unwrap_generic(s, wrapper)
        if args:
            return normalize_rust_type(args[-1], current_cls=current_cls, class_map=class_map)

    opt_args = _unwrap_generic(s, "Option")
    if opt_args and len(opt_args) == 1:
        return ("opt", normalize_rust_type(opt_args[0], current_cls=current_cls, class_map=class_map))

    vec_args = _unwrap_generic(s, "Vec")
    if vec_args and len(vec_args) == 1:
        return ("list", normalize_rust_type(vec_args[0], current_cls=current_cls, class_map=class_map))

    if s.startswith("[") and s.endswith("]"):
        return ("list", normalize_rust_type(s[1:-1], current_cls=current_cls, class_map=class_map))

    for map_name in ("BTreeMap", "HashMap"):
        map_args = _unwrap_generic(s, map_name)
        if map_args and len(map_args) == 2:
            return (
                "dict",
                normalize_rust_type(map_args[0], current_cls=current_cls, class_map=class_map),
                normalize_rust_type(map_args[1], current_cls=current_cls, class_map=class_map),
            )

    if s.startswith("(") and s.endswith(")") and find_matching_delim(s, 0, "(", ")") == len(s) - 1:
        elems = split_top_level(s[1:-1])
        return (
            "tuple",
            tuple(normalize_rust_type(e, current_cls=current_cls, class_map=class_map) for e in elems),
        )

    arr_m = re.match(r"^(?:PyReadonlyArray|PyArray)(?:\d+|Dyn)<(.+)>$", s)
    if arr_m:
        arr_args = split_top_level(arr_m.group(1))
        elem = arr_args[-1].strip()
        if elem in _RUST_NDARRAY_DTYPES:
            return ("ndarray", _RUST_NDARRAY_DTYPES[elem])
        return ("any",)

    short = s.rsplit("::", 1)[-1]
    if short in ("str", "String", "PathBuf", "Path"):
        return ("prim", "str")
    if short == "bool":
        return ("prim", "bool")
    if short in _RUST_INTS:
        return ("prim", "int")
    if short in _RUST_FLOATS:
        return ("prim", "float")
    if short == "PyDict":
        return ("dict_any",)
    if short == "Self" and current_cls is not None:
        return ("class", current_cls)
    if short in ("PyObject", "PyAny", "PyList", "PyTuple"):
        return ("any",)
    if class_map and short in class_map:
        return ("class", class_map[short])
    return ("any",)


def parse_rust_param_types(
    fn_params: str,
    *,
    current_cls: str | None = None,
    class_map: dict[str, str] | None = None,
) -> tuple[list[tuple[str, str]], dict[str, TypeSpec]]:
    """Return ordered `(name, raw_type)` pairs and normalized `{name: TypeSpec}` map."""
    ordered: list[tuple[str, str]] = []
    type_map: dict[str, TypeSpec] = {}
    for raw in split_top_level(fn_params):
        cleaned = raw.strip()
        if re.match(r"^(?:&\s*(?:mut\s+)?|mut\s+)?self\b", cleaned):
            continue
        if ":" not in cleaned:
            continue
        lhs, rhs = cleaned.split(":", 1)
        ty = rhs.strip()
        if re.search(r"\bPython\s*<", ty):
            continue
        name = re.sub(r"^(?:mut\s+)+", "", lhs.strip())
        ordered.append((name, ty))
        type_map[name] = normalize_rust_type(ty, current_cls=current_cls, class_map=class_map)
    return ordered, type_map


def parse_signature_macro(
    sig_inner: str,
    param_types: dict[str, TypeSpec],
) -> tuple[ParamSpec, ...]:
    """Parse `#[pyo3(signature = (...))]` parameter list with full Python parameter kinds."""
    params: list[ParamSpec] = []
    kw_only = False
    for token in split_top_level(sig_inner):
        if token == "/":
            params = [
                ParamSpec(
                    name=p.name,
                    kind="pos_only" if p.kind == "pos_or_kw" else p.kind,
                    has_default=p.has_default,
                    type_spec=p.type_spec,
                )
                for p in params
            ]
            continue
        if token == "*":
            kw_only = True
            continue
        if token.startswith("**"):
            name = token[2:].strip().lstrip("$")
            params.append(
                ParamSpec(name=name, kind="var_kw", has_default=False, type_spec=param_types.get(name))
            )
            continue
        if token.startswith("*"):
            name = token[1:].strip().lstrip("$")
            kw_only = True
            params.append(
                ParamSpec(name=name, kind="var_pos", has_default=False, type_spec=param_types.get(name))
            )
            continue
        if "=" in token:
            lhs, _rhs = token.split("=", 1)
            name = lhs.strip().lstrip("$")
            has_default = True
        else:
            name = token.strip().lstrip("$")
            has_default = False
        kind = "kw_only" if kw_only else "pos_or_kw"
        params.append(
            ParamSpec(name=name, kind=kind, has_default=has_default, type_spec=param_types.get(name))
        )
    return tuple(params)


def parse_rust_fn_params(
    fn_params: str,
    *,
    skip_cls: bool = False,
    current_cls: str | None = None,
    class_map: dict[str, str] | None = None,
) -> tuple[ParamSpec, ...]:
    """Parse Rust `fn` parameter list when no `#[pyo3(signature = ...)]` is set."""
    ordered, type_map = parse_rust_param_types(
        fn_params, current_cls=current_cls, class_map=class_map
    )
    params: list[ParamSpec] = []
    skipped_cls = False
    for name, _ty in ordered:
        if skip_cls and not skipped_cls and name == "cls":
            skipped_cls = True
            continue
        params.append(
            ParamSpec(
                name=name,
                kind="pos_or_kw",
                has_default=False,
                type_spec=type_map.get(name),
            )
        )
    return tuple(params)


def parse_fn_header(text: str, pos: int) -> tuple[str, str, str | None, int]:
    """Parse `fn name<...>(params) [-> ret] ... { ... }` starting at `pos`."""
    fn_m = re.match(
        r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        text[pos:],
    )
    if not fn_m:
        raise ValueError(f"expected `fn` at offset {pos}: {text[pos:pos+60]!r}")
    fn_name = fn_m.group(1)
    cursor = pos + fn_m.end()
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor < len(text) and text[cursor] == "<":
        cursor = find_matching_delim(text, cursor, "<", ">") + 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] != "(":
        raise ValueError(f"expected `(` for {fn_name} at offset {cursor}")
    paren_end = find_matching_delim(text, cursor, "(", ")")
    fn_params = text[cursor + 1 : paren_end]
    cursor = paren_end + 1
    tail_start = cursor
    while cursor < len(text) and text[cursor] not in "{;":
        cursor += 1
    tail = text[tail_start:cursor].strip()
    ret_type: str | None = None
    if tail.startswith("->"):
        after_arrow = tail[2:].strip()
        ret_type = re.split(r"\bwhere\b", after_arrow, maxsplit=1)[0].strip()
    if cursor < len(text) and text[cursor] == "{":
        body_end = find_matching_delim(text, cursor, "{", "}")
        next_pos = body_end + 1
    else:
        next_pos = cursor + 1
    return fn_name, fn_params, ret_type, next_pos


def parse_rust_module(rs_path: Path) -> ModuleSurface:
    raw = rs_path.read_text(encoding="utf-8")
    clean = strip_cfg_test_items(strip_rust_comments(raw))

    surface = ModuleSurface()
    rust_to_py_class: dict[str, str] = {}
    rust_fn_to_spec: dict[str, CallableSpec] = {}
    exported_classes: set[str] = set()
    exported_functions: set[str] = set()

    # Pass 1: discover all #[pyclass] mappings first so Self/class types resolve cleanly.
    i = 0
    n = len(clean)
    while i < n:
        while i < n and clean[i].isspace():
            i += 1
        if i >= n:
            break
        if clean[i : i + 2] != "#[":
            brace = clean.find("{", i)
            semi = clean.find(";", i)
            nxt = min([x for x in (brace, semi) if x != -1], default=n)
            i = (find_matching_delim(clean, brace, "{", "}") + 1) if nxt == brace and brace != -1 else (nxt + 1)
            continue
        attrs, pos = read_attributes(clean, i)
        if any(a.strip().startswith("pyclass") for a in attrs):
            st_m = re.match(
                r"(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\b", clean[pos:]
            )
            if st_m:
                rust_name = st_m.group(1)
                py_name = rust_name
                for a in attrs:
                    if a.strip().startswith("pyclass"):
                        nm = re.search(r'name\s*=\s*"([^"]+)"', a)
                        if nm:
                            py_name = nm.group(1)
                rust_to_py_class[rust_name] = py_name
                surface.classes.setdefault(py_name, ClassSpec(name=py_name))
        brace = clean.find("{", pos)
        semi = clean.find(";", pos)
        nxt = min([x for x in (brace, semi) if x != -1], default=n)
        i = (find_matching_delim(clean, brace, "{", "}") + 1) if nxt == brace and brace != -1 else (nxt + 1)

    # Pass 2: parse #[pymethods], #[pyfunction], #[pymodule].
    i = 0
    while i < n:
        while i < n and clean[i].isspace():
            i += 1
        if i >= n:
            break
        if clean[i : i + 2] != "#[":
            brace = clean.find("{", i)
            semi = clean.find(";", i)
            nxt = min([x for x in (brace, semi) if x != -1], default=n)
            i = (find_matching_delim(clean, brace, "{", "}") + 1) if nxt == brace and brace != -1 else (nxt + 1)
            continue

        attrs, pos = read_attributes(clean, i)
        has_pymethods = any(a.strip() == "pymethods" for a in attrs)
        has_pyfunction = any(a.strip().startswith("pyfunction") for a in attrs)
        has_pymodule = any(a.strip().startswith("pymodule") for a in attrs)

        if has_pymethods:
            imp_m = re.match(r"impl\s+(?:<[^>]*>\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\{", clean[pos:])
            if not imp_m:
                i = pos + 1
                continue
            rust_cls = imp_m.group(1)
            py_cls = rust_to_py_class.get(rust_cls, rust_cls)
            cls_spec = surface.classes.setdefault(py_cls, ClassSpec(name=py_cls))
            body_start = pos + imp_m.end() - 1
            body_end = find_matching_delim(clean, body_start, "{", "}")
            body = clean[body_start + 1 : body_end]

            j = 0
            while j < len(body):
                while j < len(body) and body[j].isspace():
                    j += 1
                if j >= len(body):
                    break
                m_attrs, m_pos = read_attributes(body, j)
                if re.match(r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?fn\s+", body[m_pos:]):
                    fn_name, fn_params, ret_raw, j = parse_fn_header(body, m_pos)
                    override_name, sig_inner = parse_pyo3_attr(m_attrs)
                    is_getter = any(a.strip().startswith("getter") for a in m_attrs)
                    is_static = any(a.strip() == "staticmethod" for a in m_attrs)
                    is_classmethod = any(a.strip() == "classmethod" for a in m_attrs)
                    is_new = any(a.strip() == "new" for a in m_attrs)
                    py_name = override_name or ("__init__" if is_new else fn_name)
                    ret_spec = normalize_rust_type(
                        ret_raw, current_cls=py_cls, class_map=rust_to_py_class
                    )
                    if is_getter:
                        for a in m_attrs:
                            gm = re.match(
                                r"^getter\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$", a.strip()
                            )
                            if gm:
                                py_name = gm.group(1)
                        cls_spec.members[py_name] = CallableSpec(
                            name=py_name, kind="property", return_type=ret_spec
                        )
                    else:
                        kind = (
                            "staticmethod"
                            if is_static
                            else "classmethod"
                            if is_classmethod
                            else "method"
                        )
                        _, param_types = parse_rust_param_types(
                            fn_params, current_cls=py_cls, class_map=rust_to_py_class
                        )
                        params = (
                            parse_signature_macro(sig_inner, param_types)
                            if sig_inner is not None
                            else parse_rust_fn_params(
                                fn_params,
                                skip_cls=is_classmethod,
                                current_cls=py_cls,
                                class_map=rust_to_py_class,
                            )
                        )
                        cls_spec.members[py_name] = CallableSpec(
                            name=py_name, kind=kind, params=params, return_type=ret_spec
                        )
                else:
                    semi = body.find(";", m_pos)
                    brace = body.find("{", m_pos)
                    nxt = min([x for x in (semi, brace) if x != -1], default=len(body))
                    j = (
                        (find_matching_delim(body, brace, "{", "}") + 1)
                        if nxt == brace and brace != -1
                        else (nxt + 1)
                    )
            i = body_end + 1
            continue

        if has_pyfunction:
            if re.match(r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+)?fn\s+", clean[pos:]):
                fn_name, fn_params, ret_raw, i = parse_fn_header(clean, pos)
                override_name, sig_inner = parse_pyo3_attr(attrs)
                py_name = override_name or fn_name
                _, param_types = parse_rust_param_types(fn_params, class_map=rust_to_py_class)
                params = (
                    parse_signature_macro(sig_inner, param_types)
                    if sig_inner is not None
                    else parse_rust_fn_params(fn_params, class_map=rust_to_py_class)
                )
                ret_spec = normalize_rust_type(ret_raw, class_map=rust_to_py_class)
                rust_fn_to_spec[fn_name] = CallableSpec(
                    name=py_name, kind="function", params=params, return_type=ret_spec
                )
                continue

        if has_pymodule:
            fn_m = re.match(r"(?:pub(?:\([^)]*\))?\s+)?fn\s+[A-Za-z_][A-Za-z0-9_]*", clean[pos:])
            if fn_m:
                brace = clean.find("{", pos + fn_m.end())
                body_end = find_matching_delim(clean, brace, "{", "}")
                mod_body = clean[brace + 1 : body_end]
                for cm in re.finditer(r"add_class::<\s*([A-Za-z_][A-Za-z0-9_]*)\s*>", mod_body):
                    exported_classes.add(rust_to_py_class.get(cm.group(1), cm.group(1)))
                for fm in re.finditer(r"wrap_pyfunction!\(\s*([A-Za-z_][A-Za-z0-9_]*)", mod_body):
                    exported_functions.add(fm.group(1))
                for am in re.finditer(r'\.\s*add\s*\(\s*"([^"]+)"\s*,', mod_body):
                    surface.constants.add(am.group(1))
                i = body_end + 1
                continue

        brace = clean.find("{", pos)
        semi = clean.find(";", pos)
        nxt = min([x for x in (brace, semi) if x != -1], default=n)
        i = (find_matching_delim(clean, brace, "{", "}") + 1) if nxt == brace and brace != -1 else (nxt + 1)

    if exported_classes:
        surface.classes = {k: v for k, v in surface.classes.items() if k in exported_classes}
        for cls_name in exported_classes:
            surface.classes.setdefault(cls_name, ClassSpec(name=cls_name))

    for fn_name in exported_functions:
        if fn_name in rust_fn_to_spec:
            spec = rust_fn_to_spec[fn_name]
            surface.functions[spec.name] = spec

    return surface


def normalize_pyi_type(node: ast.expr | None) -> TypeSpec | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if node.value is None:
            return ("prim", "None")
        if isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return ("class", node.value)
            return normalize_pyi_type(parsed)
        return ("any",)
    if isinstance(node, ast.Name):
        if node.id in ("str", "bool", "int", "float", "None"):
            return ("prim", node.id)
        if node.id == "dict":
            return ("dict_any",)
        if node.id == "list":
            return ("list", ("any",))
        if node.id in ("object", "Any"):
            return ("any",)
        return ("class", node.id)
    if isinstance(node, ast.Attribute):
        if node.attr == "Any":
            return ("any",)
        return ("class", node.attr)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        members: list[TypeSpec] = []

        def collect(expr: ast.expr) -> None:
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                collect(expr.left)
                collect(expr.right)
            else:
                t = normalize_pyi_type(expr)
                if t is not None:
                    members.append(t)

        collect(node)
        none_spec = ("prim", "None")
        non_none = [m for m in members if m != none_spec]
        if len(members) == 2 and len(non_none) == 1:
            return ("opt", non_none[0])
        return ("union", frozenset(members))
    if isinstance(node, ast.Subscript):
        base = node.value
        base_name = base.attr if isinstance(base, ast.Attribute) else (base.id if isinstance(base, ast.Name) else "")
        slc = node.slice
        if base_name == "Optional":
            inner = normalize_pyi_type(slc)
            return ("opt", inner) if inner is not None else ("any",)
        if base_name == "Union" and isinstance(slc, ast.Tuple):
            members = [normalize_pyi_type(e) for e in slc.elts]
            none_spec = ("prim", "None")
            non_none = [m for m in members if m is not None and m != none_spec]
            if len(members) == 2 and len(non_none) == 1:
                return ("opt", non_none[0])
            return ("union", frozenset(m for m in members if m is not None))
        if base_name in ("list", "Sequence"):
            inner = normalize_pyi_type(slc)
            return ("list", inner) if inner is not None else ("list", ("any",))
        if base_name == "dict" and isinstance(slc, ast.Tuple) and len(slc.elts) == 2:
            kt = normalize_pyi_type(slc.elts[0]) or ("any",)
            vt = normalize_pyi_type(slc.elts[1]) or ("any",)
            return ("dict", kt, vt)
        if base_name == "tuple":
            if isinstance(slc, ast.Tuple):
                return ("tuple", tuple(normalize_pyi_type(e) or ("any",) for e in slc.elts))
            return ("tuple", (normalize_pyi_type(slc) or ("any",),))
        if base_name == "NDArray":
            if isinstance(slc, ast.Attribute):
                return ("ndarray", slc.attr)
            if isinstance(slc, ast.Name):
                return ("ndarray", slc.id)
        return ("any",)
    return ("any",)


def parse_pyi_args(args: ast.arguments, kind: str) -> tuple[ParamSpec, ...]:
    params: list[ParamSpec] = []
    posonly = list(args.posonlyargs)
    regular = list(args.args)
    total_pos = len(posonly) + len(regular)
    first_default_idx = total_pos - len(args.defaults)

    skip_first = (
        kind == "method"
        and ((posonly and posonly[0].arg == "self") or (not posonly and regular and regular[0].arg == "self"))
    ) or (
        kind == "classmethod"
        and ((posonly and posonly[0].arg == "cls") or (not posonly and regular and regular[0].arg == "cls"))
    )

    for idx, arg in enumerate(posonly):
        if skip_first and idx == 0:
            continue
        params.append(
            ParamSpec(
                name=arg.arg,
                kind="pos_only",
                has_default=idx >= first_default_idx,
                type_spec=normalize_pyi_type(arg.annotation),
            )
        )
    offset = len(posonly)
    for rel_idx, arg in enumerate(regular):
        abs_idx = offset + rel_idx
        if skip_first and abs_idx == 0:
            continue
        params.append(
            ParamSpec(
                name=arg.arg,
                kind="pos_or_kw",
                has_default=abs_idx >= first_default_idx,
                type_spec=normalize_pyi_type(arg.annotation),
            )
        )
    if args.vararg is not None:
        params.append(
            ParamSpec(
                name=args.vararg.arg,
                kind="var_pos",
                has_default=False,
                type_spec=normalize_pyi_type(args.vararg.annotation),
            )
        )
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        params.append(
            ParamSpec(
                name=arg.arg,
                kind="kw_only",
                has_default=default is not None,
                type_spec=normalize_pyi_type(arg.annotation),
            )
        )
    if args.kwarg is not None:
        params.append(
            ParamSpec(
                name=args.kwarg.arg,
                kind="var_kw",
                has_default=False,
                type_spec=normalize_pyi_type(args.kwarg.annotation),
            )
        )
    return tuple(params)


def parse_pyi_module(pyi_path: Path) -> ModuleSurface:
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"), filename=str(pyi_path))
    surface = ModuleSurface()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            cls_spec = ClassSpec(name=node.name)
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                decorators = {
                    dec.id if isinstance(dec, ast.Name) else ast.unparse(dec)
                    for dec in item.decorator_list
                }
                ret_spec = normalize_pyi_type(item.returns)
                if "property" in decorators:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name, kind="property", return_type=ret_spec
                    )
                elif "staticmethod" in decorators:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name,
                        kind="staticmethod",
                        params=parse_pyi_args(item.args, "staticmethod"),
                        return_type=ret_spec,
                    )
                elif "classmethod" in decorators:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name,
                        kind="classmethod",
                        params=parse_pyi_args(item.args, "classmethod"),
                        return_type=ret_spec,
                    )
                else:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name,
                        kind="method",
                        params=parse_pyi_args(item.args, "method"),
                        return_type=ret_spec,
                    )
            surface.classes[node.name] = cls_spec
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            surface.functions[node.name] = CallableSpec(
                name=node.name,
                kind="function",
                params=parse_pyi_args(node.args, "function"),
                return_type=normalize_pyi_type(node.returns),
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            surface.constants.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    surface.constants.add(target.id)
    return surface


def format_type(spec: TypeSpec | None) -> str:
    if spec is None:
        return "<missing>"
    tag = spec[0]
    if tag == "prim":
        return spec[1]
    if tag == "any":
        return "Any"
    if tag == "dict_any":
        return "dict"
    if tag == "opt":
        return f"{format_type(spec[1])} | None"
    if tag == "list":
        return f"list[{format_type(spec[1])}]"
    if tag == "dict":
        return f"dict[{format_type(spec[1])}, {format_type(spec[2])}]"
    if tag == "tuple":
        return "tuple[" + ", ".join(format_type(e) for e in spec[1]) + "]"
    if tag == "ndarray":
        return f"NDArray[{spec[1]}]"
    if tag == "class":
        return spec[1]
    if tag == "union":
        return " | ".join(sorted(format_type(m) for m in spec[1]))
    return str(spec)


def types_compatible(rs_t: TypeSpec | None, pyi_t: TypeSpec | None) -> bool:
    if rs_t is None or rs_t == ("any",):
        return True
    if pyi_t is None:
        return False
    if rs_t == ("dict_any",):
        return pyi_t == ("dict_any",) or pyi_t[0] == "dict"
    if rs_t[0] != pyi_t[0]:
        return False
    if rs_t[0] in ("opt", "list"):
        return types_compatible(rs_t[1], pyi_t[1])
    if rs_t[0] == "dict":
        return types_compatible(rs_t[1], pyi_t[1]) and types_compatible(rs_t[2], pyi_t[2])
    if rs_t[0] == "tuple":
        return len(rs_t[1]) == len(pyi_t[1]) and all(
            types_compatible(a, b) for a, b in zip(rs_t[1], pyi_t[1])
        )
    return rs_t == pyi_t


def _fmt_params(params: tuple[ParamSpec, ...]) -> str:
    parts: list[str] = []
    has_posonly = any(p.kind == "pos_only" for p in params)
    emitted_slash = False
    emitted_star = False
    for p in params:
        if has_posonly and not emitted_slash and p.kind != "pos_only":
            parts.append("/")
            emitted_slash = True
        if p.kind == "kw_only" and not emitted_star:
            parts.append("*")
            emitted_star = True
        if p.kind == "var_pos":
            parts.append(f"*{p.name}")
            emitted_star = True
        elif p.kind == "var_kw":
            parts.append(f"**{p.name}")
        else:
            parts.append(f"{p.name}=..." if p.has_default else p.name)
    if has_posonly and not emitted_slash:
        parts.append("/")
    return "(" + ", ".join(parts) + ")"


def compare_callables(scope: str, rs_spec: CallableSpec, pyi_spec: CallableSpec) -> list[str]:
    errors: list[str] = []
    if rs_spec.kind != pyi_spec.kind:
        errors.append(f"{scope}: kind mismatch (Rust={rs_spec.kind}, pyi={pyi_spec.kind})")
        return errors

    if rs_spec.kind != "property":
        rs_shape = tuple((p.name, p.kind, p.has_default) for p in rs_spec.params)
        pyi_shape = tuple((p.name, p.kind, p.has_default) for p in pyi_spec.params)
        if rs_shape != pyi_shape:
            errors.append(
                f"{scope}: signature drift\n  Rust: {_fmt_params(rs_spec.params)}\n  pyi : {_fmt_params(pyi_spec.params)}"
            )
        else:
            for rp, pp in zip(rs_spec.params, pyi_spec.params):
                if rp.kind in ("var_pos", "var_kw"):
                    continue
                if not types_compatible(rp.type_spec, pp.type_spec):
                    errors.append(
                        f"{scope}: parameter `{rp.name}` type drift "
                        f"(Rust={format_type(rp.type_spec)}, pyi={format_type(pp.type_spec)})"
                    )

    if not scope.endswith(".__init__") and not types_compatible(
        rs_spec.return_type, pyi_spec.return_type
    ):
        errors.append(
            f"{scope}: return type drift "
            f"(Rust={format_type(rs_spec.return_type)}, pyi={format_type(pyi_spec.return_type)})"
        )
    return errors


def compare_surfaces(rs: ModuleSurface, pyi: ModuleSurface) -> list[str]:
    errors: list[str] = []

    for missing_const in sorted(rs.constants - pyi.constants):
        errors.append(f"module constant missing from .pyi: {missing_const}")
    for extra_const in sorted(pyi.constants - rs.constants):
        errors.append(f"module constant in .pyi not exported by Rust: {extra_const}")

    for missing_fn in sorted(set(rs.functions) - set(pyi.functions)):
        errors.append(f"module function missing from .pyi: {missing_fn}")
    for extra_fn in sorted(set(pyi.functions) - set(rs.functions)):
        errors.append(f"module function in .pyi not exported by Rust: {extra_fn}")
    for shared_fn in sorted(set(rs.functions) & set(pyi.functions)):
        errors.extend(
            compare_callables(shared_fn, rs.functions[shared_fn], pyi.functions[shared_fn])
        )

    for missing_cls in sorted(set(rs.classes) - set(pyi.classes)):
        errors.append(f"pyclass missing from .pyi: {missing_cls}")
    for extra_cls in sorted(set(pyi.classes) - set(rs.classes)):
        errors.append(f"class in .pyi not exported by Rust: {extra_cls}")

    for cls_name in sorted(set(rs.classes) & set(pyi.classes)):
        rs_members = rs.classes[cls_name].members
        pyi_members = pyi.classes[cls_name].members
        for missing_m in sorted(set(rs_members) - set(pyi_members)):
            errors.append(f"{cls_name}.{missing_m}: missing from .pyi")
        for extra_m in sorted(set(pyi_members) - set(rs_members)):
            errors.append(f"{cls_name}.{extra_m}: present in .pyi but missing from Rust")
        for member in sorted(set(rs_members) & set(pyi_members)):
            errors.extend(
                compare_callables(
                    f"{cls_name}.{member}",
                    rs_members[member],
                    pyi_members[member],
                )
            )

    return errors


def check_sync(
    rs_path: Path = DEFAULT_RS, pyi_path: Path = DEFAULT_PYI
) -> tuple[bool, list[str], ModuleSurface]:
    rs_surface = parse_rust_module(rs_path)
    pyi_surface = parse_pyi_module(pyi_path)
    errors = compare_surfaces(rs_surface, pyi_surface)
    return len(errors) == 0, errors, rs_surface


def main() -> int:
    parser = argparse.ArgumentParser(description="Check PyO3 Rust bindings match the .pyi stub.")
    parser.add_argument("--rs", type=Path, default=DEFAULT_RS, help="Path to PyO3 Rust lib.rs")
    parser.add_argument("--pyi", type=Path, default=DEFAULT_PYI, help="Path to .pyi stub file")
    args = parser.parse_args()

    ok, errors, rs_surface = check_sync(args.rs, args.pyi)
    if not ok:
        print("PyO3 / .pyi synchronization violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    member_count = sum(len(cls.members) for cls in rs_surface.classes.values())
    print(
        f"PyO3 / .pyi sync checks passed "
        f"({len(rs_surface.classes)} classes, {member_count} members, "
        f"{len(rs_surface.functions)} functions, {len(rs_surface.constants)} constants)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
