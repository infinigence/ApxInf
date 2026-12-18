#!/usr/bin/env python3
"""Verify that PyO3 bindings in Rust and the `.pyi` type stub stay in sync."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RS = REPO_ROOT / "crates/apxinf-py/src/lib.rs"
DEFAULT_PYI = REPO_ROOT / "crates/apxinf-py/apxinf_py.pyi"


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kw_only: bool
    has_default: bool


@dataclass(frozen=True)
class CallableSpec:
    name: str
    kind: str  # "method" | "staticmethod" | "classmethod" | "property" | "function"
    params: tuple[ParamSpec, ...] = ()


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
        # Block comment (supports nesting)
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
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue
        # Raw string literal: r#"..."# or br#"..."#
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
        # Normal string literal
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


def strip_cfg_test_items(text: str) -> str:
    """Remove `#[cfg(...test...)]` blocks cleanly using balanced braces."""
    chars = list(text)
    n = len(text)
    i = 0
    while i < n:
        match = re.search(r"#\[cfg\([^]]*\btest\b[^]]*\)\]", "".join(chars[i:]))
        if not match:
            break
        start = i + match.start()
        j = i + match.end()
        while j < n:
            if chars[j] == ";":
                j += 1
                break
            if chars[j] == "{":
                end = find_matching_delim(text, j, "{", "}")
                j = end + 1
                break
            j += 1
        for k in range(start, j):
            if chars[k] != "\n":
                chars[k] = " "
        i = j
    return "".join(chars)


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


def parse_signature_macro(sig_inner: str) -> tuple[ParamSpec, ...]:
    """Parse `#[pyo3(signature = (...))]` parameter list."""
    params: list[ParamSpec] = []
    kw_only = False
    for token in split_top_level(sig_inner):
        if token == "*":
            kw_only = True
            continue
        if token == "/":
            continue
        if "=" in token:
            lhs, _rhs = token.split("=", 1)
            name = lhs.strip().lstrip("$")
            has_default = True
        else:
            name = token.strip().lstrip("$")
            has_default = False
        params.append(ParamSpec(name=name, kw_only=kw_only, has_default=has_default))
    return tuple(params)


def parse_rust_fn_params(fn_params: str, skip_cls: bool = False) -> tuple[ParamSpec, ...]:
    """Parse Rust `fn` parameter list when no `#[pyo3(signature = ...)]` is set."""
    params: list[ParamSpec] = []
    skipped_cls = False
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
        if skip_cls and not skipped_cls and name == "cls":
            skipped_cls = True
            continue
        params.append(ParamSpec(name=name, kw_only=False, has_default=False))
    return tuple(params)


def parse_fn_header(text: str, pos: int) -> tuple[str, str, int]:
    """Parse `fn name<...>(params) ... { ... }` starting at `pos`."""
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
    while cursor < len(text) and text[cursor] not in "{;":
        cursor += 1
    if cursor < len(text) and text[cursor] == "{":
        body_end = find_matching_delim(text, cursor, "{", "}")
        next_pos = body_end + 1
    else:
        next_pos = cursor + 1
    return fn_name, fn_params, next_pos


def parse_rust_module(rs_path: Path) -> ModuleSurface:
    raw = rs_path.read_text(encoding="utf-8")
    clean = strip_cfg_test_items(strip_rust_comments(raw))

    surface = ModuleSurface()
    rust_to_py_class: dict[str, str] = {}
    rust_fn_to_spec: dict[str, CallableSpec] = {}
    exported_classes: set[str] = set()
    exported_functions: set[str] = set()

    # 1. Discover #[pyclass] structs, #[pymethods] impls, #[pyfunction] fns, #[pymodule]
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
            if nxt == brace and brace != -1:
                i = find_matching_delim(clean, brace, "{", "}") + 1
            else:
                i = nxt + 1
            continue

        attrs, pos = read_attributes(clean, i)
        has_pyclass = any(a.strip().startswith("pyclass") for a in attrs)
        has_pymethods = any(a.strip() == "pymethods" for a in attrs)
        has_pyfunction = any(a.strip().startswith("pyfunction") for a in attrs)
        has_pymodule = any(a.strip().startswith("pymodule") for a in attrs)

        if has_pyclass:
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
            i = (
                (find_matching_delim(clean, brace, "{", "}") + 1)
                if nxt == brace and brace != -1
                else (nxt + 1)
            )
            continue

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
                    fn_name, fn_params, j = parse_fn_header(body, m_pos)
                    override_name, sig_inner = parse_pyo3_attr(m_attrs)
                    is_getter = any(a.strip().startswith("getter") for a in m_attrs)
                    is_static = any(a.strip() == "staticmethod" for a in m_attrs)
                    is_classmethod = any(a.strip() == "classmethod" for a in m_attrs)
                    is_new = any(a.strip() == "new" for a in m_attrs)
                    py_name = override_name or ("__init__" if is_new else fn_name)
                    if is_getter:
                        for a in m_attrs:
                            gm = re.match(
                                r"^getter\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$", a.strip()
                            )
                            if gm:
                                py_name = gm.group(1)
                        cls_spec.members[py_name] = CallableSpec(name=py_name, kind="property")
                    else:
                        kind = (
                            "staticmethod"
                            if is_static
                            else "classmethod"
                            if is_classmethod
                            else "method"
                        )
                        params = (
                            parse_signature_macro(sig_inner)
                            if sig_inner is not None
                            else parse_rust_fn_params(fn_params, skip_cls=is_classmethod)
                        )
                        cls_spec.members[py_name] = CallableSpec(
                            name=py_name, kind=kind, params=params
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
                fn_name, fn_params, i = parse_fn_header(clean, pos)
                override_name, sig_inner = parse_pyo3_attr(attrs)
                py_name = override_name or fn_name
                params = (
                    parse_signature_macro(sig_inner)
                    if sig_inner is not None
                    else parse_rust_fn_params(fn_params)
                )
                rust_fn_to_spec[fn_name] = CallableSpec(
                    name=py_name, kind="function", params=params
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
        i = (
            (find_matching_delim(clean, brace, "{", "}") + 1)
            if nxt == brace and brace != -1
            else (nxt + 1)
        )

    if exported_classes:
        surface.classes = {k: v for k, v in surface.classes.items() if k in exported_classes}
        for cls_name in exported_classes:
            surface.classes.setdefault(cls_name, ClassSpec(name=cls_name))

    for fn_name in exported_functions:
        if fn_name in rust_fn_to_spec:
            spec = rust_fn_to_spec[fn_name]
            surface.functions[spec.name] = spec

    return surface


def parse_pyi_args(args: ast.arguments, kind: str) -> tuple[ParamSpec, ...]:
    params: list[ParamSpec] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    if kind == "method" and pos_args and pos_args[0].arg == "self":
        pos_args = pos_args[1:]
    elif kind == "classmethod" and pos_args and pos_args[0].arg == "cls":
        pos_args = pos_args[1:]

    num_pos = len(pos_args)
    num_pos_defaults = len(args.defaults)
    first_default_idx = num_pos - num_pos_defaults
    for idx, arg in enumerate(pos_args):
        params.append(
            ParamSpec(
                name=arg.arg,
                kw_only=False,
                has_default=idx >= first_default_idx,
            )
        )
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        params.append(
            ParamSpec(
                name=arg.arg,
                kw_only=True,
                has_default=default is not None,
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
                if "property" in decorators:
                    cls_spec.members[item.name] = CallableSpec(name=item.name, kind="property")
                elif "staticmethod" in decorators:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name,
                        kind="staticmethod",
                        params=parse_pyi_args(item.args, "staticmethod"),
                    )
                elif "classmethod" in decorators:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name,
                        kind="classmethod",
                        params=parse_pyi_args(item.args, "classmethod"),
                    )
                else:
                    cls_spec.members[item.name] = CallableSpec(
                        name=item.name,
                        kind="method",
                        params=parse_pyi_args(item.args, "method"),
                    )
            surface.classes[node.name] = cls_spec
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            surface.functions[node.name] = CallableSpec(
                name=node.name,
                kind="function",
                params=parse_pyi_args(node.args, "function"),
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            surface.constants.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    surface.constants.add(target.id)
    return surface


def compare_callables(scope: str, rs_spec: CallableSpec, pyi_spec: CallableSpec) -> list[str]:
    errors: list[str] = []
    if rs_spec.kind != pyi_spec.kind:
        errors.append(f"{scope}: kind mismatch (Rust={rs_spec.kind}, pyi={pyi_spec.kind})")
        return errors
    if rs_spec.kind == "property":
        return errors
    if rs_spec.params != pyi_spec.params:
        def fmt(params: tuple[ParamSpec, ...]) -> str:
            parts: list[str] = []
            starred = False
            for p in params:
                if p.kw_only and not starred:
                    parts.append("*")
                    starred = True
                parts.append(f"{p.name}=..." if p.has_default else p.name)
            return "(" + ", ".join(parts) + ")"

        errors.append(
            f"{scope}: signature drift\n  Rust: {fmt(rs_spec.params)}\n  pyi : {fmt(pyi_spec.params)}"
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
