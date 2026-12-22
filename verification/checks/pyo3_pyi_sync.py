#!/usr/bin/env python3
"""Verify that PyO3 bindings in Rust and the `.pyi` type stub stay in sync.

Checks:
- Exported classes, class members (methods/staticmethods/classmethods/properties),
  module functions, and constants, including sync/async matching and per-`@overload`
  validation (order-independent).
- Parameter names, order, default presence, and all Python parameter kinds
  (positional-only `/`, positional-or-keyword, `*args`, keyword-only `*`, `**kwargs`).
- High-confidence parameter and return type annotations (primitives, `PathBuf`/`Path`
  inputs as `str | os.PathLike[str]`, bounded `TypeVar` inputs, `Option<T>`,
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
    is_async: bool = False
    is_overload: bool = False


@dataclass
class ClassSpec:
    name: str
    members: dict[str, list[CallableSpec]] = field(default_factory=dict)


@dataclass
class ModuleSurface:
    classes: dict[str, ClassSpec] = field(default_factory=dict)
    functions: dict[str, list[CallableSpec]] = field(default_factory=dict)
    constants: set[str] = field(default_factory=set)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


def _scan_rust_comment(text: str, i: int) -> int | None:
    """Return index past a Rust line or nested block comment starting at `i`."""
    n = len(text)
    if i + 1 >= n or text[i] != "/":
        return None
    nxt = text[i + 1]
    if nxt == "/":
        j = i + 2
        while j < n and text[j] != "\n":
            j += 1
        return j
    if nxt == "*":
        depth = 1
        j = i + 2
        while j < n and depth > 0:
            if j + 1 < n and text[j] == "/" and text[j + 1] == "*":
                depth += 1
                j += 2
            elif j + 1 < n and text[j] == "*" and text[j + 1] == "/":
                depth -= 1
                j += 2
            else:
                j += 1
        return j
    return None


def _scan_rust_string_literal(text: str, i: int) -> int | None:
    """Return index past a Rust normal, byte, C, or raw string literal starting at `i`."""
    n = len(text)
    if i >= n:
        return None
    ch = text[i]
    if ch == '"':
        j = i + 1
        while j < n:
            if text[j] == "\\":
                j += 2
            elif text[j] == '"':
                return j + 1
            else:
                j += 1
        return n

    at_word_start = i == 0 or not _is_ident_char(text[i - 1])
    if not at_word_start:
        return None

    # Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
    prefix_len = 0
    if ch == "r":
        prefix_len = 1
    elif ch in ("b", "c") and i + 1 < n and text[i + 1] == "r":
        prefix_len = 2
    if prefix_len:
        j = i + prefix_len
        hashes = 0
        while j < n and text[j] == "#":
            hashes += 1
            j += 1
        if j < n and text[j] == '"':
            j += 1
            closing_hashes = "#" * hashes
            while j < n:
                if text[j] == '"' and text[j + 1 : j + 1 + hashes] == closing_hashes:
                    return j + 1 + hashes
                j += 1
            return n
        return None

    # Byte / C string literals: b"...", c"..."
    if ch in ("b", "c") and i + 1 < n and text[i + 1] == '"':
        j = i + 2
        while j < n:
            if text[j] == "\\":
                j += 2
            elif text[j] == '"':
                return j + 1
            else:
                j += 1
        return n

    return None


def _scan_rust_char_literal(text: str, i: int) -> int | None:
    """Return index past a Rust char or byte-char literal starting at `i`."""
    n = len(text)
    if i >= n:
        return None
    if text[i] == "'":
        q = i
    elif (
        text[i] == "b"
        and i + 1 < n
        and text[i + 1] == "'"
        and (i == 0 or not _is_ident_char(text[i - 1]))
    ):
        q = i + 1
    else:
        return None

    if q + 1 >= n:
        return None
    if text[q + 1] == "\\":
        if q + 2 >= n:
            return None
        esc = text[q + 2]
        if esc == "u" and q + 3 < n and text[q + 3] == "{":
            j = q + 4
            hex_digits: list[str] = []
            while j < n and text[j] != "}":
                c = text[j]
                if c == "_":
                    j += 1
                    continue
                if c in "0123456789abcdefABCDEF":
                    hex_digits.append(c)
                    j += 1
                    continue
                return None
            if (
                j < n
                and text[j] == "}"
                and 1 <= len(hex_digits) <= 6
                and int("".join(hex_digits), 16) <= 0x10FFFF
                and j + 1 < n
                and text[j + 1] == "'"
            ):
                return j + 2
            return None
        if esc == "x":
            if (
                q + 5 < n
                and text[q + 3] in "0123456789abcdefABCDEF"
                and text[q + 4] in "0123456789abcdefABCDEF"
                and text[q + 5] == "'"
            ):
                return q + 6
            return None
        if esc in ("n", "r", "t", "\\", "0", "'", '"'):
            if q + 3 < n and text[q + 3] == "'":
                return q + 4
            return None
        return None

    if text[q + 1] not in ("'", "\\", "\n", "\r") and q + 2 < n and text[q + 2] == "'":
        return q + 3
    return None


def _scan_rust_literal(text: str, i: int) -> int | None:
    str_end = _scan_rust_string_literal(text, i)
    if str_end is not None:
        return str_end
    return _scan_rust_char_literal(text, i)


def _skip_ws_and_comments(text: str, i: int) -> int:
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        comment_end = _scan_rust_comment(text, i)
        if comment_end is not None:
            i = comment_end
            continue
        break
    return i


def _read_ident(text: str, i: int) -> tuple[str | None, int]:
    n = len(text)
    if i >= n:
        return None, i
    if text[i : i + 2] == "r#" and i + 2 < n and _is_ident_start(text[i + 2]):
        j = i + 3
        while j < n and _is_ident_char(text[j]):
            j += 1
        return text[i:j], j
    if _is_ident_start(text[i]):
        j = i + 1
        while j < n and _is_ident_char(text[j]):
            j += 1
        return text[i:j], j
    return None, i


def _try_match_generic_angles(text: str, open_idx: int) -> int | None:
    """Match balanced `<...>` generic arguments, aborting on expression-only tokens."""
    n = len(text)
    if open_idx >= n or text[open_idx] != "<":
        return None
    depth = 1
    j = open_idx + 1
    while j < n:
        comment_end = _scan_rust_comment(text, j)
        if comment_end is not None:
            j = comment_end
            continue
        lit_end = _scan_rust_literal(text, j)
        if lit_end is not None:
            j = lit_end
            continue
        ch = text[j]
        if ch == "(":
            try:
                j = find_matching_delim(text, j, "(", ")") + 1
            except ValueError:
                return None
            continue
        if ch == "[":
            try:
                j = find_matching_delim(text, j, "[", "]") + 1
            except ValueError:
                return None
            continue
        if j + 1 < n and text[j : j + 2] == "::":
            j += 2
            continue
        if j + 1 < n and text[j : j + 2] == "->":
            j += 2
            continue
        if ch in (";", "{", "}", "=", ":"):
            return None
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return None


_RUST_DEFAULT_FOLLOWERS = frozenset({"fn", "const", "type", "unsafe", "async", "extern"})
_RUST_EXPR_CONTINUATION_KEYWORDS = frozenset({"as", "in", "where"})


def _starts_postfix_chain(text: str, pos: int) -> bool:
    """Return True if `pos` starts a Rust postfix continuation after `}` (`.` or `?`).

    In Rust statement grammar, a block expression or brace-delimited macro ending in `}`
    terminates the statement unless followed by `.` (field/method/`.await`, not `..`) or `?`.
    Tokens like `*`, `-`, `&`, `(`, `[`, `|`, `<`, or `..` begin a new independent statement.
    """
    if pos >= len(text):
        return False
    ch = text[pos]
    if ch == "?":
        return True
    if ch == ".":
        return text[pos : pos + 2] != ".."
    return False


def _find_match_arms_brace(text: str, after_match: int) -> int | None:
    """Return index of the `{` opening a `match` expression's arms, or None."""
    n = len(text)
    k = after_match
    have_scrutinee = False
    while k < n:
        if text[k].isspace():
            k += 1
            continue
        comment_end = _scan_rust_comment(text, k)
        if comment_end is not None:
            k = comment_end
            continue
        lit_end = _scan_rust_literal(text, k)
        if lit_end is not None:
            have_scrutinee = True
            k = lit_end
            continue
        ch = text[k]
        if ch in (";", ")", "]", "}"):
            return None
        if ch == "(":
            try:
                k = find_matching_delim(text, k, "(", ")") + 1
            except ValueError:
                return None
            have_scrutinee = True
            continue
        if ch == "[":
            try:
                k = find_matching_delim(text, k, "[", "]") + 1
            except ValueError:
                return None
            have_scrutinee = True
            continue
        if ch == "{":
            if have_scrutinee:
                return k
            try:
                k = find_matching_delim(text, k, "{", "}") + 1
            except ValueError:
                return None
            have_scrutinee = True
            continue
        if ch.isdigit():
            k += 1
            while k < n and _is_ident_char(text[k]):
                k += 1
            have_scrutinee = True
            continue
        if not have_scrutinee:
            blk_end = _skip_rust_block_expr(text, k)
            if blk_end is not None:
                have_scrutinee = True
                k = blk_end
                continue
        tok, nxt = _read_ident(text, k)
        if tok is not None:
            if tok in ("mut", "ref", "box", "in", "as"):
                have_scrutinee = False
                k = nxt
                continue
            after_tok = _skip_ws_and_comments(text, nxt)
            if (
                after_tok < n
                and text[after_tok] == "!"
                and text[after_tok : after_tok + 2] != "!="
            ):
                after_bang = _skip_ws_and_comments(text, after_tok + 1)
                if after_bang < n and text[after_bang] in ("{", "(", "["):
                    close_ch = (
                        "}"
                        if text[after_bang] == "{"
                        else (")" if text[after_bang] == "(" else "]")
                    )
                    try:
                        k = find_matching_delim(text, after_bang, text[after_bang], close_ch) + 1
                    except ValueError:
                        return None
                    have_scrutinee = True
                    continue
            have_scrutinee = True
            k = nxt
            continue
        if ch == "?":
            have_scrutinee = True
            k += 1
            continue
        have_scrutinee = False
        k += 1
    return None


def _skip_rust_block_expr(text: str, start: int) -> int | None:
    """Return end index past a Rust `ExpressionWithBlock` starting at `start`, or None."""
    n = len(text)
    k = _skip_ws_and_comments(text, start)
    if k < n and text[k] == "'" and _scan_rust_char_literal(text, k) is None:
        lbl, lbl_end = _read_ident(text, k + 1)
        if lbl is not None:
            after_lbl = _skip_ws_and_comments(text, lbl_end)
            if (
                after_lbl < n
                and text[after_lbl] == ":"
                and text[after_lbl : after_lbl + 2] != "::"
            ):
                k = _skip_ws_and_comments(text, after_lbl + 1)
    if k >= n:
        return None
    if text[k] == "{":
        try:
            return find_matching_delim(text, k, "{", "}") + 1
        except ValueError:
            return None
    tok, nxt = _read_ident(text, k)
    if tok in ("unsafe", "const"):
        after = _skip_ws_and_comments(text, nxt)
        if after < n and text[after] == "{":
            try:
                return find_matching_delim(text, after, "{", "}") + 1
            except ValueError:
                return None
        return None
    if tok == "async":
        after = _skip_ws_and_comments(text, nxt)
        maybe_move, move_end = _read_ident(text, after)
        if maybe_move == "move":
            after = _skip_ws_and_comments(text, move_end)
        if after < n and text[after] == "{":
            try:
                return find_matching_delim(text, after, "{", "}") + 1
            except ValueError:
                return None
        return None
    if tok == "match":
        brace_pos = _find_match_arms_brace(text, nxt)
        if brace_pos is not None:
            try:
                return find_matching_delim(text, brace_pos, "{", "}") + 1
            except ValueError:
                return None
        return None
    if tok in ("if", "while", "for", "loop"):
        j = nxt
        while j < n:
            comment_end = _scan_rust_comment(text, j)
            if comment_end is not None:
                j = comment_end
                continue
            lit_end = _scan_rust_literal(text, j)
            if lit_end is not None:
                j = lit_end
                continue
            ch = text[j]
            if ch == "(":
                try:
                    j = find_matching_delim(text, j, "(", ")") + 1
                except ValueError:
                    return None
                continue
            if ch == "[":
                try:
                    j = find_matching_delim(text, j, "[", "]") + 1
                except ValueError:
                    return None
                continue
            if ch == ";":
                return None
            if ch == "{":
                try:
                    j = find_matching_delim(text, j, "{", "}") + 1
                except ValueError:
                    return None
                if tok == "if":
                    after = _skip_ws_and_comments(text, j)
                    else_tok, else_end = _read_ident(text, after)
                    if else_tok == "else":
                        after_else = _skip_ws_and_comments(text, else_end)
                        if after_else < n and text[after_else] == "{":
                            try:
                                j = find_matching_delim(text, after_else, "{", "}") + 1
                            except ValueError:
                                return None
                        else:
                            next_tok, _ = _read_ident(text, after_else)
                            if next_tok == "if":
                                j = after_else
                                continue
                return j
            j += 1
        return None
    return None


def _scan_rust_match_arm_end(text: str, start: int) -> int:
    """Return end index (exclusive) of a Rust `match` arm starting at `start`."""
    n = len(text)
    j = _skip_ws_and_comments(text, start)
    # Phase 1: pattern and optional `if` guard through top-level `=>`.
    while j < n:
        comment_end = _scan_rust_comment(text, j)
        if comment_end is not None:
            j = comment_end
            continue
        lit_end = _scan_rust_literal(text, j)
        if lit_end is not None:
            j = lit_end
            continue
        ch = text[j]
        if ch == "(":
            j = find_matching_delim(text, j, "(", ")") + 1
            continue
        if ch == "[":
            j = find_matching_delim(text, j, "[", "]") + 1
            continue
        if ch == "{":
            j = find_matching_delim(text, j, "{", "}") + 1
            continue
        if ch == "}":
            return j
        if text[j : j + 2] == "=>":
            j += 2
            break
        j += 1

    # Skip whitespace, comments, and outer attributes on the arm RHS expression.
    rhs = _skip_ws_and_comments(text, j)
    while rhs < n and text[rhs : rhs + 2] == "#[":
        rhs = find_matching_delim(text, rhs + 1, "[", "]") + 1
        rhs = _skip_ws_and_comments(text, rhs)

    # Phase 2: RHS expression.
    blk_end = _skip_rust_block_expr(text, rhs)
    if blk_end is not None:
        tail = _skip_ws_and_comments(text, blk_end)
        if tail < n and text[tail] == ",":
            return tail + 1
        if not _starts_postfix_chain(text, tail):
            return blk_end
        j = tail
    else:
        j = rhs

    while j < n:
        comment_end = _scan_rust_comment(text, j)
        if comment_end is not None:
            j = comment_end
            continue
        lit_end = _scan_rust_literal(text, j)
        if lit_end is not None:
            j = lit_end
            continue
        ch = text[j]
        if ch == "(":
            j = find_matching_delim(text, j, "(", ")") + 1
            continue
        if ch == "[":
            j = find_matching_delim(text, j, "[", "]") + 1
            continue
        if ch == "{":
            j = find_matching_delim(text, j, "{", "}") + 1
            continue
        if ch == "<":
            angle_end = _try_match_generic_angles(text, j)
            if angle_end is not None:
                j = angle_end + 1
                continue
        if ch == ",":
            return j + 1
        if ch == "}":
            return j
        j += 1
    return n


def _scan_rust_item_end(text: str, start: int) -> int:
    """Return end index (exclusive) of a Rust item, field, macro call, or statement."""
    n = len(text)
    p = _skip_ws_and_comments(text, start)
    mode: str | None = None
    item_kw: str | None = None

    while p < n:
        tok, nxt = _read_ident(text, p)
        if tok == "pub":
            p = _skip_ws_and_comments(text, nxt)
            if p < n and text[p] == "(":
                p = _skip_ws_and_comments(text, find_matching_delim(text, p, "(", ")") + 1)
            continue
        if tok == "default":
            after = _skip_ws_and_comments(text, nxt)
            next_tok, _ = _read_ident(text, after)
            if next_tok in _RUST_DEFAULT_FOLLOWERS:
                p = after
                continue
            break
        if tok in ("unsafe", "async"):
            p = _skip_ws_and_comments(text, nxt)
            continue
        if tok == "extern":
            after = _skip_ws_and_comments(text, nxt)
            abi_end = _scan_rust_string_literal(text, after)
            if abi_end is not None:
                p = _skip_ws_and_comments(text, abi_end)
                continue
            next_tok, _ = _read_ident(text, after)
            if next_tok == "crate":
                mode = "semi"
                item_kw = "extern crate"
            else:
                mode = "block_or_semi"
                item_kw = "extern"
            break
        if tok == "const":
            after = _skip_ws_and_comments(text, nxt)
            if after < n and text[after] == "{":
                mode = "block_or_semi"
                item_kw = "const"
                p = after
                break
            next_tok, _ = _read_ident(text, after)
            if next_tok in ("fn", "unsafe", "extern", "async"):
                p = after
                continue
            mode = "semi"
            item_kw = "const"
            break
        if tok in ("use", "static", "type", "let"):
            mode = "semi"
            item_kw = tok
            break
        if tok == "union":
            after = _skip_ws_and_comments(text, nxt)
            next_tok, _ = _read_ident(text, after)
            if next_tok is not None and next_tok not in _RUST_EXPR_CONTINUATION_KEYWORDS:
                mode = "block_or_semi"
                item_kw = tok
            break
        if tok == "macro_rules":
            after = _skip_ws_and_comments(text, nxt)
            if after < n and text[after] == "!":
                name_tok, _ = _read_ident(text, _skip_ws_and_comments(text, after + 1))
                if name_tok is not None:
                    mode = "block_or_semi"
                    item_kw = tok
            break
        if tok in (
            "fn",
            "mod",
            "struct",
            "enum",
            "trait",
            "impl",
            "if",
            "while",
            "for",
            "loop",
            "match",
        ):
            mode = "block_or_semi"
            item_kw = tok
            break
        if p < n and text[p] == "{":
            mode = "block_or_semi"
            item_kw = "{"
            break
        break

    if mode == "semi":
        j = p
        while j < n:
            comment_end = _scan_rust_comment(text, j)
            if comment_end is not None:
                j = comment_end
                continue
            lit_end = _scan_rust_literal(text, j)
            if lit_end is not None:
                j = lit_end
                continue
            ch = text[j]
            if ch == "(":
                j = find_matching_delim(text, j, "(", ")") + 1
                continue
            if ch == "[":
                j = find_matching_delim(text, j, "[", "]") + 1
                continue
            if ch == "{":
                j = find_matching_delim(text, j, "{", "}") + 1
                continue
            if ch == ";":
                return j + 1
            j += 1
        return n

    scan_from: int | None = None
    if mode == "block_or_semi":
        j = p
        while j < n:
            comment_end = _scan_rust_comment(text, j)
            if comment_end is not None:
                j = comment_end
                continue
            lit_end = _scan_rust_literal(text, j)
            if lit_end is not None:
                j = lit_end
                continue
            ch = text[j]
            if ch == "(":
                j = find_matching_delim(text, j, "(", ")") + 1
                continue
            if ch == "[":
                j = find_matching_delim(text, j, "[", "]") + 1
                continue
            if ch == ";":
                return j + 1
            if ch == "{":
                j = find_matching_delim(text, j, "{", "}") + 1
                if item_kw == "if":
                    after = _skip_ws_and_comments(text, j)
                    else_tok, else_end = _read_ident(text, after)
                    if else_tok == "else":
                        after_else = _skip_ws_and_comments(text, else_end)
                        if after_else < n and text[after_else] == "{":
                            j = find_matching_delim(text, after_else, "{", "}") + 1
                        else:
                            next_tok, _ = _read_ident(text, after_else)
                            if next_tok == "if":
                                j = after_else
                                continue
                if item_kw in ("if", "while", "for", "loop", "match", "{", "const"):
                    tail = _skip_ws_and_comments(text, j)
                    if tail < n and text[tail] == ";":
                        return tail + 1
                    if _starts_postfix_chain(text, tail):
                        scan_from = j
                        break
                return j
            j += 1
        if scan_from is None:
            return n

    # Mode 3: macro invocations, struct/enum fields, struct literal fields, expression statements.
    if scan_from is None:
        q = p
        if text[q : q + 2] == "::":
            q = _skip_ws_and_comments(text, q + 2)
        seg, q = _read_ident(text, q)
        if seg is not None:
            while True:
                after_seg = _skip_ws_and_comments(text, q)
                if text[after_seg : after_seg + 2] == "::":
                    q = _skip_ws_and_comments(text, after_seg + 2)
                    seg, q = _read_ident(text, q)
                    if seg is None:
                        break
                    continue
                if after_seg < n and text[after_seg] == "!" and (
                    after_seg + 1 >= n or text[after_seg + 1] != "="
                ):
                    after_bang = _skip_ws_and_comments(text, after_seg + 1)
                    if after_bang < n and text[after_bang] == "{":
                        end = find_matching_delim(text, after_bang, "{", "}") + 1
                        tail = _skip_ws_and_comments(text, end)
                        if tail < n and text[tail] in (";", ","):
                            return tail + 1
                        if _starts_postfix_chain(text, tail):
                            scan_from = end
                        else:
                            return end
                break

    j = p if scan_from is None else scan_from
    while j < n:
        comment_end = _scan_rust_comment(text, j)
        if comment_end is not None:
            j = comment_end
            continue
        lit_end = _scan_rust_literal(text, j)
        if lit_end is not None:
            j = lit_end
            continue
        ch = text[j]
        if ch == "(":
            j = find_matching_delim(text, j, "(", ")") + 1
            continue
        if ch == "[":
            j = find_matching_delim(text, j, "[", "]") + 1
            continue
        if ch == "{":
            j = find_matching_delim(text, j, "{", "}") + 1
            continue
        if ch == "<":
            angle_end = _try_match_generic_angles(text, j)
            if angle_end is not None:
                j = angle_end + 1
                continue
        if ch in (";", ","):
            return j + 1
        if ch in ("}", ")", "]"):
            return j
        j += 1
    return n


def strip_rust_comments(text: str) -> str:
    """Replace Rust line and nested block comments with spaces while keeping string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        comment_end = _scan_rust_comment(text, i)
        if comment_end is not None:
            out.append("".join("\n" if c == "\n" else " " for c in text[i:comment_end]))
            i = comment_end
            continue
        lit_end = _scan_rust_literal(text, i)
        if lit_end is not None:
            out.append(text[i:lit_end])
            i = lit_end
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter (skipping comments and literals)."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        comment_end = _scan_rust_comment(text, i)
        if comment_end is not None:
            i = comment_end
            continue
        lit_end = _scan_rust_literal(text, i)
        if lit_end is not None:
            i = lit_end
            continue
        ch = text[i]
        if close_ch == ">" and ch == ">" and i > 0 and text[i - 1] in ("-", "="):
            i += 1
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
    """Split by `sep` outside comments, literals, and nested `()[]{}<>`."""
    parts: list[str] = []
    buf: list[str] = []
    depth_paren = depth_brack = depth_brace = depth_angle = 0
    i = 0
    n = len(text)
    while i < n:
        comment_end = _scan_rust_comment(text, i)
        if comment_end is not None:
            buf.append(text[i:comment_end])
            i = comment_end
            continue
        lit_end = _scan_rust_literal(text, i)
        if lit_end is not None:
            buf.append(text[i:lit_end])
            i = lit_end
            continue
        ch = text[i]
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
    Tracks `match`-arm braces so `#[cfg(test)]` macro patterns like `pattern! {} => ...`
    or `pattern! {} | 3 => ...` strip the full arm without affecting statement-position macros.
    """
    chars = list(text)
    n = len(text)
    i = 0
    delim_stack: list[str] = []
    match_arm_braces: set[int] = set()
    while i < n:
        comment_end = _scan_rust_comment(text, i)
        if comment_end is not None:
            i = comment_end
            continue
        lit_end = _scan_rust_literal(text, i)
        if lit_end is not None:
            i = lit_end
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
                        j = _skip_ws_and_comments(text, attr_end + 1)
                        while j < n and text[j : j + 2] == "#[":
                            j = find_matching_delim(text, j + 1, "[", "]") + 1
                            j = _skip_ws_and_comments(text, j)
                        if delim_stack and delim_stack[-1] == "match":
                            j = _scan_rust_match_arm_end(text, j)
                        else:
                            j = _scan_rust_item_end(text, j)
                        for k in range(start, j):
                            if chars[k] != "\n":
                                chars[k] = " "
                        i = j
                        continue
            i = attr_end + 1
            continue

        ch = text[i]
        if (
            ch == "m"
            and text[i : i + 5] == "match"
            and (i == 0 or not _is_ident_char(text[i - 1]))
            and (i + 5 >= n or not _is_ident_char(text[i + 5]))
            and not (i >= 2 and text[i - 2 : i] == "r#")
        ):
            prev = i - 1
            while prev >= 0 and text[prev].isspace():
                prev -= 1
            is_path_or_method = prev >= 0 and (
                text[prev] == "." or (prev >= 1 and text[prev - 1 : prev + 1] == "::")
            )
            if not is_path_or_method:
                brace_pos = _find_match_arms_brace(text, i + 5)
                if brace_pos is not None:
                    match_arm_braces.add(brace_pos)
            i += 5
            continue

        if ch in ("(", "["):
            delim_stack.append(ch)
        elif ch == "{":
            if i in match_arm_braces:
                match_arm_braces.remove(i)
                delim_stack.append("match")
            else:
                delim_stack.append("{")
        elif ch in (")", "]", "}"):
            if delim_stack:
                delim_stack.pop()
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
    if short in ("str", "String"):
        return ("prim", "str")
    if short in ("PathBuf", "Path"):
        return ("path",)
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


def parse_fn_header(text: str, pos: int) -> tuple[str, str, str | None, bool, int]:
    """Parse `fn name<...>(params) [-> ret] ... { ... }` starting at `pos`."""
    fn_m = re.match(
        r"(?:pub(?:\([^)]*\))?\s+)?((?:(?:async|unsafe|const)\s+)*)fn\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        text[pos:],
    )
    if not fn_m:
        raise ValueError(f"expected `fn` at offset {pos}: {text[pos:pos+60]!r}")
    is_async = bool(re.search(r"\basync\b", fn_m.group(1)))
    fn_name = fn_m.group(2)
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
    return fn_name, fn_params, ret_type, is_async, next_pos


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
                if re.match(
                    r"(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*fn\s+",
                    body[m_pos:],
                ):
                    fn_name, fn_params, ret_raw, is_async, j = parse_fn_header(body, m_pos)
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
                        cls_spec.members.setdefault(py_name, []).append(
                            CallableSpec(
                                name=py_name,
                                kind="property",
                                return_type=ret_spec,
                                is_async=is_async,
                            )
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
                        cls_spec.members.setdefault(py_name, []).append(
                            CallableSpec(
                                name=py_name,
                                kind=kind,
                                params=params,
                                return_type=ret_spec,
                                is_async=is_async,
                            )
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
            if re.match(
                r"(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*fn\s+",
                clean[pos:],
            ):
                fn_name, fn_params, ret_raw, is_async, i = parse_fn_header(clean, pos)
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
                    name=py_name,
                    kind="function",
                    params=params,
                    return_type=ret_spec,
                    is_async=is_async,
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
            surface.functions.setdefault(spec.name, []).append(spec)

    return surface


def _normalize_union_members(members: list[TypeSpec]) -> TypeSpec:
    unique = frozenset(members)
    none_spec = ("prim", "None")
    non_none = frozenset(m for m in unique if m != none_spec)
    if not non_none:
        return none_spec
    if none_spec in unique:
        if len(non_none) == 1:
            return ("opt", next(iter(non_none)))
        return ("opt", ("union", non_none))
    if len(non_none) == 1:
        return next(iter(non_none))
    return ("union", non_none)


def _extract_typevar(
    node: ast.Assign,
    typevars: dict[str, TypeSpec],
) -> tuple[str, TypeSpec] | None:
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
        return None
    if not isinstance(node.value, ast.Call):
        return None
    fn = node.value.func
    fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
    if fn_name != "TypeVar":
        return None
    tvar_name = node.targets[0].id
    for kw in node.value.keywords:
        if kw.arg == "bound":
            bound_spec = normalize_pyi_type(kw.value, typevars=typevars) or ("any",)
            return tvar_name, ("tvar_bound", bound_spec)
    if len(node.value.args) > 1:
        constraints = [
            m
            for m in (normalize_pyi_type(arg, typevars=typevars) for arg in node.value.args[1:])
            if m is not None
        ]
        if constraints:
            return tvar_name, ("tvar_bound", _normalize_union_members(constraints))
    return tvar_name, ("tvar_unbounded",)


def normalize_pyi_type(
    node: ast.expr | None,
    *,
    typevars: dict[str, TypeSpec] | None = None,
) -> TypeSpec | None:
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
            return normalize_pyi_type(parsed, typevars=typevars)
        return ("any",)
    if isinstance(node, ast.Name):
        if typevars and node.id in typevars:
            return typevars[node.id]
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
                t = normalize_pyi_type(expr, typevars=typevars)
                if t is not None:
                    members.append(t)

        collect(node)
        return _normalize_union_members(members)
    if isinstance(node, ast.Subscript):
        base = node.value
        base_name = base.attr if isinstance(base, ast.Attribute) else (base.id if isinstance(base, ast.Name) else "")
        slc = node.slice
        if base_name == "Optional":
            inner = normalize_pyi_type(slc, typevars=typevars)
            return ("opt", inner) if inner is not None else ("any",)
        if base_name == "Union" and isinstance(slc, ast.Tuple):
            members = [
                m
                for m in (normalize_pyi_type(e, typevars=typevars) for e in slc.elts)
                if m is not None
            ]
            return _normalize_union_members(members)
        if base_name == "PathLike":
            inner = normalize_pyi_type(slc, typevars=typevars)
            return ("pathlike", inner) if inner is not None else ("pathlike", ("any",))
        if base_name in ("list", "Sequence"):
            inner = normalize_pyi_type(slc, typevars=typevars)
            return ("list", inner) if inner is not None else ("list", ("any",))
        if base_name == "dict" and isinstance(slc, ast.Tuple) and len(slc.elts) == 2:
            kt = normalize_pyi_type(slc.elts[0], typevars=typevars) or ("any",)
            vt = normalize_pyi_type(slc.elts[1], typevars=typevars) or ("any",)
            return ("dict", kt, vt)
        if base_name == "Mapping" and isinstance(slc, ast.Tuple) and len(slc.elts) == 2:
            kt = normalize_pyi_type(slc.elts[0], typevars=typevars) or ("any",)
            vt = normalize_pyi_type(slc.elts[1], typevars=typevars) or ("any",)
            return ("mapping", kt, vt)
        if base_name == "tuple":
            if isinstance(slc, ast.Tuple):
                return (
                    "tuple",
                    tuple(normalize_pyi_type(e, typevars=typevars) or ("any",) for e in slc.elts),
                )
            return ("tuple", (normalize_pyi_type(slc, typevars=typevars) or ("any",),))
        if base_name == "NDArray":
            if isinstance(slc, ast.Attribute):
                return ("ndarray", slc.attr)
            if isinstance(slc, ast.Name):
                return ("ndarray", slc.id)
        return ("any",)
    return ("any",)


def parse_pyi_args(
    args: ast.arguments,
    kind: str,
    *,
    typevars: dict[str, TypeSpec] | None = None,
) -> tuple[ParamSpec, ...]:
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
                type_spec=normalize_pyi_type(arg.annotation, typevars=typevars),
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
                type_spec=normalize_pyi_type(arg.annotation, typevars=typevars),
            )
        )
    if args.vararg is not None:
        params.append(
            ParamSpec(
                name=args.vararg.arg,
                kind="var_pos",
                has_default=False,
                type_spec=normalize_pyi_type(args.vararg.annotation, typevars=typevars),
            )
        )
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        params.append(
            ParamSpec(
                name=arg.arg,
                kind="kw_only",
                has_default=default is not None,
                type_spec=normalize_pyi_type(arg.annotation, typevars=typevars),
            )
        )
    if args.kwarg is not None:
        params.append(
            ParamSpec(
                name=args.kwarg.arg,
                kind="var_kw",
                has_default=False,
                type_spec=normalize_pyi_type(args.kwarg.annotation, typevars=typevars),
            )
        )
    return tuple(params)


def parse_pyi_module(pyi_path: Path) -> ModuleSurface:
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"), filename=str(pyi_path))
    surface = ModuleSurface()
    typevars: dict[str, TypeSpec] = {}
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
                if any(d.endswith((".setter", ".deleter")) for d in decorators):
                    continue
                is_async = isinstance(item, ast.AsyncFunctionDef)
                is_overload = any(d == "overload" or d.endswith(".overload") for d in decorators)
                ret_spec = normalize_pyi_type(item.returns, typevars=typevars)
                if "property" in decorators:
                    spec = CallableSpec(
                        name=item.name,
                        kind="property",
                        return_type=ret_spec,
                        is_async=is_async,
                        is_overload=is_overload,
                    )
                elif "staticmethod" in decorators:
                    spec = CallableSpec(
                        name=item.name,
                        kind="staticmethod",
                        params=parse_pyi_args(item.args, "staticmethod", typevars=typevars),
                        return_type=ret_spec,
                        is_async=is_async,
                        is_overload=is_overload,
                    )
                elif "classmethod" in decorators:
                    spec = CallableSpec(
                        name=item.name,
                        kind="classmethod",
                        params=parse_pyi_args(item.args, "classmethod", typevars=typevars),
                        return_type=ret_spec,
                        is_async=is_async,
                        is_overload=is_overload,
                    )
                else:
                    spec = CallableSpec(
                        name=item.name,
                        kind="method",
                        params=parse_pyi_args(item.args, "method", typevars=typevars),
                        return_type=ret_spec,
                        is_async=is_async,
                        is_overload=is_overload,
                    )
                cls_spec.members.setdefault(item.name, []).append(spec)
            surface.classes[node.name] = cls_spec
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = {
                dec.id if isinstance(dec, ast.Name) else ast.unparse(dec)
                for dec in node.decorator_list
            }
            is_async = isinstance(node, ast.AsyncFunctionDef)
            is_overload = any(d == "overload" or d.endswith(".overload") for d in decorators)
            surface.functions.setdefault(node.name, []).append(
                CallableSpec(
                    name=node.name,
                    kind="function",
                    params=parse_pyi_args(node.args, "function", typevars=typevars),
                    return_type=normalize_pyi_type(node.returns, typevars=typevars),
                    is_async=is_async,
                    is_overload=is_overload,
                )
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            surface.constants.add(node.target.id)
        elif isinstance(node, ast.Assign):
            tvar = _extract_typevar(node, typevars)
            if tvar is not None:
                typevars[tvar[0]] = tvar[1]
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    surface.constants.add(target.id)
    return surface


_PYI_PATH_INPUT: TypeSpec = ("union", frozenset({("prim", "str"), ("pathlike", ("prim", "str"))}))


def format_type(spec: TypeSpec | None, *, is_return: bool = False) -> str:
    if spec is None:
        return "<missing>"
    tag = spec[0]
    if tag == "prim":
        return spec[1]
    if tag == "path":
        return "Path" if is_return else "str | os.PathLike[str]"
    if tag == "pathlike":
        return f"os.PathLike[{format_type(spec[1])}]"
    if tag == "any":
        return "Any"
    if tag == "dict_any":
        return "dict"
    if tag == "opt":
        return f"{format_type(spec[1], is_return=is_return)} | None"
    if tag == "list":
        return f"list[{format_type(spec[1], is_return=is_return)}]"
    if tag == "dict":
        return (
            f"dict[{format_type(spec[1], is_return=is_return)}, "
            f"{format_type(spec[2], is_return=is_return)}]"
        )
    if tag == "mapping":
        return (
            f"Mapping[{format_type(spec[1], is_return=is_return)}, "
            f"{format_type(spec[2], is_return=is_return)}]"
        )
    if tag == "tvar_bound":
        return f"TypeVar(bound={format_type(spec[1], is_return=is_return)})"
    if tag == "tvar_unbounded":
        return "TypeVar(<unbounded>)"
    if tag == "tuple":
        return "tuple[" + ", ".join(format_type(e, is_return=is_return) for e in spec[1]) + "]"
    if tag == "ndarray":
        return f"NDArray[{spec[1]}]"
    if tag == "class":
        return spec[1]
    if tag == "union":
        return " | ".join(sorted(format_type(m, is_return=is_return) for m in spec[1]))
    return str(spec)


def types_compatible(
    rs_t: TypeSpec | None,
    pyi_t: TypeSpec | None,
    *,
    is_return: bool = False,
) -> bool:
    if rs_t is None or rs_t == ("any",):
        return True
    if pyi_t is None:
        return False
    if not is_return and pyi_t[0] == "tvar_bound":
        return types_compatible(rs_t, pyi_t[1], is_return=False)
    if rs_t == ("path",):
        if is_return:
            return pyi_t == ("class", "Path")
        return pyi_t == _PYI_PATH_INPUT
    if rs_t == ("dict_any",):
        return pyi_t == ("dict_any",) or pyi_t[0] == "dict"
    if rs_t[0] != pyi_t[0]:
        return False
    if rs_t[0] in ("opt", "list"):
        return types_compatible(rs_t[1], pyi_t[1], is_return=is_return)
    if rs_t[0] == "dict":
        return types_compatible(rs_t[1], pyi_t[1], is_return=is_return) and types_compatible(
            rs_t[2], pyi_t[2], is_return=is_return
        )
    if rs_t[0] == "tuple":
        return len(rs_t[1]) == len(pyi_t[1]) and all(
            types_compatible(a, b, is_return=is_return) for a, b in zip(rs_t[1], pyi_t[1])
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
    if rs_spec.is_async != pyi_spec.is_async:
        errors.append(
            f"{scope}: async mismatch "
            f"(Rust={'async' if rs_spec.is_async else 'sync'} {rs_spec.kind}, "
            f"pyi={'async' if pyi_spec.is_async else 'sync'} {pyi_spec.kind})"
        )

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
                if not types_compatible(rp.type_spec, pp.type_spec, is_return=False):
                    errors.append(
                        f"{scope}: parameter `{rp.name}` type drift "
                        f"(Rust={format_type(rp.type_spec, is_return=False)}, "
                        f"pyi={format_type(pp.type_spec, is_return=False)})"
                    )

    if not scope.endswith(".__init__") and not types_compatible(
        rs_spec.return_type, pyi_spec.return_type, is_return=True
    ):
        errors.append(
            f"{scope}: return type drift "
            f"(Rust={format_type(rs_spec.return_type, is_return=True)}, "
            f"pyi={format_type(pyi_spec.return_type, is_return=True)})"
        )
    return errors


def compare_callable_variants(
    scope: str,
    rs_specs: list[CallableSpec],
    pyi_specs: list[CallableSpec],
) -> list[str]:
    errors: list[str] = []
    rs_spec = rs_specs[0]
    if len(pyi_specs) == 1:
        if pyi_specs[0].is_overload:
            errors.append(
                f"{scope}: single @overload declaration in .pyi without companion overloads"
            )
        errors.extend(compare_callables(scope, rs_spec, pyi_specs[0]))
        return errors
    if not all(spec.is_overload for spec in pyi_specs):
        errors.append(
            f"{scope}: duplicate declarations in .pyi (all variants must be decorated with @overload)"
        )
    for idx, pyi_spec in enumerate(pyi_specs, 1):
        errors.extend(compare_callables(f"{scope} (overload #{idx})", rs_spec, pyi_spec))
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
            compare_callable_variants(shared_fn, rs.functions[shared_fn], pyi.functions[shared_fn])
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
                compare_callable_variants(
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
