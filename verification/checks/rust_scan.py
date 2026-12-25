#!/usr/bin/env python3
"""Deterministic Rust lexical scanner, delimiter matcher, and cfg(test) module stripper.

Intentionally contains no heuristic Rust grammar/statement/match-arm parser:
- `crates/apxinf-model*/src/lib.rs` enforces `#![cfg_attr(not(test), deny(unsafe_code))]`
  in `rustc` itself for compiled features.
- Static Python gates strip test-only code strictly from `#[cfg(test)] mod <name> { ... }`
  blocks (and `tests/` / `*_test.rs` files), leaving inline `#[cfg(test)]` statements,
  functions, and match arms visible so rules stay small, sound, and easy to audit.
"""

from __future__ import annotations

import re


_TEST_MOD_RE = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:r#)?[A-Za-z_][A-Za-z0-9_]*\s*\{"
)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


def scan_rust_comment(text: str, i: int) -> int | None:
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


def scan_rust_string_literal(text: str, i: int) -> int | None:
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

    if i > 0 and _is_ident_char(text[i - 1]):
        return None

    prefix_len = 1 if ch == "r" else (2 if ch in ("b", "c") and i + 1 < n and text[i + 1] == "r" else 0)
    if prefix_len:
        j = i + prefix_len
        hashes = 0
        while j < n and text[j] == "#":
            hashes += 1
            j += 1
        if j < n and text[j] == '"':
            j += 1
            closing = "#" * hashes
            while j < n:
                if text[j] == '"' and text[j + 1 : j + 1 + hashes] == closing:
                    return j + 1 + hashes
                j += 1
            return n
        return None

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


def scan_rust_char_literal(text: str, i: int) -> int | None:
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
        if esc in ("n", "r", "t", "\\", "0", "'", '"') and q + 3 < n and text[q + 3] == "'":
            return q + 4
        return None

    if text[q + 1] not in ("'", "\\", "\n", "\r") and q + 2 < n and text[q + 2] == "'":
        return q + 3
    return None


def scan_rust_literal(text: str, i: int) -> int | None:
    """Return index past a Rust string or char literal starting at `i`."""
    str_end = scan_rust_string_literal(text, i)
    return str_end if str_end is not None else scan_rust_char_literal(text, i)


def skip_ws_and_comments(text: str, i: int) -> int:
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        comment_end = scan_rust_comment(text, i)
        if comment_end is not None:
            i = comment_end
            continue
        break
    return i


def strip_rust_comments(text: str) -> str:
    """Replace Rust line and nested block comments with spaces while keeping literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        comment_end = scan_rust_comment(text, i)
        if comment_end is not None:
            out.append("".join("\n" if c == "\n" else " " for c in text[i:comment_end]))
            i = comment_end
            continue
        lit_end = scan_rust_literal(text, i)
        if lit_end is not None:
            out.append(text[i:lit_end])
            i = lit_end
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def strip_rust_strings(text: str) -> str:
    """Replace Rust string and char literals with empty quotes while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        comment_end = scan_rust_comment(text, i)
        if comment_end is not None:
            out.append(text[i:comment_end])
            i = comment_end
            continue
        str_end = scan_rust_string_literal(text, i)
        if str_end is not None:
            out.append('""' + ("\n" * text[i:str_end].count("\n")))
            i = str_end
            continue
        char_end = scan_rust_char_literal(text, i)
        if char_end is not None:
            out.append("''")
            i = char_end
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
        comment_end = scan_rust_comment(text, i)
        if comment_end is not None:
            i = comment_end
            continue
        lit_end = scan_rust_literal(text, i)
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
        comment_end = scan_rust_comment(text, i)
        if comment_end is not None:
            buf.append(text[i:comment_end])
            i = comment_end
            continue
        lit_end = scan_rust_literal(text, i)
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
        elif ch == ">" and not (i > 0 and text[i - 1] == "-") and depth_angle > 0:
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


def eval_cfg_without_test(expr: str) -> bool | None:
    """Evaluate a Rust `cfg(...)` predicate with `test = False` (3-valued Kleene logic).

    Returns `False` ONLY when the block can never be compiled outside `cfg(test)`.
    """
    s = expr.strip()
    if s == "test":
        return False
    m = re.match(r"^(not|all|any)\s*\(", s)
    if m:
        close_idx = find_matching_delim(s, m.end() - 1, "(", ")")
        if close_idx == len(s) - 1:
            op = m.group(1)
            vals = [eval_cfg_without_test(arg) for arg in split_top_level(s[m.end() : close_idx])]
            if op == "not":
                return None if len(vals) != 1 or vals[0] is None else (not vals[0])
            if op == "all":
                return False if any(v is False for v in vals) else (True if all(v is True for v in vals) else None)
            if op == "any":
                return True if any(v is True for v in vals) else (False if all(v is False for v in vals) else None)
    return None


def strip_cfg_test_modules(text: str) -> str:
    """Blank out inline `#[cfg(test)] mod <name> { ... }` blocks (preserving line numbers).

    Only strips `mod <name> { ... }` gated strictly on `test` (such as `#[cfg(test)]` or
    `#[cfg(all(test, feature = "cuda"))]`). `#[cfg(not(test))]`, `#[cfg(any(test, ...))]`,
    and non-`mod` items/statements/match arms are intentionally left intact.
    """
    chars = list(text)
    n = len(text)
    i = 0
    while i < n:
        comment_end = scan_rust_comment(text, i)
        if comment_end is not None:
            i = comment_end
            continue
        lit_end = scan_rust_literal(text, i)
        if lit_end is not None:
            i = lit_end
            continue
        if text[i : i + 2] == "#[":
            attr_end = find_matching_delim(text, i + 1, "[", "]")
            attr = text[i + 2 : attr_end].strip()
            cfg_m = re.match(r"^cfg\s*\(", attr)
            if cfg_m:
                close_paren = find_matching_delim(attr, cfg_m.end() - 1, "(", ")")
                if close_paren == len(attr) - 1 and eval_cfg_without_test(attr[cfg_m.end() : close_paren]) is False:
                    j = skip_ws_and_comments(text, attr_end + 1)
                    while j < n and text[j : j + 2] == "#[":
                        j = skip_ws_and_comments(text, find_matching_delim(text, j + 1, "[", "]") + 1)
                    mod_m = _TEST_MOD_RE.match(text, j)
                    if mod_m:
                        mod_end = find_matching_delim(text, mod_m.end() - 1, "{", "}") + 1
                        for k in range(i, mod_end):
                            if chars[k] != "\n":
                                chars[k] = " "
                        i = mod_end
                        continue
            i = attr_end + 1
            continue
        i += 1
    return "".join(chars)
