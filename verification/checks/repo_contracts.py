#!/usr/bin/env python3
"""Enforce repo-wide verification contracts without requiring a GPU."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

CHECKS_DIR = Path(__file__).resolve().parent
if str(CHECKS_DIR) not in sys.path:
    sys.path.insert(0, str(CHECKS_DIR))

from pyo3_pyi_sync import (  # noqa: E402
    check_sync as check_pyo3_pyi_sync,
    strip_cfg_test_items,
    strip_rust_comments,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_MODEL_DIRS = frozenset({"profiling", "vla"})

# Existing unsafe sites in `crates/apxinf-model/src` (shrinking allowlist only).
# New entries must not be added; unsafe FFI/platform code belongs in backend crates.
ALLOWED_MODEL_UNSAFE_FILES = frozenset(
    {
        "accelerator.rs",
        "dcu_pi05/model_runner/prepare.rs",
        "hip_gr00t/model_runner/prepare.rs",
        "hip_pi05/model_runner/prepare.rs",
        "metal_clef/ane.rs",
    }
)


def strip_rust_strings(text: str) -> str:
    """Replace Rust string literals with empty quotes while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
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
                newlines = text[i:j].count("\n")
                out.append('""' + ("\n" * newlines))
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
            newlines = text[i:j].count("\n")
            out.append('""' + ("\n" * newlines))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def production_rust_source(path: Path) -> str:
    """Return Rust source with comments, string literals, and `#[cfg(test)]` items stripped."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    no_comments = strip_rust_comments(raw)
    no_tests = strip_cfg_test_items(no_comments)
    return strip_rust_strings(no_tests)


def is_test_source(rel_path: str) -> bool:
    parts = rel_path.split("/")
    name = parts[-1]
    return "tests" in parts or name == "tests.rs" or name.endswith("_test.rs")


def check_cross_family_isolation(model_root: Path) -> list[str]:
    if not model_root.is_dir():
        return [f"missing model source directory: {model_root}"]

    families = sorted(
        entry.name
        for entry in model_root.iterdir()
        if entry.is_dir()
        and (entry / "mod.rs").is_file()
        and entry.name not in SHARED_MODEL_DIRS
    )

    errors: list[str] = []
    for family in families:
        others = [other for other in families if other != family]
        if not others:
            continue
        for path in sorted((model_root / family).rglob("*.rs")):
            clean = strip_rust_strings(
                strip_rust_comments(path.read_text(encoding="utf-8", errors="replace"))
            )
            flattened = re.sub(r"\buse\b[^;]*;", lambda m: m.group(0).replace("\n", " "), clean)
            rel = path.relative_to(model_root).as_posix()
            for other in others:
                for match in re.finditer(rf"\bcrate::{re.escape(other)}\b", flattened):
                    line_no = flattened[: match.start()].count("\n") + 1
                    errors.append(
                        f"cross-family reference in {rel}:{line_no}: `crate::{other}` "
                        "(copy locally or extract an explicitly reviewed shared module)"
                    )
                for match in re.finditer(r"\buse\b[^;]*;", flattened):
                    item = match.group(0)
                    if not re.match(r"\s*use\s+(?:crate|super|self)\b", item):
                        continue
                    if re.search(rf"\b{re.escape(other)}\b", item):
                        line_no = flattened[: match.start()].count("\n") + 1
                        errors.append(
                            f"cross-family import in {rel}:{line_no}: `{other}` ({item.strip()})"
                        )
    return errors


def check_model_unsafe_and_ffi(model_root: Path) -> list[str]:
    errors: list[str] = []
    for path in sorted(model_root.rglob("*.rs")):
        rel = path.relative_to(model_root).as_posix()
        if is_test_source(rel):
            continue
        prod = production_rust_source(path)
        reported_ffi: set[int] = set()
        for match in re.finditer(r"::ffi\b", prod):
            line_no = prod[: match.start()].count("\n") + 1
            reported_ffi.add(line_no)
            errors.append(
                f"model-layer FFI bypass in {rel}:{line_no}: keep FFI behind backend crates"
            )
        # Also catch grouped / multi-line imports such as `use backend::{ffi, Context};`.
        for match in re.finditer(r"\buse\b[^;]*;", prod):
            item = match.group(0)
            for inner in re.finditer(r"(?:\buse\s+|::|\{|,)\s*ffi\b", item):
                line_no = prod[: match.start() + inner.end() - 3].count("\n") + 1
                if line_no in reported_ffi:
                    continue
                reported_ffi.add(line_no)
                errors.append(
                    f"model-layer FFI import in {rel}:{line_no}: keep FFI behind backend crates"
                )
        if rel not in ALLOWED_MODEL_UNSAFE_FILES:
            for match in re.finditer(r"\bunsafe\b", prod):
                line_no = prod[: match.start()].count("\n") + 1
                errors.append(
                    f"forbidden `unsafe` in model layer {rel}:{line_no}: use safe backend abstractions"
                )
    return errors


def check_no_legacy_copy_from_host(crates_root: Path) -> list[str]:
    """Forbid defining or calling legacy Stream-0 `copy_from_host` anywhere in `crates/`."""
    if not crates_root.is_dir():
        return [f"missing crates directory: {crates_root}"]
    errors: list[str] = []
    for path in sorted(crates_root.rglob("*.rs")):
        rel = path.relative_to(crates_root).as_posix()
        if "target" in rel.split("/"):
            continue
        clean = strip_rust_strings(
            strip_rust_comments(path.read_text(encoding="utf-8", errors="replace"))
        )
        for match in re.finditer(r"\bfn\s+copy_from_host\s*\(", clean):
            line_no = clean[: match.start()].count("\n") + 1
            errors.append(
                f"legacy default-stream API `fn copy_from_host` defined in crates/{rel}:{line_no}: "
                "use `copy_from_host_on` with an explicit stream or `transfers::to_cuda`"
            )
        for match in re.finditer(r"\.\s*copy_from_host\s*\(", clean):
            line_no = clean[: match.start()].count("\n") + 1
            errors.append(
                f"legacy default-stream `.copy_from_host(` call in crates/{rel}:{line_no}: "
                "use `copy_from_host_on(..., ctx.stream())` or `transfers::to_cuda`"
            )
    return errors


def check_repo(repo_root: Path) -> tuple[bool, list[str], dict[str, str]]:
    crates_root = repo_root / "crates"
    model_root = crates_root / "apxinf-model/src"
    rs_path = crates_root / "apxinf-py/src/lib.rs"
    pyi_path = crates_root / "apxinf-py/apxinf_py.pyi"

    errors: list[str] = []
    errors.extend(check_cross_family_isolation(model_root))
    errors.extend(check_model_unsafe_and_ffi(model_root))
    errors.extend(check_no_legacy_copy_from_host(crates_root))

    if not rs_path.is_file() or not pyi_path.is_file():
        errors.append(f"missing PyO3/stub files under {crates_root / 'apxinf-py'}")
        pyi_summary = "missing"
    else:
        ok_pyi, pyi_errors, rs_surface = check_pyo3_pyi_sync(rs_path, pyi_path)
        if not ok_pyi:
            errors.extend(f"PyO3/.pyi sync: {err}" for err in pyi_errors)
        pyi_summary = (
            f"{len(rs_surface.classes)} classes, "
            f"{sum(len(c.members) for c in rs_surface.classes.values())} members"
        )

    families = (
        [
            d.name
            for d in model_root.iterdir()
            if d.is_dir() and (d / "mod.rs").is_file() and d.name not in SHARED_MODEL_DIRS
        ]
        if model_root.is_dir()
        else []
    )

    stats = {
        "families": str(len(families)),
        "unsafe_allowlist": str(len(ALLOWED_MODEL_UNSAFE_FILES)),
        "pyo3": pyi_summary,
    }
    return len(errors) == 0, errors, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Enforce repository verification contracts.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root path")
    args = parser.parse_args()

    ok, errors, stats = check_repo(args.root.resolve())
    if not ok:
        print("Repository verification contract violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        "Repository verification contracts passed "
        f"({stats['families']} isolated model families, "
        f"unsafe allowlist={stats['unsafe_allowlist']}, "
        f"0 legacy copy_from_host across crates/, PyO3={stats['pyo3']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
