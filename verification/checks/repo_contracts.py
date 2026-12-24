#!/usr/bin/env python3
"""Enforce repo-wide verification contracts without requiring a GPU."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import tomllib

CHECKS_DIR = Path(__file__).resolve().parent
if str(CHECKS_DIR) not in sys.path:
    sys.path.insert(0, str(CHECKS_DIR))

from pyo3_pyi_sync import check_sync as check_pyo3_pyi_sync  # noqa: E402
from rust_scan import (  # noqa: E402
    strip_cfg_test_modules,
    strip_rust_comments,
    strip_rust_strings,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_MODEL_DIRS = frozenset({"profiling", "vla"})

ALL_GPU_BACKENDS = frozenset(
    {
        "apxinf-cuda-new",
        "apxinf-hip",
        "apxinf-dcu",
        "apxinf-maca",
        "apxinf-mlx",
        "apxinf-coreml",
    }
)
ALL_BACKENDS = ALL_GPU_BACKENDS | frozenset({"apxinf-cpu"})

ALLOWED_PROD_BACKENDS: dict[str, frozenset[str]] = {
    "apxinf-models-cpu": frozenset({"apxinf-cpu", "apxinf-cuda-new"}),
    "apxinf-models-cuda": frozenset({"apxinf-cuda-new"}),
    "apxinf-models-hip": frozenset({"apxinf-hip"}),
    "apxinf-models-dcu": frozenset({"apxinf-dcu"}),
    "apxinf-models-maca": frozenset({"apxinf-maca"}),
    "apxinf-models-mlx": frozenset({"apxinf-mlx", "apxinf-coreml"}),
}

# Production L1 ActionRunner surface ratchet: keep it strictly narrowed to its
# 4 operational members (+ __repr__). Diagnostics/calibration belong on their
# dedicated internal classes (_ActionDiagnostics / _Calibrator).
ACTION_RUNNER_ALLOWED_MEMBERS = frozenset({"load", "contract", "prepare", "infer", "__repr__"})

# Existing unsafe sites across `crates/apxinf-model*/src` (shrinking allowlist only).
# New entries must not be added; unsafe FFI/platform code belongs in backend crates.
ALLOWED_MODEL_UNSAFE_FILES = frozenset(
    {
        "apxinf-models-cuda/src/accelerator.rs",
        "apxinf-models-dcu/src/dcu_pi05/model_runner/prepare.rs",
        "apxinf-models-hip/src/hip_gr00t/model_runner/prepare.rs",
        "apxinf-models-hip/src/hip_pi05/model_runner/prepare.rs",
        "apxinf-models-maca/src/maca_pi05/runner.rs",
        "apxinf-models-mlx/src/metal_clef/ane.rs",
    }
)


def production_rust_source(path: Path) -> str:
    """Return Rust source with comments, string literals, and `#[cfg(test)] mod` blocks stripped."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    no_comments = strip_rust_comments(raw)
    no_tests = strip_cfg_test_modules(no_comments)
    return strip_rust_strings(no_tests)


def is_test_source(rel_path: str) -> bool:
    parts = rel_path.split("/")
    name = parts[-1]
    return "tests" in parts or name == "tests.rs" or name.endswith("_test.rs")


def model_crate_src_dirs(crates_root: Path) -> list[Path]:
    if not crates_root.is_dir():
        return []
    return sorted(
        entry / "src"
        for entry in crates_root.iterdir()
        if entry.is_dir()
        and (
            entry.name == "apxinf-model"
            or entry.name == "apxinf-model-api"
            or entry.name.startswith("apxinf-models-")
        )
        and (entry / "src").is_dir()
    )


def _display_rel(path: Path, crates_root: Path, fallback_root: Path) -> str:
    try:
        return path.relative_to(crates_root).as_posix()
    except ValueError:
        return path.relative_to(fallback_root).as_posix()


def _iter_manifest_deps(manifest: dict[str, object]) -> list[tuple[str, bool, str, object]]:
    """Yield `(section, is_prod, actual_crate_name, spec)` across Cargo.toml dep tables."""
    items: list[tuple[str, bool, str, object]] = []

    def collect(section: str, is_prod: bool, table: object) -> None:
        if not isinstance(table, dict):
            return
        for key, spec in table.items():
            actual = spec.get("package", key) if isinstance(spec, dict) else key
            if isinstance(actual, str):
                items.append((section, is_prod, actual, spec))

    collect("dependencies", True, manifest.get("dependencies"))
    collect("dev-dependencies", False, manifest.get("dev-dependencies"))
    collect("build-dependencies", False, manifest.get("build-dependencies"))

    targets = manifest.get("target")
    if isinstance(targets, dict):
        for target_cfg, target_table in targets.items():
            if not isinstance(target_table, dict):
                continue
            collect(f"target.{target_cfg}.dependencies", True, target_table.get("dependencies"))
            collect(
                f"target.{target_cfg}.dev-dependencies",
                False,
                target_table.get("dev-dependencies"),
            )
            collect(
                f"target.{target_cfg}.build-dependencies",
                False,
                target_table.get("build-dependencies"),
            )
    return items


def _default_enabled_features(manifest: dict[str, object]) -> set[str]:
    features = manifest.get("features")
    if not isinstance(features, dict):
        return set()
    seen: set[str] = set()
    stack = list(features.get("default", [])) if isinstance(features.get("default"), list) else []
    while stack:
        feat = stack.pop()
        if not isinstance(feat, str) or feat in seen:
            continue
        seen.add(feat)
        nested = features.get(feat)
        if isinstance(nested, list):
            stack.extend(nested)
    return seen


def check_model_api_zero_gpu_deps(crates_root: Path) -> list[str]:
    manifest_path = crates_root / "apxinf-model-api/Cargo.toml"
    if not manifest_path.is_file():
        return [f"missing apxinf-model-api manifest: {manifest_path}"]
    try:
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        return [f"invalid TOML in {manifest_path}: {exc}"]

    errors: list[str] = []
    for section, _is_prod, dep_name, _spec in _iter_manifest_deps(manifest):
        if dep_name in ALL_BACKENDS or dep_name == "apxinf-model" or dep_name.startswith("apxinf-models-"):
            errors.append(
                f"apxinf-model-api forbidden dependency `{dep_name}` in [{section}]: "
                "contract crate must have zero backend or model implementation dependencies"
            )
    return errors


def check_backend_model_crate_isolation(crates_root: Path) -> list[str]:
    if not crates_root.is_dir():
        return []
    errors: list[str] = []
    for crate_dir in sorted(crates_root.iterdir()):
        if not crate_dir.is_dir() or not crate_dir.name.startswith("apxinf-models-"):
            continue
        manifest_path = crate_dir / "Cargo.toml"
        if not manifest_path.is_file():
            continue
        try:
            manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"invalid TOML in {manifest_path}: {exc}")
            continue

        crate_name = crate_dir.name
        allowed_prod = ALLOWED_PROD_BACKENDS.get(crate_name)
        allowed_gpu = (
            (allowed_prod & ALL_GPU_BACKENDS)
            if allowed_prod is not None
            else frozenset()
        )
        default_features = _default_enabled_features(manifest)

        for section, is_prod, dep_name, spec in _iter_manifest_deps(manifest):
            if dep_name == "apxinf-model" or dep_name.startswith("apxinf-models-"):
                errors.append(
                    f"{crate_name} forbidden model-crate dependency `{dep_name}` in [{section}]: "
                    "backend model crates must be isolated from `apxinf-model` and sibling model crates"
                )
                continue

            if is_prod:
                if allowed_prod is not None:
                    if dep_name in ALL_BACKENDS and dep_name not in allowed_prod:
                        errors.append(
                            f"{crate_name} forbidden backend dependency `{dep_name}` in [{section}]: "
                            f"allowed prod backends are {sorted(allowed_prod)}"
                        )
                    if crate_name == "apxinf-models-cpu" and dep_name == "apxinf-cuda-new":
                        is_optional = isinstance(spec, dict) and spec.get("optional") is True
                        if not is_optional:
                            errors.append(
                                "apxinf-models-cpu dependency `apxinf-cuda-new` must set `optional = true`"
                            )
                        if default_features & {"cuda", "apxinf-cuda-new", "dep:apxinf-cuda-new"}:
                            errors.append(
                                "apxinf-models-cpu `default` features must not enable `cuda` / `apxinf-cuda-new`"
                            )
                else:
                    if dep_name in ALL_GPU_BACKENDS:
                        errors.append(
                            f"{crate_name} forbidden cross-backend dependency `{dep_name}` in [{section}]: "
                            "partner model crates must not depend on unrelated GPU backend crates"
                        )
            else:
                if dep_name in ALL_GPU_BACKENDS and dep_name not in allowed_gpu:
                    errors.append(
                        f"{crate_name} forbidden cross-GPU dev/build dependency `{dep_name}` in [{section}]"
                    )
    return errors


def check_cross_family_isolation(model_root: Path, crates_root: Path | None = None) -> list[str]:
    if not model_root.is_dir():
        return [f"missing model source directory: {model_root}"]

    base = crates_root if crates_root is not None else model_root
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
            rel = _display_rel(path, base, model_root)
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


def check_model_unsafe_and_ffi(model_root: Path, crates_root: Path | None = None) -> list[str]:
    base = crates_root if crates_root is not None else model_root
    errors: list[str] = []
    for path in sorted(model_root.rglob("*.rs")):
        rel = _display_rel(path, base, model_root)
        if is_test_source(rel):
            continue
        prod = production_rust_source(path)
        reported_ffi: set[int] = set()
        for match in re.finditer(r"::ffi\b", prod):
            line_no = prod[: match.start()].count("\n") + 1
            reported_ffi.add(line_no)
            errors.append(
                f"model-layer FFI bypass in {rel}:{line_no}: keep FFI behind backend crates "
                "(put test-only code in `#[cfg(test)] mod tests { ... }` or `tests/`)"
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
                    f"model-layer FFI import in {rel}:{line_no}: keep FFI behind backend crates "
                    "(put test-only code in `#[cfg(test)] mod tests { ... }` or `tests/`)"
                )
        if rel not in ALLOWED_MODEL_UNSAFE_FILES:
            for match in re.finditer(r"\bunsafe\b", prod):
                line_no = prod[: match.start()].count("\n") + 1
                errors.append(
                    f"forbidden `unsafe` in model layer {rel}:{line_no}: use safe backend abstractions "
                    "(put test-only `unsafe` in `#[cfg(test)] mod tests { ... }` or `tests/`)"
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
    model_roots = model_crate_src_dirs(crates_root)
    rs_path = crates_root / "apxinf-py/src"
    pyi_path = crates_root / "apxinf-py/apxinf_py.pyi"

    errors: list[str] = []
    if not model_roots:
        errors.append(f"no crates/apxinf-model*/src directories found under {crates_root}")
    for model_root in model_roots:
        errors.extend(check_cross_family_isolation(model_root, crates_root))
        errors.extend(check_model_unsafe_and_ffi(model_root, crates_root))
    errors.extend(check_model_api_zero_gpu_deps(crates_root))
    errors.extend(check_backend_model_crate_isolation(crates_root))
    errors.extend(check_no_legacy_copy_from_host(crates_root))

    if not rs_path.exists() or not pyi_path.is_file():
        errors.append(f"missing PyO3/stub files under {crates_root / 'apxinf-py'}")
        pyi_summary = "missing"
    else:
        ok_pyi, pyi_errors, rs_surface = check_pyo3_pyi_sync(rs_path, pyi_path)
        if not ok_pyi:
            errors.extend(f"PyO3/.pyi sync: {err}" for err in pyi_errors)
        action_runner = rs_surface.classes.get("ActionRunner")
        if action_runner is not None:
            extra_members = sorted(set(action_runner.members) - ACTION_RUNNER_ALLOWED_MEMBERS)
            if extra_members:
                errors.append(
                    "ActionRunner surface ratchet exceeded: unexpected member(s) "
                    f"{extra_members}; keep production ActionRunner narrowed to "
                    f"{sorted(ACTION_RUNNER_ALLOWED_MEMBERS)} and place calibration/"
                    "diagnostics on `_Calibrator` or `_ActionDiagnostics`"
                )
        pyi_summary = (
            f"{len(rs_surface.classes)} classes, "
            f"{sum(len(c.members) for c in rs_surface.classes.values())} members"
        )

    total_families = sum(
        1
        for model_root in model_roots
        for d in model_root.iterdir()
        if d.is_dir() and (d / "mod.rs").is_file() and d.name not in SHARED_MODEL_DIRS
    )

    stats = {
        "crates": str(len(model_roots)),
        "families": str(total_families),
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
        f"({stats['families']} isolated model families across {stats['crates']} model crates, "
        f"unsafe allowlist={stats['unsafe_allowlist']}, "
        f"0 legacy copy_from_host across crates/, PyO3={stats['pyo3']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
