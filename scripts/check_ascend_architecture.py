#!/usr/bin/env python3
"""Check Ascend module, chip and operator directory ownership."""
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "crates"
ASCEND = CRATES / "apxinf-ascend"
PI05 = CRATES / "apxinf-model/src/ascend_pi05"
CHIPS = {"910", "950"}
NATIVE_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
# Existing composed operators call these explicit, same-chip interfaces.
COMPOSITION = {
    "attention": {"gemm", "fusions"},
    "gemm": {"shape_ops", "fusions"},
    "norm": {"gemm", "fusions"},
    "rope": {"attention", "fusions", "gemm"},
    "pointwise": {"fusions"},
    "fusions": {"attention", "gemm", "norm", "pointwise", "rope", "shape_ops"},
}


def rust_source(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def check_native_sources(rust_ops):
    failures = []
    sources = [path for path in ASCEND.rglob("*") if path.suffix in NATIVE_EXTENSIONS]
    private_headers = {path.name for path in sources if path.suffix.startswith(".h")}
    for path in sources:
        if not path.is_relative_to(rust_ops):
            failures.append(f"{path.relative_to(ROOT)}: native source belongs in an operator directory")
            continue
        rel = path.relative_to(rust_ops)
        if (len(rel.parts) < 4 or rel.parts[0] not in {f"npu{chip}" for chip in CHIPS}
                or rel.parts[2] != "native" or not (rust_ops / rel.parts[0] / rel.parts[1] / "mod.rs").is_file()):
            failures.append(f"{path.relative_to(ROOT)}: expected npu<chip>/<category>/native/")
            continue
        for include in re.findall(r'^\s*#\s*include\s*["<]([^">]+)[">]', path.read_text(), flags=re.M):
            header = Path(include)
            if (header.is_absolute() or ".." in header.parts
                    or (header.name in private_headers and not (path.parent / header).is_file())):
                failures.append(f"{path.relative_to(ROOT)}: nonlocal native include {include}")

    for chip in sorted(CHIPS):
        provider = rust_ops / f"npu{chip}"
        for path in provider.rglob("*"):
            if path.name != "CMakeLists.txt" and path.suffix != ".cmake":
                continue
            code = re.sub(r"#[^\n]*", "", path.read_text())
            if re.search(r'\.\./|\bnpu(?!' + chip + r'\b)\d+/', code):
                failures.append(f"{path.relative_to(ROOT)}: CMake path escapes its chip")
            for name in re.findall(r'[^\s"()]+\.(?:c|cc|cpp|cxx)(?=[\s")]|$)', code):
                source = Path(name.removeprefix("${CMAKE_CURRENT_LIST_DIR}/"))
                if (source.is_absolute() or len(source.parts) < 3 or source.parts[1] != "native"
                        or not (provider / source).is_file()):
                    failures.append(f"{path.relative_to(ROOT)}: CMake source must be chip-local: {name}")
    return failures


def check_pi05():
    failures = []
    selector = PI05 / "model/blocks/mod.rs"
    manifest = PI05.parents[1] / "Cargo.toml"
    features = tomllib.loads(manifest.read_text())["features"]
    for feature, provider in {
        "ascend-910b-selective-int8": "910b-selective-int8",
        "ascend-910b-bf16": "910b-bf16",
        "ascend-950-bf16": "950-bf16",
    }.items():
        if set(features.get(feature, ())) != {"ascend-runtime", f"apxinf-ascend/{provider}"}:
            failures.append(f"{manifest.relative_to(ROOT)}: {feature} must select its own Ascend provider")
    implementations = {
        "selective_int8_910b/mod.rs": 'feature="ascend-910b-selective-int8"',
        "bf16_910b/mod.rs": 'feature="ascend-910b-bf16"',
        "bf16_950/mod.rs": 'feature="ascend-950-bf16"',
    }
    if "ascend" in features or (selector.parent / "bf16_cann.rs").exists():
        failures.append("PI0.5 Ascend requires a dedicated build and blocks directory")
    selector_code = rust_source(selector)
    declarations = re.findall(
        r'#\[cfg\((.*?)\)\]\s*#\[path\s*=\s*"([^"]+)"\]\s*pub\(super\)\s+mod\s+bf16\s*;',
        selector_code, flags=re.S,
    )
    if (len(declarations) != len(implementations)
            or len(re.findall(r"\bmod\s+\w+\s*;", selector_code)) != len(implementations)
            or len(re.findall(r"#\s*\[\s*path\b", selector_code)) != len(implementations)
            or {path: re.sub(r"\s+", "", cfg) for cfg, path in declarations} != implementations):
        failures.append(f"{selector.relative_to(ROOT)}: select exactly one private blocks implementation per build")

    for path in PI05.rglob("*.rs"):
        rel = path.relative_to(PI05)
        code = rust_source(path)
        # Check qualified calls, grouped imports, visibility and source inclusion,
        # including code gated out of the current build.
        is_backend = rel == Path("backend.rs")
        if not is_backend and re.search(r"\bapxinf_ascend\w*\b", code):
            failures.append(f"{path.relative_to(ROOT)}: access Ascend through backend.rs")
        if is_backend and re.search(r"\bapxinf_ascend\s*::\s*(?!l3\b)(?:\w+|\{|\*)", code):
            failures.append(f"{path.relative_to(ROOT)}: use only the Ascend L3 interface")

        layer = rel.parts[0]
        if layer not in {"model_runner", "model", "weights"}:
            continue
        in_blocks = rel.parts[:2] == ("model", "blocks")
        forbidden = {
            "model_runner": r"blocks|weights|ops|load|L3Policies|Pi05Model|Bf16Model|Bf16\w*|StepModulation",
            "model": (
                r"model_runner|load|Pi05ModelRunner|Pi05PreparedInference|PinnedReplay|"
                r"CapturedGraph|capture|with_session|prepare_with_session|VlaRequest|InferenceSpec"
            ),
            "weights": r"Pi05Model|ModelVariant|Pi05ModelRunner|Pi05PreparedInference",
        }[layer]
        forbidden_import = layer == "weights" and re.search(
            r"\b(?:model|blocks|model_runner|load)\s*::"
            r"|\buse\s+[^;]*::\s*\{[^;]*\b(?:model|blocks|model_runner|load)\b"
            r"|::\s*(?:model|blocks|model_runner|load)\b",
            code,
        )
        if forbidden_import or re.search(rf"\b(?:{forbidden})\b", code):
            failures.append(f"{path.relative_to(ROOT)}: dependency bypasses the {layer} interface")
        if re.search(r"\buse\s+(?:crate\s*::\s*)?ascend_pi05\s*::\s*\*", code):
            failures.append(f"{path.relative_to(ROOT)}: root wildcard hides dependencies")
        if re.search(r"\binclude\s*!\s*\(", code) or (
            path not in {selector, PI05 / "weights/mod.rs"}
            and re.search(r"#\s*\[\s*path\b", code)
        ):
            failures.append(f"{path.relative_to(ROOT)}: include source through the owning module")
        if layer == "model_runner" or (layer == "model" and not in_blocks):
            if re.search(r'\bfeature\s*=\s*"ascend-', code):
                failures.append(f"{path.relative_to(ROOT)}: hardware selection belongs in construction, blocks or backend")
        if not in_blocks:
            continue
        if path != selector:
            if re.search(r"\b(?:bf16_cann|bf16_950|bf16_910b|selective_int8_910b)\b", code):
                failures.append(f"{path.relative_to(ROOT)}: blocks implementations must be independent")
            # Contracts are in blocks/mod.rs. Backbones may refer to the model
            # module as a Rust visibility scope, but may not call up into it.
            calls = re.sub(r"pub\s*\(\s*in\s+[^)]*\)", "", code)
            if re.search(r"\bmodel\b|\b(?:Pi05Model|ModelVariant|PreparedForward)\b", calls):
                failures.append(f"{path.relative_to(ROOT)}: blocks must not call the parent model")
            if re.search(
                r"\bblocks\s*::|::\s*blocks\b|\buse\s+[^;]*::\s*\{[^;]*\bblocks\b"
                r"|\bsuper\s*::\s*bf16\b"
                r"|\bsuper\s*::\s*super\s*::\s*(?!Blocks\b)",
                calls,
            ):
                failures.append(f"{path.relative_to(ROOT)}: use local helpers and the Blocks contract")
    return failures


def check_walloss():
    failures = []
    family = CRATES / "apxinf-model/src/ascend_walloss"
    for path in family.rglob("*.rs"):
        rel = path.relative_to(family)
        code = rust_source(path)
        if rel == Path("backend.rs"):
            if re.search(r"\bapxinf_ascend\s*::\s*(?!l3\b)(?:\w+|\{|\*)", code):
                failures.append(f"{path.relative_to(ROOT)}: use only Ascend L3")
        elif re.search(r"\bapxinf_ascend\w*\b", code):
            failures.append(f"{path.relative_to(ROOT)}: access Ascend through backend.rs")
        if re.search(
            r"\b(?:crate|super)\s*::\s*(?:\{[^}]*\b)?(?:walloss|ascend_pi05|pi05)\b"
            r"|\bunsafe\s*(?:\{|fn\b|extern\b|impl\b|trait\b)"
            r"|#\s*\[\s*path\b|\binclude!\s*\(",
            code,
        ):
            failures.append(f"{path.relative_to(ROOT)}: use safe operators and local Nano code")
        forbidden = {
            "model_runner": r"blocks|ops|DeviceWeights|GatedDeltaRule|GemmArgs",
            "model": r"model_runner|NanoBf16Runner|NanoBf16Request|CapturedGraph|capture|ExecutionSession",
            "weights": r"model_runner|NanoModel|PreparedForward|NanoBf16Runner|PreparedBlocks",
        }.get(rel.parts[0])
        direct_weights = rel.parts[0] == "model_runner" and re.search(
            r"\bweights\s*::|\buse\s+[^;]*\{[^;]*\bweights\b",
            code,
        )
        if direct_weights or (forbidden and re.search(rf"\b(?:{forbidden})\b", code)):
            failures.append(f"{path.relative_to(ROOT)}: dependency bypasses the {rel.parts[0]} interface")
        if rel.parts[:2] == ("model", "blocks"):
            calls = re.sub(r"pub\s*\(\s*in\s+[^)]*\)", "", code)
            if re.search(r"\b(?:NanoModel|PreparedForward)\b|\bmodel\s*::", calls):
                failures.append(f"{path.relative_to(ROOT)}: blocks must not call the parent model")
    return failures


def check():
    failures = []
    for split_crate in ("apxinf-ascend-ops", "apxinf-ascend-runtime"):
        if (CRATES / split_crate).is_dir():
            failures.append(f"{split_crate}: use modules inside apxinf-ascend")

    manifest = ASCEND / "Cargo.toml"
    data = tomllib.loads(manifest.read_text())
    categories = ("dependencies", "build-dependencies", "dev-dependencies")
    for table in (data, *data.get("target", {}).values()):
        for category in categories:
            for key, value in table.get(category, {}).items():
                spec = value if isinstance(value, dict) else {}
                name = spec.get("package", key)
                if (name.startswith("apxinf-") or spec.get("path")) and name not in {
                    "apxinf-core", "apxinf-cpu",
                }:
                    failures.append(f"{manifest.relative_to(ROOT)}: forbidden dependency {name}")

    runtime = ASCEND / "src" / "runtime"
    rust_ops = ASCEND / "src" / "ops"
    for module, allowed in ((runtime, {"runtime"}), (rust_ops, {"ops", "runtime"})):
        for path in module.rglob("*.rs"):
            code = rust_source(path)
            root_imports = re.findall(r"\bcrate\s*::\s*(\w+|\{)", code)
            if set(root_imports) - allowed or re.search(r"\bapxinf_ascend\s*::", code):
                failures.append(f"{path.relative_to(ROOT)}: {module.name} may use only {sorted(allowed)}")
            depth = len(path.relative_to(module).parts) - (path.name == "mod.rs")
            if any(len(re.findall(r"\bsuper\b", chain)) > depth
                   for chain in re.findall(r"(?:\bsuper\s*::\s*)+", code)):
                failures.append(f"{path.relative_to(ROOT)}: relative path escapes {module.name}; use an explicit path")
            if re.search(r"#\s*\[\s*path\b|\binclude!\s*\(", code):
                failures.append(f"{path.relative_to(ROOT)}: source must stay in {module.name}")

    expected = {f"npu{chip}" for chip in CHIPS}
    found = {path.name for path in rust_ops.iterdir() if path.is_dir()}
    if found != expected:
        failures.append(f"{rust_ops.relative_to(ROOT)}: expected {sorted(expected)}, found {sorted(found)}")
    if (ASCEND / "native").exists():
        failures.append("crates/apxinf-ascend/native: place native sources with their operators")
    failures.extend(check_native_sources(rust_ops))
    for chip in sorted(CHIPS):
        other = next(iter(CHIPS - {chip}))
        provider = rust_ops / f"npu{chip}"
        categories = {p.name for p in provider.iterdir() if p.is_dir()}
        for path in provider.rglob("*.rs"):
            rel = path.relative_to(provider)
            code = rust_source(path)
            if re.search(rf"\bnpu{other}\b|#\s*\[\s*path\b|\binclude!\s*\(", code):
                failures.append(f"{path.relative_to(ROOT)}: provider source escapes its chip")
            if len(rel.parts) == 1:
                if rel.name not in {"mod.rs", "bf16_support.rs"}:
                    failures.append(f"{path.relative_to(ROOT)}: put operators in a category directory")
                continue
            current = rel.parts[0]
            prefixes = r"(?:\b(?:crate::ops::npu\d+|super(?:::super)*)\s*::\s*)"
            for target in re.findall(prefixes + r"(\w+)\s*::", code):
                if target in categories and target != current and target not in COMPOSITION.get(current, set()):
                    failures.append(f"{path.relative_to(ROOT)}: undeclared composition with {target}")
    if PI05.is_dir():
        failures.extend(check_pi05())
    failures.extend(check_walloss())
    return failures


if __name__ == "__main__":
    violations = check()
    if violations:
        sys.exit("\n".join(violations))
    print("Ascend architecture checks passed")
