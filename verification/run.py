#!/usr/bin/env python3
"""Unified entrypoint for ApxInf verification checks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_CATEGORIES = ("static", "self-tests", "python", "rust", "audio")


@dataclass(frozen=True)
class Check:
    name: str
    category: str
    cmd: tuple[str, ...]
    pythonpath: bool = False
    pyo3_abi_compat: bool = False
    extra_env: tuple[tuple[str, str], ...] = ()


def _python_env(
    base: dict[str, str],
    *,
    pythonpath: bool,
    pyo3_abi_compat: bool,
    extra_env: tuple[tuple[str, str], ...] = (),
) -> dict[str, str]:
    env = dict(base)
    if pythonpath:
        entries = [str(REPO_ROOT / "python/apxinf"), str(REPO_ROOT)]
        existing = env.get("PYTHONPATH", "")
        if existing:
            entries.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(entries)
    if pyo3_abi_compat and "PYO3_USE_ABI3_FORWARD_COMPATIBILITY" not in env:
        probe = subprocess.run(
            ["python3", "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if probe.returncode == 0:
            parts = probe.stdout.strip().split(".")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                major, minor = int(parts[0]), int(parts[1])
                if (major, minor) >= (3, 13):
                    env["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"
    for key, value in extra_env:
        env.setdefault(key, value)
    return env


def _audio_binary_path() -> Path:
    target_root = Path(os.environ.get("CARGO_TARGET_DIR") or (REPO_ROOT / "target"))
    if not target_root.is_absolute():
        target_root = REPO_ROOT / target_root
    return target_root / "debug" / "apxinf-audio-serve"


def checks() -> list[Check]:
    py = sys.executable
    items: list[Check] = [
        Check(
            name="repo-contracts",
            category="static",
            cmd=(py, str(REPO_ROOT / "verification/checks/repo_contracts.py")),
        ),
        Check(
            name="cuda-new-architecture",
            category="static",
            cmd=(py, str(REPO_ROOT / "verification/checks/cuda_new_architecture.py")),
        ),
        Check(
            name="model-family-boundaries",
            category="static",
            cmd=("bash", str(REPO_ROOT / "verification/checks/model_family_boundaries.sh")),
        ),
        Check(
            name="model-coverage-docs",
            category="static",
            cmd=(py, str(REPO_ROOT / "scripts/generate_model_coverage.py"), "--check"),
        ),
        Check(
            name="verification-self-tests",
            category="self-tests",
            cmd=(
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(REPO_ROOT / "verification/tests"),
                "-p",
                "test_*.py",
                "-v",
            ),
        ),
        Check(
            name="python-apxinf-tests",
            category="python",
            cmd=(py, "-m", "pytest", "-q", "python/apxinf/tests"),
            pythonpath=True,
        ),
        Check(
            name="verification-integration-tests",
            category="python",
            cmd=(
                py,
                "-m",
                "pytest",
                "-q",
                "verification/integration/benchmarks",
                "verification/integration/calibration",
                "verification/integration/eval",
                "verification/integration/serving",
            ),
            pythonpath=True,
        ),
        Check(
            name="skill-session-usage-tests",
            category="python",
            cmd=(
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "skills/finish-work-session/tests",
                "-p",
                "test_*.py",
                "-v",
            ),
        ),
        Check(
            name="pi05-reference-gate-tests",
            category="python",
            cmd=(
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "crates/apxinf-model/tests/pi05_reference",
                "-p",
                "test_gate.py",
                "-v",
            ),
        ),
        Check(
            name="pi05-reference-gate-policy",
            category="python",
            cmd=(py, "crates/apxinf-model/tests/pi05_reference/gate.py"),
        ),
        Check(
            name="rust-fmt-serving",
            category="rust",
            cmd=("cargo", "fmt", "--package", "apxinf-serving", "--", "--check"),
        ),
        Check(
            name="rust-core-and-cpu-libs",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-core", "-p", "apxinf-cpu", "-p", "apxinf-loader", "--lib"),
        ),
        Check(
            name="rust-core-opaque-storage",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-core", "--features", "opaque-storage", "--test", "opaque_storage"),
        ),
        Check(
            name="rust-tokenizer-lib",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-tokenizer", "--no-default-features", "--lib"),
        ),
        Check(
            name="rust-tokenizer-json",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-tokenizer", "--features", "minijinja/json", "--lib"),
        ),
        Check(
            name="rust-serving-contracts",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-serving", "--no-default-features"),
        ),
        Check(
            name="rust-cli-server",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf", "--features", "server", "--no-default-features"),
        ),
        Check(
            name="rust-cli-default-check",
            category="rust",
            cmd=("cargo", "check", "--locked", "-p", "apxinf", "--no-default-features"),
        ),
        Check(
            name="rust-model-api-tests",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-model-api"),
        ),
        Check(
            name="rust-models-cpu-tests",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-models-cpu", "--lib"),
        ),
        Check(
            name="rust-models-cuda-cpu-tests",
            category="rust",
            cmd=(
                "cargo",
                "test",
                "--locked",
                "-p",
                "apxinf-models-cuda",
                "--no-default-features",
                "--lib",
                "--",
                "--skip",
                "pi05::weights::host::tests::synthetic_weights_",
            ),
        ),
        Check(
            name="rust-models-hip-tests",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-models-hip", "--lib"),
        ),
        Check(
            name="rust-models-dcu-check",
            category="rust",
            cmd=("cargo", "check", "--locked", "-p", "apxinf-models-dcu", "--lib", "--tests"),
        ),
        Check(
            name="rust-models-maca-check",
            category="rust",
            cmd=("cargo", "check", "--locked", "-p", "apxinf-models-maca", "--lib", "--tests"),
        ),
        Check(
            name="rust-models-mlx-check",
            category="rust",
            cmd=("cargo", "check", "--locked", "-p", "apxinf-models-mlx", "--lib", "--tests"),
        ),
        Check(
            name="rust-model-lib-fast",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-model", "--no-default-features", "--lib"),
        ),
        Check(
            name="rust-model-integration",
            category="rust",
            cmd=(
                "cargo",
                "test",
                "--locked",
                "-p",
                "apxinf-model",
                "--no-default-features",
                "--test",
                "decision_api_compat",
                "--test",
                "unified_llm_input",
                "--test",
                "public_entry_contracts",
                "--test",
                "direct_backend_construction",
                "--test",
                "model_family_boundaries",
                "--test",
                "cpu_pi05",
                "--test",
                "pi05_reference_gate",
                "--test",
                "qwen3_tts_decode",
            ),
        ),
        Check(
            name="rust-model-vision-build",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-model", "--no-default-features", "--test", "vision_preprocessing", "--no-run"),
        ),
        Check(
            name="rust-model-vision-offline",
            category="rust",
            cmd=("cargo", "test", "--offline", "--locked", "-p", "apxinf-model", "--no-default-features", "--test", "vision_preprocessing"),
        ),
    ]

    if sys.platform != "darwin" or "MLX_ROOT" in os.environ:
        items.extend(
            [
                Check(
                    name="rust-mlx-feature-isolation",
                    category="rust",
                    cmd=("cargo", "check", "--locked", "--features", "mlx"),
                ),
                Check(
                    name="rust-mlx-signpost-isolation",
                    category="rust",
                    cmd=("cargo", "check", "--locked", "--features", "mlx-signpost"),
                ),
                Check(
                    name="rust-models-mlx-native-check",
                    category="rust",
                    cmd=(
                        "cargo",
                        "check",
                        "--locked",
                        "-p",
                        "apxinf-models-mlx",
                        "--features",
                        "native",
                        "--lib",
                        "--tests",
                    ),
                ),
            ]
        )

    items.extend(
        [
            Check(
                name="rust-cuda-new-build-sources",
                category="rust",
                cmd=("cargo", "test", "--locked", "-p", "apxinf-cuda-new", "--test", "build_sources"),
            ),
            Check(
                name="rust-cuda-new-tests-check",
                category="rust",
                cmd=("cargo", "check", "--locked", "-p", "apxinf-cuda-new", "--tests"),
            ),
            Check(
                name="rust-models-cuda-check",
                category="rust",
                cmd=(
                    "cargo",
                    "check",
                    "--locked",
                    "-p",
                    "apxinf-models-cuda",
                    "--features",
                    "cuda",
                    "--lib",
                    "--tests",
                ),
            ),
            Check(
                name="rust-model-cuda-check",
                category="rust",
                cmd=(
                    "cargo",
                    "check",
                    "--locked",
                    "-p",
                    "apxinf-model",
                    "--features",
                    "cuda",
                    "--lib",
                    "--tests",
                    "--example",
                    "pi05_bench",
                    "--example",
                    "pi05_stage_dump",
                    "--example",
                    "gr00t_bench",
                ),
            ),
            Check(
                name="rust-apxinf-py-check",
                category="rust",
                cmd=("cargo", "check", "--locked", "-p", "apxinf-py", "--tests"),
                pyo3_abi_compat=True,
            ),
            Check(
                name="rust-audio-serving",
                category="audio",
                cmd=("cargo", "test", "--locked", "-p", "apxinf-audio-serving"),
            ),
            Check(
                name="rust-audio-serving-build",
                category="audio",
                cmd=("cargo", "build", "--locked", "-p", "apxinf-audio-serving", "--bin", "apxinf-audio-serve"),
            ),
            Check(
                name="audio-serving-e2e",
                category="audio",
                cmd=(
                    py,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "verification/integration/audio_serving",
                    "-p",
                    "test_*.py",
                    "-v",
                ),
                extra_env=(("APXINF_AUDIO_BIN", str(_audio_binary_path())),),
            ),
        ]
    )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ApxInf repository verification checks.")
    parser.add_argument(
        "--only",
        action="append",
        choices=ALL_CATEGORIES,
        help="Optional category filter (repeatable)",
    )
    args = parser.parse_args()

    selected = set(args.only) if args.only else set(ALL_CATEGORIES)
    selected_checks = [check for check in checks() if check.category in selected]

    results: list[tuple[str, str, int, float]] = []
    for idx, check in enumerate(selected_checks, 1):
        print(f"[{idx}/{len(selected_checks)}] ({check.category}) {check.name}: {' '.join(check.cmd)}", flush=True)
        started = time.perf_counter()
        env = _python_env(
            os.environ,
            pythonpath=check.pythonpath,
            pyo3_abi_compat=check.pyo3_abi_compat,
            extra_env=check.extra_env,
        )
        proc = subprocess.run(check.cmd, cwd=REPO_ROOT, env=env, check=False)
        elapsed = time.perf_counter() - started
        results.append((check.category, check.name, proc.returncode, elapsed))
        if proc.returncode != 0:
            print(
                f"\nFAILED at [{idx}/{len(selected_checks)}] {check.name} (exit {proc.returncode})",
                file=sys.stderr,
            )
            break

    print("\nVerification summary:")
    for category, name, code, elapsed in results:
        status = "PASS" if code == 0 else f"FAIL({code})"
        print(f"  - [{category}] {name}: {status} ({elapsed:.2f}s)")

    if any(code != 0 for _, _, code, _ in results):
        return 1
    print(f"All {len(results)} verification checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
