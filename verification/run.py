#!/usr/bin/env python3
"""Unified entrypoint for ApxInf Verification checks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_CATEGORIES = ("static", "self-tests", "python", "rust")


@dataclass(frozen=True)
class Check:
    name: str
    category: str
    cmd: tuple[str, ...]
    pythonpath: bool = False
    pyo3_abi_compat: bool = False


def _python_env(base: dict[str, str], *, pythonpath: bool, pyo3_abi_compat: bool) -> dict[str, str]:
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
    return env


def checks() -> list[Check]:
    py = sys.executable
    return [
        Check(
            name="repo-contracts",
            category="static",
            cmd=(py, str(REPO_ROOT / "verification/checks/repo_contracts.py")),
        ),
        Check(
            name="cuda-new-architecture",
            category="static",
            cmd=(py, str(REPO_ROOT / "scripts/check_cuda_new_architecture.py")),
        ),
        Check(
            name="model-family-boundaries",
            category="static",
            cmd=("bash", str(REPO_ROOT / "scripts/check_model_family_boundaries.sh")),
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
            name="root-python-tests",
            category="python",
            cmd=(
                py,
                "-m",
                "pytest",
                "-q",
                "tests/test_calibrate_pi05.py",
                "tests/test_calibrate_pi0fast.py",
                "tests/test_calibration_framework.py",
                "tests/test_eval_libero_norm_stats.py",
                "tests/test_libero_observation.py",
                "tests/test_validate_pi05_calibration.py",
                "tests/test_pi05_openpi_websocket.py",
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
            name="rust-public-entry-contracts",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-model", "--test", "public_entry_contracts"),
        ),
        Check(
            name="rust-model-family-boundaries",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-model", "--test", "model_family_boundaries"),
        ),
        Check(
            name="rust-cpu-pi05",
            category="rust",
            cmd=("cargo", "test", "--locked", "-p", "apxinf-model", "--test", "cpu_pi05"),
        ),
        Check(
            name="rust-cuda-new-tests-check",
            category="rust",
            cmd=("cargo", "check", "--locked", "-p", "apxinf-cuda-new", "--tests"),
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
            ),
        ),
        Check(
            name="rust-apxinf-py-check",
            category="rust",
            cmd=("cargo", "check", "--locked", "-p", "apxinf-py"),
            pyo3_abi_compat=True,
        ),
    ]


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
