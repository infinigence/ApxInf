"""Exercise the KDA handoff and the evaluator's promotion gates."""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import apxeval


def put(path, value):
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def task(tmp_path, monkeypatch):
    guidance = put(tmp_path / "guidance.json", {
        "schema_version": 1,
        "run": {"id": "example", "model": "fixture", "precision": "bf16", "arch": "sm_110a"},
        "candidates": [
            {"id": "smaller", "label": "Small group", "gap_ms": 0.5},
            {"id": "gemm", "label": "GEMM", "gap_ms": 100},
        ],
    })
    bench = tmp_path / "bench.py"
    bench.write_text("""
import json
import os
import sys

state = os.environ["VARIANT"]
print(json.dumps({
    "scope": "other" if state == "mismatch" else "request",
    "ok": state != "broken",
    "error": 0.01 if state == "inaccurate" else 0,
    "p50": 9 if state in ("faster", "tail") else 10,
    "p95": 14 if state == "tail" else 11,
}))
sys.exit(1 if state == "broken" else 0)
""")
    executable = str(Path(sys.executable).resolve())
    batch = tmp_path / "batch.json"
    contract = tmp_path / "task"

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["apxeval", *map(str, args)])
        return apxeval.main()

    def build(variant):
        recipe = put(tmp_path / "recipe.json", {
            "schema_version": 1, "workload": "request", "numerical_requirement": "L2 <= 0.001",
            "cwd": str(tmp_path), "benchmark_args": [str(bench)],
            "baseline": {"id": "base", "executable": executable, "env": {"VARIANT": "base"}},
            "candidate": {"id": variant, "executable": executable, "env": {"VARIANT": variant}},
            "fields": {"p50": "p50", "p95": "p95", "correctness": "ok"},
            "identity": {"scope": "request"}, "max_errors": {"error": 0.001},
            "frozen_files": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                             for path in (executable, bench)},
            "policy": {"baseline_p50_ms": 10, "min_improvement_ms": 0.5,
                       "max_p95_regression_ms": 0.25, "timeout_s": 5,
                       "budget_s": 10, "pairs": 6},
        })
        assert run("plan", "--guidance", guidance, "--out", batch) is None
        assert run("contract", "--batch", batch, "--recipe", recipe,
                   "--approach", "Update GEMM", "--expected-ms", 1,
                   "--out", contract) is None
        return contract / "contract.json"

    return build, run, bench


@pytest.mark.parametrize("variant, code, reason", [
    ("faster", 0, "passed"),
    ("base", 1, "performance"),
    ("tail", 1, "performance"),
    ("broken", 1, "candidate_correctness"),
    ("inaccurate", 1, "candidate_correctness"),
    ("mismatch", 2, "candidate workload mismatch at scope"),
])
def test_confirm(task, tmp_path, variant, code, reason):
    build, run, _ = task
    contract = build(variant)
    out = tmp_path / "result"
    assert run("confirm", "--contract", contract, "--out", out) == code
    result = apxeval.read(out / "decision.json")
    assert result["operator"] == "gemm"
    assert result["reason"] == reason
    if code == 0:
        assert result["next_baseline"]["id"] == variant
        assert result["looks"][0]["p50_improvement_ms"] == 1
        assert result["looks"][0]["p_value"] == 1 / 64
        assert result["pairs"][1]["order"] == ["candidate", "baseline"]
        assert (out / "02-candidate/command.json").is_file()
    else:
        assert "next_baseline" not in result


def test_changed_baseline_inputs_fail_before_measurement(task, tmp_path):
    build, run, bench = task
    contract = build("faster")
    bench.write_text("raise AssertionError('must not reach the benchmark')")
    result = tmp_path / "result"
    assert run("confirm", "--contract", contract, "--out", result) == 2
    assert not result.exists()


def test_second_look_uses_split_alpha():
    policy = {"min_improvement_ms": 0.5, "max_p95_regression_ms": 0.1,
              "extra_pairs": 8}
    faster = ({"p50": 10, "p95": 11}, {"p50": 9, "p95": 11})
    equal = ({"p50": 10, "p95": 11}, {"p50": 10, "p95": 11})
    first = apxeval.summarize([faster] * 7 + [equal], policy)
    second = apxeval.summarize([faster] * 15 + [equal], policy)
    assert first["alpha"] == second["alpha"] == 0.0125
    assert first["p_value"] <= 0.2 and first["passed"] is False
    assert second["passed"] is True


def test_refresh_imports_the_promoted_workload(task, tmp_path):
    build, run, _ = task
    contract = build("faster")
    out = tmp_path / "result"
    assert run("confirm", "--contract", contract, "--out", out) == 0
    capture = tmp_path / "capture.sqlite"
    with sqlite3.connect(capture) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (1,'kernel(double)'), (2,'kernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start INTEGER, end INTEGER, demangledName INTEGER, shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
                graphId INTEGER, graphNodeId INTEGER, streamId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (100,150,1,2,1,1,1,32,1,1,0,0,2,31,7);
        """)
    refresh = tmp_path / "refresh"
    assert run("refresh", "--contract", contract, "--decision", out / "decision.json",
               "--nsys", capture, "--graph-id", 2, "--start-ns", 100, "--end-ns", 150,
               "--out", refresh) == 0
    timing = apxeval.read(refresh / "timing.json")
    assert timing["run"]["e2e_ms"] == 9
    assert timing["run"]["revision"].startswith("faster ")
    assert len(timing["activities"]) == 1
