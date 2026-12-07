"""Verify the run contract, baseline transitions, and shared board lock."""

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/apxoptimize.py"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("APXOPTIMIZE_LOCK_DIR", str(tmp_path))
    folder = tmp_path / "run"
    fixture = tmp_path / "benchmark.py"
    fixture.write_text("""
import json
import os
from pathlib import Path
import sys

variant = os.environ["VARIANT"]
p50 = {"initial": 10, "fast": 8, "intermediate": 9}[variant]
reference = Path(sys.argv[1]).read_text()
print(json.dumps({"scope": "decode", "correct": reference == "reference", "p50": p50, "p95": p50 + 1}))
""")
    reference = tmp_path / "reference"
    reference.write_text("reference")
    binary = str(Path(sys.executable).resolve())
    config = tmp_path / "workload.json"
    config.write_text(json.dumps({
        "schema_version": 1, "model": "fixture", "arch": "sm110", "board": "thor3",
        "repo": str(ROOT), "revision": "HEAD", "wall_budget_s": 60, "max_attempts": 2,
        "workload": "decode", "cwd": str(tmp_path), "benchmark_args": [str(fixture), str(reference)],
        "numerical_requirement": "reference equality",
        "fields": {"p50": "p50", "p95": "p95", "correctness": "correct"},
        "identity": {"scope": "decode"}, "inputs": [str(fixture)], "reference": str(reference),
        "baseline": {"id": "initial", "executable": binary, "env": {"VARIANT": "initial"}},
        "evaluation": {"timeout_s": 5, "budget_s": 10, "pairs": 6,
                       "min_improvement_ms": 0.5, "max_p95_regression_ms": 0},
    }))

    def command(action, *args, workdir=folder):
        return [sys.executable, str(CLI), action, "--run", str(workdir), *map(str, args)]

    def call(*args, **kwargs):
        return subprocess.run(command(*args, **kwargs), capture_output=True, text=True, timeout=15)

    def candidate(name):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps({"id": name, "executable": binary, "env": {"VARIANT": name}}))
        return ("evaluate", "--candidate", path, "--revision", "HEAD", "--approach", name, "--expected-ms", 1)

    return call, command, candidate, config, folder, reference


def test_resume_uses_promoted_baseline_and_frozen_reference(run):
    call, _, candidate, config, folder, reference = run
    assert call("init", "--config", config).returncode == 0
    assert call("baseline").returncode == 0
    assert call(*candidate("fast")).returncode == 0
    result = call(*candidate("intermediate"))
    assert result.returncode == 1, result.stderr
    state = json.loads(call("status").stdout)
    assert state["initial_measurement"]["p50"] == 10
    assert state["baseline"]["p50"] == 8
    assert state["baseline"]["variant"]["id"] == "fast"
    assert state["status"] == "attempt_limit"
    decision = json.loads(Path(state["attempts"][1]["decision"]).read_text())
    assert decision["baseline"] == "fast"
    assert call(*candidate("intermediate")).returncode == 3
    assert str(reference) in json.loads((folder / "run.json").read_text())["inputs"]


def test_changed_reference_blocks_evaluation(run):
    call, _, candidate, config, _, reference = run
    assert call("init", "--config", config).returncode == 0
    assert call("baseline").returncode == 0
    reference.write_text("different")
    result = call(*candidate("fast"))
    assert result.returncode == 2
    state = json.loads(call("status").stdout)
    assert state["status"] == "blocked"
    assert state["baseline"]["variant"]["id"] == "initial"
    assert str(reference) in state["reason"]


def test_board_lock_wait_counts_against_run_budget(run):
    call, command, _, config, folder, _ = run
    assert call("init", "--config", config).returncode == 0
    workload = json.loads(config.read_text())
    workload["wall_budget_s"] = 2
    config.write_text(json.dumps(workload))
    second = folder.with_name("second")
    signal = folder / "held"
    board_command = [sys.executable, "-c",
                     "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(5)",
                     str(signal)]
    with subprocess.Popen(command("board-exec", "--", *board_command)) as holder:
        deadline = time.monotonic() + 2
        while not signal.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert signal.exists()
        assert call("init", "--config", config, workdir=second).returncode == 0
        result = call("baseline", workdir=second)
        assert result.returncode == 3, result.stderr
        state = json.loads(call("status", workdir=second).stdout)
        assert state["status"] == "budget_exhausted"
        assert state["baseline"] is None


def test_interrupted_attempt_preserves_confirmed_baseline(run):
    call, _, candidate, config, folder, _ = run
    assert call("init", "--config", config).returncode == 0
    assert call("baseline").returncode == 0
    path = folder / "state.json"
    state = json.loads(path.read_text())
    state.update(active={"operation": "evaluate"}, status="running")
    state["attempts"].append({"status": "running", "candidate": "interrupted"})
    path.write_text(json.dumps(state))

    resumed = json.loads(call("status").stdout)
    assert resumed["status"] == "blocked"
    assert resumed["attempts"][0]["status"] == "blocked"
    assert resumed["remaining_attempts"] == 1
    assert call(*candidate("fast")).returncode == 0
    done = json.loads(call("status").stdout)
    assert done["baseline"]["variant"]["id"] == "fast"
    assert [attempt["status"] for attempt in done["attempts"]] == ["blocked", "promoted"]


@pytest.mark.parametrize(("pattern", "calls"), [
    ("producer_consumer", ["producer", "consumer"]),
    ("computation_reuse", ["repeated encoder"]),
    ("dead_computation", ["unused projection"]),
])
def test_graph_evidence_keeps_probe_and_variants_in_contract(run, pattern, calls):
    import hashlib

    call, _, candidate, config, folder, _ = run
    assert call("init", "--config", config).returncode == 0
    assert call("baseline").returncode == 0
    baseline = json.loads(call("status").stdout)["baseline"]
    trace = folder / "trace.txt"
    trace.write_text("fixture trace")
    probe = folder / "probe.json"
    evidence = {
        "baseline_id": "initial", "baseline_sha256": baseline["sha256"],
        "candidate_id": "fast", "candidate_sha256": baseline["sha256"],
        "baseline_env": {"VARIANT": "initial"}, "candidate_env": {"VARIANT": "fast"},
    }

    def reference(path):
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    proposal = folder / "fusion.json"
    document = {
        **evidence, "schema_version": 1, "pattern": pattern,
        "baseline_revision": baseline["revision"],
        "trace": reference(trace),
        **dict.fromkeys(("phase", "boundary", "external_uses", "numerics", "state",
                         "capture", "expected_savings", "added_costs"), "fixture"),
    }

    def submit(correct, replaced_calls=calls, **overrides):
        probe.write_text(json.dumps({**evidence, "correct": correct, "case_count": 2, **overrides}))
        proposal.write_text(json.dumps({
            **document, "replaced_calls": replaced_calls, "probe": reference(probe),
        }))
        return call(*candidate("fast"), "--fusion", proposal)

    assert submit(False).returncode == 2
    assert submit(True, candidate_env={"VARIANT": "intermediate"}).returncode == 2
    assert submit(True, replaced_calls=calls[:-1]).returncode == 2
    assert json.loads(call("status").stdout)["attempts"] == []
    assert submit(True).returncode == 0
    recipe = json.loads((folder / "attempt-001/recipe.json").read_text())
    for artifact in (proposal, probe, trace):
        assert recipe["frozen_files"][str(artifact)] == reference(artifact)["sha256"]
