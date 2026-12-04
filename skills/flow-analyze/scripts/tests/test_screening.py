"""P1 acceptance cases through the public offline commands."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_analyze.cli import main  # noqa: E402


def write(path, payload):
    path.write_text(json.dumps(payload))
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(path):
    return {"file": path.name, "sha256": sha(path), "locator": "fixture call records"}


def gemm(m, n, k, calls, **extra):
    return {
        "kind": "gemm", "calls": calls,
        "params": {"m": m, "n": n, "k": k, "dtype_a": "bf16", "dtype_b": "bf16",
                   "dtype_c": "bf16", "precision": "bf16"},
        **extra,
    }


def entry(identifier, selected, kernel_calls, workload, evidence):
    return {
        "id": identifier, "label": identifier, "provider": "fixture-provider",
        "target": f"fixture operator {identifier}", "timing_ids": selected,
        "kernel_calls": kernel_calls, "work": workload, "evidence": evidence,
    }


@pytest.fixture
def run(tmp_path):
    identity = {"id": "decoder-replay", "model": "fixture-decoder", "revision": "r1",
                "workload": "decode batch 1", "precision": "bf16", "arch": "fixture",
                "e2e_ms": 4, "e2e_basis": "fixture wall time"}
    hardware = {
        "arch": "fixture",
        "fields": {
            "memory_bandwidth_bytes_s": {"value": 1e6, "source_kind": "nominal", "source": "fixture"},
            "peak": {"value": 1e8, "source_kind": "nominal", "source": "fixture"},
        },
        "precision_for_roof": {"bf16": "peak"},
    }
    return (
        write(tmp_path / "run.json", identity),
        write(tmp_path / "hardware.json", hardware),
    )


def arguments(run, timing, mapping, entries, **extra):
    run_path, hardware = run
    write(mapping, {"schema_version": 1, "run": json.loads(run_path.read_text()),
                    "timing_sha256": sha(timing), "entries": entries, **extra})
    return ["--timing", str(timing), "--mapping", str(mapping), "--hardware", str(hardware)]


def test_group_gap_and_unresolved_are_stable(tmp_path, run):
    timing = tmp_path / "timing.json"
    families = write(tmp_path / "families.json", [
        {"kernel": "shared_projection", "calls": 3, "ms": 1.2},
        {"kernel": "ambiguous_projection", "calls": 7, "ms": 2.5},
    ])
    assert main(["import-timing", "--families", str(families), "--run", str(run[0]),
                 "--out", str(timing)]) == 0
    evidence_file = tmp_path / "calls.txt"
    evidence_file.write_text("shared_projection launch range covers sizes 2x3x4 twice and 4x3x4 once")
    evidence = {"method": "reviewed", "sources": [reference(evidence_file)],
                "reason": "Call record identifies the complete two-shape group."}
    selected = entry("shared_projection", ["family:1"], 3, [gemm(2, 3, 4, 2), gemm(4, 3, 4, 1)], evidence)
    args = arguments(run, timing, tmp_path / "mapping.json", [selected],
                     unresolved={"family:2": "same symbol, unknown call set"})

    assert main(["check", *args]) == 0
    out = tmp_path / "reports"
    assert main(["screen", *args, "--out", str(out)]) == 0
    first = (out / "guidance.json").read_bytes()
    result = json.loads(first)
    candidate, = result["candidates"]
    unresolved, = result["unresolved"]
    # (2*4+4*3+2*3)*2 bytes twice, (4*4+4*3+4*3)*2 bytes once.
    assert candidate["nominal_ms"] == pytest.approx(0.184)
    assert candidate["gap_ms"] == pytest.approx(1.016)
    assert candidate["assurance"] == "interpretation_recorded"
    assert unresolved["gpu_ms"] == 2.5 and unresolved["gap_ms"] is None
    assert unresolved["reason"] == "same symbol, unknown call set"
    assert "1.016" in (out / "report.md").read_text()
    assert main(["screen", *args, "--out", str(out)]) == 0
    assert (out / "guidance.json").read_bytes() == first

    args = arguments(run, timing, tmp_path / "mapping.json", [selected],
                     unresolved={"family:2": "same symbol, unknown call set"}, report_stages={
        "default": {"labels": ["decode"], "evidence": "trace replay window"},
        "operators": {"shared_projection": {
            "labels": ["prefill", "decode"], "evidence": "call record covers both stages",
        }},
        "unresolved": {"family:2": {"labels": []}},
    })
    assert main(["screen", *args, "--out", str(out)]) == 0
    tagged = json.loads((out / "guidance.json").read_bytes())
    assert tagged["candidates"] == result["candidates"]
    assert tagged["unresolved"] == result["unresolved"]
    report = (out / "report.md").read_text()
    assert "| 跨阶段 | 1.200 | 0.000 | 1.200 | 30.00% |" in report
    assert "| 未归类 | 0.000 | 2.500 | 2.500 | 62.50% |" in report
    assert "400.00 | 1.200 | 30.00% | 0.184 | +1.016 | 15.3%" in report


def test_reject_duplicate_wrong_run_and_missing_source(tmp_path, run, capsys):
    timing = tmp_path / "timing.json"
    family = write(tmp_path / "families.json", [{"kernel": "proj", "calls": 1, "ms": 1.0}])
    assert main(["import-timing", "--families", str(family), "--run", str(run[0]),
                 "--out", str(timing)]) == 0
    source = tmp_path / "calls.txt"
    source.write_text("fixture call record")
    evidence = {"method": "reviewed", "sources": [reference(source)], "reason": "fixture"}
    selected = entry("first", ["family:1"], 1, [gemm(2, 3, 4, 1)], evidence)
    mapping = tmp_path / "mapping.json"
    args = arguments(run, timing, mapping, [selected, {**selected, "id": "second"}])
    capsys.readouterr()
    out = tmp_path / "reports"
    assert main(["screen", *args, "--out", str(out)]) == 1
    assert "already assigned to first" in capsys.readouterr().out
    assert not (out / "guidance.json").exists()

    document = json.loads(mapping.read_text())
    document["run"]["precision"] = "fp8"
    write(mapping, document)
    assert main(["check", *args]) == 2
    assert "another run" in capsys.readouterr().out

    args = arguments(run, timing, mapping, [selected])
    source.write_text("changed source")
    assert main(["check", *args]) == 1
    assert "evidence file digest differs" in capsys.readouterr().out

    altered = json.loads(timing.read_text())
    altered["activities"][0]["gpu_ms"] += 1
    write(timing, altered)
    args = arguments(run, timing, mapping, [selected])
    assert main(["check", *args]) == 2
    assert "imported timings differ" in capsys.readouterr().out


def test_sqlite_scope_checks_node_ids_and_shapes(tmp_path, run, capsys):
    nsys = tmp_path / "capture with spaces.sqlite"
    with sqlite3.connect(nsys) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (1,'fixture kernel(double)'), (2,'fixture_kernel');
            CREATE TABLE CUDA_GRAPH_NODE_EVENTS(graphNodeId INTEGER, originalGraphNodeId INTEGER);
            INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (31,101), (32,102), (33,103);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start INTEGER, end INTEGER, demangledName INTEGER, shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
                graphId INTEGER, graphNodeId INTEGER, streamId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (100,150,1,2,1,1,1,32,1,1,0,0,2,31,7),
                (150,250,1,2,1,1,1,32,1,1,0,0,2,32,7),
                (300,450,1,2,1,1,1,32,1,1,0,0,2,31,7);
        """)
    timing = tmp_path / "timing.json"
    command = ["import-timing", "--nsys", str(nsys), "--graph-id", "2", "--start-ns", "100",
               "--run", str(run[0]), "--out", str(timing)]
    assert main([*command, "--end-ns", "450"]) == 2
    assert "graph node IDs repeat" in capsys.readouterr().out
    assert main([*command, "--end-ns", "250"]) == 0
    data = json.loads(timing.read_text())
    assert data["groups"][0]["kernel"] == "fixture kernel(double)"
    assert data["activities"][0]["stream_id"] == 7

    scopes = tmp_path / "scopes.jsonl"
    scopes.write_text(json.dumps({"kind": "op", "seq": 3, "node_start": 1, "nodes_inclusive": 2,
                                 "inputs": [{"dims": [2, 4], "dtype": "bf16"},
                                            {"dims": [4, 3], "dtype": "bf16"}]}) + "\n")
    evidence = {"method": "scope", "source": reference(scopes), "node_id_base": 30,
                "reason": "capture fixture uses an offset of 30"}
    selected = entry("proj", ["group:1"], 2, [gemm(2, 3, 4, 1, scope_seqs=[3])], evidence)
    mapping = tmp_path / "mapping.json"
    args = arguments(run, timing, mapping, [selected])
    assert main(["check", *args]) == 0
    summary = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert summary["at_or_below_nominal"] == [{"id": "proj", "assurance": "scope_checked"}]
    assert not summary["candidates"]

    selected["evidence"]["node_id_base"] = 31
    args = arguments(run, timing, mapping, [selected])
    assert main(["check", *args]) == 1
    assert "scope node ranges" in capsys.readouterr().out

    selected["evidence"]["node_id_base"] = 30
    selected["work"][0]["params"]["n"] = 4
    args = arguments(run, timing, mapping, [selected])
    assert main(["check", *args]) == 1
    assert "GEMM operands differ" in capsys.readouterr().out

    scope = json.loads(scopes.read_text())
    scope["nodes_inclusive"] = 3
    scopes.write_text(json.dumps(scope) + "\n")
    inventory = tmp_path / "nodes.jsonl"
    inventory.write_text("\n".join(json.dumps({
        "index": index, "original_graph_node_id": 100 + index, "kind": kind,
    }) for index, kind in ((1, "kernel"), (2, "kernel"), (3, "mem_free"))))
    selected["work"] = [{
        "kind": "timing_only", "calls": 1, "description": "Fixture fused op", "scope_seqs": [3],
    }]
    selected["evidence"].update(source=reference(scopes), node_inventory=reference(inventory))
    args = arguments(run, timing, mapping, [selected])
    out = tmp_path / "inventory-report"
    assert main(["screen", *args, "--out", str(out)]) == 0
    report = json.loads((out / "guidance.json").read_text())
    assert not report["unresolved"] and not report["candidates"]
    assert report["mapped_without_nominal"][0]["kernel_calls"] == 2
    assert report["mapped_without_nominal"][0]["nominal_ms"] is None

    del selected["evidence"]["node_inventory"]
    selected["evidence"]["replay_kernel_intersection"] = True
    args = arguments(run, timing, mapping, [selected])
    assert main(["check", *args]) == 0
    selected["evidence"]["node_id_base"] = 31
    args = arguments(run, timing, mapping, [selected])
    assert main(["check", *args]) == 1
