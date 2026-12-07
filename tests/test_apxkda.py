"""Regression checks for the flow evidence and measured catalog interfaces."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from apxkda import locate
from apxeval import digest

WIKI = ROOT / "skills/kernel-wiki/scripts/kernel_wiki.py"


def save(path, value):
    path.write_text(json.dumps(value))
    return path


def test_locator_preserves_family_ownership(tmp_path):
    (tmp_path / "operator.rs").write_text("fn decode() {\n    launch();\n}\n")
    ids = ["activity:1"]
    run = {"model": "test"}
    mapping = save(tmp_path / "mapping", {"run": run, "entries": [
        {"id": "op", "timing_ids": ids, "evidence": {"method": "scope"}}
    ]})
    timing = save(tmp_path / "timing", {"run": run, "groups": [
        {"id": "group:1", "activity_ids": [*ids, "activity:2"], "kernel": "launch_kernel"}
    ], "activities": [{"id": "activity:1", "start_ns": 3, "graph_node_id": 5}]})
    guidance = save(tmp_path / "guidance", {"schema_version": 1, "run": run, "errors": [], "unresolved": [],
        "candidates": [{"id": "op", "timing_ids": ids}], "at_or_below_nominal": [],
        "mapped_without_nominal": [],
        "timing": {"file": str(timing), "sha256": digest(timing)},
        "mapping": {"file": str(mapping), "sha256": digest(mapping)}})
    source_map = save(tmp_path / "source-map", {"schema_version": 1, "model": "test", "calls": {
        "op": [{"path": "operator.rs", "function": "decode", "anchor": "launch();"}]
    }})
    result = locate(guidance, source_map, tmp_path)["operators"]["op"]
    assert result["sites"][0]["line"] == 2
    assert result["launches"][0]["exclusive"] is False
    assert result["launches"][0]["activities"][0]["graph_node_id"] == 5


def test_catalog_promotions_and_failures_are_bound_to_contract(tmp_path):
    catalog = tmp_path / "catalog"
    patch = tmp_path / "candidate.diff"
    patch.write_text("test patch")
    experiment = save(tmp_path / "experiment.json", {
        "arch": "sm110", "state": "smem_bank_conflict", "cause": "smem_bank_conflict",
        "technique": "test_technique", "precondition": "test shape", "board": "thor3",
        "date": "2026-12-03", "revision": "test", "model": "pi05", "patch": str(patch)})
    contract = tmp_path / "contract.json"
    decision = tmp_path / "decision.json"
    command = [sys.executable, str(WIKI), "record", "--catalog", str(catalog),
               "--experiment", str(experiment), "--contract", str(contract), "--decision", str(decision)]
    variant = {"id": "candidate"}
    for attempt in range(4):
        save(contract, {"attempt": attempt, "batch": {"candidate": {"id": "op"}}, "recipe": {
            "candidate": variant, "frozen_files": {str(patch): digest(patch)}}})
        promoted = attempt == 0
        save(decision, {"contract_sha256": hashlib.sha256(contract.read_bytes()).hexdigest(),
                        "operator": "op", "status": "promoted" if promoted else "rejected",
                        "reason": "passed" if promoted else "performance", "next_baseline": variant,
                        "looks": [{"passed": promoted, "p50_improvement_ms": 1.0 if promoted else 0.1}]})
        subprocess.run(command, check=True)
    subprocess.run(command, check=True)
    lookup = [sys.executable, str(WIKI), "lookup", "--arch", "sm110", "--state", "smem_bank_conflict",
              "--json", "--catalog", str(catalog), "--model", "pi05", "--operator", "op"]
    result = json.loads(subprocess.check_output(lookup, text=True))
    assert result["status"] == "verified_page"
    assert len(result["results"]) == 4
    technique, = result["techniques"]
    assert technique["deprioritized"] and len(technique["observed_failures"]) == 3
    assert technique["verified_on"]["board"] == "thor3"
    patch.write_text("changed")
    assert subprocess.run(command).returncode == 2


def test_nsight_template_name_renderings_preserve_tactic_parameters():
    from apxkda import canonical_kernel

    systems = ("void cutlass::device_kernel<apxinf::WidePairGemm<"
               "cute::tuple<cute::C<(int)128>, cute::C<(cutlass::Major)1>>>>(T1::Params)")
    compute = "void device_kernel<WidePairGemm<tuple<C<128>, C<1>>>>(Params)"
    assert canonical_kernel(systems) == canonical_kernel(compute)
    assert canonical_kernel(systems) != canonical_kernel(compute.replace("C<128>", "C<64>"))
