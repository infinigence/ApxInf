"""Configuration and evidence for the staged model optimization workflow."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import apxeval
import apxkda


ROOT = Path(__file__).resolve().parents[1]
STEP_TIMEOUTS = {
    "capture": 600, "map": 600, "profile": 600, "draft": 3600, "build": 3600, "self-test": 600,
}


def arch(value):
    return value.lower().replace("_", "").removesuffix("a")


def configure(config, architecture):
    workflow = {key: config[key] for key in ("precision", "capture", "map", "hooks", "catalog")}
    apxeval.line(workflow["precision"], "precision")
    for key in ("capture", "map"):
        apxeval.argv(workflow[key], key)
    hooks = workflow["hooks"]
    workflow["hooks"] = {key: apxeval.argv(hooks[key], key) for key in ("profile", "build", "self_test")}
    workflow["hooks"]["draft"] = apxeval.argv(
        hooks.get("draft", [sys.executable, str(ROOT / "scripts/apxkda.py"), "draft-agent"]), "draft")
    overrides = config.get("step_timeouts_s", {})
    if not isinstance(overrides, dict) or overrides.keys() - STEP_TIMEOUTS.keys():
        raise ValueError("unknown workflow step timeout")
    workflow["step_timeouts_s"] = {
        key: apxeval.number(overrides.get(key, limit), key, minimum=1)
        for key, limit in STEP_TIMEOUTS.items()
    }
    workflow["isolated_build"] = config.get("isolated_build", False)
    if type(workflow["isolated_build"]) is not bool:
        raise ValueError("workflow.isolated_build must be a boolean")
    workflow["catalog"] = str(Path(workflow["catalog"]).resolve())
    hardware = Path(config["hardware"]).resolve(strict=True)
    hardware_arch = apxeval.line(apxeval.read(hardware)["arch"], "hardware.arch")
    if arch(hardware_arch) != arch(architecture):
        raise ValueError("workflow hardware architecture differs from the run")
    workflow["hardware"] = {"file": str(hardware), "sha256": apxeval.digest(hardware),
                            "arch": hardware_arch}
    return workflow


def flow(command, *args):
    return [sys.executable, ROOT / "skills/flow-analyze/scripts/flow_analyze.py", command, *args]


def refresh(directory, contract, baseline, generation, execute):
    workflow = contract["workflow"]
    directory.mkdir()
    snapshot = directory / "baseline.json"
    apxeval.write(snapshot, baseline)
    run_identity = directory / "identity.json"
    apxeval.write(run_identity, {
        "id": str(directory), "model": contract["model"], "revision": baseline["revision"],
        "workload": contract["benchmark"]["workload"], "precision": workflow["precision"],
        "arch": workflow["hardware"]["arch"], "e2e_ms": baseline["p50"],
        "e2e_basis": "confirmed benchmark p50", "baseline": baseline, "generation": generation,
    })
    snapshot_hash = apxeval.digest(snapshot)
    identity_hash = apxeval.digest(run_identity)
    execute("capture", [*workflow["capture"], directory, snapshot])
    trace_hash = apxeval.digest(directory / "trace.sqlite")
    window = apxeval.read(directory / "window.json")
    trace = directory / "trace.sqlite"
    timing = directory / "timing.json"
    args = ["--nsys", trace, "--run", run_identity, "--out", timing,
            "--start-ns", str(window["start_ns"]), "--end-ns", str(window["end_ns"])]
    if window.get("graph_id") is not None:
        args.extend(("--graph-id", str(window["graph_id"])))
    execute("import", flow("import-timing", *args))
    timing_hash = apxeval.digest(timing)
    execute("map", [*workflow["map"], directory, snapshot])
    if (apxeval.digest(snapshot) != snapshot_hash or apxeval.digest(run_identity) != identity_hash
            or apxeval.digest(timing) != timing_hash):
        raise ValueError("capture or mapping hook modified generated baseline evidence")
    hardware = workflow["hardware"]
    if apxeval.digest(hardware["file"]) != hardware["sha256"]:
        raise ValueError("nominal hardware description changed")
    inputs = ["--timing", timing, "--mapping", directory / "mapping.json",
              "--hardware", hardware["file"]]
    execute("check", flow("check", *inputs))
    execute("screen", flow("screen", *inputs, "--out", directory))
    result = apxeval.read(directory / "guidance.json")
    if result["run"]["baseline"] != baseline or result["run"]["generation"] != generation:
        raise ValueError("refreshed guidance identity differs from the confirmed baseline")
    files = {str(trace): trace_hash, str(timing): timing_hash,
             hardware["file"]: hardware["sha256"]}
    for name in ("mapping.json", "source-map.json", "guidance.json"):
        path = directory / name
        files[str(path)] = apxeval.digest(path)
    for entry in apxeval.read(directory / "mapping.json")["entries"]:
        evidence = entry["evidence"]
        refs = [*evidence.get("sources", [])]
        if "source" in evidence:
            refs.append(evidence["source"])
        if "node_inventory" in evidence:
            refs.append(evidence["node_inventory"])
        for ref in refs:
            path = str((directory / ref["file"]).resolve())
            if path in files and files[path] != ref["sha256"]:
                raise ValueError(f"conflicting evidence digest for {path}")
            files[path] = ref["sha256"]
    return {"directory": str(directory), "generation": generation, "files": files}


def is_current(state):
    capture = state["capture"]
    return capture is not None and capture["generation"] == state["generation"]


def trace_digest(capture):
    return capture["files"][str(Path(capture["directory"]) / "trace.sqlite")]


def guidance(capture, baseline):
    directory = Path(capture["directory"])
    document = apxeval.read(directory / "guidance.json")
    if document["run"]["baseline"] != baseline:
        raise ValueError("guidance belongs to a different baseline")
    return document


def launch_for(contract, capture, baseline, operator):
    directory = Path(capture["directory"])
    guidance_path = directory / "guidance.json"
    source_map = directory / "source-map.json"
    if not apxeval.read(source_map)["calls"].get(operator):
        return None
    locations = apxkda.locate(guidance_path, source_map, Path(contract["repo"]),
                              baseline["revision"], only=operator)["operators"]
    launches = [launch for launch in locations[operator]["launches"]
                if launch["exclusive"] and launch["activities"]]
    return max(launches, key=lambda row: sum(
        activity["end_ns"] - activity["start_ns"] for activity in row["activities"]), default=None)


def next_candidate(contract, capture, baseline, excluded):
    document = guidance(capture, baseline)
    for item in document["candidates"]:
        operator = item["id"]
        if operator in excluded:
            continue
        launch = launch_for(contract, capture, baseline, operator)
        if launch:
            return operator, launch
    return None


def plan(capture, baseline, target_p50_ms):
    document = guidance(capture, baseline)
    candidates = document["candidates"]
    gap = sum(item["gap_ms"] for item in candidates)
    # Give overlapping activity only one share of elapsed GPU time.
    timing = apxeval.read(Path(capture["directory"]) / "timing.json")
    activity_ids = {activity for item in candidates for activity in item["activity_ids"]}
    intervals = sorted((row["start_ns"], row["end_ns"]) for row in timing["activities"]
                       if row["id"] in activity_ids)
    busy_ns, right = 0, 0
    for start, end in intervals:
        busy_ns += max(0, end - max(start, right))
        right = max(right, end)
    gpu_ms = sum(item["gpu_ms"] for item in candidates)
    covered_ms = min(baseline["p50"], busy_ns / 1e6, gpu_ms)
    projected_gap = covered_ms * (gap / gpu_ms) if gpu_ms else 0
    unattributed = len(document["unresolved"]) + len(document["mapped_without_nominal"])
    requested = target_p50_ms
    if requested is None and (candidates or not unattributed):
        requested = baseline["p50"] - projected_gap
    fraction = 1
    if target_p50_ms is not None and projected_gap:
        fraction = min(1, max(0, baseline["p50"] - target_p50_ms) / projected_gap)
    return {
        "baseline": baseline, "capture": capture["directory"], "target_p50_ms": requested,
        "target_is_estimate": target_p50_ms is None, "screening_gap_ms": gap,
        "projected_gap_ms": projected_gap, "covered_gpu_ms": covered_ms,
        "unattributed": unattributed,
        "operators": [{
            "id": item["id"], "initial_gpu_ms": item["gpu_ms"], "gap_ms": item["gap_ms"],
            "target_gpu_ms": (item["nominal_ms"] if fraction == 1
                              else item["gpu_ms"] - fraction * item["gap_ms"]),
        } for item in candidates],
    }


def prepare(directory, contract, current, capture, operator, launch, execute, *, search=None, timeout=None):
    workflow = contract["workflow"]
    folder = directory / "kda"
    source = Path(capture["directory"])
    job = directory / "job.json"
    config = {
        "revision": current["revision"], "arch": arch(contract["arch"]), "board": contract["board"],
        "launch": launch["id"], "kernel_token": launch["kernel"].split("(")[0].strip(),
        "candidate": operator, "hooks": workflow["hooks"], "baseline": current,
        "run_contract": contract,
    }
    if search is not None:
        config["search"] = search
    apxeval.write(job, config)
    if search is None:
        execute("prepare", [sys.executable, ROOT / "scripts/apxkda.py", "prepare",
                            "--job", job, "--guidance", source / "guidance.json",
                            "--source-map", source / "source-map.json", "--repo", contract["repo"],
                            "--catalog", workflow["catalog"], "--out", folder])
    elif not apxkda.prepare(SimpleNamespace(
            job=job, out=folder, repo=Path(contract["repo"]), guidance=source / "guidance.json",
            source_map=source / "source-map.json", catalog=workflow["catalog"]),
            execute=execute, timeout=timeout):
        return {"no_candidate": apxeval.read(folder / "no-candidate.json")["reason"]}
    prepared = apxeval.read(folder / "frozen-recipe.json")
    if prepared["baseline"] != current["variant"]:
        raise ValueError("KDA prepared against a different baseline variant")
    candidate = prepared["candidate"]
    apxeval.line(candidate["id"], "KDA candidate id")
    if not Path(candidate["executable"]).is_absolute():
        raise ValueError("KDA candidate executable must be absolute")
    if candidate["executable"] not in prepared["frozen_files"]:
        raise ValueError("KDA candidate executable is missing from the frozen inputs")
    worktree = folder / "worktree"
    worktree_command = ["git", "-C", worktree]
    patch = folder / "candidate.diff"
    head = subprocess.check_output([*worktree_command, "rev-parse", "HEAD"], text=True, timeout=10).strip()
    if head != current["revision"]:
        raise ValueError("KDA worktree revision changed during preparation")
    if subprocess.check_output([*worktree_command, "diff", "--binary", "HEAD"], timeout=10) != patch.read_bytes():
        raise ValueError("KDA worktree changed after preparation")
    execute("commit", [*worktree_command, "-c", "user.name=ApxInf optimizer",
                       "-c", "user.email=apxinf-optimizer@localhost", "-c", "core.hooksPath=/dev/null",
                       "commit", "-qam", f"Optimize {operator}", "--no-gpg-sign"])
    return {
        "candidate": candidate, "revision": subprocess.check_output(
            [*worktree_command, "rev-parse", "HEAD"], text=True, timeout=10).strip(),
        "files": prepared["frozen_files"], "batch": folder / "batch.json",
        "draft": apxeval.read(folder / "draft.json"),
        **({"patch_id": subprocess.check_output(
            ["git", "patch-id", "--stable"], input=patch.read_bytes(), timeout=10,
        ).decode().split()[0]} if search is not None else {}),
    }


def record(directory, catalog, timeout):
    folder = directory / "kda"
    apxkda.record(folder, catalog, timeout=timeout, task=directory / "task")
