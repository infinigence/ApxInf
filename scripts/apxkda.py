#!/usr/bin/env python3
"""Resolve flow evidence and run one KDA candidate through the workload hooks."""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import apxeval as evaluator

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("candidates", "at_or_below_nominal", "mapped_without_nominal")


def evidence(document, key):
    reference = document[key]
    path = Path(reference["file"])
    if evaluator.digest(path) != reference["sha256"]:
        raise ValueError(f"changed {key} evidence: {path}")
    return evaluator.read(path)


def locate(guidance_path, source_map, repo):
    guidance = evaluator.read(guidance_path)
    timing = evidence(guidance, "timing")
    mapping = evidence(guidance, "mapping")
    if (guidance["schema_version"] != 1 or guidance["errors"]
            or timing["run"] != guidance["run"] or mapping["run"] != guidance["run"]):
        raise ValueError("guidance, timing and mapping must describe the same checked run")
    locations = evaluator.read(source_map)
    if locations["schema_version"] != 1 or locations["model"] != guidance["run"]["model"]:
        raise ValueError("source map model differs from the profiled model")
    entries = {entry["id"]: entry for entry in mapping["entries"]}
    activities = {row["id"]: row for row in timing.get("activities", [])}
    result = {}
    for bucket in GROUPS:
        for candidate in guidance[bucket]:
            target = candidate["id"]
            entry = entries[target]
            ids = set(candidate["timing_ids"])
            if ids != set(entry["timing_ids"]):
                raise ValueError(f"{target}: guidance and mapping cover different activity sets")
            sites = []
            for call in locations["calls"].get(target, []):
                path = (repo / call["path"]).resolve()
                if not path.is_relative_to(repo.resolve()):
                    raise ValueError(f"{target}: source path is outside the repository")
                lines = path.read_text().splitlines()
                function = re.compile(r"\bfn\s+" + re.escape(call["function"]) + r"\s*\(")
                starts = [i for i, line in enumerate(lines) if function.search(line)]
                matches = []
                for start in starts:
                    end = next((i for i in range(start + 1, len(lines))
                                if re.match(r"^\s*(?:pub(?:\([^)]*\))? )?fn \w+", lines[i])), len(lines))
                    scope = "\n".join(lines[start:end])
                    matches.extend(start + 1 + scope[:match.start()].count("\n")
                                   for match in re.finditer(re.escape(call["anchor"]), scope))
                if len(matches) != 1:
                    raise ValueError(f"{target}: missing or ambiguous call anchor in {path}: {call['anchor']}")
                sites.append({**call, "line": matches[0], "sha256": evaluator.digest(path)})
            launches = []
            for group in timing["groups"]:
                covered = ids.intersection(group.get("activity_ids", [group["id"]]))
                if covered:
                    launches.append({**{key: group[key] for key in
                                        ("id", "kernel", "grid", "block", "shared_mem_bytes") if key in group},
                                     "timing_ids": sorted(covered),
                                     "exclusive": covered == set(group.get("activity_ids", [group["id"]])),
                                     "activities": sorted((activities[item] for item in covered if item in activities),
                                                          key=lambda row: row["start_ns"])})
            if not sites or not launches or set().union(*(row["timing_ids"] for row in launches)) != ids:
                raise ValueError(f"{target}: incomplete source or launch coverage")
            result[target] = {"sites": sites, "launches": launches, "evidence": entry["evidence"]}
    return {"run": guidance["run"], "guidance_sha256": evaluator.digest(guidance_path),
            "operators": result, "unresolved": guidance["unresolved"]}


def run_hook(command, out, worktree, label):
    log = out / f"{label}.log"
    with log.open("xb") as stream:
        subprocess.run(evaluator.argv(command, label) + [str(out), str(worktree)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def diagnose(report, arch, state, folder, catalog=None, model=None, operator=None):
    ncu = ROOT / "skills/ncu-report"
    judge = subprocess.check_output([sys.executable, "-m", "ncu_report", "judge", "--arch", arch,
                                     "--report", report, "--show-slots"], text=True,
                                    env={**os.environ, "PYTHONPATH": str(ncu / "scripts")})
    (folder / "judge.txt").write_text(judge)
    cause, = [line.split()[1] for line in judge.splitlines() if line.startswith("primary: ")]
    state = state or cause
    wiki = ROOT / "skills/kernel-wiki/scripts/kernel_wiki.py"
    command = [sys.executable, wiki, "lookup", "--arch", arch, "--state", state,
               "--cause", cause, "--json"]
    if catalog:
        command.extend(["--catalog", catalog, "--model", model, "--operator", operator])
    (folder / "wiki.json").write_text(subprocess.check_output(command, text=True))
    evaluator.write(folder / "diagnosis.json", {"arch": arch, "state": state, "cause": cause,
                                              "report_sha256": evaluator.digest(report)})
    return state, cause


def run(args):
    config = evaluator.read(args.job)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    repo = args.repo.resolve()
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", config["revision"] + "^{commit}"],
                                     text=True).strip()
    worktree = folder / "worktree"
    subprocess.run(["git", "-C", repo, "worktree", "add", "--detach", worktree, commit], check=True)
    batch = folder / "batch.json"
    evaluator.plan(SimpleNamespace(guidance=args.guidance, candidate=config.get("candidate"), out=batch))
    selected = evaluator.read(batch)
    operator = selected["candidate"]["id"]
    arch = config["arch"]
    trace_arch = selected["run"]["arch"].lower().replace("_", "").removesuffix("a")
    if trace_arch != arch:
        raise ValueError("job architecture differs from the selected trace")
    locations = locate(args.guidance, args.source_map, worktree)
    evaluator.write(folder / "locations.json", locations)
    if locations["guidance_sha256"] != selected["guidance"]["sha256"]:
        raise ValueError("guidance changed during planning")
    location = locations["operators"][operator]
    launch, = [row for row in location["launches"] if row["id"] == config["launch"]]
    if not launch["exclusive"] or not launch["activities"]:
        raise ValueError("profiling hook needs an exclusive, individually attributed kernel family")
    evaluator.write(folder / "target.json", {"operator": operator, "launch": launch,
                                            "sites": location["sites"], "revision": commit})
    run_hook(config["hooks"]["profile"], folder, worktree, "profile")
    report = folder / "baseline.csv"
    with report.open() as stream:
        rows = list(csv.DictReader(stream))
    profiled, = [row for row in rows if row["ID"]]
    token = config["kernel_token"]
    if token not in launch["kernel"] or token not in profiled["Kernel Name"]:
        raise ValueError("profile kernel differs from the selected trace family")
    for field, key in (("Grid Size", "grid"), ("Block Size", "block")):
        if list(map(int, re.findall(r"\d+", profiled[field]))) != launch[key]:
            raise ValueError(f"profile {field} differs from the selected trace family")
    shared = "launch__shared_mem_per_block_dynamic"
    if shared in profiled and profiled[shared] and "shared_mem_bytes" in launch:
        units = next((row[shared] for row in rows if not row["ID"]), "")
        scale = {"byte/block": 1, "Kbyte/block": 1000}.get(units)
        if scale and round(float(profiled[shared].replace(",", "")) * scale) != launch["shared_mem_bytes"]:
            raise ValueError("profile dynamic shared memory differs from the selected trace family")

    state, cause = diagnose(report, arch, config.get("state"), folder, args.catalog,
                            selected["run"]["model"], operator)
    wiki = ROOT / "skills/kernel-wiki/scripts/kernel_wiki.py"
    run_hook(config["hooks"]["draft"], folder, worktree, "draft")
    draft = evaluator.read(folder / "draft.json")
    for field in ("technique", "precondition", "approach"):
        evaluator.line(draft[field], field)
    evaluator.number(draft["expected_ms"], "expected_ms")
    patch = folder / "candidate.diff"
    patch.write_bytes(subprocess.check_output(["git", "-C", worktree, "diff", "--binary", "HEAD"]))
    if not patch.stat().st_size:
        raise ValueError("draft hook must produce a tracked source change")
    run_hook(config["hooks"]["build"], folder, worktree, "build")
    run_hook(config["hooks"]["self_test"], folder, worktree, "self-test")
    if patch.read_bytes() != subprocess.check_output(["git", "-C", worktree, "diff", "--binary", "HEAD"]):
        raise ValueError("tracked source changed after drafting")
    recipe = evaluator.read(folder / "recipe.json")
    for filename in ("candidate.diff", "diagnosis.json", "judge.txt", "wiki.json", "target.json",
                     "baseline.csv", "self-test.log", "draft.json"):
        path = folder / filename
        recipe["frozen_files"][str(path)] = evaluator.digest(path)
    recipe_path = folder / "frozen-recipe.json"
    evaluator.write(recipe_path, recipe)
    task = folder / "task"
    evaluator.contract(SimpleNamespace(batch=batch, recipe=recipe_path, out=task,
                                       approach=draft["approach"], expected_ms=draft["expected_ms"]))
    evaluation = task / "evaluation"
    code = evaluator.confirm(SimpleNamespace(contract=task / "contract.json", out=evaluation))
    if code not in (0, 1):
        return code
    record = folder / "catalog-record.json"
    evaluator.write(record, {"schema_version": 1, "arch": arch, "state": state, "cause": cause,
                             "technique": draft["technique"], "precondition": draft["precondition"],
                             "board": config["board"], "date": datetime.date.today().isoformat(),
                             "revision": commit, "model": selected["run"]["model"], "patch": str(patch)})
    subprocess.run([sys.executable, wiki, "record", "--catalog", args.catalog,
                    "--experiment", record, "--contract", task / "contract.json",
                    "--decision", evaluation / "decision.json"], check=True)
    if code == 0 and "refresh" in config["hooks"]:
        run_hook(config["hooks"]["refresh"], folder, worktree, "refresh")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    diagnostic = commands.add_parser("diagnose")
    diagnostic.add_argument("--report", type=Path, required=True)
    diagnostic.add_argument("--arch", required=True)
    diagnostic.add_argument("--state")
    diagnostic.add_argument("--out", type=Path, required=True)
    diagnostic.set_defaults(run="diagnose")
    for name in ("locate", "run"):
        command = commands.add_parser(name)
        command.add_argument("--guidance", type=Path, required=True)
        command.add_argument("--source-map", type=Path, required=True)
        command.add_argument("--repo", type=Path, default=ROOT)
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(run=name)
        if name == "run":
            command.add_argument("--job", type=Path, required=True)
            command.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.run == "diagnose":
            args.out.mkdir(parents=True, exist_ok=False)
            diagnose(args.report, args.arch, args.state, args.out)
            return 0
        if args.run == "locate":
            evaluator.write(args.out, locate(args.guidance, args.source_map, args.repo))
            return 0
        return run(args)
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"apxkda: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
