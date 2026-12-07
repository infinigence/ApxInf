#!/usr/bin/env python3
"""Prepare a KDA task and evaluate its candidate with the workload's benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(value, label, *, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value < minimum):
        raise ValueError(f"{label} must be a finite number >= {minimum}")
    return value


def integer(value, label, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def line(value, label):
    if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
        raise ValueError(f"{label} must be a nonempty single line")
    return value


def at(document, dotted_path):
    for key in dotted_path.split("."):
        document = document[key]
    return document


def argv(value, label):
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be a nonempty JSON array of strings")
    return value


def plan(args):
    guidance = read(args.guidance)
    if guidance.get("schema_version") != 1 or guidance.get("errors"):
        raise ValueError("expected flow-analyze v1 guidance without errors")
    candidates = guidance["candidates"]
    if args.candidate is not None:
        candidates = [item for item in candidates if item["id"] == args.candidate]
    target = max(candidates, key=lambda item: item["gap_ms"], default=None)
    if target is None or number(target["gap_ms"], "gap_ms") == 0:
        raise ValueError("no candidate with a positive screening gap")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, {
        "schema_version": 1,
        "guidance": {"path": str(args.guidance.resolve()), "sha256": digest(args.guidance)},
        "run": guidance["run"],
        "candidate": target,
    })


def validate_recipe(recipe):
    if recipe.get("schema_version") != 1:
        raise ValueError("expected recipe schema_version 1")
    for key in ("workload", "numerical_requirement"):
        line(recipe[key], key)
    cwd = Path(recipe["cwd"])
    if not cwd.is_absolute():
        raise ValueError("cwd must be absolute on the evaluation machine")
    argv(recipe["benchmark_args"], "benchmark_args")
    shared_env = recipe.get("env", {})
    for variant in ("baseline", "candidate"):
        item = recipe[variant]
        executable = line(item["executable"], f"{variant}.executable")
        if not Path(executable).is_absolute():
            raise ValueError(f"{variant}.executable must be absolute")
        line(item["id"], f"{variant}.id")
        for env in (shared_env, item.get("env", {})):
            if not isinstance(env, dict) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in env.items()
            ):
                raise ValueError("environment overrides must map strings to strings")
    if set(recipe["baseline"].get("env", {})) != set(recipe["candidate"].get("env", {})):
        raise ValueError("variants must explicitly set the same variant environment keys")
    for field in ("p50", "p95", "correctness"):
        line(recipe["fields"][field], f"fields.{field}")
    identity = recipe["identity"]
    if not isinstance(identity, dict) or not identity:
        raise ValueError("identity must contain expected benchmark output fields")
    for field in identity:
        line(field, "identity field")
    for field, limit in recipe.get("max_errors", {}).items():
        line(field, "error metric path")
        number(limit, f"limit for {field}")
    files = recipe["frozen_files"]
    if not isinstance(files, dict) or not files or any(
        not Path(path).is_absolute() or len(sha256) != 64 for path, sha256 in files.items()
    ):
        raise ValueError("frozen_files must map absolute paths to SHA-256 digests")
    if not all(recipe[item]["executable"] in files for item in ("baseline", "candidate")):
        raise ValueError("freeze both benchmark executables in frozen_files")
    policy = recipe["policy"]
    for key in ("baseline_p50_ms", "min_improvement_ms", "timeout_s", "budget_s"):
        if number(policy[key], key) == 0:
            raise ValueError(f"{key} must be positive")
    number(policy["max_p95_regression_ms"], "max_p95_regression_ms")
    rounds = integer(policy["pairs"], "pairs", 6)
    extension = integer(policy.get("extra_pairs", 0), "extra_pairs", 0)
    if rounds % 2 or extension % 2:
        raise ValueError("pair counts must be even to balance AB and BA")
    if extension and rounds < 8:
        raise ValueError("two looks require at least eight initial pairs")


def contract(args):
    batch, recipe = read(args.batch), read(args.recipe)
    if batch.get("schema_version") != 1:
        raise ValueError("expected batch schema_version 1")
    validate_recipe(recipe)
    approach = line(args.approach, "approach")
    expected_ms = number(args.expected_ms, "expected_ms")
    policy = recipe["policy"]
    output = args.out.resolve()
    benchmark = shlex.join([recipe["baseline"]["executable"], *recipe["benchmark_args"]])
    evaluate = shlex.join([sys.executable, str(Path(__file__).resolve()), "confirm",
                           "--contract", str(output / "contract.json"),
                           "--out", str(output / "evaluation")])
    output.mkdir(parents=True)
    operator_target = getattr(args, "operator_target", None)
    write(output / "contract.json", {
        "schema_version": 1, "batch": batch, "recipe": recipe,
        "approach": approach, "expected_ms": expected_ms,
        **({"operator_target": operator_target} if operator_target is not None else {}),
    })
    operator_goal = "\n"
    if operator_target is not None:
        operator_goal = (f"\nOperator GPU time per replay: {operator_target['current_gpu_ms']:.6g} ms. "
                         f"Search goal: {operator_target['target_gpu_ms']:.6g} ms.\n")
    (output / "CONTRACT.md").write_text(f"""# KDA task — {batch['candidate']['label']}

## Objective

Reduce end-to-end p50 for {recipe['workload']}.
Baseline p50: {policy['baseline_p50_ms']} ms. Minimum paired improvement:
{policy['min_improvement_ms']} ms. Agent estimate: {expected_ms} ms.
Approach: {approach}
{operator_goal}## Constraints

Use the workload, input files and executables pinned in `contract.json`.
Numerical requirement: {recipe['numerical_requirement']}

## Validation

The workload benchmark reports correctness and timing from the same process.
Its baseline command is `{benchmark}`. The contract specifies both variants,
their environment, and the expected output identity.

```sh
{evaluate}
```

## Promotion criteria

Every measured process must pass correctness. The paired p50 improvement
must clear {policy['min_improvement_ms']} ms with a one-sided sign test, and
the median paired p95 regression must be at most {policy['max_p95_regression_ms']} ms.
Run {policy['pairs']} alternating AB/BA pairs with up to {policy.get('extra_pairs', 0)}
additional pairs. The evaluation writes the decision and evidence.
""")


def sign_probability(wins, count):
    return sum(math.comb(count, k) / 2**count for k in range(wins, count + 1))


def summarize(pairs, policy):
    improvements = [base["p50"] - candidate["p50"] for base, candidate in pairs]
    tail = [candidate["p95"] - base["p95"] for base, candidate in pairs]
    threshold = policy["min_improvement_ms"]
    wins = sum(delta > threshold for delta in improvements)
    losses = sum(delta < threshold for delta in improvements)
    p_value = sign_probability(wins, wins + losses)
    alpha = 0.025 / (2 if policy.get("extra_pairs") else 1)
    median = statistics.median(improvements)
    p95_regression = statistics.median(tail)
    return {
        "pairs": len(pairs), "p50_improvement_ms": median,
        "baseline_p50_ms": statistics.median(base["p50"] for base, _ in pairs),
        "candidate_p50_ms": statistics.median(candidate["p50"] for _, candidate in pairs),
        "p95_regression_ms": p95_regression, "wins": wins, "losses": losses,
        "p_value": p_value, "alpha": alpha,
        "passed": (wins >= 6 and median > threshold and p_value <= alpha
                   and p95_regression <= policy["max_p95_regression_ms"]),
    }


def measure(recipe, variant, directory, timeout, *, runner=subprocess.run):
    implementation = recipe[variant]
    command = [implementation["executable"], *recipe["benchmark_args"]]
    env = {**recipe.get("env", {}), **implementation.get("env", {})}
    directory.mkdir()
    write(directory / "command.json", {"argv": command, "env_overrides": env})
    with (directory / "stdout.json").open("wb") as output, (directory / "stderr.log").open("wb") as err:
        child = runner(command, cwd=recipe["cwd"], env={**os.environ, **env},
                       stdout=output, stderr=err, timeout=timeout)
    fields = recipe["fields"]
    details = read(directory / "stdout.json")
    for path, expected in recipe["identity"].items():
        observed = at(details, path)
        if type(observed) is not type(expected) or observed != expected:
            raise ValueError(f"{variant} workload mismatch at {path}")
    correct = at(details, fields["correctness"]) is True
    for field, limit in recipe.get("max_errors", {}).items():
        correct = correct and number(at(details, field), field) <= limit
    if not correct:
        return {"correctness": False, "returncode": child.returncode}
    child.check_returncode()
    p50 = number(at(details, fields["p50"]), f"{variant} p50")
    p95 = number(at(details, fields["p95"]), f"{variant} p95")
    if p50 == 0 or p95 < p50:
        raise ValueError(f"{variant} has invalid ordered latency percentiles")
    return {"correctness": True, "p50": p50, "p95": p95}


def report(result):
    lines = [
        "# KDA confirmation", "",
        f"**{result['status'].capitalize()}** ({result['reason']})",
        "", f"Operator `{result['operator']}`",
        f"Baseline `{result['baseline']}` · Candidate `{result['candidate']}`",
        f"Expected p50 improvement {result['expected_ms']:.3f} ms.",
    ]
    if result["looks"]:
        stats = result["looks"][-1]
        lines.extend([
            "",
            "| Paired runs | Baseline p50 | Candidate p50 | Median p50 improvement | Median p95 regression | Sign-test p |",
            "|---:|---:|---:|---:|---:|---:|",
            f"| {stats['pairs']} | {stats['baseline_p50_ms']:.3f} ms | "
            f"{stats['candidate_p50_ms']:.3f} ms | {stats['p50_improvement_ms']:.3f} ms | "
            f"{stats['p95_regression_ms']:.3f} ms | {stats['p_value']:.6g} |",
        ])
    lines.extend(["", "[Decision and paired measurements](decision.json)", ""])
    return "\n".join(lines)


def confirm(args):
    contract_hash = digest(args.contract)
    document = read(args.contract)
    if document.get("schema_version") != 1:
        raise ValueError("expected contract schema_version 1")
    recipe = document["recipe"]
    validate_recipe(recipe)
    for path, expected in recipe["frozen_files"].items():
        if digest(path) != expected:
            raise ValueError(f"frozen input changed: {path}")
    args.out.mkdir(parents=True)
    policy = recipe["policy"]
    started = time.monotonic()
    evidence = []
    looks = []
    status = "rejected"
    reason = "performance"
    limit = policy["pairs"]
    try:
        while len(evidence) < limit:
            pair = len(evidence) + 1
            order = ("baseline", "candidate") if pair % 2 else ("candidate", "baseline")
            results = {}
            evidence.append({"pair": pair, "order": order, "results": results})
            for variant in order:
                remaining = policy["budget_s"] - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("evaluation budget exhausted")
                directory = args.out / f"{pair:02d}-{variant}"
                results[variant] = measure(recipe, variant, directory,
                                           min(remaining, policy["timeout_s"]))
                if not results[variant]["correctness"]:
                    status = "invalid" if variant == "baseline" else "rejected"
                    reason = f"{variant}_correctness"
                    break
            if reason != "performance":
                break
            if pair == limit:
                stats = summarize([(item["results"]["baseline"], item["results"]["candidate"])
                                   for item in evidence], policy)
                looks.append(stats)
                if stats["passed"]:
                    status, reason = "promoted", "passed"
                elif pair == policy["pairs"] and stats["p_value"] <= 0.2:
                    extra = policy.get("extra_pairs", 0)
                    if extra:
                        elapsed = time.monotonic() - started
                        stats["estimated_extension_s"] = elapsed * extra / pair
                        if stats["estimated_extension_s"] <= policy["budget_s"] - elapsed:
                            limit += extra
                        else:
                            status, reason = "invalid", "insufficient budget for second look"
        for path, expected in recipe["frozen_files"].items():
            if digest(path) != expected:
                raise ValueError(f"frozen input changed during evaluation: {path}")
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        status, reason = "invalid", str(error)

    if digest(args.contract) != contract_hash:
        status, reason = "invalid", "contract changed during evaluation"
    result = {
        "schema_version": 1, "status": status, "reason": reason,
        "contract_sha256": contract_hash, "operator": document["batch"]["candidate"]["id"],
        "baseline": recipe["baseline"]["id"], "candidate": recipe["candidate"]["id"],
        "expected_ms": document["expected_ms"], "elapsed_s": time.monotonic() - started,
        "looks": looks, "pairs": evidence,
    }
    if status == "promoted":
        result["next_baseline"] = recipe["candidate"]
    if looks and document["expected_ms"] > 0:
        ratio = looks[-1]["p50_improvement_ms"] / document["expected_ms"]
        if math.isfinite(ratio):
            result["measured_to_expected"] = ratio
    write(args.out / "decision.json", result)
    (args.out / "report.md").write_text(report(result))
    with (args.out / "candidates.jsonl").open("x") as stream:
        ledger = {key: value for key, value in result.items() if key != "pairs"}
        ledger["decision"] = "decision.json"
        stream.write(json.dumps(ledger, allow_nan=False) + "\n")
    print(f"{status}: {reason} ({args.out / 'decision.json'})")
    return 0 if status == "promoted" else 1 if status == "rejected" else 2


def refresh(args):
    document, decision = read(args.contract), read(args.decision)
    if decision["status"] != "promoted" or decision["contract_sha256"] != digest(args.contract):
        raise ValueError("refresh requires a promotion from the supplied contract")
    recipe = document["recipe"]
    if decision["next_baseline"] != recipe["candidate"]:
        raise ValueError("promotion does not identify the contract's candidate")
    candidate = recipe["candidate"]
    binary = recipe["frozen_files"][candidate["executable"]]
    source = document["batch"]["run"]
    args.out.mkdir(parents=True)
    identity = args.out / "run.json"
    write(identity, {
        "id": f"p2-{decision['contract_sha256'][:16]}",
        "model": source["model"],
        "precision": source["precision"],
        "arch": source["arch"],
        "revision": f"{candidate['id']} (executable sha256 {binary})",
        "workload": recipe["workload"],
        "e2e_ms": decision["looks"][-1]["candidate_p50_ms"],
        "e2e_basis": "median of the promoted candidate's measured process p50s",
    })
    flow = Path(__file__).resolve().parents[1] / "skills/flow-analyze/scripts/flow_analyze.py"
    command = [sys.executable, str(flow), "import-timing", "--nsys", str(args.nsys),
               "--run", str(identity), "--out", str(args.out / "timing.json")]
    for option in ("graph_id", "start_ns", "end_ns"):
        value = getattr(args, option)
        if value is not None:
            command.extend(("--" + option.replace("_", "-"), str(value)))
    return subprocess.run(command, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planner = commands.add_parser("plan")
    planner.add_argument("--guidance", type=Path, required=True)
    planner.add_argument("--candidate")
    planner.add_argument("--out", type=Path, required=True)
    planner.set_defaults(run=plan)
    builder = commands.add_parser("contract")
    builder.add_argument("--batch", type=Path, required=True)
    builder.add_argument("--recipe", type=Path, required=True)
    builder.add_argument("--approach", required=True)
    builder.add_argument("--expected-ms", type=float, required=True)
    builder.add_argument("--out", type=Path, required=True)
    builder.set_defaults(run=contract)
    evaluator = commands.add_parser("confirm")
    evaluator.add_argument("--contract", type=Path, required=True)
    evaluator.add_argument("--out", type=Path, required=True)
    evaluator.set_defaults(run=confirm)
    next_run = commands.add_parser("refresh", help="import a fresh trace after promotion")
    next_run.add_argument("--contract", type=Path, required=True)
    next_run.add_argument("--decision", type=Path, required=True)
    next_run.add_argument("--nsys", type=Path, required=True)
    next_run.add_argument("--graph-id", type=int)
    next_run.add_argument("--start-ns", type=int, required=True)
    next_run.add_argument("--end-ns", type=int, required=True)
    next_run.add_argument("--out", type=Path, required=True)
    next_run.set_defaults(run=refresh)
    args = parser.parse_args()
    try:
        return args.run(args)
    except (KeyError, IndexError, TypeError, ValueError, OSError) as error:
        print(f"apxeval: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
