"""Offline operator screening from existing timing and evidence-backed mappings."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from .roofline import count, nominal_cost, number
from .timing import read_nsys

RUN_FIELDS = ("id", "model", "revision", "workload", "precision", "arch")


def digest(path: Path) -> str:
    sha256 = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def check_run(run: dict) -> None:
    for key in RUN_FIELDS:
        text(run[key], f"run.{key}")
    if "e2e_ms" in run:
        number(run["e2e_ms"], "run.e2e_ms", positive=True)


def _import_nsys(args) -> tuple[list[dict], list[dict], dict]:
    if args.start_ns is None or args.end_ns is None or not 0 <= args.start_ns < args.end_ns:
        raise ValueError("SQLite input needs an explicit --start-ns and --end-ns replay window")
    selected = [
        row for row in read_nsys(args.nsys)
        if row.start < args.end_ns and row.end > args.start_ns
        and (args.graph_id is None or row.graph_id == args.graph_id)
    ]
    if not selected:
        raise ValueError("no kernel activity in the selected interval")
    if any(row.start < args.start_ns or row.end > args.end_ns for row in selected):
        raise ValueError("the selected interval clips kernel activity")
    contexts = {
        (row.process_id, row.device_id, row.context_id, row.graph_id, row.graph_exec_id)
        for row in selected
    }
    if len(contexts) != 1:
        raise ValueError("the interval contains more than one process/device/context/graph; select one replay")
    _, _, _, graph_id, _ = next(iter(contexts))
    nodes = [row.graph_node_id for row in selected if row.graph_node_id >= 0]
    if graph_id and len(nodes) != len(set(nodes)):
        raise ValueError("graph node IDs repeat in the selected interval; select one replay")

    records, members = [], defaultdict(list)
    for row in selected:
        if row.end <= row.start:
            raise ValueError(f"kernel activity {row.row_id} has an invalid duration")
        identifier = f"activity:{row.row_id}"
        records.append({
            "id": identifier,
            "gpu_ms": (row.end - row.start) / 1e6,
            "kernel_calls": 1,
            "start_ns": row.start,
            "end_ns": row.end,
            "stream_id": row.stream_id,
            "graph_node_id": row.graph_node_id if row.graph_node_id >= 0 else None,
        })
        members[row.kernel_name, row.short_name, row.grid, row.block, row.smem].append(identifier)
    groups = [
        {"id": f"group:{i}", "kernel": name, "short_name": short, "grid": list(grid), "block": list(block),
         "shared_mem_bytes": smem, "activity_ids": ids}
        for i, ((name, short, grid, block, smem), ids) in enumerate(members.items(), 1)
    ]
    return records, groups, {"format": "nsys-sqlite", "graph_id": graph_id or None,
                              "start_ns": args.start_ns, "end_ns": args.end_ns}


def _import_families(path: Path) -> tuple[list[dict], list[dict], dict]:
    records, groups = [], []
    for index, row in enumerate(read_json(path), 1):
        identifier = f"family:{index}"
        name = text(row["kernel"], f"{identifier}.kernel")
        records.append({"id": identifier, "gpu_ms": number(row["ms"], f"{identifier}.ms"),
                        "kernel_calls": count(row["calls"], f"{identifier}.calls")})
        groups.append({"id": identifier, "kernel": name, "activity_ids": [identifier]})
    if not groups:
        raise ValueError("family summary has no records")
    return records, groups, {"format": "family-summary"}


def _annotate_groups(records: list[dict], groups: list[dict]) -> None:
    by_id = {row["id"]: row for row in records}
    for group in groups:
        group["gpu_ms"] = sum(by_id[key]["gpu_ms"] for key in group["activity_ids"])
        group["kernel_calls"] = sum(by_id[key]["kernel_calls"] for key in group["activity_ids"])
    groups.sort(key=lambda group: (-group["gpu_ms"], group["id"]))


def import_timing(args) -> int:
    run = read_json(args.run)
    check_run(run)
    if args.nsys:
        path = args.nsys
        records, groups, metadata = _import_nsys(args)
    else:
        if any(value is not None for value in (args.start_ns, args.end_ns, args.graph_id)):
            raise ValueError("graph and window options apply to SQLite input")
        path = args.families
        records, groups, metadata = _import_families(path)
    _annotate_groups(records, groups)
    write_json(args.out, {
        "schema_version": 1, "run": run, "latency_basis": "summed_gpu_activity",
        "source": {"file": os.path.relpath(path.resolve(), args.out.resolve().parent),
                   "sha256": digest(path), **metadata},
        "groups": groups, "activities": records,
    })
    print(f"{len(records)} timing records in {len(groups)} groups")
    return 0


def _reference(reference: dict, directory: Path) -> Path:
    path = directory / text(reference["file"], "evidence file")
    if digest(path) != reference["sha256"]:
        raise ValueError(f"evidence file digest differs: {path}")
    text(reference["locator"], "evidence locator")
    return path


def _check_scope(entry: dict, path: Path, activities: list[dict]) -> None:
    evidence = entry["evidence"]
    if any(row.get("graph_node_id") is None for row in activities):
        raise ValueError("scope evidence requires trace activity with graph node IDs")
    scopes = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("kind") == "op":
                if row["seq"] in scopes:
                    raise ValueError(f"scope sequence {row['seq']} occurs more than once")
                scopes[row["seq"]] = row
    base = count(evidence["node_id_base"], "scope node_id_base", 0)
    expected_nodes = []
    for work in entry["work"]:
        sequences = work["scope_seqs"]
        if len(sequences) != work["calls"]:
            raise ValueError("scope count differs from logical call count")
        for sequence in sequences:
            scope = scopes[sequence]
            start = count(scope["node_start"], "scope node_start", 0)
            nodes = count(scope["nodes_inclusive"], "scope nodes_inclusive")
            expected_nodes.extend(range(base + start, base + start + nodes))
            if work["kind"] == "gemm":
                params = work["params"]
                a = {"dims": [params["m"], params["k"]], "dtype": params["dtype_a"]}
                b = {"dims": [params["k"], params["n"]], "dtype": params["dtype_b"]}
                if params.get("batch", 1) != 1 or scope["inputs"][:2] != [a, b]:
                    raise ValueError(f"GEMM operands differ from scope {sequence}")
    actual_nodes = [row["graph_node_id"] for row in activities]
    if len(expected_nodes) != len(set(expected_nodes)) or sorted(expected_nodes) != sorted(actual_nodes):
        raise ValueError("selected activity does not match the scope node ranges exactly")


def _candidate(entry: dict, activities: list[dict], hardware: dict, directory: Path) -> dict:
    identifier = text(entry["id"], "mapping id")
    for key in ("label", "provider", "target"):
        text(entry[key], key)
    evidence = entry["evidence"]
    text(evidence["reason"], "evidence reason")
    kernel_calls = sum(row["kernel_calls"] for row in activities)
    expected_kernel_calls = count(entry["kernel_calls"], "expected kernel calls")
    if kernel_calls != expected_kernel_calls:
        raise ValueError(f"selected activity has {kernel_calls} kernel calls, mapping claims {expected_kernel_calls}")
    costs = [nominal_cost(work, hardware) for work in entry["work"]]
    if not costs:
        raise ValueError("mapping has no logical work")
    method = evidence["method"]
    if method == "scope":
        path = _reference(evidence["source"], directory)
        for reference in evidence.get("sources", []):
            _reference(reference, directory)
        _check_scope(entry, path, activities)
        assurance = "scope_checked"
    elif method == "reviewed":
        if not evidence["sources"]:
            raise ValueError("reviewed evidence needs at least one source")
        for reference in evidence["sources"]:
            _reference(reference, directory)
        assurance = "interpretation_recorded"
    else:
        raise ValueError(f"unknown evidence method {method!r}")
    gpu_ms = sum(row["gpu_ms"] for row in activities)
    nominal_ms = sum(cost["nominal_ms"] for cost in costs)
    return {
        "id": identifier, "label": entry["label"], "provider": entry["provider"], "target": entry["target"],
        "timing_ids": entry["timing_ids"], "kernel_calls": kernel_calls,
        "activity_ids": [row["id"] for row in activities], "logical_calls": sum(cost["calls"] for cost in costs),
        "work": costs, "gpu_ms": gpu_ms, "nominal_ms": nominal_ms, "gap_ms": gpu_ms - nominal_ms,
        "gpu_over_nominal": gpu_ms / nominal_ms, "assurance": assurance, "evidence": evidence,
    }


def evaluate(timing_path: Path, mapping_path: Path, hardware_path: Path) -> dict:
    timing, mapping, hardware = (read_json(path) for path in (timing_path, mapping_path, hardware_path))
    check_run(timing["run"])
    if timing["schema_version"] != 1 or mapping["schema_version"] != 1:
        raise ValueError("unsupported timing or mapping schema version")
    if mapping["run"] != timing["run"] or mapping["timing_sha256"] != digest(timing_path):
        raise ValueError("mapping belongs to another run or timing artifact")
    if timing["latency_basis"] != "summed_gpu_activity":
        raise ValueError("unsupported latency basis")
    source = timing_path.parent / timing["source"]["file"]
    if digest(source) != timing["source"]["sha256"]:
        raise ValueError("original timing source digest differs")
    source_format = timing["source"]["format"]
    if source_format == "nsys-sqlite":
        window = {
            key: timing["source"][key] for key in ("graph_id", "start_ns", "end_ns")
        }
        window["graph_id"] = window["graph_id"] or 0
        records, source_groups, _ = _import_nsys(SimpleNamespace(nsys=source, **window))
    elif source_format == "family-summary":
        records, source_groups, _ = _import_families(source)
    else:
        raise ValueError(f"unsupported timing source {source_format!r}")
    _annotate_groups(records, source_groups)
    if timing["activities"] != records or timing["groups"] != source_groups:
        raise ValueError("imported timings differ from the original source")
    if hardware["arch"] != timing["run"]["arch"]:
        raise ValueError("hardware architecture differs from the timing run")
    by_id = {row["id"]: row for row in timing["activities"]}
    groups = {group["id"]: group["activity_ids"] for group in timing["groups"]}
    pending = mapping.get("unresolved", {})
    if not isinstance(pending, dict) or not isinstance(mapping["entries"], list):
        raise ValueError("mapping needs an entries array and an optional unresolved object")
    for group_id, reason in pending.items():
        if group_id not in groups:
            raise ValueError(f"unknown unresolved timing group {group_id}")
        text(reason, "unresolved reason")

    owner, matches, errors, seen = {}, [], [], set()
    for entry in mapping["entries"]:
        if not isinstance(entry, dict):
            raise ValueError("mapping entries must be objects")
        try:
            name = text(entry["id"], "mapping id")
            if name in seen:
                raise ValueError("duplicate mapping id")
            seen.add(name)
            activity_ids = [
                identifier for key in entry["timing_ids"] for identifier in groups.get(key, [key])
            ]
            if not activity_ids or len(set(activity_ids)) != len(activity_ids):
                raise ValueError("selection is empty or repeats activity")
            duplicate = next((key for key in activity_ids if key in owner), None)
            if duplicate:
                raise ValueError(f"{duplicate} already assigned to {owner[duplicate]}")
            candidate = _candidate(entry, [by_id[key] for key in activity_ids], hardware, mapping_path.parent)
            matches.append(candidate)
            owner.update(dict.fromkeys(activity_ids, name))
        except (KeyError, ValueError, TypeError, OSError, OverflowError) as error:
            errors.append({"id": entry.get("id"), "error": str(error)})

    unresolved = []
    for group in timing["groups"]:
        left = [by_id[key] for key in group["activity_ids"] if key not in owner]
        if left:
            unresolved.append({
                "timing_id": group["id"], "kernel": group["kernel"],
                "short_name": group.get("short_name", group["kernel"]),
                "activity_ids": [row["id"] for row in left],
                "kernel_calls": sum(row["kernel_calls"] for row in left),
                "gpu_ms": sum(row["gpu_ms"] for row in left), "gap_ms": None,
                "reason": pending.get(group["id"], "No accepted mapping for these GPU activities"),
            })
    ordered = sorted(matches, key=lambda item: (-item["gap_ms"], item["id"]))
    return {
        "schema_version": 1, "run": timing["run"], "latency_basis": timing["latency_basis"],
        "timing": {"file": str(timing_path.resolve()), "sha256": digest(timing_path), "source": timing["source"]},
        "mapping": {"file": str(mapping_path.resolve()), "sha256": digest(mapping_path)},
        "hardware": {"file": str(hardware_path.resolve()), "sha256": digest(hardware_path)},
        "included_gpu_ms": sum(row["gpu_ms"] for row in by_id.values()),
        "mapped_gpu_ms": sum(item["gpu_ms"] for item in matches),
        "candidates": [item for item in ordered if item["gap_ms"] > 0],
        "at_or_below_nominal": [item for item in ordered if item["gap_ms"] <= 0],
        "unresolved": sorted(unresolved, key=lambda item: (-item["gpu_ms"], item["timing_id"])),
        "errors": errors,
    }


def _cell(value) -> str:
    return str(value).replace("|", r"\|").replace("\n", " ")


def _report(result: dict) -> str:
    run = result["run"]
    lines = [
        f"# {run['model']} operator screening",
        "",
        f"{run['workload']} · {run['precision']} · {run['arch']} · {run['revision']}",
        "",
        "GPU time sums activities. The nominal gap is a screening metric in milliseconds.",
        f"Mapped GPU time {result['mapped_gpu_ms']:.3f} ms / {result['included_gpu_ms']:.3f} ms in the input.",
    ]
    if "e2e_ms" in run:
        lines.append(f"Workload wall-time reference {run['e2e_ms']:.3f} ms.")
    lines.extend([
        "",
        "| Operator | Provider | Workload per call | Logical calls | GPU ms | Nominal ms | Gap ms | GPU / nominal | Evidence |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for item in result["candidates"] + result["at_or_below_nominal"]:
        shapes = []
        for work in item["work"]:
            params = work["params"]
            if work["kind"] == "gemm":
                dims = "×".join(str(params[key]) for key in ("m", "n", "k"))
                shapes.append(f"{params['precision']} GEMM {dims} ({work['calls']} calls)")
            else:
                description = work.get("description") or (
                    f"{params['precision']} "
                    f"{work['estimated_read_bytes_per_call'] + work['estimated_write_bytes_per_call']} B, "
                    f"{work['flops_per_call']} FLOPs"
                )
                shapes.append(f"{_cell(description)} ({work['calls']} calls)")
        lines.append(
            f"| {_cell(item['label'])} | {_cell(item['provider'])} | {'; '.join(shapes)} | {item['logical_calls']} | "
            f"{item['gpu_ms']:.3f} | {item['nominal_ms']:.3f} | {item['gap_ms']:+.3f} | "
            f"{item['gpu_over_nominal']:.2f}× | {item['assurance']} |"
        )
    lines.extend(["", "## Unresolved timing", "",
                  "| Timing ID | Kernel | GPU ms | Kernel calls | Gap | Reason |", "|---|---|---:|---:|---|---|"])
    for item in result["unresolved"]:
        lines.append(
            f"| {item['timing_id']} | {_cell(item['short_name'])} | {item['gpu_ms']:.3f} | "
            f"{item['kernel_calls']} | — | {_cell(item['reason'])} |"
        )
    return "\n".join(lines) + "\n"


def run_check(args, *, screen: bool) -> int:
    result = evaluate(args.timing, args.mapping, args.hardware)
    check = {
        "passed": not result["errors"], "errors": result["errors"],
        "mapped_gpu_ms": result["mapped_gpu_ms"], "included_gpu_ms": result["included_gpu_ms"],
    }
    for key in ("candidates", "at_or_below_nominal"):
        check[key] = [{"id": item["id"], "assurance": item["assurance"]} for item in result[key]]
    if screen and not result["errors"]:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "guidance.json", result)
        (args.out / "report.md").write_text(_report(result), encoding="utf-8")
    print(json.dumps(check, indent=2, ensure_ascii=False))
    return 1 if result["errors"] else 0


def dispatch(args) -> int:
    try:
        if args.command == "import-timing":
            return import_timing(args)
        return run_check(args, screen=args.command == "screen")
    except (KeyError, ValueError, TypeError, OSError, OverflowError, sqlite3.Error) as error:
        print(json.dumps({"passed": False, "errors": [{"error": str(error)}]}, ensure_ascii=False))
        return 2
