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
    if "e2e_basis" in run:
        text(run["e2e_basis"], "run.e2e_basis")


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


def _original_node_ids(timing_source: Path) -> dict[int, int]:
    with sqlite3.connect(f"{timing_source.resolve().as_uri()}?mode=ro", uri=True) as database:
        rows = database.execute(
            "SELECT graphNodeId, MIN(originalGraphNodeId) FROM CUDA_GRAPH_NODE_EVENTS "
            "WHERE originalGraphNodeId IS NOT NULL GROUP BY graphNodeId "
            "HAVING COUNT(DISTINCT originalGraphNodeId) = 1"
        )
        return dict(rows)


def _inventory_nodes(reference: dict, directory: Path, ranges: list[range]) -> list[int]:
    inventory = {}
    with _reference(reference, directory).open(encoding="utf-8") as source:
        for line in source:
            node = json.loads(line)
            index = count(node["index"], "inventory node index", 0)
            if index in inventory:
                raise ValueError(f"duplicate inventory node index {index}")
            inventory[index] = node
    expected = []
    for span in ranges:
        before = len(expected)
        for index in span:
            node = inventory[index]
            if node["kind"] == "kernel":
                expected.append(count(node["original_graph_node_id"], "original graph node ID", 0))
            elif node["kind"] not in ("empty", "memcpy", "memset", "mem_alloc", "mem_free"):
                raise ValueError(f"unsupported graph node type at inventory index {index}")
        if len(expected) == before:
            raise ValueError("a logical call has no kernel in the node inventory")
    return expected


def _check_scope(
    entry: dict, path: Path, activities: list[dict], directory: Path,
    original_ids: dict[int, int], replay_nodes: set[int],
) -> None:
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
    ranges = []
    for work in entry["work"]:
        sequences = work["scope_seqs"]
        if len(sequences) != work["calls"]:
            raise ValueError("scope count differs from logical call count")
        for sequence in sequences:
            scope = scopes[sequence]
            start = count(scope["node_start"], "scope node_start", 0)
            nodes = count(scope["nodes_inclusive"], "scope nodes_inclusive")
            ranges.append(range(start, start + nodes))
            if work["kind"] == "gemm":
                params = work["params"]
                a = {"dims": [params["m"], params["k"]], "dtype": params["dtype_a"]}
                b = {"dims": [params["k"], params["n"]], "dtype": params["dtype_b"]}
                if params.get("batch", 1) != 1 or scope["inputs"][:2] != [a, b]:
                    raise ValueError(f"GEMM operands differ from scope {sequence}")
    indices = [index for span in ranges for index in span]
    if len(indices) != len(set(indices)):
        raise ValueError("selected scopes overlap")
    if "node_inventory" in evidence:
        if evidence.get("replay_kernel_intersection"):
            raise ValueError("use either the node inventory or replay kernel intersection evidence")
        expected_nodes = _inventory_nodes(evidence["node_inventory"], directory, ranges)
        actual_nodes = [original_ids[row["graph_node_id"]] for row in activities]
    else:
        base = count(evidence["node_id_base"], "scope node_id_base", 0)
        expected_nodes = [base + index for index in indices]
        actual_nodes = [row["graph_node_id"] for row in activities]
        if evidence.get("replay_kernel_intersection") is True:
            if (set(expected_nodes) - replay_nodes) - original_ids.keys():
                raise ValueError("the trace has no clone record for one or more silent scope nodes")
            if any(not any(base + index in replay_nodes for index in span) for span in ranges):
                raise ValueError("a logical call has no kernel activity in the replay")
            expected_nodes = [node for node in expected_nodes if node in replay_nodes]
    if len(expected_nodes) != len(set(expected_nodes)) or sorted(expected_nodes) != sorted(actual_nodes):
        raise ValueError("selected activity does not match the scope node ranges exactly")


def _candidate(
    entry: dict, activities: list[dict], hardware: dict, directory: Path, original_ids: dict[int, int],
    replay_nodes: set[int],
) -> dict:
    identifier = text(entry["id"], "mapping id")
    for key in ("label", "provider", "target"):
        text(entry[key], key)
    evidence = entry["evidence"]
    text(evidence["reason"], "evidence reason")
    kernel_calls = sum(row["kernel_calls"] for row in activities)
    expected_kernel_calls = count(entry["kernel_calls"], "expected kernel calls")
    if kernel_calls != expected_kernel_calls:
        raise ValueError(f"selected activity has {kernel_calls} kernel calls, mapping claims {expected_kernel_calls}")
    costs = []
    for work in entry["work"]:
        if work["kind"] == "timing_only":
            count(work["calls"], "logical calls")
            text(work["description"], "timing-only workload description")
            costs.append({**work, "nominal_ms": None})
        else:
            costs.append(nominal_cost(work, hardware))
    if not costs:
        raise ValueError("mapping has no logical work")
    method = evidence["method"]
    if method == "scope":
        path = _reference(evidence["source"], directory)
        for reference in evidence.get("sources", []):
            _reference(reference, directory)
        _check_scope(entry, path, activities, directory, original_ids, replay_nodes)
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
    nominal_ms = None if any(cost["nominal_ms"] is None for cost in costs) else sum(
        cost["nominal_ms"] for cost in costs
    )
    return {
        "id": identifier, "label": entry["label"], "provider": entry["provider"], "target": entry["target"],
        "timing_ids": entry["timing_ids"], "kernel_calls": kernel_calls,
        "activity_ids": [row["id"] for row in activities], "logical_calls": sum(cost["calls"] for cost in costs),
        "work": costs, "gpu_ms": gpu_ms, "nominal_ms": nominal_ms,
        "gap_ms": gpu_ms - nominal_ms if nominal_ms is not None else None,
        "gpu_over_nominal": gpu_ms / nominal_ms if nominal_ms else None,
        "assurance": assurance, "evidence": evidence,
    }


def _stage_annotations(mapping: dict, operators: set[str], groups: set[str]) -> dict:
    annotations = mapping.get("report_stages", {})
    if not isinstance(annotations, dict) or annotations.keys() - {"default", "operators", "unresolved"}:
        raise ValueError("report_stages accepts default, operators, and unresolved")

    def label(annotation: dict) -> str:
        labels = annotation["labels"]
        if not isinstance(labels, list):
            raise ValueError("stage labels must be an array")
        for item in labels:
            text(item, "stage label")
        if len(set(labels)) != len(labels) or set(labels) & {"跨阶段", "未归类"}:
            raise ValueError("stage labels must be distinct model stage names")
        if not labels:
            return "未归类"
        text(annotation.get("evidence"), "stage evidence")
        return labels[0] if len(labels) == 1 else "跨阶段"

    result = {"default": label(annotations["default"]) if "default" in annotations else "未归类"}
    for key, allowed in (("operators", operators), ("unresolved", groups)):
        entries = annotations.get(key, {})
        if not isinstance(entries, dict) or entries.keys() - allowed:
            raise ValueError(f"report_stages.{key} contains an unknown ID")
        result[key] = {identifier: label(annotation) for identifier, annotation in entries.items()}
    return result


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
    original_ids = None
    replay_nodes = {row["graph_node_id"] for row in by_id.values() if row.get("graph_node_id") is not None}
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
            evidence = entry["evidence"]
            if ("node_inventory" in evidence or evidence.get("replay_kernel_intersection")) and original_ids is None:
                if source_format != "nsys-sqlite":
                    raise ValueError("graph clone evidence requires a Nsight Systems SQLite trace")
                original_ids = _original_node_ids(source)
            candidate = _candidate(
                entry, [by_id[key] for key in activity_ids], hardware, mapping_path.parent,
                original_ids if original_ids is not None else {}, replay_nodes,
            )
            matches.append(candidate)
            owner.update(dict.fromkeys(activity_ids, name))
        except (KeyError, ValueError, TypeError, OSError, OverflowError, sqlite3.Error) as error:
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
    ordered = sorted(
        (item for item in matches if item["gap_ms"] is not None),
        key=lambda item: (-item["gap_ms"], item["id"]),
    )
    return {
        "schema_version": 1, "run": timing["run"], "latency_basis": timing["latency_basis"],
        "timing": {"file": str(timing_path.resolve()), "sha256": digest(timing_path), "source": timing["source"]},
        "mapping": {"file": str(mapping_path.resolve()), "sha256": digest(mapping_path)},
        "hardware": {"file": str(hardware_path.resolve()), "sha256": digest(hardware_path)},
        "included_gpu_ms": sum(row["gpu_ms"] for row in by_id.values()),
        "mapped_gpu_ms": sum(item["gpu_ms"] for item in matches),
        "candidates": [item for item in ordered if item["gap_ms"] > 0],
        "at_or_below_nominal": [item for item in ordered if item["gap_ms"] <= 0],
        "mapped_without_nominal": sorted(
            (item for item in matches if item["gap_ms"] is None),
            key=lambda item: (-item["gpu_ms"], item["id"]),
        ),
        "unresolved": sorted(unresolved, key=lambda item: (-item["gpu_ms"], item["timing_id"])),
        "report_stages": _stage_annotations(mapping, seen, set(groups)),
        "errors": errors,
    }


def _cell(value) -> str:
    return str(value).replace("|", r"\|").replace("\n", " ")


def _workload_label(operator: dict) -> str:
    shapes = []
    for work in operator["work"]:
        if work["kind"] == "gemm":
            params = work["params"]
            dims = "×".join(str(params[key]) for key in ("m", "n", "k"))
            description = f"{params['precision']} GEMM {dims}"
        elif work["kind"] == "traffic":
            description = work.get("description") or (
                f"{work['estimated_read_bytes_per_call'] + work['estimated_write_bytes_per_call']} B, "
                f"{work['flops_per_call']} FLOPs"
            )
        else:
            description = work["description"]
        suffix = f" ({work['calls']} calls)" if len(operator["work"]) > 1 else ""
        shapes.append(_cell(description) + suffix)
    return "<br>".join(shapes)


def _report(result: dict) -> str:
    run = result["run"]
    stages = result["report_stages"]
    operators = result["candidates"] + result["at_or_below_nominal"] + result["mapped_without_nominal"]
    wall = run.get("e2e_ms")
    totals = defaultdict(lambda: {"mapped": 0.0, "unresolved": 0.0})
    details = []

    def share(gpu_ms: float) -> str:
        return f"{100 * gpu_ms / wall:.2f}%" if wall else "—"

    def ideal_columns(item: dict) -> tuple[str, str, str]:
        nominal = item.get("nominal_ms")
        if nominal is None:
            return "—", "—", "—"
        efficiency = f"{100 * nominal / item['gpu_ms']:.1f}%" if item["gpu_ms"] else "—"
        return f"{nominal:.3f}", f"{item['gap_ms']:+.3f}", efficiency

    for item in operators:
        stage = stages["operators"].get(item["id"], stages["default"])
        totals[stage]["mapped"] += item["gpu_ms"]
        details.append((stage, item["gpu_ms"], [
            _cell(item["label"]), _cell(item["provider"]), _workload_label(item),
            str(item["logical_calls"]), f"{1000 * item['gpu_ms'] / item['logical_calls']:.2f}",
            f"{item['gpu_ms']:.3f}", share(item["gpu_ms"]), *ideal_columns(item),
            item["assurance"] if item["nominal_ms"] is not None else f"{item['assurance']} · timing only",
        ]))
    for item in result["unresolved"]:
        stage = stages["unresolved"].get(item["timing_id"], stages["default"])
        totals[stage]["unresolved"] += item["gpu_ms"]
        details.append((stage, item["gpu_ms"], [
            _cell(item["short_name"]), "—", "—", f"{item['kernel_calls']} kernels",
            f"{1000 * item['gpu_ms'] / item['kernel_calls']:.2f}", f"{item['gpu_ms']:.3f}",
            share(item["gpu_ms"]), *ideal_columns(item),
            f"{item['timing_id']} · {_cell(item['reason'])}",
        ]))

    lines = [
        f"# {run['model']} operator screening",
        "",
        f"{run['workload']} · {run['precision']} · {run['arch']} · {run['revision']}",
        "",
        f"Mapped GPU time {result['mapped_gpu_ms']:.3f} ms / {result['included_gpu_ms']:.3f} ms in the selected workload.",
        "GPU times sum individual kernel activities. Overlap and a separately measured wall-time reference can push shares above 100%.",
        "Per-call time divides by logical calls for mapped operators and by kernel launches for unmapped rows.",
        "Nominal efficiency is ideal time divided by measured GPU time. A nominal gap ranks work for KDA.",
        "Timing-only rows have an operator mapping and no nominal estimate.",
    ]
    if wall:
        basis = run.get("e2e_basis", "workload wall-time reference supplied with this run")
        lines.append(f"End-to-end denominator {wall:.3f} ms ({basis}).")
    else:
        lines.append("End-to-end shares are blank because no wall-time reference was supplied.")
    lines.extend([
        "",
        "## Highest nominal gaps",
        "",
        "| Rank | Operator | GPU ms | Nominal ms | Gap ms | Nominal efficiency | Share of end-to-end |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for rank, item in enumerate(result["candidates"][:10], 1):
        nominal, gap, efficiency = ideal_columns(item)
        lines.append(
            f"| {rank} | {_cell(item['label'])} | {item['gpu_ms']:.3f} | {nominal} | {gap} | "
            f"{efficiency} | {share(item['gpu_ms'])} |"
        )
    lines.extend([
        "",
        "## Model stages",
        "",
        "人读报告按已确认的模型阶段汇总。跨阶段共享且无法拆分的调用标为「跨阶段」，阶段未知的标为「未归类」。KDA 排序沿用原始算子组及其映射证据。",
        "",
        "| Stage | Mapped GPU ms | Unmapped GPU ms | Total GPU ms | Share of end-to-end |",
        "|---|---:|---:|---:|---:|",
    ])
    stage_order = sorted(totals, key=lambda stage: (-sum(totals[stage].values()), stage))
    for stage in stage_order:
        values = totals[stage]
        total = sum(values.values())
        lines.append(
            f"| {_cell(stage)} | {values['mapped']:.3f} | {values['unresolved']:.3f} | "
            f"{total:.3f} | {share(total)} |"
        )
    lines.extend([
        "",
        "## Complete operator breakdown",
        "",
        "| Stage | Operator or kernel | Provider | Workload per call | Calls | GPU µs / call | GPU ms | Share of end-to-end | Nominal ms | Gap ms | Nominal efficiency | Evidence |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    order = {stage: index for index, stage in enumerate(stage_order)}
    for stage, _, columns in sorted(details, key=lambda row: (order[row[0]], -row[1], row[2][0])):
        lines.append("| " + " | ".join([_cell(stage), *columns]) + " |")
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
        (args.out / "report.md").write_text(_report(result), encoding="utf-8")
        result.pop("report_stages")
        write_json(args.out / "guidance.json", result)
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
