"""Command line: turn a capture into guidance, a report, and semantics.

    flow_analyze analyze --flow <capture dir> --timing <timing.json> \
        --board <board.json> --out <dir>
    flow_analyze semantics --flow <capture dir> --out <semantics.json>
    flow_analyze checks --flow <capture dir> --timing <timing.json>

`analyze` refuses to write guidance while a fail-closed check is failing: a
ranked list built on an unverified join is worse than no list, because it reads
as authoritative.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import screening
from . import semantics as semantics_mod
from .analyze import Analysis, Board, CheckFailed, analyse
from .flowio import load_capture, load_timing
from .report import guidance, report


def _board(path: Path) -> Board:
    payload = json.loads(path.read_text())
    return Board(
        bandwidth_gbs=float(payload["bandwidth_gbs"]),
        sm_count=int(payload["sm_count"]),
        launch_floor_us=float(payload["launch_floor_us"]),
        measured_on=str(payload.get("measured_on", "")),
    )


def _emit_summary(analysis: Analysis, stream) -> None:
    print(
        f"e2e {analysis.e2e_us / 1e3:.3f} ms | chain {analysis.chain_us / 1e3:.3f} ms | "
        f"floors {analysis.floor_total_us / 1e3:.3f} ms | upper "
        f"{analysis.upper_total_us / 1e3:.3f} ms",
        file=stream,
    )
    for name, ok, detail in analysis.checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}", file=stream)


def _analyze(args: argparse.Namespace) -> int:
    capture = load_capture(Path(args.flow))
    timing = load_timing(Path(args.timing))
    board = _board(Path(args.board))
    try:
        analysis = analyse(capture, timing, board)
    except CheckFailed as failure:
        print(f"refusing to analyse: {failure.name}: {failure.detail}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    semantics_path = out / "semantics.json"
    document = semantics_mod.build(capture)
    if semantics_path.is_file():
        # An existing agent-written semantics file supplies source positions;
        # measured fields are regenerated rather than trusted from the file.
        document = semantics_mod.merge(document, semantics_mod.load(semantics_path))
    semantics_mod.save(document, semantics_path)

    payload = {
        "e2e_us": analysis.e2e_us,
        "chain_us": analysis.chain_us,
        "upper_total_us": analysis.upper_total_us,
        "floor_total_us": analysis.floor_total_us,
        "board": {
            "bandwidth_gbs": board.bandwidth_gbs,
            "sm_count": board.sm_count,
            "launch_floor_us": board.launch_floor_us,
            "measured_on": board.measured_on,
        },
        "checks": [
            {"name": name, "pass": ok, "detail": detail}
            for name, ok, detail in analysis.checks
        ],
        "items": [
            {
                "stage": group.stage,
                "signature": group.key[1],
                "kernel": group.kernel,
                "grid": list(group.nodes[0].node.grid),
                "block": list(group.nodes[0].node.block),
                "calls": group.calls,
                "nodes": [member.idx for member in group.nodes],
                "dur_us": group.dur_us,
                "floor_us": group.floor_us,
                "upper_us": group.upper_us,
                "w_bytes": group.w_bytes,
                "bandwidth_gbs": group.bandwidth_gbs,
                "roof_share": group.roof_share,
                "wave_fill": group.wave_fill,
                "state": group.state,
                "criterion": max(
                    group.nodes, key=lambda member: member.upper_us
                ).criterion,
            }
            for group in analysis.groups
        ],
    }
    (out / "guidance.json").write_text(json.dumps(payload, indent=1) + "\n")
    (out / "guidance.md").write_text(guidance(analysis, capture))
    (out / "report.md").write_text(report(analysis, capture, guidance_path="guidance.md"))

    _emit_summary(analysis, sys.stdout)
    failing = [name for name, ok, _ in analysis.checks if not ok]
    if failing and not args.allow_failing_checks:
        print(
            f"failing checks {failing}: guidance written but do not act on it",
            file=sys.stderr,
        )
        return 1
    return 0


def _semantics(args: argparse.Namespace) -> int:
    capture = load_capture(Path(args.flow))
    document = semantics_mod.build(capture)
    target = Path(args.out)
    if target.is_file() and args.keep_sources:
        document = semantics_mod.merge(document, semantics_mod.load(target))
    semantics_mod.save(document, target)
    unnamed = sum(1 for entry in document["nodes"].values() if not entry["weights"])
    print(f"{len(document['nodes'])} kernel nodes, {unnamed} without weight names")
    return 0


def _checks(args: argparse.Namespace) -> int:
    capture = load_capture(Path(args.flow))
    timing = load_timing(Path(args.timing))
    board = _board(Path(args.board))
    try:
        analysis = analyse(capture, timing, board)
    except CheckFailed as failure:
        print(f"{failure.name}: {failure.detail}", file=sys.stderr)
        return 2
    _emit_summary(analysis, sys.stdout)
    return 0 if all(ok for _, ok, _ in analysis.checks) else 1


def _timing(args: argparse.Namespace) -> int:
    from . import timing as timing_mod

    capture = load_capture(Path(args.flow))
    rows = timing_mod.read_nsys(Path(args.nsys))
    try:
        payload = timing_mod.build_timing(
            rows, capture, e2e_us=args.e2e_ms * 1e3, graph_id=args.graph_id
        )
    except ValueError as error:
        print(f"timing join refused: {error}", file=sys.stderr)
        return 2
    timing_mod.write_timing(payload, Path(args.out))
    print(
        f"{len(payload['dur_us'])} nodes joined by {payload['source']}; "
        f"{sum(payload['dur_us']) / 1e3:.3f} ms of kernel time"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flow_analyze", description="Screen operators offline against nominal hardware performance."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    timing_import = sub.add_parser("import-timing", help="normalize existing profiler timings")
    timing_source = timing_import.add_mutually_exclusive_group(required=True)
    timing_source.add_argument("--nsys", type=Path, help="Nsight Systems SQLite export")
    timing_source.add_argument("--families", type=Path, help="JSON kernel-family summary")
    timing_import.add_argument("--run", type=Path, required=True, help="workload identity JSON")
    timing_import.add_argument("--graph-id", type=int)
    timing_import.add_argument("--start-ns", type=int)
    timing_import.add_argument("--end-ns", type=int)
    timing_import.add_argument("--out", type=Path, required=True)
    timing_import.set_defaults(func=screening.dispatch)

    for command, help_text in (
        ("check", "validate timing and mapping evidence"),
        ("screen", "validate and write nominal gap guidance"),
    ):
        offline = sub.add_parser(command, help=help_text)
        offline.add_argument("--timing", type=Path, required=True, help="imported timings")
        offline.add_argument("--mapping", type=Path, required=True, help="operator mapping and evidence")
        offline.add_argument("--hardware", type=Path, required=True, help="nominal hardware profile")
        if command == "screen":
            offline.add_argument("--out", type=Path, required=True, help="output directory")
        offline.set_defaults(func=screening.dispatch)

    analyze_parser = sub.add_parser("analyze", help="emit guidance and a report")
    analyze_parser.add_argument("--flow", required=True, help="capture directory")
    analyze_parser.add_argument("--timing", required=True, help="node-level timing JSON")
    analyze_parser.add_argument("--board", required=True, help="measured board profile")
    analyze_parser.add_argument("--out", required=True, help="output directory")
    analyze_parser.add_argument(
        "--allow-failing-checks",
        action="store_true",
        help="exit 0 even when a fail-closed check fails",
    )
    analyze_parser.set_defaults(func=_analyze)

    semantics_parser = sub.add_parser("semantics", help="write the semantics document")
    semantics_parser.add_argument("--flow", required=True)
    semantics_parser.add_argument("--out", required=True)
    semantics_parser.add_argument(
        "--keep-sources",
        action="store_true",
        help="merge source positions written by an earlier pass",
    )
    semantics_parser.set_defaults(func=_semantics)

    checks_parser = sub.add_parser("checks", help="report the fail-closed checks only")
    checks_parser.add_argument("--flow", required=True)
    checks_parser.add_argument("--timing", required=True)
    checks_parser.add_argument("--board", required=True)
    checks_parser.set_defaults(func=_checks)

    timing_parser = sub.add_parser("timing", help="convert an nsys sqlite export")
    timing_parser.add_argument("--nsys", required=True, help="nsys .sqlite export")
    timing_parser.add_argument("--flow", required=True, help="capture directory")
    timing_parser.add_argument(
        "--e2e-ms",
        type=float,
        required=True,
        help="end-to-end iteration time measured without a profiler",
    )
    timing_parser.add_argument("--graph-id", type=int, default=None)
    timing_parser.add_argument("--out", required=True)
    timing_parser.set_defaults(func=_timing)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
