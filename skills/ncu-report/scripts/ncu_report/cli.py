"""Command line: probe / collect / judge.

    python3 -m ncu_report probe --arch sm110
    python3 -m ncu_report collect --arch sm110 --kernel gemm -o run.ncu-rep --set full --app ./bench
    python3 -m ncu_report judge --arch sm110 --report run.ncu-rep
    python3 -m ncu_report judge --arch sm110 --csv raw.csv
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from .collect import (
    NcuError, Probe, _sudo_ok, build_collect_command, find_binary, probe, render_probe,
)
from .csvparse import ParseError, parse
from .judge import assess, render
from .profile import Profile, ProfileError
from .runner import run_capture
from .vocab import BASE_SLOTS, DERIVED_SLOTS, SLOTS


def _load(args: argparse.Namespace) -> Profile:
    if args.profile:
        return Profile.load(args.profile)
    return Profile.for_arch(args.arch)


def _read_report(profile: Profile, result: Probe | None, path: Path) -> str:
    if path.suffix == ".csv":
        return path.read_text()
    binary = (result.binary if result else None) or find_binary(profile)
    if binary is None:
        raise NcuError("cannot import a .ncu-rep without ncu on PATH")
    argv = [binary, "--import", str(path), "--csv", "--page", "raw"]
    if result and result.sudo:
        argv = ["sudo", "-n", *argv]
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0 and not proc.stdout.strip():
        raise NcuError(f"ncu --import failed: {proc.stderr.strip().splitlines()[-1:]}")
    return proc.stdout


def cmd_probe(args: argparse.Namespace) -> int:
    profile = _load(args)
    result = probe(profile, binary=args.binary)
    print(render_probe(profile, result))
    return 0 if result.usable else 1


def cmd_slots(args: argparse.Namespace) -> int:
    profile = _load(args)
    for slot in BASE_SLOTS:
        names = profile.candidates(slot)
        print(f"{slot:28s} {names[0] if names else '(unavailable)'}")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    profile = _load(args)
    binary = args.binary or find_binary(profile)
    if binary is None:
        print("ncu not found", file=sys.stderr)
        return 1
    sudo = profile.requiring_sudo() and _sudo_ok(binary)
    argv = build_collect_command(
        profile,
        binary=binary,
        sudo=sudo,
        app=args.app,
        kernel_name=args.kernel,
        out=args.out,
        set_name=args.set,
        extra=args.ncu_arg,
    )
    print("+ " + " ".join(shlex.quote(a) for a in argv), file=sys.stderr)
    if args.dry_run:
        return 0
    return run_capture(argv, args.timeout_s, elevated=sudo)


def cmd_judge(args: argparse.Namespace) -> int:
    profile = _load(args)
    if args.report in (None, "-"):
        text = sys.stdin.read()
    else:
        path = Path(args.report)
        result = probe(profile, binary=args.binary) if path.suffix != ".csv" else None
        text = _read_report(profile, result, path)
    measurements = parse(text, profile)
    verdict = assess(measurements, profile)

    header = {"arch": profile.arch}
    duration = measurements.get("time.duration_ns")
    if duration:
        # The parser normalizes the report's display unit to the profile unit.
        header["duration"] = f"{duration:.1f} {profile.time_unit}"
    print(render(verdict, header))
    if args.show_slots:
        print("-- slots --")
        for slot in SLOTS + DERIVED_SLOTS:
            value = measurements.get(slot)
            if value is not None:
                print(f"  {slot:28s} {value:.4g}   ({measurements.source(slot)})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ncu_report", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arch", default="sm110", help="hardware profile stem, e.g. sm110")
        p.add_argument("--profile", help="path to a hardware profile instead of --arch")
        p.add_argument("--binary", help="path to ncu")

    p_probe = sub.add_parser("probe", help="prove what this machine can answer")
    add_common(p_probe)
    p_probe.set_defaults(func=cmd_probe)

    p_slots = sub.add_parser("slots", help="list semantic slots and their metric names")
    add_common(p_slots)
    p_slots.set_defaults(func=cmd_slots)

    p_collect = sub.add_parser("collect", help="run ncu against an application")
    add_common(p_collect)
    p_collect.add_argument("--app", nargs=argparse.REMAINDER, required=True)
    p_collect.add_argument("--kernel", help="kernel name regex")
    p_collect.add_argument("-o", "--out", help="write .ncu-rep here")
    p_collect.add_argument("--set", default="detailed")
    p_collect.add_argument("--timeout-s", type=int, default=300,
                           help="maximum seconds for the application and NCU replay (default: 300)")
    p_collect.add_argument("--ncu-arg", action="append", default=[])
    p_collect.add_argument("--dry-run", action="store_true")
    p_collect.set_defaults(func=cmd_collect)

    p_judge = sub.add_parser("judge", help="turn a report into ranked causes")
    add_common(p_judge)
    p_judge.add_argument("--report", "--csv", dest="report", help=".ncu-rep, .csv, or - for stdin")
    p_judge.add_argument("--show-slots", action="store_true")
    p_judge.set_defaults(func=cmd_judge)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "collect" and args.timeout_s < 1:
            raise NcuError("--timeout-s must be at least 1")
        return args.func(args)
    except (ProfileError, NcuError, ParseError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
