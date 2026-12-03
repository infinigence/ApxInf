"""Look up verified techniques for a measured state, or say there are none.

    python3 kernel_wiki.py lookup --arch sm110 --state streaming_deficit
    python3 kernel_wiki.py lookup --arch orin --state streaming_deficit
    python3 kernel_wiki.py list --arch sm110

The lookup never falls back to a neighbouring architecture. A page that does
not exist returns `no_verified_page`, because a plausible-looking technique
borrowed from another chip is worse than no answer — that is how the upstream
KernelWiki was silently bypassed on Thor.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog"
STATE_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


def _arch_dirs() -> list[str]:
    return sorted(p.name for p in CATALOG.iterdir() if p.is_dir())


def _normalise_arch(arch: str) -> str:
    """Accept `sm110`, `sm_110`, `thor`, `thor-sm110`, `sm110a`."""
    a = arch.lower().replace("_", "").replace("-", "")
    alias = {"thor": "sm110", "gb10b": "sm110", "sm110a": "sm110",
             "orin": "sm87", "ga10b": "sm87", "sm87b": "sm87"}
    return alias.get(a, a)


def load_page(arch: str, state: str) -> dict | None:
    path = CATALOG / _normalise_arch(arch) / f"{state}.yaml"
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text())


def render_lookup(arch: str, state: str, page: dict, limit: int = 20) -> str:
    lines = [f"{arch}/{state}  ({len(page.get('techniques', []))} techniques)"]
    verified = page.get("verified_on") or {}
    if verified:
        lines.append(f"verified_on: board={verified.get('board')} date={verified.get('date')}")
    for tech in (page.get("techniques") or []):
        lines.append("")
        lines.append(f"* {tech['technique']} — {tech.get('name', '')}")
        if tech.get("precondition"):
            lines.append(f"  precondition: {' '.join(str(tech['precondition']).split())}")
        if tech.get("expected_upper"):
            lines.append(f"  expected: {tech['expected_upper']}")
        failures = tech.get("observed_failures") or []
        if failures:
            lines.append(f"  does NOT work ({len(failures)} measured):")
            for f in failures[:3]:
                if isinstance(f, dict):
                    lines.append(f"    - {f.get('variant')}: {' '.join(str(f.get('result','')).split())}")
        if tech.get("lesson"):
            lines.append(f"  lesson: {' '.join(str(tech['lesson']).split())}")
    return "\n".join(lines[:limit])


def cmd_lookup(args: argparse.Namespace) -> int:
    arch = _normalise_arch(args.arch)
    if not STATE_PATTERN.fullmatch(arch) or not STATE_PATTERN.fullmatch(args.state):
        raise ValueError("invalid architecture or state")
    page = load_page(arch, args.state)
    techniques = {entry["technique"]: dict(entry) for entry in (page or {}).get("techniques", [])
                  if not entry.get("causes") or not args.cause or args.cause in entry["causes"]}
    results = []
    if args.catalog:
        results_path = args.catalog / arch / f"{args.state}.results.yaml"
        if results_path.is_file():
            results = [row for row in yaml.safe_load(results_path.read_text())["results"].values()
                       if (not args.cause or row["cause"] == args.cause)
                       and (not args.model or row["model"] == args.model)
                       and (not args.operator or row["operator"] == args.operator)]
            for row in results:
                if row["status"] != "promoted":
                    continue
                entry = techniques.setdefault(row["technique"], {"technique": row["technique"]})
                entry.update(precondition=row["precondition"], verified_on=row["verified_on"],
                             expected_upper=f"{row['measurement']['p50_improvement_ms']:.3f} ms on {row['model']} / {row['operator']}")
    for name, technique in techniques.items():
        failures = [row for row in results if row["technique"] == name and row["status"] == "rejected"]
        if failures:
            observed = list(technique.get("observed_failures", []))
            for failure in failures:
                measurement = failure["measurement"]
                result = failure["reason"] if measurement is None else (
                    f"paired p50 improvement {measurement['p50_improvement_ms']:.3f} ms")
                observed.append({"variant": failure["patch_sha256"][:12], "result": result})
            technique["observed_failures"] = observed
        technique["deprioritized"] = len(failures) >= 3
    ordered = sorted(techniques.values(), key=lambda entry: entry["deprioritized"])
    verified = page is not None or bool(ordered)
    if args.as_json:
        print(json.dumps({"status": "verified_page" if verified else "no_verified_page",
                          "arch": arch, "state": args.state, "cause": args.cause,
                          "verified_on": (page or {}).get("verified_on"), "techniques": ordered,
                          "results": results}, default=str))
        return 0
    if not verified:
        print(f"no_verified_page(arch={_normalise_arch(args.arch)}, state={args.state})")
        known = _arch_dirs()
        print(f"covered archs: {', '.join(known)}")
        return 0
    print(render_lookup(args.arch, args.state, {**(page or {}), "techniques": ordered}, args.limit))
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    """Write one measured result to a persistent catalog, keyed by contract hash."""
    experiment = json.loads(args.experiment.read_text())
    contract_bytes = args.contract.read_bytes()
    key = hashlib.sha256(contract_bytes).hexdigest()
    contract = json.loads(contract_bytes)
    decision = json.loads(args.decision.read_text())
    if (decision["contract_sha256"] != key or decision["operator"] != contract["batch"]["candidate"]["id"]
            or decision["status"] not in ("promoted", "rejected")):
        raise ValueError("expected a final decision for this contract")
    arch = _normalise_arch(experiment["arch"])
    state = experiment["state"]
    if arch not in ("sm110", "sm87") or not STATE_PATTERN.fullmatch(state):
        raise ValueError("unsupported architecture or invalid state")
    patch = Path(experiment["patch"])
    patch_hash = hashlib.sha256(patch.read_bytes()).hexdigest()
    if contract["recipe"]["frozen_files"].get(str(patch)) != patch_hash:
        raise ValueError("candidate patch does not match the evaluated contract")
    row = {field: experiment[field] for field in
           ("technique", "precondition", "cause", "board", "date", "revision", "model")}
    row.update(status=decision["status"], reason=decision["reason"], operator=decision["operator"],
               patch_sha256=patch_hash, decision_sha256=hashlib.sha256(args.decision.read_bytes()).hexdigest(),
               measurement=decision["looks"][-1] if decision["looks"] else None)
    if row["status"] == "promoted":
        if (not row["measurement"] or not row["measurement"]["passed"]
                or decision["next_baseline"] != contract["recipe"]["candidate"]):
            raise ValueError("promotion is missing its passed measurement or baseline")
        row["verified_on"] = {field: row[field] for field in ("board", "date", "revision")}
    directory = args.catalog / arch
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{state}.results.yaml"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog = yaml.safe_load(path.read_text()) if path.is_file() else {"results": {}}
        if key in catalog["results"]:
            if catalog["results"][key] != row:
                raise ValueError("conflicting measurement for a recorded contract")
            return 0
        catalog["results"][key] = row
        fd, temporary = tempfile.mkstemp(dir=directory)
        try:
            with os.fdopen(fd, "w") as stream:
                yaml.safe_dump(catalog, stream, sort_keys=False)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    print(path)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    arch = _normalise_arch(args.arch)
    directory = CATALOG / arch
    if not directory.exists():
        print(f"no_verified_page(arch={arch}, state=*)")
        print(f"covered archs: {', '.join(_arch_dirs())}")
        return 0
    for path in sorted(directory.glob("*.yaml")):
        page = yaml.safe_load(path.read_text())
        n = len(page.get("techniques") or [])
        print(f"{arch}/{path.stem}: {n} techniques")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kernel_wiki", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lookup = sub.add_parser("lookup", help="techniques for one state")
    p_lookup.add_argument("--arch", required=True)
    p_lookup.add_argument("--state", required=True,
                          help="streaming_deficit | wave_deficit | side_contention | ...")
    p_lookup.add_argument("--limit", type=int, default=20)
    p_lookup.add_argument("--cause")
    p_lookup.add_argument("--catalog", type=Path)
    p_lookup.add_argument("--model")
    p_lookup.add_argument("--operator")
    p_lookup.add_argument("--json", dest="as_json", action="store_true")
    p_lookup.set_defaults(func=cmd_lookup)

    p_list = sub.add_parser("list", help="what is covered for one chip")
    p_list.add_argument("--arch", required=True)
    p_list.set_defaults(func=cmd_list)

    record = sub.add_parser("record", help="record a measured KDA decision in a writable catalog")
    for option in ("catalog", "experiment", "contract", "decision"):
        record.add_argument(f"--{option}", type=Path, required=True)
    record.set_defaults(func=cmd_record)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError, OSError) as error:
        print(f"kernel_wiki: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
