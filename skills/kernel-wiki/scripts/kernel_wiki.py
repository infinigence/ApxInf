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
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog"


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
    page = load_page(args.arch, args.state)
    if page is None:
        print(f"no_verified_page(arch={_normalise_arch(args.arch)}, state={args.state})")
        known = _arch_dirs()
        print(f"covered archs: {', '.join(known)}")
        return 0
    print(render_lookup(args.arch, args.state, page, args.limit))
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
    p_lookup.set_defaults(func=cmd_lookup)

    p_list = sub.add_parser("list", help="what is covered for one chip")
    p_list.add_argument("--arch", required=True)
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
