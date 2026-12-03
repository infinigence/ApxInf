"""Locate ncu, prove what this machine can actually answer, and build commands.

The probe is the point of this module. A skill that cannot say "this chip has
no dram__ counters" gets bypassed by the agent and replaced with hand-rolled
ncu calls — which is exactly what happened on Thor before this rewrite.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .profile import Profile
from .vocab import BASE_SLOTS


class NcuError(RuntimeError):
    pass


@dataclass
class Probe:
    binary: str | None = None
    version: str = ""
    sudo: bool = False
    chip_query_ok: bool = False
    query_metrics_hint: str = ""
    cache_control_none: bool = False
    slots_ok: dict[str, str] = field(default_factory=dict)
    slots_missing: dict[str, str] = field(default_factory=dict)
    sections: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.binary is not None and self.chip_query_ok and bool(self.slots_ok)


def _run(argv: list[str], timeout: int = 120, stdin_text: str | None = None) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout,
            input=stdin_text if stdin_text is not None else None,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def sudo_password() -> str | None:
    """Set NCU_SUDO_PASSWORD to let the skill use `sudo -S`.

    Deliberately an environment variable rather than a profile field: the
    password must never end up in a file that gets committed or copied around.
    """
    return os.environ.get("NCU_SUDO_PASSWORD") or None


def find_binary(profile: Profile) -> str | None:
    for candidate in profile.bin_candidates():
        found = shutil.which(candidate)
        if found:
            return found
        path = Path(candidate)
        if path.is_file():
            return str(path)
    return None


def _ncu(profile: Profile, binary: str, sudo: bool, *args: str, timeout: int = 120):
    """Run ncu, feeding a password to `sudo -S` when one is configured."""
    return _run(_argv(profile, binary, sudo, *args), timeout=timeout,
                stdin_text=_stdin_for_sudo(sudo))


def _sudo_ok(binary: str) -> bool:
    password = sudo_password()
    if password:
        code, _, _ = _run(["sudo", "-S", "-v"], timeout=30, stdin_text=password + "\n")
        return code == 0
    # Boards may authorize only the profiler via sudoers.
    code, _, _ = _run(["sudo", "-n", binary, "--version"], timeout=20)
    return code == 0


def _argv(profile: Profile, binary: str, sudo: bool, *args: str) -> list[str]:
    if not sudo:
        return [binary, *args]
    password = sudo_password()
    prefix = ["sudo", "-S"] if password else ["sudo", "-n"]
    return [*prefix, binary, *args]


def _stdin_for_sudo(sudo: bool) -> str | None:
    password = sudo_password()
    return password + "\n" if (sudo and password) else None


def _base(name: str) -> str:
    """`sm__warps_active.avg.pct_of_peak_sustained_active` -> `sm__warps_active`."""
    return name.split(".", 1)[0]


def resolves(
    profile: Profile, binary: str, sudo: bool, name: str, cache: dict[str, set[str]]
) -> bool:
    """Does this exact metric name exist on this chip?

    Measured the hard way: `--query-metrics` in base mode is NOT an availability
    oracle (dram__ and launch__ are missing from it on Thor/Orin yet present in
    reports), and `--query-metrics-mode suffix --metrics <full name with suffix>`
    returns nothing because the argument is parsed as a base name. The only
    reliable question is: ask for the base name's suffixes and look for the full
    name in the answer.
    """
    base = _base(name)
    if base not in cache:
        chip_args = ["--chips", profile.chip] if profile.chip_arg() else []
        code, stdout, _ = _ncu(profile, binary, sudo, "--query-metrics", "--query-metrics-mode",
             "suffix", *chip_args, "--metrics", base, timeout=120)
        cache[base] = {
            line.split()[0] for line in stdout.splitlines() if line.strip()
        } if code == 0 else set()
    listed = cache[base]
    return name in listed or (name == base and bool(listed))


def probe(profile: Profile, *, binary: str | None = None, force_sudo: bool | None = None) -> Probe:
    out = Probe()
    out.binary = binary or find_binary(profile)
    if out.binary is None:
        out.query_metrics_hint = (
            f"ncu not found; looked for {list(profile.bin_candidates())}"
        )
        return out

    want_sudo = profile.requiring_sudo() if force_sudo is None else force_sudo
    out.sudo = want_sudo and _sudo_ok(out.binary)

    code, stdout, stderr = _ncu(profile, out.binary, out.sudo, "--version", timeout=60)
    out.version = (stdout or stderr).strip().splitlines()[0] if (stdout or stderr).strip() else ""
    version_match = re.search(r"Version\s+([\d.]+)", out.version)
    if version_match:
        out.version = version_match.group(1)

    code, help_stdout, _ = _ncu(profile, out.binary, out.sudo, "--help", timeout=60)
    out.cache_control_none = "--cache-control" in help_stdout

    code, sets_stdout, _ = _ncu(profile, out.binary, out.sudo, "--list-sections", timeout=120)
    if code == 0:
        out.sections = [
            line.split()[0]
            for line in sets_stdout.splitlines()
            if line and not line.startswith(("-", " ")) and " " in line
        ]

    cache: dict[str, set[str]] = {}
    for slot in BASE_SLOTS:
        candidates = profile.candidates(slot)
        if not candidates:
            out.slots_missing[slot] = profile.reason(slot)
            continue
        hit = next(
            (c for c in candidates if resolves(profile, out.binary, out.sudo, c, cache)),
            None,
        )
        if hit:
            out.slots_ok[slot] = hit
            out.chip_query_ok = True
        else:
            out.slots_missing[slot] = (
                f"{slot}: none of {list(candidates)} resolve on chip {profile.chip or '?'}"
            )
    if not out.chip_query_ok:
        out.query_metrics_hint = "no slot resolved; ncu cannot enumerate metrics on this device"
    return out


def render_probe(profile: Profile, result: Probe) -> str:
    lines = [f"arch={profile.arch} chip={profile.chip} device={profile.device_name}"]
    if result.binary is None:
        lines.append(f"FAIL {result.query_metrics_hint}")
        return "\n".join(lines)
    lines.append(f"binary={result.binary}  version={result.version or 'unknown'}  sudo={result.sudo}")
    lines.append(f"cache-control-none={'yes' if result.cache_control_none else 'NO'}")
    if not result.chip_query_ok:
        lines.append(f"FAIL metric enumeration: {result.query_metrics_hint}")
        return "\n".join(lines)
    lines.append(f"slots resolvable: {len(result.slots_ok)}/{len(BASE_SLOTS)}")
    if result.slots_missing:
        lines.append("unavailable on this chip:")
        for slot, why in sorted(result.slots_missing.items()):
            lines.append(f"  - {why}")
    return "\n".join(lines)


def build_collect_command(
    profile: Profile,
    *,
    binary: str,
    sudo: bool,
    app: list[str] | None = None,
    kernel_name: str | None = None,
    out: str | None = None,
    set_name: str = "detailed",
    extra: list[str] | None = None,
) -> list[str]:
    argv = _argv(profile, binary, sudo, "--set", set_name, "--csv")

    cache_control = profile.default_cache_control()
    if cache_control:
        # FM-7: the default flushes caches between replay passes, which makes
        # every L2-resident kernel look miss-bound. This is a correctness
        # requirement for prefetch work, not a nicety.
        argv += ["--cache-control", cache_control]

    argv += ["--target-processes", "all"]
    if kernel_name:
        argv += ["--kernel-name", f"regex:{kernel_name}"]
    if out:
        argv += ["-o", out, "--force-overwrite"]
    if extra:
        argv += extra
    if app is None:
        raise NcuError("build_collect_command needs a target application")
    return argv + ["--"] + list(app)
