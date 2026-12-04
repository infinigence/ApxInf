"""Hardware profiles: what one GPU can answer, in the shared vocabulary.

A profile never contains a rule. It only says "on this chip, semantic slot X
is read from metric Y", or "this chip cannot answer X, here is why".
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from .vocab import BASE_SLOTS, DERIVED_SLOTS, SLOTS

HARDWARE_DIR = Path(__file__).resolve().parents[2] / "hardware"


class ProfileError(ValueError):
    """A profile is malformed or contradicts the vocabulary."""


@dataclass(frozen=True)
class Profile:
    arch: str
    chip: str | None
    device_name: str
    compute_capability: str
    time_unit: str
    peak_bw_gbps: float | None
    peak_bw_source: str
    verified: bool
    verified_on: dict[str, Any]
    ncu: dict[str, Any]
    metrics: dict[str, tuple[str, ...]]
    why_null: dict[str, str]
    limits: tuple[dict[str, str], ...]
    path: Path
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    # -- construction ------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "Profile":
        path = Path(path)
        if not path.exists():
            raise ProfileError(f"no such profile: {path}")
        data = yaml.safe_load(path.read_text())
        return cls.from_mapping(data, path)

    @classmethod
    def for_arch(cls, arch: str, hardware_dir: Path | None = None) -> "Profile":
        """Load ``hardware/<arch>.yaml``; ``arch`` accepts the file stem or the
        ``arch:`` value inside it."""
        hardware_dir = hardware_dir or HARDWARE_DIR
        stem = arch.replace("_", "").replace("-", "")
        for path in sorted(hardware_dir.glob("*.yaml")):
            if path.stem.replace("-", "") == stem:
                return cls.load(path)
        for path in sorted(hardware_dir.glob("*.yaml")):
            profile = cls.load(path)
            if profile.arch.replace("_", "").lower() == stem.lower():
                return profile
        raise ProfileError(
            f"unknown arch {arch!r}; known: {[p.stem for p in hardware_dir.glob('*.yaml')]}"
        )

    @classmethod
    def from_mapping(cls, data: dict[str, Any], path: Path) -> "Profile":
        for key in ("arch", "metrics"):
            if key not in data:
                raise ProfileError(f"{path}: missing required key {key!r}")

        metrics_raw = data["metrics"] or {}
        unknown = set(metrics_raw) - set(SLOTS)
        derived = set(metrics_raw) & set(DERIVED_SLOTS)
        if unknown:
            raise ProfileError(f"{path}: unknown slots {sorted(unknown)}")
        if derived:
            raise ProfileError(
                f"{path}: {sorted(derived)} are derived by the parser and must not be mapped"
            )

        metrics: dict[str, tuple[str, ...]] = {}
        for slot in SLOTS:
            value = metrics_raw.get(slot)
            if value is None:
                continue
            names = (value,) if isinstance(value, str) else tuple(value)
            if not names or not all(isinstance(n, str) and n for n in names):
                raise ProfileError(f"{path}: {slot} must be a metric name or a non-empty list")
            metrics[slot] = names

        return cls(
            arch=str(data["arch"]),
            chip=data.get("chip"),
            device_name=str(data.get("device_name", data["arch"])),
            compute_capability=str(data.get("compute_capability", "")),
            time_unit=str(data.get("time_unit", "ns")),
            peak_bw_gbps=(float(data["peak_bw_gbps"]) if data.get("peak_bw_gbps") else None),
            peak_bw_source=str(data.get("peak_bw_source", "")),
            verified=bool(data.get("verified", False)),
            verified_on=dict(data.get("verified_on") or {}),
            ncu=dict(data.get("ncu") or {}),
            metrics=metrics,
            why_null={k: str(v) for k, v in (data.get("why_null") or {}).items()},
            limits=tuple(dict(x) for x in (data.get("limits") or ())),
            path=path,
            raw=copy.deepcopy(data),
        )

    # -- queries -----------------------------------------------------------
    def candidates(self, slot: str) -> tuple[str, ...]:
        """Metric names that could answer ``slot``, best first. Empty when the
        profile says this chip cannot answer it."""
        return self.metrics.get(slot, ())

    def resolves(self, slot: str) -> bool:
        return bool(self.metrics.get(slot))

    def reason(self, slot: str) -> str:
        """Why this chip cannot answer ``slot``, for an honest report."""
        if slot in self.why_null:
            return f"{slot}: {self.why_null[slot]}"
        return f"{slot}: not mapped for {self.arch}"

    def unassessable_slots(self) -> tuple[str, ...]:
        return tuple(s for s in BASE_SLOTS if not self.resolves(s))

    def requiring_sudo(self) -> bool:
        return bool(self.ncu.get("requires_sudo", False))

    def chip_arg(self) -> str | None:
        if self.ncu.get("query_metrics_needs_chip") and self.chip:
            return self.chip
        return None

    def default_cache_control(self) -> str | None:
        return self.ncu.get("default_cache_control")

    def bin_candidates(self) -> Iterable[str]:
        return self.ncu.get("binary_candidates") or ("ncu",)


def pick(pairs: Iterable[tuple[str, float | None]], available: Iterable[str]) -> str | None:
    """Return the first candidate name present in ``available``."""
    have = set(available)
    for name, _value in pairs:
        if name in have:
            return name
    return None
