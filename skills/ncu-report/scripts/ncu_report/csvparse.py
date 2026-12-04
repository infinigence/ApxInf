"""Read ``ncu --csv`` output into semantic slots.

We parse the CSV rather than the ``ncu_report`` Python module on purpose: the
module ships with the full Nsight Compute install and is not importable from
the system Python on Jetson images, while ``ncu --csv`` works everywhere.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field

from .profile import Profile
from .vocab import SECTOR_BYTES

_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_TIME_SCALE = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}

# Metric names we can compare exactly; anything else is treated as a prefix and
# stripped at the first "." so that "sm__x" matches "sm__x.avg.pct".
# "avg" is preferred over "sum"/"max" because a warp-level percentage averaged
# across sub-units is what the thresholds in vocab.py were reasoned about with.


class ParseError(ValueError):
    pass


@dataclass
class Measurements:
    """Resolved metric values, keyed by semantic slot."""

    values: dict[str, float] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)

    def get(self, slot: str) -> float | None:
        return self.values.get(slot)

    def source(self, slot: str) -> str | None:
        return self.sources.get(slot)

    def why_missing(self, slot: str) -> str:
        return self.missing.get(slot, f"{slot}: not present in this report")


def _to_float(cell: str) -> float | None:
    """ncu writes suffixes ("%", "cycle", "byte/s"); take the leading number."""
    if cell is None:
        return None
    text = cell.strip().replace(",", "")
    if not text or text in {"--", "-", "n/a", "N/A"}:
        return None
    match = _FLOAT_RE.match(text)
    return float(match.group(0)) if match else None


def read_rows(text: str) -> tuple[list[dict[str, str]], str, dict[str, str]]:
    """Parse ncu CSV, retaining the wide-format metric units.

    ``ncu --csv --page raw`` emits a **wide** table: one column per metric and
    a units row (``%``, ``byte``, ...) immediately under the header, which must
    not be mistaken for data. ``ncu --import x.ncu-rep --csv`` emits a **long**
    table with Metric Name / Metric Unit / Metric Value columns.

    Production notes: run ncu with ``-o report.ncu-rep`` and import it, rather
    than letting ``--csv`` write to stdout — the target program's own stdout is
    interleaved into the CSV and corrupts it.
    """
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if not rows:
        raise ParseError("empty CSV")

    header = rows[0]
    if "Metric Name" in header:
        names = header
        out = []
        for row in rows[1:]:
            if len(row) < len(names):
                continue
            out.append(dict(zip(names, row)))
        return [r for r in out if r.get("Metric Name")], "long", {}

    # Wide format: skip the units row, which has no kernel identity.
    identity = next((i for i, col in enumerate(header) if col in {"ID", "Kernel Name"}), 0)
    out = []
    units = {}
    for row in rows[1:]:
        if len(row) < len(header):
            continue
        if not row[identity].strip():
            units.update(zip(header, row))
            continue
        out.append(dict(zip(header, row)))
    if not out:
        raise ParseError("wide CSV had a header but no data rows")
    return out, "wide", units


def parse(text: str, profile: Profile) -> Measurements:
    rows, fmt, wide_units = read_rows(text)
    present = set(rows[0]) if fmt == "wide" else {r["Metric Name"] for r in rows}

    chosen: dict[str, str] = {}
    for slot, candidates in profile.metrics.items():
        hit = next((name for name in candidates if name in present), None)
        if hit:
            chosen[slot] = hit

    totals: dict[str, float] = {}
    wanted = set(chosen.values())
    duration_metric = chosen.get("time.duration_ns")

    def add_value(name: str, cell: str, unit: str) -> None:
        value = _to_float(cell)
        if value is None:
            return
        if name == duration_metric and unit.strip():
            unit = unit.strip().replace("µ", "u").replace("μ", "u")
            if unit not in _TIME_SCALE or profile.time_unit not in _TIME_SCALE:
                raise ParseError(f"unsupported duration unit: {unit!r} → {profile.time_unit!r}")
            value *= _TIME_SCALE[unit] / _TIME_SCALE[profile.time_unit]
        totals[name] = totals.get(name, 0.0) + value

    for row in rows:
        if fmt == "long":
            name = row["Metric Name"]
            if name not in wanted:
                continue
            add_value(name, row.get("Metric Value", ""), row.get("Metric Unit", ""))
            continue
        # Wide: every column is a candidate, so take them all.
        for name in wanted:
            add_value(name, row.get(name, ""), wide_units.get(name, ""))

    out = Measurements()
    for slot in profile.metrics:
        name = chosen.get(slot)
        if name is None:
            out.missing[slot] = profile.reason(slot)
            continue
        if name not in totals:
            out.missing[slot] = f"{slot}: {name} has no numeric value in this report"
            continue
        out.values[slot] = totals[name]
        out.sources[slot] = name

    _add_derived(out, profile)
    return out


def _add_derived(m: Measurements, profile: Profile) -> None:
    sectors = m.get("l1.sectors_global_ld")
    requests = m.get("l1.requests_global_ld")
    if sectors is not None and requests:
        m.values["l1.sectors_per_request"] = sectors / requests
        m.sources["l1.sectors_per_request"] = f"{m.source('l1.sectors_global_ld')} / {m.source('l1.requests_global_ld')}"
    else:
        m.missing["l1.sectors_per_request"] = (
            "l1.sectors_per_request: needs both global-load sectors and requests"
        )

    grid = m.get("launch.grid_size")
    sms = m.get("launch.sm_count")
    if grid is not None and sms:
        remainder = grid % sms
        # Tail loss is wasted CTA slots relative to the WHOLE grid, not relative
        # to one wave. 16384 CTAs on 20 SMs leaves 16 slots empty in the last
        # wave — but that is one wave out of 819, i.e. 0.1% of the work, and
        # restructuring the kernel for it would be pure waste. Measuring the
        # last wave alone would have called that a 0.8 loss.
        m.values["launch.tail_loss"] = 0.0 if remainder == 0 else (sms - remainder) / grid
        m.sources["launch.tail_loss"] = "derived: (sm_count - grid mod sm_count) / grid"
    else:
        m.missing["launch.tail_loss"] = (
            "launch.tail_loss: needs grid size and SM count"
        )

    # DRAM bandwidth from L2 misses. On the Jetson SoCs the direct dram__
    # utilisation counter reads 0 for kernels that demonstrably do touch DRAM,
    # so the number that gets trusted is derived from L2 miss sectors instead:
    # every sector that misses L2 was fetched from DRAM, 32 B at a time.
    miss = m.get("l2.miss_sectors")
    duration = m.get("time.duration_ns")
    if miss is not None and duration:
        seconds = duration * _TIME_SCALE.get(profile.time_unit, 1e-9)
        bytes_read = miss * SECTOR_BYTES
        bps = bytes_read / seconds if seconds > 0 else None
        if bps is not None:
            m.values["dram.read_bps"] = bps
            m.sources["dram.read_bps"] = (
                f"derived: {m.source('l2.miss_sectors')} x {SECTOR_BYTES} B / duration"
            )
            if profile.peak_bw_gbps:
                m.values["dram.util_pct.derived"] = 100.0 * bps / (profile.peak_bw_gbps * 1e9)
                m.sources["dram.util_pct.derived"] = (
                    f"derived: dram.read_bps / {profile.peak_bw_gbps:g} GB/s "
                    f"({profile.peak_bw_source or 'profile'})"
                )

    # Stall shares. Unit-agnostic on purpose: `--set full` gives percentages of
    # warp-active cycles, `--set detailed` gives PM-sampling sample counts, and
    # their ratio is the only thing that means the same on both.
    stall_keys = [k for k in m.values if k.startswith("stall.")]
    total = sum(m.values[k] for k in stall_keys)
    if total > 0:
        for key in stall_keys:
            m.values[f"{key}.share"] = m.values[key] / total
            m.sources[f"{key}.share"] = f"derived: {key} / sum(stalls)"
    elif stall_keys:
        # The columns exist but are all zero: the report was collected without
        # the sections that populate them. Say so — silently degrading to
        # "no stall data" is how a diagnosis goes wrong without anyone noticing.
        for key in stall_keys:
            m.missing[key] = (
                f"{key}: resolved but reads 0 — stalls need --set full "
                "(WarpStateStats / PmSampling)"
            )
