"""Nominal performance formulas from the theoretical-perf-table prototype."""

from __future__ import annotations

import math

DTYPE_BYTES = {"fp8": 1, "int8": 1, "uint8": 1, "fp16": 2, "bf16": 2, "fp32": 4}


def count(value, field: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def number(value, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{field} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def workload(kind: str, params: dict) -> tuple[int, int, int, str]:
    """Return estimated input bytes, output bytes, FLOPs, and compute precision."""
    if kind == "gemm":
        m, n, k = (count(params[key], key) for key in ("m", "n", "k"))
        batch = count(params.get("batch", 1), "batch")
        a, b, c = (DTYPE_BYTES[params[key]] for key in ("dtype_a", "dtype_b", "dtype_c"))
        read = batch * (m * k * a + k * n * b)
        write = batch * m * n * c
        flops = batch * 2 * m * n * k
        return read, write, flops, params["precision"]
    if kind == "traffic":
        read, write, flops = (count(params[key], key, 0) for key in ("read_bytes", "write_bytes", "flops"))
        if read + write + flops == 0:
            raise ValueError("traffic must describe some work")
        return read, write, flops, params["precision"]
    raise ValueError(f"unsupported workload kind {kind!r}")


def nominal_cost(work: dict, hardware: dict) -> dict:
    calls = count(work["calls"], "logical calls")
    read, write, flops, precision = workload(work["kind"], work["params"])
    fields = hardware["fields"]
    bandwidth = fields["memory_bandwidth_bytes_s"]
    peak = fields[hardware["precision_for_roof"][precision]] if flops else None
    for field in (bandwidth, peak):
        if field is not None and field["source_kind"] not in ("nominal", "derived", "claimed", "spec"):
            raise ValueError(f"roofline for {precision} requires a nominal hardware value")
        if field is not None and not str(field["source"]).strip():
            raise ValueError("hardware value needs a source")
    memory = (read + write) / number(bandwidth["value"], "bandwidth", positive=True)
    compute = flops / number(peak["value"], "compute peak", positive=True) if peak else 0.0
    return {
        **work,
        "estimated_read_bytes_per_call": read,
        "estimated_write_bytes_per_call": write,
        "flops_per_call": flops,
        "nominal_ms": max(memory, compute) * calls * 1000,
        "limiting_roof": "memory" if memory >= compute else "compute",
        "bandwidth": bandwidth,
        "compute_peak": peak,
    }
