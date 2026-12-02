---
name: ncu-report
description: Diagnose why a CUDA kernel is slow on NVIDIA Thor (sm_110, GB10B) or Jetson Orin (sm_87, GB10B/GA10B) — and refuse to guess when the chip cannot answer. Use when profiling a kernel, reading an ncu report, asking "为什么这个 kernel 慢" / "profile 一下" / "这个算子还有多少空间", or when you already have a bandwidth gap from the graph-level tool and need the cause. Not for Blackwell B200 (sm_100) diagnosis — that profile is unverified here.
---

# ncu-report — cause, not a report

**Golden rule: a cause is either measured or declared unassessable. It is never inferred.**

This skill answers one question about one kernel: *of the eight known reasons a kernel
fails to reach its roof, which one is this?* Everything else — how much time is recoverable,
whether a change helped, what the end-to-end effect was — belongs to the graph-level tool.

## What it is not

- It does not decide **what to optimise**. That is the flow analysis (which node, how many µs).
- It does not decide **whether a change worked**. That is paired end-to-end A/B.
- It does not carry optimising knowledge. That is the technique catalog, keyed by
  `(arch, cause)`.

The split is deliberate: this skill produces the middle column — the **why** — and nothing else.

## Quickstart

```bash
# 1. Prove what this machine can actually answer, before trusting anything.
python3 -m ncu_report probe --arch sm110        # Thor
python3 -m ncu_report probe --arch sm87         # Orin

# 2. Collect. `-o` is mandatory: with --csv to stdout, the target program's own
#    output is interleaved into the CSV and silently corrupts it.
python3 -m ncu_report collect --arch sm110 --app ./bench --kernel my_kernel \
        -o run.ncu-rep --set full

# 3. Diagnose.
python3 -m ncu_report judge --arch sm110 --report run.ncu-rep
python3 -m ncu_report judge --arch sm110 --report raw.csv --show-slots
```

Requirements: `pip install pyyaml`. `ncu_report` (the Nsight Python module) is **not**
required — everything is parsed from `ncu --csv`.

## The eight causes

Fixed set. Adding one is a design change, not an extension.

| cause | means | first thing to try |
|---|---|---|
| `dram_bound_no_window` | already at DRAM throughput | do not prefetch into it; move fewer bytes |
| `uncoalesced` | warps read more sectors than they need | vectorise / swizzle the tile |
| `smem_bank_conflict` | shared accesses collide | pad the leading dimension |
| `insufficient_occupancy` | too few warps to hide latency | cut registers/smem per block |
| `wave_tail` | last wave underfilled | tile so CTA count divides the SM count |
| `scoreboard_stall` | warps wait on memory | raise memory-level parallelism |
| `issue_throttle` | issue slots/queues saturated | fewer instructions per byte |
| `unknown` | not enough evidence | collect more, or read the report |

Causes can co-occur; the output is ranked, with `primary` first. A cause whose slots the
chip cannot provide is listed as **unassessable with the reason** — it is never silently
demoted to a different answer.

## Hardware profiles, and why they exist

`hardware/<arch>.yaml` maps each semantic slot to the metric that answers it on that chip,
or to `null` with a stated reason. Rules read slots, never metric names, so the same numbers
produce the same verdict on every chip.

`probe` is the self-certification step: it reports which slots resolve here and which do not.
**Read its output before believing any diagnosis.**

Three things measured the hard way on Thor/Orin, all encoded in the profiles:

1. **`ncu --query-metrics` in base mode is not an availability oracle.** The entire `dram__`
   and `launch__` families are missing from that listing on these chips yet present and
   collectable. Gating on the base listing produces a profile that claims the chip cannot
   measure bandwidth — and a rule that then never fires.
2. **`--query-metrics-mode suffix` is not authoritative either.** It answers "does this
   *base* name have suffixes", and rejects names that a real report nonetheless contains.
   The only ground truth is a report you actually collected.
3. **`--cache-control none` is a correctness requirement here.** With the default, ncu
   flushes caches between replay passes and every L2-resident kernel reports ~11% hit rate.
   Anyone measuring a prefetch change with defaults will conclude the opposite of the truth.

## When the GPU is busy

`CUDA-capable device(s) is/are busy or unavailable` during collection, followed by
`No kernels were profiled`, usually means **someone else holds the GPU**, not that the
kernel or the invocation is wrong. Check `nvidia-smi --query-gpu=compute_mode` and the
compute-apps list first. `Exclusive_Process` plus an X server is enough to cause it.
Never kill another user's process to get a profiling slot.

## Stall data needs `--set full`

Per-warp stall percentages live in `WarpStateStats`/`SchedulerStats`, which `--set detailed`
does not collect. A lighter set still shows `smsp__pcsamp_warps_issue_stalled_*` columns,
but they read 0 without PM sampling. The parser detects that and says so rather than
reporting "no stall data".

## Extending to a new chip

Add `hardware/<arch>.yaml`, run `probe`, and copy what it reports into the file. Do not
copy metric names from another architecture — that is exactly how the B200-bound version
of this skill ended up being bypassed and replaced with hand-rolled `ncu` calls.
