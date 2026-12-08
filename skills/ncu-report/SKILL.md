---
name: ncu-report
description: Diagnose CUDA kernel bottlenecks with Nsight Compute on NVIDIA Thor (SM110, sm_110a, GB10B) and Jetson Orin (SM87, sm_87, GA10B). Use for ncu reports and raw CSVs, low bandwidth or stalls, "为什么这个 kernel 慢", and when end-to-end optimization reaches a specific Thor or Orin kernel. Reports the measured cause or marks it unassessable.
---

# ncu-report — cause, not a report

**Golden rule: a cause is either measured or declared unassessable. It is never inferred.**

This skill answers one question about one kernel: *of the eight known reasons a kernel
fails to reach its roof, which one is this?* Everything else — how much time is recoverable,
whether a change helped, what the end-to-end effect was — belongs to the graph-level tool.

## What it is not

- It does not decide **what to optimise**. That is the flow analysis (which node, how many µs).
- It does not decide **whether a change worked**. That is paired end-to-end A/B.
- The project [kernel-wiki skill](../kernel-wiki/SKILL.md) looks up measured
  techniques by architecture and bottleneck state after diagnosis.

The split is deliberate: this skill produces the middle column — the **why** — and nothing else.

## Run from the repository root

Use a Python interpreter with PyYAML. If `python3 -c 'import yaml'` fails,
use `devlocal/kernel-tuning-skills/.venv/bin/python` in the commands below.
To create that interpreter, run `python3 -m venv devlocal/kernel-tuning-skills/.venv`
and `devlocal/kernel-tuning-skills/.venv/bin/python -m pip install PyYAML`.

- **Existing raw CSV.** Run
  `PYTHONPATH=skills/ncu-report/scripts python3 -m ncu_report judge --arch sm110 --report raw.csv --show-slots`.
  This runs offline. Use `--arch sm87` for Orin. Report the primary cause and its measured evidence.
- **Existing `.ncu-rep`.** Run the same `judge` command with that file and an
  available `ncu` for CSV export.
- **New collection.** On the target board, run
  `PYTHONPATH=skills/ncu-report/scripts python3 -m ncu_report probe --arch sm110`.
  Then run
  `PYTHONPATH=skills/ncu-report/scripts python3 -m ncu_report collect --arch sm110 --kernel my_kernel -o run.ncu-rep --set full --timeout-s 180 --app ./bench`.
  Put collector options before `--app`. Arguments after the executable go to the target program.
  Exporting from `.ncu-rep` keeps the target program's output out of the CSV.
  Diagnose the resulting report with `judge`.

When `judge` returns `unknown`, a relevant rule is `unassessable`, or the
collection fails, read the [profiling methods to qualify on the target board](references/unverified-profiling.md).
Record the missing evidence and use the methods to plan a targeted capture.
Keep the recorded verdict until a matching report supports a new `judge` result.

`collect` defaults to 300 seconds for the application and replay. Exit 124 means
the collection timed out and its managed processes were cleaned up. Elevated
collection uses a delegated cgroup v2 scope on the board via `systemd-run --user`.
Run it where the board account has a working user systemd manager. After a
timeout or interruption, check GPU occupancy before retrying. A matching
isolated launch can provide the diagnosis when it preserves the workload
geometry and relevant memory and replay conditions.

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

Collection details for Thor and Orin:

1. **`ncu --query-metrics` in base mode is not an availability oracle.** The entire `dram__`
   and `launch__` families are missing from that listing on these chips yet present and
   collectable. Gating on the base listing produces a profile that claims the chip cannot
   measure bandwidth — and a rule that then never fires.
2. **`--query-metrics-mode suffix` is not authoritative either.** It answers "does this
   *base* name have suffixes", and rejects names that a real report nonetheless contains.
   The only ground truth is a report you actually collected.
3. The Thor profile uses `--cache-control none` to preserve cache state during
   replay. Evaluate prefetch gains with paired end-to-end A/B measurements and
   use Nsight Compute to diagnose the observed behavior.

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
