"""Hardware-independent vocabulary for ncu-based cause diagnosis.

Two things live here and nowhere else:

* the **semantic slot** vocabulary — what a diagnostic question is called,
  independent of which metric a given GPU uses to answer it;
* the **cause** enum — the fixed set of diagnoses this skill can return.

Hardware differences belong in ``hardware/*.yaml``, never in this file.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Causes
# --------------------------------------------------------------------------
# The enum is frozen: adding a cause is a design change, not an extension.
# Order is precedence, used to break ties between equal scores.
#   dram_bound_no_window first: if DRAM is already saturated, nothing else
#   you do to this kernel can pay off, so it must win over any secondary
#   symptom.
CAUSE_ORDER: tuple[str, ...] = (
    "dram_bound_no_window",
    "uncoalesced",
    "smem_bank_conflict",
    "insufficient_occupancy",
    "wave_tail",
    "scoreboard_stall",
    "issue_throttle",
    "unknown",
)

CAUSE_FIX: dict[str, str] = {
    "dram_bound_no_window": (
        "already at DRAM throughput: do not prefetch into this node; "
        "reduce bytes moved (fusion, narrower dtype) or accept it"
    ),
    "uncoalesced": (
        "loads issue more sectors than a warp needs: make the access "
        "contiguous per warp (vectorize, transpose in smem, swizzle the tile)"
    ),
    "smem_bank_conflict": (
        "shared-memory accesses collide on banks: pad the leading dimension "
        "or change the swizzle"
    ),
    "insufficient_occupancy": (
        "too few warps resident to hide latency: cut registers/smem per block, "
        "raise the block count, or move state to shared memory"
    ),
    "wave_tail": (
        "the last wave is underfilled: change the tile so CTA count divides "
        "the SM count, or use a smaller/more granular decomposition"
    ),
    "scoreboard_stall": (
        "warps wait on memory: raise memory-level parallelism (deeper "
        "pipeline, more in-flight requests) rather than adding compute"
    ),
    "issue_throttle": (
        "issue slots or queues are saturated: reduce instruction count per "
        "byte, or shift work off the throttled pipe"
    ),
    "unknown": "no rule fired with enough evidence; collect more slots or read the report",
}

# --------------------------------------------------------------------------
# Stall reasons (ncu's own set, kept verbatim)
# --------------------------------------------------------------------------
STALL_REASONS: tuple[str, ...] = (
    "long_scoreboard",
    "short_scoreboard",
    "mio_throttle",
    "lg_throttle",
    "math_pipe_throttle",
    "not_selected",
    "wait",
    "barrier",
    "drain",
    "misc",
    "no_instruction",
    "sleeping",
    "dispatch_stall",
    "membar",
    "branch_resolving",
    "tex_throttle",
    "selected",
    "imc_miss",
)

# Stalls that mean "the pipes are full" rather than "we are waiting".
THROTTLE_STALLS: frozenset[str] = frozenset(
    {"mio_throttle", "lg_throttle", "math_pipe_throttle", "not_selected"}
)

# --------------------------------------------------------------------------
# Semantic slots
# --------------------------------------------------------------------------
# A profile maps each of these to a concrete metric name on one GPU. A slot a
# profile cannot answer is set to null, and every rule that needs it degrades
# to "unassessable" instead of guessing.
BASE_SLOTS: tuple[str, ...] = (
    "time.duration_ns",
    "sm.util_pct",
    "l2.util_pct",
    "dram.util_pct",
    "occ.achieved_pct",
    "occ.achieved_warps",
    "occ.theoretical_pct",
    "launch.grid_size",
    "launch.block_size",
    "launch.sm_count",
    "launch.waves_per_sm",
    "l2.miss_sectors",
    "l1.sectors_global_ld",
    "l1.requests_global_ld",
    "smem.bank_conflicts",
    "smem.wavefronts",
    "smem.conflict_nway",
    "regs.per_thread",
    "smem.bytes_per_block",
)

STALL_SLOTS: tuple[str, ...] = tuple(f"stall.{r}" for r in STALL_REASONS)

# Slots derived by the parser from other slots; profiles must not define them.
DERIVED_SLOTS: tuple[str, ...] = (
    "l1.sectors_per_request",
    "launch.tail_loss",
    "dram.read_bps",
    "dram.util_pct.derived",
)

SECTOR_BYTES = 32
"""Bytes moved per L2 sector. Fixed on every NVIDIA architecture since Volta."""

SLOTS: tuple[str, ...] = BASE_SLOTS + STALL_SLOTS

# --------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------
# Each threshold is a judgement call with a stated reason; none of them are
# tuned per architecture. If one needs to differ per GPU, that is a signal
# the cause is arch-specific and should not be in this enum.
DRAM_UTIL_TERMINAL_PCT = 85.0
"""Above this share of peak DRAM throughput, optimising the kernel further is
pointless — the bytes are the problem, not the code."""

SECTORS_PER_REQUEST_MAX = 4.5
"""A fully coalesced 32-thread warp load issues 4 sectors of 32 B. Anything
materially above that is wasted sectors."""

BANK_CONFLICT_PER_WAVEFRONT = 0.25
"""Shared-memory conflicts per shared wavefront. Some conflicts are normal;
a quarter of wavefronts replaying is not."""

OCCUPANCY_MIN_PCT = 33.0
"""Below a third of peak resident warps, latency hiding is unlikely."""

TAIL_LOSS_MAX = 0.10
"""Fraction of the whole grid left as idle CTA slots in the last wave. Under
10% the tail is not worth restructuring for."""

TAIL_STRUCTURAL = 0.15
"""Tail fraction above which the empty tail outranks every stall symptom.

A kernel that ends with a quarter of the machine idle will also show memory
stall symptoms — those are consequences of the tail, not independent findings.
Reporting the symptom as primary sends the agent to rewrite the inner loop of a
kernel whose actual problem is its launch shape. Above this fraction the
structural cause is promoted; below it, the symptoms stand on their own."""

DOMINANT_STALL = 1.0
"""Warps stalled per issue-active above which a stall reason is worth acting
on. Below 1.0 the kernel is issuing roughly once per warp anyway."""

STALL_SHARE_DOMINANT = 0.40
"""Share of all stall weight that one reason must hold to be called primary.

Share rather than magnitude on purpose: `--set full` reports stalls as a
percentage of warp-active cycles, `--set detailed` only has PM-sampling sample
counts, and neither is comparable across chips. Their *share* is."""

STALLS_NEED_SET = "full"
"""The per-warp-active stall metrics live in WarpStateStats/SchedulerStats,
which `--set detailed` does not collect. With a lighter set the parser falls
back to `smsp__pcsamp_warps_issue_stalled_*` sample counts."""
