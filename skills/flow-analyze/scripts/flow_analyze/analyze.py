"""L1 judgement: how much room each node has, and what kind of room it is.

Everything here is arithmetic on measured inputs — weight bytes counted from the
graph's own argument packs, durations from a node-level trace, bandwidth measured
on the board. No step infers a quantity it was not given: a missing input fails
the run instead of defaulting to zero.

The output is a *space*, not a *plan*. `upper_us` says how much time a node could
give back if it ran at its roof; the state says which roof it is missing. What to
do about it is not decided here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .flowio import Capture, KIND_KERNEL, Node, Timing, Weight

# ── states ────────────────────────────────────────────────────────────────
AT_FLOOR = "at_floor"
EXHAUSTED = "exhausted"
STREAMING_DEFICIT = "streaming_deficit"
WAVE_DEFICIT = "wave_deficit"
SIDE_CONTENTION = "side_contention"
UNRESOLVED = "unresolved"
NO_WEIGHTS = "no_weights"

STATES = (
    AT_FLOOR,
    EXHAUSTED,
    STREAMING_DEFICIT,
    WAVE_DEFICIT,
    SIDE_CONTENTION,
    UNRESOLVED,
    NO_WEIGHTS,
)

# A node within this factor of its streaming floor is treated as done. The
# tolerance exists because the floor is compulsory traffic only: a node at 1.08×
# of it is not where the remaining milliseconds are.
AT_FLOOR_TOLERANCE = 1.10
# Below this share of a full wave, an under-filled grid is the dominant cause.
WAVE_FILL_TOLERANCE = 0.85
# `upper` smaller than this fraction of end-to-end time is noise, not headroom.
EXHAUSTED_SHARE = 0.002


class CheckFailed(RuntimeError):
    """A fail-closed check did not hold; no guidance may be emitted."""

    def __init__(self, name: str, detail: str):
        super().__init__(f"{name}: {detail}")
        self.name = name
        self.detail = detail


@dataclass
class Board:
    """Measured hardware numbers, never spec-sheet ones."""

    bandwidth_gbs: float
    sm_count: int
    launch_floor_us: float
    measured_on: str = ""

    @property
    def bytes_per_us(self) -> float:
        return self.bandwidth_gbs * 1e3


@dataclass
class NodeMetrics:
    idx: int
    node: Node
    dur_us: float
    on_chain: bool
    w_bytes: int
    floor_us: float
    window_us: float
    wave_fill: float
    upper_us: float
    state: str

    @property
    def bandwidth_gbs(self) -> float:
        return self.w_bytes / self.dur_us / 1e3 if self.dur_us > 0 else 0.0

    @property
    def roof_share(self) -> float:
        """Fraction of measured bandwidth the node actually sustained."""
        if self.dur_us <= 0 or self.floor_us <= 0:
            return 0.0
        return min(1.0, self.floor_us / self.dur_us)

    @property
    def criterion(self) -> str:
        if self.state == UNRESOLVED:
            return "argument pack exposed no device pointer; weights unmeasurable"
        if self.state == NO_WEIGHTS:
            return (
                "no weight traffic on this node, so it has no streaming roof here; "
                "ranking it needs a compute peak and M/N/K, which this layer does "
                "not measure"
            )
        if self.state == AT_FLOOR:
            return (
                f"{self.dur_us:.1f} us against a {self.floor_us:.1f} us streaming "
                f"floor ({self.roof_share * 100:.0f}% of roof)"
            )
        if self.state == EXHAUSTED:
            return f"upper {self.upper_us:.1f} us is below the noise floor"
        if self.state == SIDE_CONTENTION:
            return (
                "runs off the critical chain, so its window overlaps work that "
                "cannot be shortened by making this node faster"
            )
        if self.state == WAVE_DEFICIT:
            return (
                f"{self.node.blocks} blocks on {self.wave_fill * 100:.0f}% of a wave: "
                f"{self.dur_us:.1f} us against a {self.floor_us:.1f} us floor, but the "
                f"grid cannot reach the bandwidth a full machine would"
            )
        return (
            f"{self.w_bytes / 1e6:.1f} MB of weights in {self.dur_us:.1f} us "
            f"({self.bandwidth_gbs:.0f} GB/s, {self.roof_share * 100:.0f}% of roof) "
            f"while the grid fills {self.wave_fill * 100:.0f}% of the machine"
        )


@dataclass
class Group:
    """Nodes with the same identity, which is the granularity a fix works at."""

    key: tuple
    nodes: list[NodeMetrics] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.nodes)

    @property
    def kernel(self) -> str:
        return self.nodes[0].node.kernel

    @property
    def stage(self) -> str:
        return self.key[0]

    @property
    def signature(self) -> str:
        return self.key[1]

    @property
    def state(self) -> str:
        """The state of the members that hold the time, not the average."""
        return max(self.nodes, key=lambda node: node.upper_us).state

    @property
    def dur_us(self) -> float:
        return sum(node.dur_us for node in self.nodes)

    @property
    def floor_us(self) -> float:
        return sum(node.floor_us for node in self.nodes)

    @property
    def upper_us(self) -> float:
        return sum(node.upper_us for node in self.nodes)

    @property
    def w_bytes(self) -> int:
        return sum(node.w_bytes for node in self.nodes)

    @property
    def wave_fill(self) -> float:
        weighted = sum(node.wave_fill * node.dur_us for node in self.nodes)
        total = self.dur_us
        return weighted / total if total > 0 else 0.0

    @property
    def bandwidth_gbs(self) -> float:
        return self.w_bytes / self.dur_us / 1e3 if self.dur_us > 0 else 0.0

    @property
    def roof_share(self) -> float:
        """Group-level fraction of the streaming roof actually sustained."""
        return self.floor_us / self.dur_us if self.dur_us > 0 else 0.0


@dataclass
class Analysis:
    board: Board
    metrics: list[NodeMetrics]
    groups: list[Group]
    e2e_us: float
    chain_us: float
    checks: list[tuple[str, bool, str]]
    notes: list[str]

    @property
    def upper_total_us(self) -> float:
        return sum(metric.upper_us for metric in self.metrics)

    @property
    def floor_total_us(self) -> float:
        return sum(metric.floor_us for metric in self.metrics)

    @property
    def exhausted(self) -> bool:
        """No group still has headroom worth a candidate."""
        return all(group.state in (AT_FLOOR, EXHAUSTED) for group in self.groups)


def _wave_fill(node: Node, board: Board) -> float:
    """Share of one full wave the grid occupies.

    Grid blocks over SMs is an upper bound on fill: real occupancy can only be
    lower. Reporting it as a *bound on the achievable ceiling* keeps the error
    in the safe direction — it never claims more headroom than exists.
    """
    if board.sm_count <= 0:
        return 1.0
    blocks = node.blocks
    if blocks <= 0:
        return 1.0
    waves = -(-blocks // board.sm_count)  # ceil
    return blocks / (waves * board.sm_count)


def critical_path(capture: Capture, durations: list[float]) -> tuple[float, list[bool]]:
    """Longest dependency path in node-duration terms, and the nodes on it.

    The chain, not the sum of durations, is what the end-to-end time can be
    compared against: independent branches overlap.
    """
    order = [node.idx for node in capture.nodes]
    finish = [0.0] * len(order)
    parent_of = [-1] * len(order)
    for index in order:
        node = capture.nodes[index]
        best = 0.0
        best_parent = -1
        for dep in node.deps:
            if 0 <= dep < len(order) and finish[dep] > best:
                best = finish[dep]
                best_parent = dep
        finish[index] = best + max(durations[index], 0.0)
        parent_of[index] = best_parent

    if not order:
        return 0.0, []
    end = max(order, key=lambda index: finish[index])
    total = finish[end]
    on_chain = [False] * len(order)
    cursor = end
    while cursor >= 0:
        on_chain[cursor] = True
        cursor = parent_of[cursor]
    return total, on_chain


def check_capture(capture: Capture, timing: Timing) -> list[tuple[str, bool, str]]:
    """The checks that must hold before any number is reported."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Every checkpoint tensor is accounted for, or the shortfall is named.
    ckpt_bytes = capture.meta.get("ckpt_bytes", 0)
    registered = capture.meta.get("weight_bytes_registered", 0)
    attributed = capture.meta.get("weight_bytes_attributed", 0)
    if ckpt_bytes == 0:
        checks.append(
            (
                "checkpoint_totals",
                False,
                "the checkpoint registered no tensors: weights were built without "
                "the SafeTensors loader, so byte totals are not comparable",
            )
        )
    else:
        ratio = registered / ckpt_bytes
        ok = 1.0 <= ratio <= 1.10
        untouched = len(capture.meta.get("untouched", []))
        checks.append(
            (
                "checkpoint_totals",
                ok,
                f"registered {registered} B vs checkpoint {ckpt_bytes} B "
                f"({ratio:.3f}×); {untouched} tensors never attributed",
            )
        )

    # 2. The chain has to explain the end-to-end time; if it cannot, the join or
    # the graph is wrong and every per-node number is suspect.
    if timing.shape_keys is not None:
        expected = [node.shape_key() for node in capture.nodes]
        mismatch = [
            index
            for index, (left, right) in enumerate(zip(expected, timing.shape_keys))
            if left != right
        ]
        checks.append(
            (
                "timing_join",
                not mismatch,
                "every node matched its timing row"
                if not mismatch
                else f"{len(mismatch)} nodes disagree; first at {mismatch[:5]}",
            )
        )

    # 3. A node that lists the same weight twice would double-count its traffic.
    duplicates = [
        node.idx for node in capture.nodes if len(set(node.tensors)) != len(node.tensors)
    ]
    checks.append(
        (
            "no_duplicate_weights",
            not duplicates,
            "each weight counted once per node"
            if not duplicates
            else f"duplicate weight ids on nodes {duplicates[:5]}",
        )
    )

    # A capture with no inspectable kernel parameter pack cannot attribute
    # anything, and silently reporting zeros would read as "no weights here".
    kernel_nodes = [node for node in capture.kernel_nodes]
    blind = [
        node for node in kernel_nodes if node.param_words == 0 and node.pointer_words == 0
    ]
    share = len(blind) / len(kernel_nodes) if kernel_nodes else 0.0
    checks.append(
        (
            "parameter_packs_inspectable",
            share <= 0.05,
            f"{len(blind)} of {len(kernel_nodes)} kernel nodes expose no arguments "
            f"({share * 100:.1f}%)",
        )
    )

    # Attribution has to cover the checkpoint, not just some of it.
    unattributed = attributed / registered if registered else 0.0
    checks.append(
        (
            "weight_attribution_coverage",
            registered > 0 and unattributed >= 0.95,
            f"{attributed} of {registered} registered weight bytes appear in some "
            f"node's arguments ({unattributed * 100:.1f}%)",
        )
    )
    return checks


def analyse(capture: Capture, timing: Timing, board: Board) -> Analysis:
    if len(timing.dur_us) != len(capture.nodes):
        raise CheckFailed(
            "node_count",
            f"the capture has {len(capture.nodes)} nodes but the timing source has "
            f"{len(timing.dur_us)}; a join by position would be a guess",
        )

    checks = check_capture(capture, timing)
    chain_us, on_chain = critical_path(capture, timing.dur_us)

    metrics: list[NodeMetrics] = []
    for node in capture.nodes:
        dur = timing.dur_us[node.idx]
        floor_us = node.w_bytes / board.bytes_per_us if board.bytes_per_us > 0 else 0.0
        window_us = max(0.0, board.bytes_per_us * dur - node.w_bytes)
        fill = _wave_fill(node, board)
        has_span = node.kind == KIND_KERNEL and dur > 0
        # The space is the time above the compulsory streaming roof. Wave fill
        # classifies *why* it is above the roof; it is not multiplied in, because
        # a full grid that runs at half bandwidth has headroom too — that is the
        # common case, and folding `(1 - fill)` into the bound would report it as
        # zero.
        upper = max(0.0, dur - floor_us) if has_span else 0.0

        if not has_span:
            state = EXHAUSTED
            upper = 0.0
        elif node.param_words == 0 and node.pointer_words == 0:
            state = UNRESOLVED
            upper = 0.0
        elif node.w_bytes == 0:
            # No weight traffic means no streaming roof to measure against. This
            # layer ranks bandwidth gaps, and saying "no gap" about a compute-
            # bound node would be a claim it cannot support.
            state = NO_WEIGHTS
            upper = 0.0
        elif not on_chain[node.idx]:
            state = SIDE_CONTENTION
            upper = 0.0
        elif dur <= floor_us * AT_FLOOR_TOLERANCE:
            state = AT_FLOOR
        elif upper <= board.launch_floor_us:
            state = EXHAUSTED
            upper = 0.0
        elif fill < WAVE_FILL_TOLERANCE:
            state = WAVE_DEFICIT
        else:
            state = STREAMING_DEFICIT

        metrics.append(
            NodeMetrics(
                idx=node.idx,
                node=node,
                dur_us=dur,
                on_chain=on_chain[node.idx],
                w_bytes=node.w_bytes,
                floor_us=floor_us,
                window_us=window_us,
                wave_fill=fill,
                upper_us=upper,
                state=state,
            )
        )

    groups = _group(capture, metrics)
    # A group whose whole recoverable time is below the noise floor is done,
    # whatever its roof says. Only actionable states are downgraded: a node that
    # already reads `at_floor` must not be relabelled as if it had been tried.
    for group in groups:
        if group.upper_us <= timing.e2e_us * EXHAUSTED_SHARE:
            for metric in group.nodes:
                if metric.state in (STREAMING_DEFICIT, WAVE_DEFICIT):
                    metric.state = EXHAUSTED
                    metric.upper_us = 0.0

    notes: list[str] = []
    upper_total = sum(metric.upper_us for metric in metrics)
    floor_total = sum(metric.floor_us for metric in metrics)
    # 4. The parts cannot exceed the whole.
    checks.append(
        (
            "budget_bounds",
            upper_total <= timing.e2e_us - floor_total + 1e-6,
            f"sum upper {upper_total / 1e3:.3f} ms vs e2e {timing.e2e_us / 1e3:.3f} ms "
            f"minus floors {floor_total / 1e3:.3f} ms",
        )
    )
    if chain_us > 0 and timing.e2e_us > 0:
        ratio = chain_us / timing.e2e_us
        checks.append(
            (
                "chain_explains_e2e",
                0.90 <= ratio <= 1.15,
                f"chain {chain_us / 1e3:.3f} ms is {ratio:.3f}× the measured "
                f"{timing.e2e_us / 1e3:.3f} ms",
            )
        )

    return Analysis(
        board=board,
        metrics=metrics,
        groups=groups,
        e2e_us=timing.e2e_us,
        chain_us=chain_us,
        checks=checks,
        notes=notes,
    )


def _group(capture: Capture, metrics: Iterable[NodeMetrics]) -> list[Group]:
    groups: dict[tuple, Group] = {}
    for metric in metrics:
        node = metric.node
        if node.kind != KIND_KERNEL:
            continue
        weights = [capture.weight(index) for index in node.tensors]
        stages = {weight.stage for weight in weights if weight is not None and weight.stage}
        stage = stages.pop() if len(stages) == 1 else ("mixed" if stages else "unassigned")
        sizes = tuple(sorted(weight.bytes for weight in weights if weight is not None))
        signature = "×".join(str(size) for size in sizes) if sizes else "no-weights"
        key = (stage, signature, node.kernel, node.grid, node.block, node.smem)
        groups.setdefault(key, Group(key=key)).nodes.append(metric)
    return sorted(groups.values(), key=lambda group: group.upper_us, reverse=True)
