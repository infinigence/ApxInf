"""Two renderings of one analysis: a short list for an agent, a table for a person.

Neither is a source of truth. Both are derived from `flow.csv` + `guidance.json`,
they must not be edited by hand, and every number in the table is traceable to a
node id in the capture.

The split exists because the two readers want opposite things. An agent decides
by a ranked list where "which operator" is the subject of the sentence; a person
checks by a table where the row order is stable and every column is defined. A
single document serving both makes the agent scan a table it cannot rank and the
person read prose that hides the totals.
"""

from __future__ import annotations

from .analyze import (
    AT_FLOOR,
    EXHAUSTED,
    NO_WEIGHTS,
    SIDE_CONTENTION,
    STREAMING_DEFICIT,
    UNRESOLVED,
    WAVE_DEFICIT,
    Analysis,
    Group,
)
from .flowio import Capture

ACTIONABLE = (STREAMING_DEFICIT, WAVE_DEFICIT)

_STATE_TEXT = {
    STREAMING_DEFICIT: "streaming",
    WAVE_DEFICIT: "wave",
    AT_FLOOR: "at floor",
    EXHAUSTED: "exhausted",
    SIDE_CONTENTION: "off chain",
    UNRESOLVED: "unresolved",
    NO_WEIGHTS: "no weights",
}


def _ms(us: float) -> str:
    return f"{us / 1e3:.3f}"


def _gb(bytes_count: int) -> str:
    return f"{bytes_count / 1e9:.3f}"


def _group_subject(group: Group) -> str:
    sizes = group.key[1].split("×")
    weights = "+".join(f"{int(size) / 1e6:.1f}MB" for size in sizes if size.isdigit())
    geometry = "×".join(str(value) for value in group.nodes[0].node.grid)
    return f"{group.stage} {_STATE_TEXT[group.state]} of a {geometry} grid over {weights}"


def guidance(analysis: Analysis, capture: Capture, limit: int = 12) -> str:
    """The agent-facing list: one item per grouped operator, five lines maximum."""
    actionable = [group for group in analysis.groups if group.state in ACTIONABLE]
    lines = [
        "# guidance",
        "",
        f"End-to-end {_ms(analysis.e2e_us)} ms; measured bandwidth "
        f"{analysis.board.bandwidth_gbs:.1f} GB/s; upper bound "
        f"{_ms(analysis.upper_total_us)} ms across {len(actionable)} operators.",
        "",
        "Ranked by recoverable time. `upper` is the space, not a prediction of the",
        "gain: nothing here has been tried.",
        "",
    ]
    if not actionable:
        lines.append("No operator has recoverable headroom; the graph is at its roof.")
        return "\n".join(lines) + "\n"

    for rank, group in enumerate(actionable[:limit], start=1):
        members = group.nodes
        criterion = max(members, key=lambda member: member.upper_us).criterion
        source = _source_of(capture, members)
        lines.append(f"{rank}. improve the {_group_subject(group)} | upper {_ms(group.upper_us)} ms")
        lines.append(
            f"   {group.calls}x, {_ms(group.dur_us)} ms of the {_ms(analysis.e2e_us)} ms "
            f"end-to-end; {_gb(group.w_bytes)} GB of weights, "
            f"{group.bandwidth_gbs:.0f} GB/s ({group.roof_share * 100:.0f}% of roof)"
        )
        lines.append(f"   {criterion}")
        lines.append(f"   nodes {_node_span(members)}" + (f"; {source}" if source else ""))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _node_span(members) -> str:
    indices = [member.idx for member in members]
    if len(indices) == 1:
        return str(indices[0])
    return f"{min(indices)}-{max(indices)} ({len(indices)})"


def _source_of(capture: Capture, members) -> str:
    names = capture.weight_names(members[0].node)
    if not names:
        return ""
    first = names[0].split("+")[0]
    return f"weights from `{first}`"


def report(analysis: Analysis, capture: Capture, guidance_path: str = "") -> str:
    """The human table: one row per operator, columns defined, totals reconciled."""
    lines = [
        "# Flow report",
        "",
        f"- end-to-end: **{_ms(analysis.e2e_us)} ms** (measured)",
        f"- critical chain: **{_ms(analysis.chain_us)} ms**",
        f"- streaming floors, summed: {_ms(analysis.floor_total_us)} ms",
        f"- recoverable upper bound, summed: **{_ms(analysis.upper_total_us)} ms**",
        f"- board: {analysis.board.bandwidth_gbs:.1f} GB/s measured read bandwidth, "
        f"{analysis.board.sm_count} SMs, {analysis.board.launch_floor_us:.3f} us launch floor"
        + (f" ({analysis.board.measured_on})" if analysis.board.measured_on else ""),
        "",
        "## Checks",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in analysis.checks:
        lines.append(f"| `{name}` | {'pass' if ok else '**FAIL**'} | {detail} |")
    failed = [name for name, ok, _ in analysis.checks if not ok]
    lines.append("")
    if failed:
        lines.append(
            f"> Failing checks: {', '.join('`' + name + '`' for name in failed)}. "
            "Numbers below are reported anyway; do not act on them until the check "
            "passes."
        )
        lines.append("")

    lines += [
        "## Operators",
        "",
        "Sorted by recoverable time. `calls` counts same-shaped invocations — a fix is "
        "worth having only if it repeats.",
        "",
        "| # | stage | operator | calls | measured ms | floor ms | upper ms | share | "
        "GB/s | % of B | wave fill | state | nodes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    ranked = sorted(analysis.groups, key=lambda group: group.upper_us, reverse=True)
    for rank, group in enumerate(ranked[:40], start=1):
        members = group.nodes
        share = group.dur_us / analysis.e2e_us * 100 if analysis.e2e_us else 0.0
        lines.append(
            "| {rank} | {stage} | {op} | {calls} | {dur} | {floor} | {upper} | "
            "{share:.1f}% | {bw:.0f} | {roof:.0f}% | {fill:.0f}% | {state} | {nodes} |".format(
                rank=rank,
                stage=group.stage,
                op=f"`{group.kernel}` {group.key[1]}",
                calls=group.calls,
                dur=_ms(group.dur_us),
                floor=_ms(group.floor_us),
                upper=_ms(group.upper_us),
                share=share,
                bw=group.bandwidth_gbs,
                roof=group.roof_share * 100,
                fill=group.wave_fill * 100,
                state=_STATE_TEXT[group.state],
                nodes=_node_span(members),
            )
        )

    other = [group for group in ranked if group.state not in ACTIONABLE and group.state != EXHAUSTED]
    if other:
        lines += ["", "## Not actionable", ""]
        for group in other[:15]:
            lines.append(
                f"- `{group.kernel}` {group.key[1]} ×{group.calls}: "
                f"{_STATE_TEXT[group.state]} — {max(group.nodes, key=lambda m: m.dur_us).criterion}"
            )

    untouched = capture.meta.get("untouched", [])
    if untouched:
        lines += [
            "",
            "## Weights never attributed",
            "",
            f"{len(untouched)} registered weights ("
            f"{sum(item['bytes'] for item in untouched) / 1e6:.1f} MB) appear in no "
            "node's arguments. Either the model does not read them on this path, or "
            "their pointer is reached through a descriptor the scan cannot follow.",
            "",
        ]
        for item in untouched[:20]:
            lines.append(f"- `{item['name'] or '<unnamed>'}` — {item['bytes'] / 1e6:.2f} MB")
        if len(untouched) > 20:
            lines.append(f"- … and {len(untouched) - 20} more")

    lines += [
        "",
        "## Provenance",
        "",
        "Every row is derived from `flow.csv` (per-node weight attribution, written by "
        "the engine at graph instantiation), a node-level GPU trace, and a measured "
        "bandwidth for this board. Node ids in the last column are the join key.",
    ]
    if guidance_path:
        lines.append(f"The agent-facing ranking is in `{guidance_path}`.")
    return "\n".join(lines) + "\n"
