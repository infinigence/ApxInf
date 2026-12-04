"""Turning a node-level GPU trace into per-node durations.

The capture knows a node by position; a trace knows a kernel by when it ran. The
only join this module performs is by **graph node id when the trace exposes one**,
and by **launch geometry in execution order** otherwise — never by kernel name,
because one name serves several shapes in the same graph.

Whatever the join is, it is proven before it is used: the geometry sequence on
both sides has to agree node for node. A join that merely looks plausible is how
a per-operator table ends up describing a different graph than the one measured.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .flowio import Capture

# CUPTI reports nanoseconds; every other unit in this tool is microseconds.
_NS_PER_US = 1e3


@dataclass
class Row:
    start: int
    end: int
    name: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int
    graph_id: int
    graph_node_id: int
    graph_exec_id: int = 0
    row_id: int = 0
    stream_id: int | None = None
    context_id: int | None = None
    device_id: int | None = None
    process_id: int | None = None
    short_name: str = ""
    kernel_name: str = ""

    @property
    def dur_us(self) -> float:
        return (self.end - self.start) / _NS_PER_US


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def read_nsys(sqlite_path: Path) -> list[Row]:
    """Every kernel activity row nsys recorded, in execution order."""
    connection = sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        available = _columns(connection, "CUPTI_ACTIVITY_KIND_KERNEL")
        if not available:
            raise ValueError(
                f"{sqlite_path} has no CUPTI_ACTIVITY_KIND_KERNEL table: export the "
                f"report with `nsys export --type sqlite`"
            )
        graph_id = "graphId" if "graphId" in available else "0"
        graph_node = "graphNodeId" if "graphNodeId" in available else "-1"
        graph_exec = "graphExecId" if "graphExecId" in available else "0"
        optional = ", ".join(
            f"k.{column}" if column in available else "NULL"
            for column in ("streamId", "contextId", "deviceId", "globalPid")
        )
        names = _columns(connection, "StringIds")
        name_join = ""
        long_name, short_name = "k.demangledName", "NULL"
        if {"id", "value"} <= names:
            name_join = "LEFT JOIN StringIds AS names ON names.id = k.demangledName"
            long_name = "COALESCE(names.value, CAST(k.demangledName AS TEXT))"
            if "shortName" in available:
                name_join += " LEFT JOIN StringIds AS short ON short.id = k.shortName"
                short_name = "short.value"
        query = f"""
            SELECT start, end, k.demangledName, gridX, gridY, gridZ, blockX, blockY,
                   blockZ, staticSharedMemory + dynamicSharedMemory AS smem,
                   {graph_id} AS graphId, {graph_node} AS graphNodeId,
                   {graph_exec} AS graphExecId, k.rowid, {optional}, {short_name}, {long_name}
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k {name_join}
            ORDER BY start, k.rowid
        """
        rows = []
        for (
            start,
            end,
            name,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            smem,
            recorded_graph,
            recorded_node,
            recorded_exec,
            row_id,
            stream_id,
            context_id,
            device_id,
            process_id,
            short_name,
            kernel_name,
        ) in connection.execute(query):
            rows.append(
                Row(
                    start=int(start),
                    end=int(end),
                    name=name or "",
                    grid=(int(gx or 1), int(gy or 1), int(gz or 1)),
                    block=(int(bx or 1), int(by or 1), int(bz or 1)),
                    smem=int(smem or 0),
                    graph_id=int(recorded_graph or 0),
                    graph_node_id=int(recorded_node if recorded_node is not None else -1),
                    graph_exec_id=int(recorded_exec or 0),
                    row_id=row_id,
                    stream_id=stream_id,
                    context_id=context_id,
                    device_id=device_id,
                    process_id=process_id,
                    short_name=short_name or str(name or ""),
                    kernel_name=str(kernel_name or ""),
                )
            )
        return rows
    finally:
        connection.close()


def _graph_rows(rows: list[Row], graph_id: int | None) -> list[Row]:
    in_graph = [row for row in rows if row.graph_id != 0]
    if not in_graph:
        raise ValueError(
            "the trace has no graph-scoped kernel rows: capture with "
            "`nsys profile --cuda-graph-trace=node` or the graph replays as one "
            "opaque unit and cannot be joined node by node"
        )
    if graph_id is None:
        counts: dict[int, int] = {}
        for row in in_graph:
            counts[row.graph_id] = counts.get(row.graph_id, 0) + 1
        graph_id = max(counts, key=lambda key: counts[key])
    selected = [row for row in in_graph if row.graph_id == graph_id]
    if not selected:
        raise ValueError(f"no kernel rows recorded for graph {graph_id}")

    # Several replays of the same graph share one graph id. One replay is what a
    # node-level table describes, so pick a single execution rather than
    # concatenating them — which would double every count and look like a
    # capture/trace mismatch.
    execs = {row.graph_exec_id for row in selected}
    if len(execs) > 1:
        by_exec: dict[int, list[Row]] = {}
        for row in selected:
            by_exec.setdefault(row.graph_exec_id, []).append(row)
        selected = max(by_exec.values(), key=len)
    return selected


def build_timing(rows: list[Row], capture: Capture, e2e_us: float, graph_id: int | None = None):
    """Align trace rows to capture nodes and return the join, or raise."""
    selected = _graph_rows(rows, graph_id)

    if all(row.graph_node_id >= 0 for row in selected):
        by_node = {row.graph_node_id: row for row in selected}
        if set(by_node) == set(range(len(selected))):
            ordered = [by_node[index] for index in range(len(selected))]
            source = "nsys graphNodeId"
        else:
            ordered = selected
            source = "nsys execution order"
    else:
        ordered = selected
        source = "nsys execution order"

    if len(ordered) != len(capture.nodes):
        raise ValueError(
            f"the capture has {len(capture.nodes)} nodes but the trace has "
            f"{len(ordered)} graph kernels; the capture and the measured graph are "
            f"not the same graph"
        )

    mismatched = [
        index
        for index, (captured, recorded) in enumerate(zip(capture.nodes, ordered))
        if (captured.grid, captured.block, captured.smem)
        != (recorded.grid, recorded.block, recorded.smem)
    ]
    if mismatched:
        first = mismatched[0]
        raise ValueError(
            f"{len(mismatched)} of {len(ordered)} nodes disagree on launch geometry; "
            f"first at {first}: capture "
            f"{capture.nodes[first].grid}/{capture.nodes[first].block}/"
            f"{capture.nodes[first].smem} vs trace "
            f"{ordered[first].grid}/{ordered[first].block}/{ordered[first].smem}"
        )

    return {
        "e2e_us": e2e_us,
        "dur_us": [row.dur_us for row in ordered],
        "source": source,
        "shape_keys": [
            [row.name, list(row.grid), list(row.block), row.smem] for row in ordered
        ],
    }


def write_timing(payload: dict, path: Path) -> None:
    import json

    Path(path).write_text(json.dumps(payload, indent=1) + "\n")
