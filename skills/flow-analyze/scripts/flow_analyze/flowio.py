"""Reading the L0 capture: nodes, weights, and timing.

The capture is three plain files, written by the engine while the graph is
being instantiated. Nothing here re-derives them; this module only parses and
refuses to invent what the files do not contain.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

KIND_KERNEL = 0
KIND_MEMCPY = 1
KIND_MEMSET = 2
KIND_OTHER = 3

KIND_NAMES = {
    KIND_KERNEL: "kernel",
    KIND_MEMCPY: "memcpy",
    KIND_MEMSET: "memset",
    KIND_OTHER: "other",
}


@dataclass
class Weight:
    id: int
    ptr: int
    bytes: int
    name: str
    touched: bool

    @property
    def stage(self) -> str:
        """Second-level checkpoint prefix: the module the weight belongs to.

        `paligemma_with_expert.paligemma.model.language_model...` →
        `paligemma`. Names a checkpoint happens to use are the only
        model-specific knowledge this tool needs, and it reads them rather
        than being told them.
        """
        return self.name.split(".", 1)[0] if self.name else ""


@dataclass
class Node:
    idx: int
    kind: int
    kernel: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int
    param_words: int
    pointer_words: int
    w_bytes: int
    tensors: list[int] = field(default_factory=list)
    deps: list[int] = field(default_factory=list)

    @property
    def blocks(self) -> int:
        gx, gy, gz = self.grid
        return max(gx, 1) * max(gy, 1) * max(gz, 1)

    @property
    def threads(self) -> int:
        bx, by, bz = self.block
        return max(bx, 1) * max(by, 1) * max(bz, 1)

    def shape_key(self) -> tuple:
        """Identity a timing source can be matched against, ordinal-free."""
        return (self.kernel, self.grid, self.block, self.smem)


@dataclass
class Capture:
    nodes: list[Node]
    weights: list[Weight]
    meta: dict

    def weight(self, index: int) -> Weight | None:
        if 0 <= index < len(self.weights):
            return self.weights[index]
        return None

    def weight_names(self, node: Node) -> list[str]:
        names = []
        for index in node.tensors:
            weight = self.weight(index)
            if weight is not None:
                names.append(weight.name or f"<unnamed:{index}>")
        return names

    @property
    def kernel_nodes(self) -> list[Node]:
        return [node for node in self.nodes if node.kind == KIND_KERNEL]


def _parse_multi(value: str) -> list[int]:
    value = value.strip()
    if not value:
        return []
    return [int(part) for part in value.split("|") if part]


def load_capture(directory: Path) -> Capture:
    directory = Path(directory)
    flow_path = directory / "flow.csv"
    weights_path = directory / "weights.csv"
    meta_path = directory / "flow-meta.json"
    for path in (flow_path, weights_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing: the engine only writes a capture when "
                f"APXINF_FLOW_OUT points at a directory before the graph is built"
            )

    nodes: list[Node] = []
    with flow_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            nodes.append(
                Node(
                    idx=int(row["idx"]),
                    kind=int(row["kind"]),
                    kernel=row["kernel"],
                    grid=(int(row["grid_x"]), int(row["grid_y"]), int(row["grid_z"])),
                    block=(
                        int(row["block_x"]),
                        int(row["block_y"]),
                        int(row["block_z"]),
                    ),
                    smem=int(row["smem"]),
                    param_words=int(row["param_words"]),
                    pointer_words=int(row["pointer_words"]),
                    w_bytes=int(row["w_bytes"]),
                    tensors=_parse_multi(row["tensors"]),
                    deps=_parse_multi(row["deps"]),
                )
            )

    weights: list[Weight] = []
    with weights_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            weights.append(
                Weight(
                    id=int(row["id"]),
                    ptr=int(row["ptr"], 0),
                    bytes=int(row["bytes"]),
                    name=row["name"],
                    touched=row["touched"].strip() == "1",
                )
            )

    meta = json.loads(meta_path.read_text())
    return Capture(nodes=nodes, weights=weights, meta=meta)


@dataclass
class Timing:
    """Per-node GPU duration, keyed by capture node index."""

    e2e_us: float
    dur_us: list[float]
    source: str
    # (kernel, grid, block, smem) as the timing source reported them, in the
    # same order as `dur_us`. Used to prove the join before trusting it.
    shape_keys: list[tuple] | None = None


def load_timing(path: Path) -> Timing:
    payload = json.loads(Path(path).read_text())
    durations = payload["dur_us"]
    if not isinstance(durations, list):
        raise ValueError("timing.json: dur_us must be a list, one entry per node")
    keys = payload.get("shape_keys")
    if keys is not None:
        keys = [tuple(key) for key in keys]
        if len(keys) != len(durations):
            raise ValueError(
                "timing.json: shape_keys and dur_us disagree on node count"
            )
    return Timing(
        e2e_us=float(payload["e2e_us"]),
        dur_us=[float(value) for value in durations],
        source=str(payload.get("source", "unknown")),
        shape_keys=keys,
    )


def weights_by_stage(weights: Iterable[Weight]) -> dict[str, list[Weight]]:
    stages: dict[str, list[Weight]] = {}
    for weight in weights:
        stages.setdefault(weight.stage, []).append(weight)
    return stages
