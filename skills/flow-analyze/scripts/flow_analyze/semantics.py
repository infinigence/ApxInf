"""S9 semantics: from structural identity to a name a reader can act on.

The L0 capture knows a node by position, launch geometry, and the checkpoint
keys of the weights it reads. That is enough to *find* an operator — and not
enough to *describe* one, because the sentence a person wants ("language FFN
up-projection") is not in the capture.

Two things are derived here and nothing else:

* **From checkpoint keys**, which are model-given: the stage (which module tree
  a weight lives in), the layer index, and the projection name. This works for
  any model whose loader keeps its keys, with no table to maintain.
* **From the kernel name**, which is the implementation's own vocabulary: what
  kind of work the node does.

What no rule can derive is where the corresponding source lives. That is an
agent's job, it is done once per model, and it is written into the same file
under `source`. A missing `source` stays missing: this module never guesses a
file path.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .flowio import Capture, Node, Weight

LAYER = re.compile(r"(?:layers|blocks|h|layer)\.(\d+)(?:\.|$)")

KERNEL_KINDS = (
    ("gemm", ("gemm", "nvjet", "cutlass", "matmul", "gemv", "cublas", "sgemm")),
    ("attention", ("flash", "fmha", "attn", "attention")),
    ("norm", ("norm", "rms")),
    ("activation", ("geglu", "silu", "gelu", "swiglu", "relu")),
    ("softmax", ("softmax",)),
    ("rope", ("rope", "rotary")),
    ("embedding", ("embed", "patch")),
    ("quantize", ("quant", "fp8", "e4m3", "w8a8")),
    ("copy", ("memcpy", "memset", "copy")),
)

PROJECTION = re.compile(
    r"(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|"
    r"fc1|fc2|qkv|gate_up|linear|dense|embed_tokens|lm_head|proj)"
)


@dataclass
class Semantics:
    stage: str
    kind: str
    module: str
    layer: int | None
    weights: list[str] = field(default_factory=list)
    source: str = ""

    def label(self) -> str:
        parts = [self.stage, self.module or self.kind]
        if self.layer is not None:
            parts.append(f"L{self.layer}")
        return " ".join(part for part in parts if part)


def kernel_kind(kernel: str) -> str:
    lowered = kernel.lower()
    for kind, needles in KERNEL_KINDS:
        if any(needle in lowered for needle in needles):
            return kind
    return "other"


def _module_of(weights: list[Weight]) -> tuple[str, int | None]:
    """Module and layer from the checkpoint keys of the weights a node reads.

    A packed weight carries several keys joined with `+`; the first one names the
    module, and the layer is taken only when every source agrees — a packed
    matrix that spans layers is not a single layer's operator.
    """
    if not weights:
        return "", None
    names = [name for weight in weights for name in weight.name.split("+") if name]
    if not names:
        return "", None
    layers = {int(match.group(1)) for name in names if (match := LAYER.search(name))}
    layer = layers.pop() if len(layers) == 1 else None
    projection = PROJECTION.search(names[0])
    if projection:
        return projection.group(1), layer
    # Fall back to the last two dotted components, which is where loaders put
    # the module name regardless of depth.
    parts = names[0].split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else names[0], layer


def classify(capture: Capture, node: Node) -> Semantics:
    weights = [capture.weight(index) for index in node.tensors]
    weights = [weight for weight in weights if weight is not None]
    stages = {weight.stage for weight in weights if weight.stage}
    stage = stages.pop() if len(stages) == 1 else ("mixed" if stages else "unassigned")
    module, layer = _module_of(weights)
    return Semantics(
        stage=stage,
        kind=kernel_kind(node.kernel),
        module=module,
        layer=layer,
        weights=[weight.name for weight in weights if weight.name],
    )


def build(capture: Capture) -> dict:
    """Structural identity → semantics, for every weight-bearing kernel node."""
    entries = {}
    for node in capture.kernel_nodes:
        sense = classify(capture, node)
        entries[str(node.idx)] = {
            "stage": sense.stage,
            "kind": sense.kind,
            "module": sense.module,
            "layer": sense.layer,
            "kernel": node.kernel,
            "weights": sense.weights,
            "source": "",
        }
    return {
        "note": (
            "Generated rules fill stage/kind/module/layer from checkpoint keys and "
            "kernel names. `source` is for the agent that reads the model's code: "
            "fill it once, then reuse it."
        ),
        "nodes": entries,
    }


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def save(document: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(document, indent=1, sort_keys=False) + "\n")


def merge(base: dict, overlay: dict) -> dict:
    """Apply an agent's overlay without letting it overwrite measured fields."""
    result = json.loads(json.dumps(base))
    for key, entry in overlay.get("nodes", {}).items():
        existing = result["nodes"].setdefault(key, {})
        for name in ("source", "module", "kind", "stage"):
            if entry.get(name):
                existing[name] = entry[name]
    return result


def lookup(document: dict, node: Node) -> Semantics:
    entry = document.get("nodes", {}).get(str(node.idx), {})
    return Semantics(
        stage=entry.get("stage", "unassigned"),
        kind=entry.get("kind", "other"),
        module=entry.get("module", ""),
        layer=entry.get("layer"),
        weights=entry.get("weights", []),
        source=entry.get("source", ""),
    )
