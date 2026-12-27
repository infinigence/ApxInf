#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate independent FP32 reference vectors for the SM89 operator catalog.

Only the public shapes, data types and binding order come from the catalog.
The GPU tests consume checked-in bytes and never import Python. Inputs repeat
small, non-power-of-two typed patterns to bound fixture size. All outputs
are compared, including tails of strided and partial matrices.
"""

import argparse
import gzip
import math
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "native/kernels/ultrafast/triton"))
from catalog import catalog

BF = torch.bfloat16
F8 = torch.float8_e4m3fn
DTYPES = {
    "Bf16": BF,
    "E4M3": F8,
    "F32": torch.float32,
    "F64": torch.float64,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
}


def pattern(spec, b):
    key, dtype = b.name, DTYPES[b.dtype]
    a = torch.randint(-7, 8, (11,), dtype=torch.int32)
    if spec.op == "QkNorm" and key in ("C", "S"):
        # Each pair of RoPE half-planes shares its angle.
        angle = torch.arange(64, dtype=torch.float32) / 32.0
        return (angle.cos() if key == "C" else angle.sin()).to(dtype).repeat(2)
    if key == "Step":
        return torch.tensor([2], dtype=dtype)
    if key == "Ids":
        return torch.tensor([0, 4, 92, 151935, 37], dtype=dtype)
    if key == "I":
        return torch.cat([torch.arange(4, 68), torch.arange(70, 134)]).to(dtype)
    if key == "xy":
        # Valid interpolating coordinates with a nonzero fractional component.
        return torch.tensor([[6, 0], [7, 864], [15, 2048], [254, 1104]], dtype=dtype)
    if key == "bounds":
        h = b.shape[0] // 2
        return torch.cat(
            [-torch.linspace(1.0, 2.0, h), torch.linspace(2.0, 3.0, h)]
        ).to(dtype)
    if key in ("lut", "T") and b.shape == (65536,):
        # Normative GELU on every possible input here. An invalid lookup
        # hits a sentinel, rather than a plausible neighboring activation.
        table = torch.full((65536,), -1234.0, dtype=BF)
        grid = (torch.arange(-7, 8) / 8.0).to(BF)
        table[grid.view(torch.uint16).long()] = F.gelu(grid, approximate="tanh")
        if spec.op == "VisionUp":
            # VisionUp also indexes values obtained after a dense projection.
            bits = torch.arange(65536, dtype=torch.int32).short().view(BF)
            return F.gelu(bits, approximate="tanh").nan_to_num()
        return table
    if key == "lut":
        return torch.linspace(-1.0, 1.0, 256).to(dtype)
    if dtype in (torch.uint8, torch.int8, torch.int32):
        return (a * 13 + 110 if dtype == torch.uint8 else a).to(dtype)
    if dtype == torch.float32 and key in ("A", "B", "SW"):
        return ((a.abs() + 1) / 128).float()
    if key == "inv":
        return (a.float() + 0.5) / 4
    if dtype == F8:
        return (a.float() / 4).to(dtype)
    return (a.float() / (256 if key == "W" and len(b.shape) == 2 else 8)).to(dtype)


def bf(x):
    return x.to(BF).float()


def fp8(x):
    return x.clamp(-448, 448).to(F8).float()


def unpack(w, group, depth):
    # Invert the public on-disk permutation into one logical N x K matrix.
    n, k = w.shape
    return w.reshape(n // group, k // depth, group, depth).transpose(1, 2).reshape(n, k)


def rotate(x, half):
    lo, hi = x.chunk(2, -1)
    return torch.cat([-hi, lo], dim=-1) * half


def attend(q, k, v, width, causal=False):
    def heads(x):
        return x.reshape(-1, x.shape[-1] // width, width).transpose(0, 1)

    q, k, v = map(heads, (q, k, v))
    if len(k) < len(q):
        k, v = [x.repeat_interleave(len(q) // len(k), dim=0) for x in (k, v)]
    if width == 48:
        # The FP8 attention contract multiplies BF16 unnormalized
        # probabilities by V and normalizes the sum in float32.
        scores = (q @ k.transpose(1, 2)) / math.sqrt(width)
        p = (scores - scores.amax(-1, keepdim=True)).exp()
        y = (bf(p) @ v) / p.sum(-1, keepdim=True)
    else:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return y.transpose(0, 1).reshape(q.shape[1], -1)


def norm(x, w=None, b=None, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def quantize(op, x, a):
    width = 256 if op in ("QuantQkv", "QuantOut", "QuantUp", "QuantGate") else 64
    if op in ("QuantQkv", "QuantUp"):
        x = bf(bf(F.rms_norm(x, (2048,), eps=1e-6)) * a["n"])
    if op == "QuantLayerNorm":
        x = bf(norm(x, a["n"], a["b"]))
    if op == "QuantGelu":
        x = a["lut"][x.to(BF).view(torch.uint16).long()]
    if op == "QuantGate":
        gate, value = x.chunk(2, dim=-1)
        x = bf(bf(F.silu(gate)) * value)
    x = x * a["inv"]
    if width == 64:
        x = bf(x)
    # Explicit basis multiplication is independent of the CUDA shuffle tree.
    h = torch.ones(1, 1)
    while len(h) < width:
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    z = (x.view(-1, width) @ h).view_as(x)
    if width == 64:
        z = bf(z)
    maximum = z.abs().amax(-1).clamp_min(1.0e-12)
    q = torch.round(z * (127.0 / maximum[:, None]))
    return {"q": q, "a": maximum / (127 * math.sqrt(width))}


def image(a):
    # Independent two-axis fixed-point interpolation, then temporal packing.
    rgb = a["x"].int()
    index, weight = a["xy"].int().unbind(dim=1)
    horizontal = (
        rgb[:, :, index] * (2048 - weight[:, None])
        + rgb[:, :, index + 1] * weight[:, None]
    ) >> 4
    high = (horizontal[:, index] * (2048 - weight[:, None, None])) >> 16
    low = (horizontal[:, index + 1] * weight[:, None, None]) >> 16
    y = a["lut"][(high + low + 2) >> 2]
    y = y.reshape(2, 8, 2, 16, 8, 2, 16, 3).permute(0, 1, 4, 2, 5, 7, 3, 6)
    return y.reshape(512, 3, 1, 256).repeat(1, 1, 2, 1).reshape(512, 1536)


def vision(op, x, a):
    if op == "Pad":
        return F.pad(x.reshape(512, 3, 512).transpose(1, 2), (0, 5)).reshape(512, -1)
    if op == "Patch":
        return bf(bf(x @ a["W"].T) + a["B"]) + a["P"]
    if op == "VisionQkv":
        y = bf(F.linear(x, a["W"], a["B"]))
        # Recover logical pairs, rotate Q/K, then return the public head grouping.
        qk = y[:, :2048].reshape(512, 32, 4, 2, 8).transpose(2, 3).reshape(512, 32, 64)
        c, s = [a[key][:, None, :32].repeat(1, 1, 2) for key in ("C", "S")]
        y[:, :2048] = (qk * c + rotate(qk, s)).flatten(1)
        return y.view(2, 256, 12, 4, 64).transpose(1, 2).reshape(512, 3072)
    if op == "VisionAttention":
        y = x.view(2, 12, 256, 4, 64).transpose(1, 2).reshape(2, 256, 3, 1024)
        return torch.cat([attend(*view.unbind(dim=1), 64) for view in y])
    if op == "VisionUp":
        index = F.linear(x, a["W"], a["B"]).to(BF).view(torch.uint16).long()
        return a["T"][index]
    if op in ("VisionOut", "VisionDown", "MergeUp", "MergeDown"):
        return F.linear(x, a["W"], a.get("B"))
    if op in ("DeepNorm", "VlNorm"):
        return norm(x, a["W"], a["B"], 1e-6 if op == "DeepNorm" else 1e-5)
    raise KeyError(op)


# Logical INT8 matrices and their public packing parameters.
INT8 = {
    "TextQkv": (4096, 64),
    "TextOut": (2048, 64),
    "TextUp": (128, 64),
    "ConditionQkv": (128, 64),
    "ConditionOut": (128, 128),
    "ConditionUp": (128, 64),
    "ImageKv": (128, 128),
    "TextKv": (256, 128),
}


def reference(spec, a):
    op = spec.op
    x = a.get("X", a.get("x"))
    b, w = a.get("B"), a.get("W")
    if op == "Image":
        return image(a)
    if op == "State":
        lo, hi = a["bounds"].chunk(2)
        return F.pad((((x - lo) / (hi - lo)).float() * 2 - 1).clamp(-1, 1), (0, 124))
    if op == "Decode":
        lo, hi = a["bounds"].chunk(2)
        return ((x[:16, :7].clamp(-1, 1) + 1) / 2).double() * (hi - lo) + lo
    if op in ("StateBias", "StateBiasRelu"):
        return F.relu(x + b) if op.endswith("Relu") else x + b
    if op in ("VisionResidual", "VisionNorm", "VisionWarm"):
        y = bf(x + a.get("skip", 0))
        r = norm(y, a["g"], a["b"], 1.0e-6)
        return r if op == "VisionNorm" else {"y": r, "sum": y}
    if op.startswith("Quant") or op == "Rotate":
        return quantize(op, x, a)
    if op in INT8:
        y = (x @ unpack(w, *INT8[op]).T) * a["A"][:, None] * b + a.get("Bias", 0)
        return bf(y) + a.get("Res", 0)
    if op.endswith("Pieces"):
        w = unpack(w, 2048 if op == "TextPieces" else 128, 128)
        return torch.stack([v @ z.T for v, z in zip(x.chunk(2, 1), w.chunk(2, 1))])
    if op.endswith("Fold"):
        return bf(a["P"].sum(0) * a["A"][:, None] * b + a.get("Bias", 0)) + a["R"]
    if op == "QkNorm":
        q, k, v = x.reshape(-1, 32, 128).split((16, 8, 8), dim=1)

        def apply(z, weight):
            z = bf(bf(F.rms_norm(z, (128,), eps=1e-6)) * weight)
            return bf(z * a["C"][:, None]) + bf(rotate(z, a["S"][:, None]))

        return torch.cat([apply(q, a["Q"]), apply(k, a["K"]), v], 1).reshape_as(x)
    if op == "Causal":
        return attend(*x.split((2048, 1024, 1024), 1), 128, causal=True)
    if op == "Condition":
        return attend(*x.chunk(3, 1), 64)
    if op == "Gate":
        left, right = x.chunk(2, -1)
        return bf(F.silu(left)) * right
    indices = torch.cat([torch.arange(4, 68), torch.arange(70, 134)])
    if op == "Embed":
        return a["Table"][a["Ids"].long()].index_copy(0, indices, a["Image"])
    if op == "Inject":
        return x.index_add(0, a["I"].long(), a["Deep"])
    if op == "Separate":
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[indices] = False
        return {"Image": x[indices], "Text": x[mask]}
    if op == "Encode":
        return F.silu(bf(bf(x @ w.T) + a["T"][int(a["Step"].item()), 0]))
    if op == "Join":
        return torch.cat([a["State"][None], bf(F.linear(x, w, b)) + a["Pos"]])
    if op in ("DecoderUp", "DecoderDown"):
        y = bf(x @ w.T) + b
        return F.relu(y) if op == "DecoderUp" else y
    if op == "Euler":
        return x + a["V"] * 0.25
    if op in ("Ada", "Adaptive", "MergeSelf", "MergeCross", "Sum"):
        if op not in ("Ada", "Adaptive"):
            x = bf(a["P"].sum(0) * a["SW"] / 4 + (a["R"] + a.get("Bias", b)))
        if op == "Sum":
            return x
        scale, shift = a["A"][int(a["Step"].item())].chunk(2)
        # The SM89 step affine is one BF16 fused multiply-add. Evaluate
        # the product and shift in FP32, then round once to BF16. Rounding
        # the product separately can move the result across an E4M3 tie.
        z = bf(bf(norm(x)) * scale + shift)
        if op.startswith("Merge"):
            return {"Y": x, "Out": fp8(z * 4)}
        return z if op == "Adaptive" else fp8(z * 4)
    if op == "PreFf":
        return fp8(norm(x) * 8)
    if op == "SelfAttention":
        return fp8(bf(attend(a["Q"], a["K"], a["V"], 48)) * 4)
    if op in ("Partial", "FinalPartial"):
        w = unpack(w, 32, 128)
        return torch.stack([v @ z.T for v, z in zip(x.chunk(3, 1), w.chunk(3, 1))])
    groups = {"SelfQkv": 32, "AttentionOut": 512, "Cross": 384, "FfUp": 256}
    if op in groups:
        y = (x @ unpack(w, groups[op], 128).T) * a["SW"] / (
            8 if op == "FfUp" else 4
        ) + b
        if op == "Cross":
            return fp8(bf(attend(bf(y), a["K"], a["V"], 48)) * 4)
        if op == "FfUp":
            return fp8(F.gelu(y, approximate="tanh") * 4)
        return y + a.get("R", 0)
    return vision(op, x, a)


def encode_reference(raw):
    # The same rows or tiles recur across heads. Share exact FP32 chunks,
    # including any output tail, before applying ordinary gzip compression.
    raw += bytes(-len(raw) % 256)
    blocks = {}
    ids = []
    for start in range(0, len(raw), 256):
        block = raw[start : start + 256]
        ids.append(blocks.setdefault(block, len(blocks)))
    return (
        struct.pack("<I", len(blocks))
        + b"".join(blocks)
        + struct.pack(f"<{len(ids)}I", *ids)
    )


def encode(spec):
    arrays = {}
    patterns = []
    for b in spec.bindings:
        if b.access == "Write":
            continue
        p = pattern(spec, b).contiguous().flatten()
        size = math.prod(b.shape)
        raw = p.view(torch.uint8).numpy().tobytes()
        patterns.append(struct.pack("<I", len(raw)) + raw)
        logical = p.repeat(math.ceil(size / len(p)))[:size].reshape(b.shape)
        arrays[b.name] = logical if b.dtype == "F64" else logical.float()
    values = reference(spec, arrays)
    outputs = [b for b in spec.bindings if b.access != "Read"]
    if not isinstance(values, dict):
        assert len(outputs) == 1
        values = {outputs[0].name: values}
    refs = []
    for b in outputs:
        x = values[b.name].contiguous().float()
        assert tuple(x.shape) == b.shape and torch.isfinite(x).all(), (spec, x.shape)
        refs.append(encode_reference(x.numpy().astype("<f4", copy=False).tobytes()))
    return b"".join(patterns + refs)


@torch.inference_mode()
def main(all_shapes=None):
    torch.set_num_threads(4)
    torch.manual_seed(20261212)
    # One full representative per public signature. Include both the text and
    # image lengths for operations which admit both modalities.
    ops = set()
    destination = all_shapes or HERE / "ultrafast.torch"
    with destination.open("xb" if all_shapes else "wb") as output:
        # Cover the short-text 16-column attention tile separately.
        specs = list(catalog())
        selected = [s for s in specs if s.rows in (0, 149, 128, 21)]
        selected.extend(s for s in specs if s.rows == 10)
        # Preserve the same typed inputs when changing only the token count.
        saved = {}
        extra = [s for s in specs if s not in selected] if all_shapes else []
        for spec in selected + extra:
            if spec in selected:
                saved[spec.op, spec.rows] = torch.get_rng_state()
            else:
                row = (10 if spec.rows <= 16 else 21) if spec.rows < 128 else 149
                torch.set_rng_state(saved[spec.op, row])
            ops.add(spec.op)
            record = gzip.compress(encode(spec), compresslevel=9, mtime=0)
            print(spec.op, spec.rows, len(record))
            output.write(f"{spec.op} {spec.rows} {len(record)}\n".encode("ascii"))
            output.write(record)
    assert ops == {s.op for s in catalog()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-shapes",
        type=Path,
        metavar="FILE",
        help="write all compiled shapes to a new local fixture",
    )
    main(parser.parse_args().all_shapes)
