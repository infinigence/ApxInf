#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack GR00T N1.7 LIBERO-10 for ApxInf's SM89 runtime.

Offline only. Reads SafeTensors and local JSON/NPZ assets. Does not load
checkpoint code, import the UltraFast runtime or run an inference request.
Packing and calibration follow UltraFast Embodied (see the kernel VENDOR.md).
"""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

# Format 1 is also checked by ultrafast_cuda_gr00t/weights.rs before upload.
SCHEMA = "ba0f30cb9e7e612bd357a6735cb019e8cc737cd395974d4111e4cdfa322c53a6"
BF = torch.bfloat16
KEYS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
VISION = "backbone.model.model.visual."
LANGUAGE = "backbone.model.model.language_model."
CALIBRATION = {
    "ranges": "9fa2548571d1f6c15c5d492f083a459dc46b77a8560290b8ffd439f9850c2c70",
    "cond": "51a7ae0d2f8093e38f5c2601b84dd85e8ab0cacf1350119634465a2b2a5e1f45",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def processor_asset(root, name):
    path = root / name
    return path if path.is_file() else root / "processor" / name


def check_schema(weights):
    """Validate all names, storage types and logical shapes before publication."""
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        check(0 < size <= 1 << 20, "invalid packed header size")
        header = json.loads(stream.read(size))
    schema = hashlib.sha256()
    for name, entry in sorted(header.items()):
        dims = ",".join(map(str, entry["shape"]))
        schema.update(f"{name}|{entry['dtype']}|{dims}\n".encode())
    check(schema.hexdigest() == SCHEMA, "unexpected GR00T format-1 weight layout")


def validate(root, cosmos):
    config = read(root / "config.json")
    required = {
        "model_type": "Gr00tN1d7",
        "action_horizon": 40,
        "max_action_dim": 132,
        "max_state_dim": 132,
        "num_inference_timesteps": 4,
        "num_timestep_buckets": 1000,
        "select_layer": 16,
        "use_alternate_vl_dit": True,
        "add_pos_embed": True,
        "use_vl_self_attention": True,
        "use_vlln": True,
        "exclude_state": False,
        "reproject_vision": False,
        "use_future_tokens": False,
        "action_space_prompt": False,
    }
    for key, expected in required.items():
        check(config.get(key) == expected, f"expected {key}={expected}")
    check(
        not config.get("strict_action_padding_mask"),
        "strict action padding is unsupported",
    )
    check(
        read(processor_asset(root, "embodiment_id.json"))["libero_sim"] == 2,
        "expected LIBERO category 2",
    )
    processor = read(processor_asset(root, "processor_config.json"))["processor_kwargs"]
    spec = processor["modality_configs"]["libero_sim"]
    check(
        processor["use_percentiles"]
        and not processor["use_mean_std"]
        and processor["shortest_image_edge"] == 256
        and processor["crop_fraction"] == 0.95
        and processor["formalize_language"]
        and not processor["apply_sincos_state_encoding"],
        "incompatible LIBERO preprocessing",
    )
    check(
        spec["video"]["modality_keys"] == ["image", "wrist_image"]
        and spec["video"]["delta_indices"] == [0]
        and spec["state"]["delta_indices"] == [0]
        and spec["state"]["modality_keys"] == spec["action"]["modality_keys"] == KEYS
        and spec["action"]["delta_indices"] == list(range(16))
        and all(a["rep"] == "ABSOLUTE" for a in spec["action"]["action_configs"]),
        "incompatible LIBERO modalities",
    )
    tokens = read(cosmos / "tokenizer.json")
    special = {t["content"]: t["id"] for t in tokens["added_tokens"]}
    for token, index in [
        ("im_start", 151644),
        ("im_end", 151645),
        ("vision_start", 151652),
        ("vision_end", 151653),
        ("image_pad", 151655),
    ]:
        check(
            special.get(f"<|{token}|>") == index, f"incompatible Cosmos token: {token}"
        )
    vocab = tokens["model"]["vocab"]
    check(
        vocab.get("user") == 872 and vocab.get("Ċ") == 198, "incompatible chat template"
    )
    q = read(cosmos / "config.json")
    check(
        q["image_token_id"] == 151655
        and q["text_config"]["vocab_size"] == 151936
        and q["text_config"]["rope_theta"] == 5000000
        and q["text_config"]["rope_scaling"]["mrope_section"] == [24, 20, 20]
        and q["vision_config"]["deepstack_visual_indexes"] == [5, 11, 17]
        and q["vision_config"]["hidden_act"] == "gelu_pytorch_tanh",
        "incompatible Cosmos config",
    )


def load_shards(root):
    index = read(root / "model.safetensors.index.json")["weight_map"]
    weights = {}
    for shard in sorted(set(index.values())):
        check(
            Path(shard).name == shard and shard.endswith(".safetensors"),
            "invalid shard name",
        )
        with safe_open(root / shard, framework="pt") as tensors:
            names = tensors.keys()
            for name in names:
                check(index[name] == shard, f"incorrect shard for {name}")
                if name != "backbone.model.lm_head.weight":
                    weights[name] = tensors.get_tensor(name).to(device="cuda", dtype=BF)
    check(
        set(index) - {"backbone.model.lm_head.weight"} == weights.keys(),
        "incomplete weight index",
    )
    return weights


def layout(weight, group, tile):
    n, k = weight.shape
    return (
        weight.view(n // group, group, k // tile, tile)
        .transpose(1, 2)
        .contiguous()
        .view(n, k)
    )


def cat(params, names, suffix):
    return torch.cat([params[n + "." + suffix] for n in names])


class Rotation:
    """Consume signs in layer order, including the first unquantized down projection."""

    def __init__(self, file, width):
        check(
            digest(file) == CALIBRATION[file.stem],
            f"unexpected calibration data: {file}",
        )
        with np.load(file, allow_pickle=False) as data:
            self.stats = dict(data)
        self.rng = torch.Generator(device="cuda").manual_seed(20261212)
        h = torch.ones(1, 1, device="cuda")
        while len(h) < width:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
        self.h = (h / math.sqrt(width)).to(BF if width == 64 else torch.float32)

    def pack(self, out, name, key, weight, power, group, tile, bias=None, skip=False):
        sign = (
            torch.randint(
                0, 2, (weight.shape[1],), device="cuda", generator=self.rng
            ).float()
            * 2
            - 1
        )
        if skip:
            out[name + ".w"] = weight
            return
        stats = self.stats[key]
        if stats.ndim == 2:
            stats = stats[1]
        scale = torch.as_tensor(stats, device="cuda").clamp_min(1e-6) ** power * sign
        rotated = (weight.float() * scale).view(-1, len(self.h)).to(
            self.h.dtype
        ) @ self.h
        w = rotated.view_as(weight).float()
        s = w.abs().amax(-1).clamp_min(1e-12) / 127
        out[name + ".inv"] = 1.0 / scale
        out[name + ".s"] = s
        out[name + ".w"] = layout((w / s[:, None]).round().to(torch.int8), group, tile)
        if bias is not None:
            out[name + ".b"] = bias


def fp8(out, name, weight, bias, group):
    w = weight.float()
    scale = w.abs().amax().view(1) / 448.0
    check(
        bool(torch.isfinite(scale).all() & (scale > 0).all()),
        f"invalid FP8 scale {name}",
    )
    out[name + ".s"] = scale
    out[name + ".w"] = layout(
        (w / scale).clamp(-448, 448).to(torch.float8_e4m3fn), group, 128
    )
    out[name + ".b"] = bias


def pair(out, src, dst, key):
    out[dst + ".w"] = src[key + ".weight"]
    out[dst + ".b"] = src[key + ".bias"]


def metadata(out, root, params):
    stats = read(processor_asset(root, "statistics.json"))["libero_sim"]
    for kind, n in [("action", 7), ("state", 8)]:
        bounds = np.concatenate(
            [stats[kind][k][b] for b in ("q01", "q99") for k in KEYS]
        )
        check(
            bounds.size == 2 * n
            and np.isfinite(bounds).all()
            and (bounds[n:] > bounds[:n]).all(),
            f"invalid {kind} bounds",
        )
        out[kind + ".bounds"] = torch.tensor(bounds, dtype=torch.float64)
    i = np.arange(256)
    src = i * 243 // 256
    a = np.maximum(i + 1 - (src + 1) * (256 / 243), 0).astype(np.float32)
    out["resize"] = torch.tensor(
        np.stack([src + 6, np.rint(a * 2048)], -1), dtype=torch.int32
    )
    out["rgb"] = ((torch.arange(256).float() - 127.5) / 127.5).to(BF)
    patterns = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(BF)
    out["gelu"] = F.gelu(patterns, approximate="tanh")
    out["exact_gelu"] = F.gelu(patterns)
    out["image_index"] = torch.cat([torch.arange(4, 68), torch.arange(70, 134)])

    # Vision positions are interpolated in BF16 before grouping 2x2 patches.
    positions = params[VISION + "pos_embed.weight"].view(48, 48, 1024)
    coords = torch.linspace(0, 47, 16)
    low = coords.long()
    high = (low + 1).clamp_max(47)
    delta = coords - low
    y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    order = torch.arange(256).view(8, 2, 8, 2).transpose(1, 2).flatten().repeat(2)
    terms = []
    for r, rw in ((low, 1 - delta), (high, delta)):
        for c, cw in ((low, 1 - delta), (high, delta)):
            plane = positions[r[y], c[x]]
            terms.append(plane * (rw[y] * cw[x]).to(device="cuda", dtype=BF)[..., None])
    out["vision.pos"] = sum(terms).reshape(256, 1024)[order]
    inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, device="cuda").float() / 32))
    rc = torch.stack([y.flatten()[order], x.flatten()[order]], 1).cuda()
    rot = (rc[..., None] * inv).flatten(1).repeat(1, 2)
    out["vision.cos"], out["vision.sin"] = rot.cos(), rot.sin()

    # 2 * 64 image tokens occupy fixed positions. Changing prompt length
    # only shortens the trailing sequential positions of this MRoPE table.
    pos = torch.arange(160).expand(3, -1).clone()
    for start, base in ((4, 4), (70, 14)):
        pos[0, start : start + 64] = base
        pos[1, start : start + 64] = base + torch.arange(64) // 8
        pos[2, start : start + 64] = base + torch.arange(64) % 8
    pos[:, 68:70] = torch.tensor([12, 13])
    pos[:, 134:] = torch.arange(22, 48)
    inv = 1.0 / (5000000.0 ** (torch.arange(0, 128, 2, device="cuda").float() / 128))
    axes = torch.arange(64) % 3
    axes[60:] = 0
    rot = (pos[axes].T.cuda() * inv).repeat(1, 2)
    out["text.cos"], out["text.sin"] = rot.cos().to(BF), rot.sin().to(BF)


def vision(out, params):
    patch = VISION + "patch_embed.proj"
    w = params[patch + ".weight"].reshape(1024, 3, 512).transpose(1, 2)
    out["patch.w"] = F.pad(w, (0, 5)).reshape(1024, 4096)
    out["patch.b"] = params[patch + ".bias"]
    for i in range(24):
        key = VISION + f"blocks.{i}."
        name = f"vision.{i}."
        for short, full in (
            ("norm1", "norm1"),
            ("norm2", "norm2"),
            ("out", "attn.proj"),
            ("up", "mlp.linear_fc1"),
            ("down", "mlp.linear_fc2"),
        ):
            pair(out, params, name + short, key + full)
        for suffix in ("weight", "bias"):
            w = params[key + "attn.qkv." + suffix]
            shuffled = (
                w[:2048].view(32, 2, 4, 8, -1).transpose(1, 2).reshape_as(w[:2048])
            )
            out[name + "qkv." + suffix[0]] = torch.cat([shuffled, w[2048:]])
    for i in range(4):
        key = VISION + (f"deepstack_merger_list.{i}" if i < 3 else "merger")
        for short, full in (
            ("norm", "norm"),
            ("up", "linear_fc1"),
            ("down", "linear_fc2"),
        ):
            pair(out, params, f"merge.{i}." + short, key + "." + full)


def language(out, params, calibration):
    out["embedding"] = params[LANGUAGE + "embed_tokens.weight"]
    text = Rotation(calibration / "ranges.npz", 256)
    for i in range(16):
        key = LANGUAGE + f"layers.{i}."
        name = f"text.{i}."
        for short, full in (
            ("input", "input_layernorm"),
            ("post", "post_attention_layernorm"),
            ("qn", "self_attn.q_norm"),
            ("kn", "self_attn.k_norm"),
        ):
            out[name + short] = params[key + full + ".weight"]
        matrices = [
            ("q", ["self_attn." + t + "_proj" for t in "qkv"], 0.4, 4096, 64),
            ("o", ["self_attn.o_proj"], 0.5, 2048, 64),
            ("u", ["mlp.gate_proj", "mlp.up_proj"], 0.5, 128, 64),
            ("d", ["mlp.down_proj"], 0.4, 2048, 128),
        ]
        for op, names, power, group, tile in matrices:
            w = cat(params, [key + n for n in names], "weight")
            text.pack(
                out,
                name + op,
                f"{i}{op}",
                w,
                power,
                group,
                tile,
                skip=i == 0 and op == "d",
            )

    pair(out, params, "vlln", "action_head.vlln")
    cond = Rotation(calibration / "cond.npz", 64)
    for i in range(4):
        key = f"action_head.vl_self_attention.transformer_blocks.{i}."
        name = f"cond.{i}."
        for norm in ("norm1", "norm3"):
            pair(out, params, name + norm, key + norm)
        matrices = [
            ("q", ["attn1.to_" + t for t in "qkv"], 64),
            ("o", ["attn1.to_out.0"], 128),
            ("u", ["ff.net.0.proj"], 64),
            ("d", ["ff.net.2"], 128),
        ]
        for op, names, tile in matrices:
            keys = [key + n for n in names]
            cond.pack(
                out,
                name + op,
                f"{i}{op}",
                cat(params, keys, "weight"),
                0.4,
                128,
                tile,
                bias=cat(params, keys, "bias"),
            )
    for offset, group, name in ((2, 128, "image"), (0, 256, "text")):
        keys = [
            f"action_head.model.transformer_blocks.{i}.attn1.to_{t}"
            for i in range(offset, 32, 4)
            for t in "kv"
        ]
        cond.pack(
            out,
            name + "_kv",
            "vl",
            cat(params, keys, "weight"),
            0.4,
            group,
            128,
            bias=cat(params, keys, "bias"),
        )


def diffusion(out, params):
    def p(name):
        return params["action_head." + name]

    def linear(x, key):
        return F.linear(x, p("model." + key + ".weight"), p("model." + key + ".bias"))

    times = torch.arange(4, device="cuda") * 250
    # Match Diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1).
    rate = -math.log(10000.0) * torch.arange(128, device="cuda", dtype=torch.float32)
    angles = times[:, None].float() * torch.exp(rate / 127.0)
    time = torch.cat([angles.cos(), angles.sin()], dim=1).to(BF)
    prefix = "timestep_encoder.timestep_embedder."
    te = torch.cat(
        [
            linear(F.silu(linear(t[None], prefix + "linear_1")), prefix + "linear_2")
            for t in time
        ]
    )
    for i in range(32):
        key = f"transformer_blocks.{i}."
        name = f"dit.{i}."
        matrices = [
            (
                "q",
                ["attn1.to_" + t for t in ("qkv" if i % 2 else "q")],
                32 if i % 2 else 384,
            ),
            ("o", ["attn1.to_out.0"], 512),
            ("u", ["ff.net.0.proj"], 256),
            ("d", ["ff.net.2"], 32),
        ]
        for op, names, group in matrices:
            keys = ["action_head.model." + key + n for n in names]
            fp8(
                out,
                name + op,
                cat(params, keys, "weight"),
                cat(params, keys, "bias"),
                group,
            )
        scale, shift = torch.cat(
            [linear(F.silu(t[None]), key + "norm1.linear") for t in te]
        ).chunk(2, -1)
        out[name + "ada"] = torch.cat([1 + scale, shift], -1)
    shift, scale = torch.cat([linear(F.silu(t[None]), "proj_out_1") for t in te]).chunk(
        2, -1
    )
    out["final.ada"] = torch.cat([1 + scale, shift], -1)

    # Fold adjacent affine transforms for the selected embodiment. Keep the
    # intermediate BF16 rounding of the time-dependent half of the encoder.
    def category(key):
        return p(key + ".W")[2], p(key + ".b")[2]

    for layer in (1, 2):
        w, b = category(f"state_encoder.layer{layer}")
        out[f"state.{layer}.w"], out[f"state.{layer}.b"] = w, b
    w1, b1 = category("action_encoder.W1")
    w2, b2 = category("action_encoder.W2")
    w3, b3 = category("action_encoder.W3")
    rate = -torch.arange(768, device="cuda", dtype=torch.float32) * (
        math.log(10000.0) / 768
    )
    angles = times[:, None, None].float().expand(-1, 40, 1) * rate.exp()
    tau = torch.cat([angles.sin(), angles.cos()], -1).to(BF)
    projected = tau @ w2[1536:] + b2
    c = w2[:1536].T.contiguous().float().T
    out["encoder.w"] = (w1.float() @ c).T.to(BF)
    out["encoder.tau"] = (projected.float() + b1.float() @ c).to(BF)
    out["join.w"], out["join.b"] = w3.T, b3
    out["join.pos"] = p("position_embedding.weight")[:40]
    up, bias = category("action_decoder.layer1")
    down, last = category("action_decoder.layer2")
    out["decoder.up.w"] = (p("model.proj_out_2.weight").T.float() @ up.float()).T.to(BF)
    out["decoder.up.b"] = (p("model.proj_out_2.bias").float() @ up.float() + bias).to(
        BF
    )
    out["decoder.down.w"], out["decoder.down.b"] = down.T, last


@torch.inference_mode()
def convert(root, cosmos, calibration, output):
    validate(root, cosmos)
    check(
        torch.cuda.get_device_capability() == (8, 9), "conversion requires an SM89 GPU"
    )
    check(not output.exists(), f"choose a new output directory: {output}")
    torch.set_float32_matmul_precision("highest")
    params = load_shards(root)
    tensors = {}
    metadata(tensors, root, params)
    vision(tensors, params)
    language(tensors, params, calibration)
    diffusion(tensors, params)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ultrafast-") as temp:
        stage = Path(temp) / "pack"
        stage.mkdir()
        weights = stage / "model.safetensors"
        save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, weights)
        check_schema(weights)
        shutil.copyfile(cosmos / "tokenizer.json", stage / "tokenizer.json")
        config = {
            "model_type": "ultrafast_cuda_gr00t",
            "format_version": 1,
            "embodiment": "libero_sim",
            "num_inference_timesteps": 4,
            "weights_sha256": digest(weights),
            "tokenizer_sha256": digest(stage / "tokenizer.json"),
            "calibration_sha256": CALIBRATION,
        }
        (stage / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        check(not output.exists(), f"output appeared during conversion: {output}")
        stage.rename(output)
    print(f"Wrote {len(tensors)} tensors to {output / 'model.safetensors'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "cosmos", "calibration", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    convert(args.checkpoint, args.cosmos, args.calibration, args.output)
