#!/usr/bin/env python3
"""Convert a Hugging Face Qwen3-ASR-1.7B checkpoint into the ApxInf BF16 layout.

Output directory contents:
  weights.safetensors   Single safetensors file (BF16 weights + F32 frontend.mel_filter)
  config.json           ApxInf model_type "qwen3_asr" and runtime metadata
  tokenizer.json / ...  Tokenizer, generation, and processor assets copied from --hf-dir

Usage:
    python scripts/convert_qwen3asr_weights.py \\
        --hf-dir /path/to/Qwen3-ASR-1.7B-hf \\
        --out /path/to/Qwen3-ASR-1.7B-apxinf
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ENC_LAYERS = 24
TXT_LAYERS = 28
CONV_CH = 480
FREQ = 16  # post-conv3 frequency bins per chunk
TIME = 13  # post-conv3 time steps per chunk
MEL_BINS = 128
N_FFT_BINS = 201

TOKENIZER_REQUIRED_ANY = (
    ("tokenizer.json",),
    ("vocab.json", "merges.txt"),
)

METADATA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Hugging Face Qwen3-ASR-1.7B weights and tokenizer assets for ApxInf."
    )
    parser.add_argument(
        "--hf-dir",
        type=Path,
        required=True,
        help="Path to the Hugging Face Qwen3-ASR-1.7B directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination ApxInf checkpoint directory.",
    )
    parser.add_argument(
        "--whisper-frontend",
        type=Path,
        default=None,
        help=(
            "Optional path to a Whisper frontend.safetensors to read mel_filter from. "
            "If omitted, computes the Slaney mel filterbank via transformers.audio_utils."
        ),
    )
    return parser.parse_args()


def load_hf_state(hf_dir: Path) -> dict[str, torch.Tensor]:
    single = hf_dir / "model.safetensors"
    if single.is_file():
        return dict(load_file(str(single)))
    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(index["weight_map"].values()))
        merged: dict[str, torch.Tensor] = {}
        for shard in shard_files:
            merged.update(load_file(str(hf_dir / shard)))
        return merged
    raise FileNotFoundError(
        f"missing model.safetensors (or model.safetensors.index.json) in {hf_dir}"
    )


def compute_mel_filter(whisper_frontend: Path | None) -> torch.Tensor:
    if whisper_frontend is not None:
        mel = load_file(str(whisper_frontend))["mel_filter"].to(torch.float32).contiguous()
    else:
        from transformers.audio_utils import mel_filter_bank

        bank = mel_filter_bank(
            num_frequency_bins=N_FFT_BINS,
            num_mel_filters=MEL_BINS,
            min_frequency=0.0,
            max_frequency=8000.0,
            sampling_rate=16000,
            norm="slaney",
            mel_scale="slaney",
        ).astype(np.float32)
        mel = torch.from_numpy(np.ascontiguousarray(bank))
    if mel.shape != (N_FFT_BINS, MEL_BINS) or mel.dtype != torch.float32:
        raise ValueError(f"unexpected mel_filter shape/dtype: {mel.shape} {mel.dtype}")
    return mel


def copy_tokenizer_and_metadata(hf_dir: Path, out_dir: Path) -> list[str]:
    has_tokenizer = any(
        all((hf_dir / name).is_file() for name in group)
        for group in TOKENIZER_REQUIRED_ANY
    )
    if not has_tokenizer:
        raise FileNotFoundError(
            f"missing tokenizer assets in {hf_dir} (expected tokenizer.json or vocab.json+merges.txt)"
        )
    copied: list[str] = []
    for name in METADATA_FILES:
        src = hf_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    return copied


def convert_weights(hf_dir: Path, out_dir: Path, whisper_frontend: Path | None) -> tuple[int, int]:
    state = load_hf_state(hf_dir)
    out: dict[str, torch.Tensor] = {}

    def take(key: str) -> torch.Tensor:
        if key not in state:
            raise KeyError(f"missing expected HF tensor {key!r}")
        return state.pop(key)

    out["frontend.mel_filter"] = compute_mel_filter(whisper_frontend)

    # Audio tower convolutions (HF [out, in, mel, time] -> ApxInf [out, in, time, mel])
    for i in (1, 2, 3):
        w = take(f"model.audio_tower.conv2d{i}.weight")
        out[f"audio.conv2d{i}.w"] = w.permute(0, 1, 3, 2).contiguous()
        out[f"audio.conv2d{i}.b"] = take(f"model.audio_tower.conv2d{i}.bias")

    # conv_out: permute NHWC flattened rows n = f*480 + c -> HF channel-major d = c*16 + f
    w = take("model.audio_tower.conv_out.weight")  # [1024, 7680]
    wt = w.t()  # [7680, 1024]
    n = torch.arange(CONV_CH * FREQ)
    f = n // CONV_CH
    c = n % CONV_CH
    d = c * FREQ + f
    out["audio.conv_out.w"] = wt[d].contiguous()

    # Sinusoidal positional embedding [13, 1024] matching HF Qwen3ASREncoder
    channels = 1024
    inc = np.log(10000.0) / (channels // 2 - 1)
    inv = np.exp(-inc * np.arange(channels // 2)).astype(np.float32)
    scaled = np.arange(TIME)[:, None].astype(np.float32) * inv[None, :]
    emb = np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1)
    out["audio.pos_emb"] = torch.from_numpy(emb.copy())

    for layer in range(ENC_LAYERS):
        p = f"model.audio_tower.layers.{layer}"
        for proj, short in (
            ("q_proj", "q"),
            ("k_proj", "k"),
            ("v_proj", "v"),
            ("out_proj", "o"),
        ):
            out[f"audio.layers.{layer}.self_attn.{short}.w"] = (
                take(f"{p}.self_attn.{proj}.weight").t().contiguous()
            )
            out[f"audio.layers.{layer}.self_attn.{short}.b"] = take(
                f"{p}.self_attn.{proj}.bias"
            )
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            out[f"audio.layers.{layer}.{norm}.w"] = take(f"{p}.{norm}.weight")
            out[f"audio.layers.{layer}.{norm}.b"] = take(f"{p}.{norm}.bias")
        out[f"audio.layers.{layer}.fc1.w"] = take(f"{p}.fc1.weight").t().contiguous()
        out[f"audio.layers.{layer}.fc1.b"] = take(f"{p}.fc1.bias")
        out[f"audio.layers.{layer}.fc2.w"] = take(f"{p}.fc2.weight").t().contiguous()
        out[f"audio.layers.{layer}.fc2.b"] = take(f"{p}.fc2.bias")

    out["audio.ln_post.w"] = take("model.audio_tower.ln_post.weight")
    out["audio.ln_post.b"] = take("model.audio_tower.ln_post.bias")

    # Multimodal projector
    out["proj.linear_1.w"] = take("model.multi_modal_projector.linear_1.weight").t().contiguous()
    out["proj.linear_1.b"] = take("model.multi_modal_projector.linear_1.bias")
    out["proj.linear_2.w"] = take("model.multi_modal_projector.linear_2.weight").t().contiguous()
    out["proj.linear_2.b"] = take("model.multi_modal_projector.linear_2.bias")

    # Text decoder (28-layer Qwen3, tied embeddings)
    embed = take("model.language_model.embed_tokens.weight")
    out["text.embed.w"] = embed
    out["text.lm_head.w"] = embed.t().contiguous()
    out["text.norm.w"] = take("model.language_model.norm.weight")
    for layer in range(TXT_LAYERS):
        p = f"model.language_model.layers.{layer}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out[f"text.layers.{layer}.self_attn.{proj[0]}.w"] = (
                take(f"{p}.self_attn.{proj}.weight").t().contiguous()
            )
        out[f"text.layers.{layer}.self_attn.q_norm.w"] = take(
            f"{p}.self_attn.q_norm.weight"
        )
        out[f"text.layers.{layer}.self_attn.k_norm.w"] = take(
            f"{p}.self_attn.k_norm.weight"
        )
        out[f"text.layers.{layer}.input_layernorm.w"] = take(
            f"{p}.input_layernorm.weight"
        )
        out[f"text.layers.{layer}.post_attention_layernorm.w"] = take(
            f"{p}.post_attention_layernorm.weight"
        )
        gate = take(f"{p}.mlp.gate_proj.weight").t()
        up = take(f"{p}.mlp.up_proj.weight").t()
        out[f"text.layers.{layer}.mlp.gate_up.w"] = torch.cat([gate, up], dim=1).contiguous()
        out[f"text.layers.{layer}.mlp.down.w"] = take(f"{p}.mlp.down_proj.weight").t().contiguous()

    if state:
        raise RuntimeError(f"unconsumed keys in HF checkpoint: {sorted(state)[:10]}")

    out["audio.pos_emb"] = out["audio.pos_emb"].to(torch.bfloat16)
    out = {
        k: (v if k == "frontend.mel_filter" else v.to(torch.bfloat16))
        for k, v in out.items()
    }
    save_file(out, str(out_dir / "weights.safetensors"))
    total_bytes = sum(t.numel() * t.element_size() for t in out.values())
    return total_bytes, len(out)


def main() -> None:
    args = parse_args()
    hf_dir = args.hf_dir.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    copied = copy_tokenizer_and_metadata(hf_dir, out_dir)
    total_bytes, tensor_count = convert_weights(hf_dir, out_dir, args.whisper_frontend)

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_asr",
                "apxinf": {
                    "runtime": "cuda-new",
                    "dtype": "bf16",
                    "languages": ["Chinese"],
                    "task": "transcribe",
                    "max_audio_seconds": 30,
                    "sample_rate": 16000,
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"CONVERT OK -> {out_dir / 'weights.safetensors'} "
        f"({total_bytes / 2**30:.2f} GiB, {tensor_count} tensors, assets={copied})"
    )


if __name__ == "__main__":
    main()
