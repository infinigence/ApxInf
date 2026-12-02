#!/usr/bin/env python3
"""Generate the oracle case directories the X-VLA GPU parity harnesses read.

The checkpoint ships its own reference implementation, so the dumps come from
`modeling_xvla.XVLA` running fp32 on CUDA. Each case is a directory of raw
`.f32` / `.i64` / `.u8` files in the layout `crates/apxinf-model/src/cuda_xvla`
expects (see the `#[ignore]`d harnesses for the exact names).

Usage:
    python scripts/xvla_oracle_dump.py --model-dir /path/to/X-VLA-Libero --out /tmp/xvla-cases
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def write_f32(path: Path, values) -> None:
    array = np.asarray(values, dtype=np.float32).ravel()
    path.write_bytes(array.tobytes())


def write_i64(path: Path, values) -> None:
    path.write_bytes(np.asarray(values, dtype=np.int64).ravel().tobytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--instruction", default="put both moka pots on the stove")
    parser.add_argument("--domain", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoProcessor

    checkpoint = Path(args.model_dir)
    out = Path(args.out)
    model = (
        AutoModel.from_pretrained(
            str(checkpoint), local_files_only=True, trust_remote_code=True
        )
        .cuda()
        .eval()
    )
    processor = AutoProcessor.from_pretrained(
        str(checkpoint), local_files_only=True, trust_remote_code=True
    )

    rng = np.random.default_rng(args.seed)
    frames = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    proprio = rng.normal(0, 0.5, 20).astype(np.float32)
    noise = rng.normal(0, 1.0, (30, 20)).astype(np.float32)

    inputs = processor(images=[frames], language_instruction=[args.instruction])
    image_input = inputs["image_input"].float().cuda()      # [1, V, 3, H, W]
    input_ids = inputs["input_ids"].cuda()                  # [1, L]
    image_mask = inputs["image_mask"].cuda()                # [1, V]

    with torch.no_grad():
        # Vision: per-view tower features, [N, 1024] each.
        flat = image_input.flatten(0, 1)
        features = model.vlm._encode_image(flat)            # [V, N, D]
        # Language: merged encoder output plus the remaining-view stream.
        enc = model.forward_vlm(input_ids, image_input, image_mask)

        # Flow: replay the reference loop with the fixed latent.
        domain = torch.full((1,), args.domain, dtype=torch.long, device="cuda")
        proprio_t = torch.as_tensor(proprio, device="cuda").unsqueeze(0)
        x1 = torch.as_tensor(noise, device="cuda").unsqueeze(0)
        action = torch.zeros_like(x1)
        steps = 10
        step_actions = []
        for i in range(steps, 0, -1):
            t = torch.full((1,), i / steps, device="cuda", dtype=torch.float32)
            x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
            proprio_m, x_t_m = model.action_space.preprocess(proprio_t, x_t)
            action = model.transformer(
                domain_id=domain,
                action_with_noise=x_t_m,
                proprio=proprio_m,
                t=t,
                **enc,
            )
            step_actions.append(action[0].float().cpu().numpy().copy())
        final = model.action_space.postprocess(action)

    pixels = image_input[0].float().cpu().numpy()           # [V, 3, H, W]
    mask = image_mask[0].int().cpu().numpy()
    ids64 = input_ids[0].long().cpu().numpy()
    feats = features.float().cpu().numpy()

    vision = out / "vision"
    vision.mkdir(parents=True, exist_ok=True)
    write_f32(vision / "pixel_values.f32", pixels[0])
    write_f32(vision / "cnn_feats.f32", feats[0])

    vlm = out / "vlm"
    vlm.mkdir(parents=True, exist_ok=True)
    (vlm / "view_mask.u8").write_bytes(mask.astype(np.uint8).tobytes())
    for index in range(int(mask.sum())):
        write_f32(vlm / f"pixel_{index}.f32", pixels[index])
        write_f32(vlm / f"cnn_feats_{index}.f32", feats[index])
    write_i64(vlm / "input_ids.i64", ids64)
    write_f32(vlm / "vlm_features.f32", enc["vlm_features"][0].float().cpu().numpy())
    write_f32(vlm / "aux_visual_inputs.f32", enc["aux_visual_inputs"][0].float().cpu().numpy())

    action_dir = out / "action"
    action_dir.mkdir(parents=True, exist_ok=True)
    write_f32(action_dir / "pixel_0.f32", pixels[0])
    write_f32(action_dir / "pixel_1.f32", pixels[1])
    (action_dir / "view_mask.u8").write_bytes(mask.astype(np.uint8).tobytes())
    write_i64(action_dir / "input_ids.i64", ids64)
    write_f32(action_dir / "vlm_features.f32", enc["vlm_features"][0].float().cpu().numpy())
    write_f32(
        action_dir / "aux_visual_inputs.f32", enc["aux_visual_inputs"][0].float().cpu().numpy()
    )
    write_f32(action_dir / "proprio.f32", proprio)
    write_f32(action_dir / "x1.f32", noise)
    write_f32(action_dir / "step_actions.f32", np.stack(step_actions))
    write_f32(action_dir / "final_action.f32", final[0].float().cpu().numpy())
    write_i64(action_dir / "domain_id.i64", [args.domain])

    runtime = out / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    for index in range(int(mask.sum())):
        write_f32(runtime / f"pixel_{index}.f32", pixels[index])
    (runtime / "view_mask.u8").write_bytes(mask.astype(np.uint8).tobytes())
    write_i64(runtime / "input_ids.i64", ids64)
    write_f32(runtime / "proprio.f32", proprio)
    write_f32(runtime / "x1.f32", noise)
    write_f32(runtime / "final_action.f32", final[0].float().cpu().numpy())
    write_i64(runtime / "domain_id.i64", [args.domain])

    print("wrote cases to", out)
    print("  ids", ids64.tolist())
    print("  mask", mask.tolist(), "features", feats.shape)
    print("  final", np.asarray(final[0].float().cpu()).shape,
          "range", float(final.min()), float(final.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
