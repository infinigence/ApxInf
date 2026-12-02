#!/usr/bin/env python3
"""Numerical parity between apxinf's cuda_xvla runtime and the checkpoint's own
reference implementation (modeling_xvla.py, shipped inside the checkpoint).

Both sides see the same raw uint8 frames, the same instruction, the same
proprioception vector and the same initial noise, so the only difference left is
the implementation. The reference's `generate_actions` samples its own `x1`, so
`torch.randn` is patched to return the fixed latent for the duration of the call.

Usage:
    python scripts/xvla_reference_parity.py --model-dir /path/to/X-VLA-Libero
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def reference_actions(
    checkpoint: Path, frames, instruction: str, proprio, noise, domain=3, dtype="float32"
):
    import torch
    from transformers import AutoProcessor, AutoModel

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The checkpoint's modules use relative imports, so they load as a package
    # through `trust_remote_code` rather than as loose modules on `sys.path`.
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    model = (
        AutoModel.from_pretrained(
            str(checkpoint),
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        .to(device)
        .eval()
    )
    processor = AutoProcessor.from_pretrained(
        str(checkpoint), local_files_only=True, trust_remote_code=True
    )

    inputs = processor(
        images=[list(frames)],
        language_instruction=[instruction],
    )
    moved = {key: value.to(device) for key, value in inputs.items() if hasattr(value, "to")}
    moved["image_input"] = moved["image_input"].to(torch_dtype)
    fixed_noise = torch.as_tensor(noise, dtype=torch_dtype, device=device).unsqueeze(0)

    original_randn = torch.randn

    def patched(*args, **kwargs):
        kwargs.pop("names", None)
        return fixed_noise

    torch.randn = patched
    try:
        with torch.no_grad():
            actions = model.generate_actions(
                input_ids=moved["input_ids"],
                image_input=moved["image_input"],
                image_mask=moved["image_mask"],
                domain_id=torch.full((1,), domain, dtype=torch.long, device=device),
                proprio=torch.as_tensor(proprio, dtype=torch_dtype, device=device).unsqueeze(0),
                steps=10,
            )
    finally:
        torch.randn = original_randn
    return actions[0].float().cpu().numpy(), inputs["input_ids"][0].tolist()


def compare(label: str, actual: np.ndarray, expected: np.ndarray) -> bool:
    actual = np.asarray(actual, dtype=np.float64).ravel()
    expected = np.asarray(expected, dtype=np.float64).ravel()
    if actual.shape != expected.shape:
        print(f"{label}: SHAPE MISMATCH {actual.shape} vs {expected.shape}")
        return False
    difference = np.abs(actual - expected)
    cosine = float(
        actual @ expected / (np.linalg.norm(actual) * np.linalg.norm(expected) + 1e-12)
    )
    print(
        f"{label}: max_abs={difference.max():.6f} mean_abs={difference.mean():.6f} "
        f"cosine={cosine:.8f}"
    )
    return difference.max() <= 0.02 and cosine >= 0.999


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--instruction", default="put both moka pots on the stove")
    parser.add_argument("--domain", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=("float32", "bfloat16"),
        help="reference precision; bf16 tests the port's storage floor",
    )
    args = parser.parse_args()

    checkpoint = Path(args.model_dir)
    rng = np.random.default_rng(args.seed)
    frames = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    proprio = rng.normal(0, 0.5, 20).astype(np.float32)
    noise = rng.normal(0, 1.0, (30, 20)).astype(np.float32)

    expected, reference_ids = reference_actions(
        checkpoint, frames, args.instruction, proprio, noise, args.domain, args.dtype
    )
    print("reference actions", expected.shape)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "apxinf"))
    from apxinf import AutoPolicy

    policy = AutoPolicy.from_pretrained(str(checkpoint), domain_id=args.domain, seed=0)
    observation = {
        "image0": frames[0],
        "image1": frames[1],
        "proprio": proprio,
        "language_instruction": args.instruction,
    }
    result = policy.infer(observation, noise=noise)
    actual = np.asarray(result["actions"], dtype=np.float32)
    ours_ids = [int(i) for i in result["token_ids"]]
    policy.close()

    print("token ids agree:", ours_ids == reference_ids)
    if ours_ids != reference_ids:
        print("  reference:", reference_ids)
        print("  apxinf   :", ours_ids)

    ok = compare("final_action", actual, expected)
    # Per-block breakdown, since the first rows of the chunk drift together.
    ok = compare("block0", actual[:10], expected[:10]) and ok
    ok = compare("block1", actual[10:20], expected[10:20]) and ok
    ok = compare("block2", actual[20:30], expected[20:30]) and ok
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
