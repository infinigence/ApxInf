#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the twenty public UltraFast LIBERO-10 frames through AutoPolicy.

With --reference, first verify the input hashes and decoded actions in the
published measurements.json. PyTorch is used only to reproduce that report's
CPU control noise. Timed requests draw successive noise on the ordinary
AutoPolicy path. All asset and result paths are explicit.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from apxinf import AutoPolicy


def observation(path):
    with np.load(path, allow_pickle=False) as data:
        images = data["images"]
        return {
            "observation/image": images[0],
            "observation/wrist_image": images[1],
            "observation/state": data["state"],
            "prompt": str(data["prompt"]),
        }


def published(path):
    import torch

    report = json.loads(path.read_text(encoding="utf-8"))
    if report["variant"] != "4090_best" or report["seed"] != 20261212:
        raise ValueError("expected the UltraFast 4090_best measurements.json")
    tasks = {int(t["task"]): t for t in report["tasks"]}
    if set(tasks) != set(range(10)) or len(report["tasks"]) != 10:
        raise ValueError("expected all ten LIBERO-10 tasks")
    noise = torch.randn(
        (1, 40, 132),
        generator=torch.Generator().manual_seed(report["seed"]),
        dtype=torch.bfloat16,
    )
    return tasks, noise.float().numpy(), noise.view(torch.uint8).numpy().tobytes()


def reference_action(source, task, view, obs):
    tasks, control, bf16_bytes = source
    entry = tasks[task]
    if entry["language"] != obs["prompt"]:
        raise ValueError(f"task {task} has the wrong instruction")
    # The public digest uses lexicographic field order: gripper (both
    # fingers), pitch, roll, x, y, yaw, z, front RGB, wrist RGB, BF16 noise.
    digest = hashlib.sha256()
    digest.update(obs["observation/state"][[6, 7, 4, 3, 0, 1, 5, 2]].tobytes())
    for key in ("observation/image", "observation/wrist_image"):
        digest.update(obs[key].tobytes())
    digest.update(bf16_bytes)
    if digest.hexdigest() != entry["input_sha256"][view]:
        raise ValueError(f"input mismatch for task {task}, frame {view}")
    expected = np.asarray(entry["reference_actions"][view], dtype=np.float64)
    if expected.shape != (1, 16, 7) or not np.isfinite(expected).all():
        raise ValueError("expected finite [1,16,7] reference actions")
    return control, expected[0]


def compare(actions, expected):
    diff = actions.astype(np.float64) - expected
    maximum = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    relative = float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-20))
    return {
        "max_abs": maximum,
        "rmse": rmse,
        "relative_l2": relative,
        "passed": maximum <= 0.10 and rmse <= 0.025 and relative <= 0.05,
    }


def summarize(values):
    samples = np.sort(values)
    n = len(samples)
    return {
        "p50": float(samples[math.ceil(0.50 * n) - 1]),
        "p95": float(samples[math.ceil(0.95 * n) - 1]),
        "mean": float(np.mean(samples)),
        "count": n,
    }


def run(args):
    source = published(args.reference) if args.reference else None
    policy = AutoPolicy.from_pretrained(
        args.model_dir,
        device=args.device,
        execution=args.execution,
        tactics=args.tactics,
        autotune=args.autotune,
        seed=args.seed,
        noise_mode="stream",
    )
    requested = {"require-graph": "cuda-graph", "eager": "eager"}[args.execution]

    def check_mode():
        mode = policy.model_runner.execution_mode
        if mode != requested:
            raise RuntimeError(
                f"unexpected execution mode {mode}, expected {requested}"
            )
        return mode

    frames = []
    try:
        if policy.metadata["model_type"] != "ultrafast_cuda_gr00t":
            raise ValueError("expected an ultrafast_cuda_gr00t pack")
        for task in range(10):
            for view, query in enumerate((0, 8)):
                name = f"t{task:02d}_i07_q{query:02d}"
                path = args.frames / f"{name}.npz"
                obs = observation(path)
                if source:
                    control, expected = reference_action(source, task, view, obs)
                else:
                    rng = np.random.default_rng(args.seed)
                    control = rng.standard_normal((40, 132), dtype=np.float32)
                if args.rounds:
                    for _ in range(args.warmup):
                        policy.infer(obs)
                first = policy.infer(obs, noise=control)["actions"].copy()
                replay = policy.infer(obs, noise=control)["actions"]
                if not np.array_equal(first, replay):
                    raise RuntimeError(f"unstable replay for {name}")
                row = {
                    "name": name,
                    "mode": check_mode(),
                    "frame_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "actions_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
                }
                if source:
                    row["reference"] = compare(first, expected)
                times, model_times = [], []
                for _ in range(args.rounds):
                    start = time.perf_counter_ns()
                    result = policy.infer(obs)
                    times.append((time.perf_counter_ns() - start) * 1e-6)
                    model_times.append(result["timing"]["model_ms"])
                    check_mode()
                row.update(total_ms=times, model_ms=model_times)
                frames.append(row)
    finally:
        policy.close()

    summary = {
        "frames": len(frames),
        "rounds": args.rounds,
        "warmup": args.warmup if args.rounds else 0,
        "seed": args.seed,
        "execution": args.execution,
        "autotune": args.autotune,
        "quantile": "nearest rank",
        "control": "torch-bf16-20261212" if source else "numpy-f32-seeded",
    }
    for key in ("total_ms", "model_ms"):
        if args.rounds:
            samples = np.concatenate([r[key] for r in frames])
            summary[key] = summarize(samples)
    if source:
        summary["reference_sha256"] = hashlib.sha256(
            args.reference.read_bytes()
        ).hexdigest()
        summary["reference_passed"] = sum(r["reference"]["passed"] for r in frames)
        for key in ("max_abs", "rmse", "relative_l2"):
            summary["worst_" + key] = max(r["reference"][key] for r in frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"summary": summary, "frames": frames}, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    if source and summary["reference_passed"] != len(frames):
        raise SystemExit("decoded action reference check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument(
        "--reference", type=Path, help="UltraFast docs/results/4090/measurements.json"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tactics", type=Path, help="cuda-new recipe directory")
    parser.add_argument(
        "--autotune",
        action="store_true",
        help="tune missing BF16 state GEMMs during preparation",
    )
    parser.add_argument(
        "--execution", choices=("require-graph", "eager"), default="require-graph"
    )
    parser.add_argument(
        "--rounds", type=int, default=100, help="timed calls per frame, 0 verifies only"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=80504)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 0 or args.warmup < 0:
        parser.error("rounds and warmup must be nonnegative")
    run(args)
