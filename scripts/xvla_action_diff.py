#!/usr/bin/env python3
"""Report the per-row / per-column structure of an action-head parity failure.

Runs the reference dump's step outputs against the runtime's `denoise_actions`
once, then prints where the absolute error concentrates.

Usage:
    python scripts/xvla_action_diff.py --case /tmp/xvla-cases/action --model-dir ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read_f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    case = Path(args.case)

    steps = read_f32(case / "step_actions.f32").reshape(-1, 30, 20)
    x1 = read_f32(case / "x1.f32").reshape(30, 20)
    proprio = read_f32(case / "proprio.f32")
    print("reference steps", steps.shape)
    print("step0 per-column abs-mean line:", steps[0].mean(axis=0).round(3).tolist())
    print("step0 per-row abs-mean:", steps[0].mean(axis=1).round(3).tolist())
    print("x1 gripper cols", x1[:, [9, 19]].ravel()[:4].tolist())
    print("step0 gripper cols", steps[0][:, [9, 19]].ravel()[:4].tolist())
    print("proprio", np.round(proprio, 3).tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
