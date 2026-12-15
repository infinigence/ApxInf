#!/usr/bin/env python3
"""Verify this immutable release, or run its pinned PI0.5 benchmark case."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    require(manifest["files"], "Release checksum manifest is empty")
    for name, expected in manifest["files"].items():
        require(digest(ROOT / name) == expected, f"File checksum mismatch: {name}")
    for name in ("best", "original"):
        expected = {p for p in manifest["files"] if p.startswith(name + "/")}
        actual = {str(p.relative_to(ROOT)) for p in (ROOT / name).glob("*.recipe")}
        require(len(actual) == 21 and actual == expected, f"Invalid {name} recipe set")
    print("Verified release files and both 21-record recipe sets.")
    return manifest


def run(args, manifest):
    binary = args.binary.resolve(strict=True)
    model = args.model.resolve(strict=True)
    require(digest(model / "model.safetensors") == manifest["model"]["weight_sha256"],
            "Checkpoint checksum differs from the validated case")
    require(digest(model / "config.json") == manifest["model"]["config_sha256"],
            "Model config checksum differs from the validated case")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("APXINF_PI05_L2PF", "APXINF_L2PF"))}
    env.update(PR264_RECIPE_DIR=str(ROOT / args.recipe_set),
               APXINF_GEMM_REPORT="1", APXINF_ATTENTION_REPORT="1",
               OPENBLAS_NUM_THREADS="1")
    command = [str(binary), str(model), "--model-variant", "fp8_static",
               "--calibration", str(ROOT / "inputs/calibration.json"),
               "--views", "2", "--action-horizon", "10", "--token-count", "10",
               "--image-input", "nhwc", "--token-ids-u32le",
               str(ROOT / "inputs/tokens.u32le"), "--noise-bf16-u16le",
               str(ROOT / "inputs/noise.bf16"), "--iterations", "50"]
    receipt = {"command": command, "binary_sha256": digest(binary),
               "recipe_set": args.recipe_set, "default_prefetch": True}
    (output / "command.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with (output / "stdout.log").open("w") as stdout, \
            (output / "stderr.log").open("w") as stderr:
        process = subprocess.run(command, env=env, stdout=stdout, stderr=stderr,
                                 timeout=900, check=False)
    require(process.returncode == 0, f"Benchmark failed; see {output / 'stderr.log'}")
    verify()
    data = json.loads((output / "stdout.log").read_text().strip().splitlines()[-1])
    (output / "result.json").write_text(json.dumps(data, indent=2) + "\n")
    reference = json.loads((ROOT / "validation.json").read_text())
    require(data["passed"] and data["integrity"]["passed"], "Integrity check failed")
    bits = data["action_bits"]
    require(bits == reference["reference_action_bits"], "Action bits differ from reference")
    require(len(bits) == 320 and all(math.isfinite(struct.unpack("<f", struct.pack("<I", b))[0])
                                    for b in bits), "Invalid action output")
    lines = [line for line in (output / "stderr.log").read_text().splitlines()
             if line.startswith(("[apxinf-gemm]", "[apxinf-attention]"))]
    require(lines and all(line.rsplit("source=", 1)[-1] in ("recipe", "memory-recipe")
                          for line in lines), "Missing recipe dispatch or fallback/autotune occurred")
    expected = next(r["dispatch_choices"] for r in reference["runs"]
                    if r["recipe_set"] == args.recipe_set)
    require(sorted({line.rsplit(" source=", 1)[0] for line in lines}) == expected,
            "Dispatch choices differ from the validated release")
    latency = data["image_input"]["input_update_plus_graph_latency_ms"]
    require(len(latency["samples_ms"]) == 50 and
            all(math.isfinite(v) and v > 0 for v in latency["samples_ms"]),
            "Invalid latency samples")
    print(f"Passed: {args.recipe_set}, P50 {latency['p50']:.6f} ms; results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="patched, pinned pi05_bench binary")
    parser.add_argument("--model", type=Path, help="existing pi05_libero_base checkpoint directory")
    parser.add_argument("--output", type=Path, help="new directory for this run's results")
    parser.add_argument("--recipe-set", choices=("best", "original"), default="best")
    args = parser.parse_args()
    if any((args.binary, args.model, args.output)) and not all((args.binary, args.model, args.output)):
        parser.error("--binary, --model and --output must be supplied together")
    manifest = verify()
    if args.binary:
        run(args, manifest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
