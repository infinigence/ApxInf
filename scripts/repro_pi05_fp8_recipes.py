#!/usr/bin/env python3
"""Build and reproduce the released Thor SM110 PI0.5 FP8 prefetch case."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4"
PROFILE = CACHE / "pi05-fp8-prefetch"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rgb_fixture():
    return bytes((index * 73 + index // 11 + 19) & 0xFF for index in range(2 * 224 * 224 * 3))


def verify():
    manifest = json.loads((PROFILE / "manifest.json").read_text())
    require(manifest["sha256"], "Empty release checksum manifest")
    for name, expected in manifest["sha256"].items():
        require(digest(CACHE / name) == expected, f"Release checksum mismatch: {name}")
    require(hashlib.sha256(rgb_fixture()).hexdigest() == manifest["rgb_sha256"],
            "Generated RGB input differs from the frozen case")
    print("Verified the 21 released recipes and fixed inputs.", flush=True)
    return manifest


def run(args, manifest):
    model = args.model_dir.resolve(strict=True)
    require(digest(model / "model.safetensors") == manifest["model"]["weight_sha256"],
            "Checkpoint differs from the released case")
    require(digest(model / "config.json") == manifest["model"]["config_sha256"],
            "Model configuration differs from the released case")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("APXINF_PI05_L2PF", "APXINF_L2PF"))}
    for key in ("APXINF_PI05_EAGER_ONLY", "APXINF_PI05_PROFILE_REPLAY", "APXINF_KERNEL_BUILD_ID"):
        env.pop(key, None)
    env.update(APXINF_GEMM_REPORT="1", APXINF_ATTENTION_REPORT="1", OPENBLAS_NUM_THREADS="1")
    if args.binary:
        binary = args.binary.resolve(strict=True)
    else:
        env.setdefault("APXINF_CUDA_ARCH", "sm_110a")
        require(env["APXINF_CUDA_ARCH"] == "sm_110a",
                "This release requires APXINF_CUDA_ARCH=sm_110a; other builds have different exact keys")
        env.setdefault("APXINF_NVCC_PARALLELISM", "6")
        env.setdefault("CARGO_BUILD_JOBS", "6")
        subprocess.run(["cargo", "build", "--locked", "--release", "-p", "apxinf-model",
                        "--features", "cuda", "--example", "pi05_bench"],
                       cwd=ROOT, env=env, check=True)
        target = Path(env.get("CARGO_TARGET_DIR", "target"))
        if not target.is_absolute():
            target = ROOT / target
        binary = (target / "release/examples/pi05_bench").resolve(strict=True)
    output = (args.output or ROOT / "devlocal/pi05-fp8-prefetch" /
              time.strftime("run-%Y%m%d-%H%M%S")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images.rgb.u8"
    images.write_bytes(rgb_fixture())
    # No explicit recipe directory: exercise the ordinary hardware/toolkit
    # lookup. Source revision in the manifest is provenance, not a load gate.
    command = [str(binary), str(model), "--model-variant", "fp8_static", "--calibration",
               str(PROFILE / "calibration.json"), "--views", "2", "--action-horizon", "10",
               "--token-count", "10", "--image-input", "nhwc", "--images-u8", str(images), "--token-ids-u32le",
               str(PROFILE / "tokens.u32le"), "--noise-bf16-u16le", str(PROFILE / "noise.bf16"),
               "--input-update-only", "--iterations", "50"]
    receipt = {"command": command, "cwd": str(ROOT), "binary_sha256": digest(binary),
               "default_prefetch": True, "implicit_default_recipe_directory": True}
    (output / "command.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with (output / "stdout.log").open("w") as out, (output / "stderr.log").open("w") as err:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err,
                                 timeout=900, check=False)
    logs = (output / "stderr.log").read_text()
    lines = [s for s in logs.splitlines() if s.startswith(("[apxinf-gemm]", "[apxinf-attention]"))]
    require(all(s.rsplit("source=", 1)[-1] in ("recipe", "memory-recipe") for s in lines),
            "A recipe missed or an autotune/fallback path ran; check build, GPU and library compatibility")
    require(process.returncode == 0, f"Benchmark failed; see {output / 'stderr.log'}")
    verify()
    data = json.loads((output / "stdout.log").read_text().strip().splitlines()[-1])
    (output / "result.json").write_text(json.dumps(data, indent=2) + "\n")
    require(data["passed"] and data["integrity"]["passed"], "Eager/Graph integrity failed")
    bits = data["action_bits"]
    require(len(bits) == 320 and all(math.isfinite(struct.unpack("<f", struct.pack("<I", v))[0])
                                    for v in bits), "Non-finite or incomplete action output")
    action_bytes = b"".join(struct.pack("<I", value) for value in bits)
    require(hashlib.sha256(action_bytes).hexdigest() == manifest["reference_action_sha256"],
            "Action bits differ from the frozen case")
    require("recipe_cache=configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4" in logs,
            "The expected default recipe directory was not selected")
    require(lines, "No recipe dispatch records were reported")
    require(sorted({s.rsplit(" source=", 1)[0] for s in lines}) == manifest["dispatch_choices"],
            "The dispatched algorithms differ from the released case")
    latency = data["image_input"]["input_update_plus_graph_latency_ms"]
    require(len(latency["samples_ms"]) == 50 and
            all(math.isfinite(v) and v > 0 for v in latency["samples_ms"]), "Invalid latency samples")
    receipt.update(passed=True, p50_ms=latency["p50"], recipes_immutable=True,
                   action_bitwise_equal=True, dispatch_validated=True)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Passed: P50 {latency['p50']:.6f} ms; recipes hit; action bits match; results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="existing pi05_libero_base checkpoint")
    parser.add_argument("--binary", type=Path, help="use a prebuilt pi05_bench instead of building")
    parser.add_argument("--output", type=Path, help="new output directory (default: devlocal timestamp)")
    parser.add_argument("--verify-only", action="store_true", help="verify release files without GPU/build")
    args = parser.parse_args()
    if not args.verify_only and args.model_dir is None:
        parser.error("--model-dir is required unless --verify-only is used")
    manifest = verify()
    if not args.verify_only:
        run(args, manifest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
