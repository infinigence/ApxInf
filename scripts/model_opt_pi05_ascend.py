"""Build and verify a configured PI0.5 graph workload on Ascend."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

BINARY = "pi05_ascend_bench"
BUILDS = {
    ("910b", "bf16"): ("ascend-910b-bf16", None, "Ascend910B4"),
    ("910b", "int8_dynamic"): ("ascend-910b-selective-int8", "libapxinf_910b_selective_int8_kernels.so", "Ascend910B4"),
    ("950", "bf16"): ("ascend-950-bf16", "libapxinf_950_bf16_kernels.so", "Ascend950PR_9589"),
    ("950", "fp8_static"): ("ascend-950-fp8", "libapxinf_950_bf16_kernels.so", "Ascend950PR_9589"),
}
LEGACY_ARCHIVED_LIBRARIES = {
    "libapxinf_910b_selective_int8_kernels.so": "libapxinf_910b_fusions.so",
    "libapxinf_950_bf16_kernels.so": "libapxinf_950_fusions.so",
}
FILE_ARGS = {
    "images": "--images-u8",
    "tokens": "--token-ids-u32le",
    "noise": "--noise-bf16-u16le",
    "reference": "--reference-actions-f32",
}


def load_workload(path):
    workload = json.loads(path.read_text())
    if not isinstance(workload, dict):
        raise ValueError("workload must be a JSON object")
    selection = (workload.get("hardware"), workload.get("model_variant"))
    if not all(isinstance(value, str) for value in selection) or selection not in BUILDS:
        raise ValueError("select a supported hardware and model_variant")
    for key in ("checkpoint", *FILE_ARGS):
        if not isinstance(workload.get(key), str) or not Path(workload[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path on the execution host")
    for key, minimum in (("device", 0), ("warmup", 0), ("iterations", 1), ("token_count", 1)):
        if key in workload and (type(workload[key]) is not int or workload[key] < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("max_rel_l2", "max_abs_error", "min_cosine"):
        if key == "min_cosine" and key not in workload:
            continue
        value = workload[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if workload.get("min_cosine", 0) > 1:
        raise ValueError("min_cosine must be at most 1")
    return workload


def build(workload, workspace, output):
    feature, library_name, default_soc = BUILDS[workload["hardware"], workload["model_variant"]]
    soc = workload.get("soc", os.environ.get("APXINF_ASCEND_SOC", default_soc))
    if not isinstance(soc, str) or not soc.lower().startswith("ascend" + workload["hardware"][:3]):
        raise ValueError(f"SoC {soc} does not match {workload['hardware']}")
    argv = ["cargo", "build", "--locked", "--release", "-p", "apxinf-model",
            "--features", feature, "--example", BINARY, "--message-format=json"]
    env = dict(os.environ)
    env["APXINF_ASCEND_SOC"] = soc
    env.setdefault("CARGO_TARGET_DIR", str(workspace / "target"))
    build = subprocess.run(argv, cwd=workspace, env=env, text=True, stdout=subprocess.PIPE, check=True)
    (output.parent / f"{output.name}-cargo.jsonl").write_text(build.stdout)
    executable = library = None
    for line in build.stdout.splitlines():
        event = json.loads(line)
        if event["reason"] == "compiler-artifact" and event["target"]["name"] == BINARY:
            executable = event["executable"]
        if library_name is not None and event["reason"] == "build-script-executed":
            candidate = Path(event["out_dir"]) / "fusions" / "lib" / library_name
            if candidate.is_file():
                library = candidate
    if executable is None or (library_name is not None and library is None):
        raise RuntimeError("Cargo did not identify the benchmark and its fusion library")
    shutil.copy2(executable, output / BINARY)
    if library is not None:
        shutil.copy2(library, output / library_name)


def validate_actions(actual, golden, workload):
    if not all(map(math.isfinite, golden)):
        raise ValueError("reference actions must be finite")
    norm_golden = math.fsum(y * y for y in golden)
    if norm_golden == 0:
        raise ValueError("reference actions must have nonzero norm")
    finite = all(map(math.isfinite, actual))
    validation = {"finite": finite, "correct": False}
    if finite:
        errors = [x - y for x, y in zip(actual, golden)]
        norm_actual = math.fsum(x * x for x in actual)
        cosine = (math.fsum(x * y for x, y in zip(actual, golden))
                  / math.sqrt(norm_actual * norm_golden)) if norm_actual else 0.0
        rel_l2 = math.sqrt(math.fsum(error * error for error in errors) / norm_golden)
        max_abs = max(map(abs, errors))
        validation.update(cosine=cosine, rel_l2=rel_l2, max_abs=max_abs,
                          correct=cosine >= workload["min_cosine"] and rel_l2 <= workload["max_rel_l2"]
                          and max_abs <= workload["max_abs_error"])
    return validation


def verify(workload, compiled, output):
    library = BUILDS[workload["hardware"], workload["model_variant"]][1]
    if library is not None and not (compiled / library).is_file():
        legacy = LEGACY_ARCHIVED_LIBRARIES[library]
        if not (compiled / legacy).is_file():
            raise ValueError(f"missing archived library: {compiled / library}")

    checkpoint = Path(workload["checkpoint"]).resolve()
    if "denoise_steps" in workload or "image_resolution" in workload:
        root = checkpoint if checkpoint.is_dir() else checkpoint.parent
        config = json.loads((root / "config.json").read_text())
        geometry = {"denoise_steps": config.get("num_inference_steps"),
                    "image_resolution": config.get("image_resolution", [224, 224])}
        if any(workload.get(key, value) != value for key, value in geometry.items()):
            raise ValueError("checkpoint does not match the workload's denoise steps or image resolution")

    files = {key: Path(workload[key]).resolve() for key in FILE_ARGS}
    for path in files.values():
        if not path.is_file():
            raise ValueError(f"missing fixture: {path}")
    token_bytes = files["tokens"].stat().st_size
    if not token_bytes or token_bytes % 4:
        raise ValueError("token fixture must contain complete nonempty u32 token IDs")
    token_count = token_bytes // 4
    if token_count != workload.get("token_count", token_count):
        raise ValueError("token fixture does not match the workload's token count")
    device = workload.get("device", 0)
    warmup = workload.get("warmup", 10)
    iterations = workload.get("iterations", 100)
    argv = [
        str(compiled / BINARY), str(checkpoint), "--model-variant", workload["model_variant"],
        "--device", str(device), "--image-input", "patches", "--token-count", str(token_count),
        "--warmup", str(warmup), "--iterations", str(iterations),
    ]
    for key in ("images", "tokens", "noise"):
        argv.extend((FILE_ARGS[key], str(files[key])))
    actions = output / "actions.f32"
    if "min_cosine" in workload:
        argv.extend(("--dump-actions-f32", str(actions)))
    else:
        argv.extend((FILE_ARGS["reference"], str(files["reference"]),
                     "--max-rel-l2", str(workload["max_rel_l2"]),
                     "--max-abs-error", str(workload["max_abs_error"])))
    env = dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(output))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(compiled), env.get("LD_LIBRARY_PATH"))))
    raw = subprocess.run(argv, env=env, text=True, stdout=subprocess.PIPE, check=True).stdout
    (output / "benchmark-raw.json").write_text(raw)
    result = json.loads(raw)
    expected = {"model_variant": workload["model_variant"], "device": f"Ascend NPU:{device}",
                "execution": "graph", "image_input": "patches", "token_count": token_count,
                "iterations": iterations}
    expected.update({key: workload[key] for key in ("views", "action_horizon", "action_dim") if key in workload})
    # Older archived INT8 benchmarks took the warmup argument without echoing it.
    reported_warmup = result.get("warmup", warmup if "min_cosine" in workload else None)
    if reported_warmup != warmup or any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"unexpected benchmark workload in {output}")
    if "min_cosine" in workload:
        data, reference = actions.read_bytes(), files["reference"].read_bytes()
        expected_bytes = 4 * result["action_horizon"] * result["action_dim"]
        if len(data) != expected_bytes or len(reference) != expected_bytes:
            raise ValueError(f"action output or reference has the wrong size in {output}")
        fmt = f"<{expected_bytes // 4}f"
        result["validation"] = validate_actions(struct.unpack(fmt, data), struct.unpack(fmt, reference), workload)
    if not isinstance(result.get("validation"), dict) or type(result["validation"].get("correct")) is not bool:
        raise ValueError(f"missing action correctness result in {output}")
    (output / "benchmark-verified.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("workspace", type=Path)
    builder.add_argument("output", type=Path)
    verifier = commands.add_parser("verify")
    verifier.add_argument("compiled", type=Path)
    verifier.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        workload = load_workload(args.workload)
        if args.command == "build":
            build(workload, args.workspace.resolve(), args.output.resolve())
        else:
            verify(workload, args.compiled.resolve(), args.output.resolve())
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"PI0.5 Ascend workload: {error}\n")


if __name__ == "__main__":
    main()
