#!/usr/bin/env python3
"""Run one local M4 inference request. See doc/m4-offline.md."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

from m4_archive import ARCHIVES

PROJECT = Path(__file__).resolve().parents[1]
OMNI = PROJECT / "devlocal/t7-coverage/metal/bin/llama-cli"
MODELS = Path("Agent4Kernel-models")
PATHS = {
    "lco": Path("apx-lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"),
    "vision": MODELS / "MiniCPM-V-4.7-1B",
    "jev": MODELS / "MiniCPM-OCR-Jev-56960237",
    "asr": MODELS / "Qwen3-ASR-1.7B-7278e1e7",
    "d3-mini": MODELS / "d3-mini",
    "d3-lite": MODELS / "d3-lite-9c10703",
    "qwen38": MODELS / "qwen38-local-bf16-256k",
    "inkling": Path("ApxInf-Model/Inkling-2-Mini"),
    "muse": MODELS / "Muse-Glimmer-1.5-30B-MLX-4bit-1ede117a",
}
MANIFEST = "db0b93454f95c801cf99fb961091e1c19d9dfea9ea63a598270107dde73a0907"
INKLING_OQ = Path("ApxInf-Model/Inkling-2-Mini-oQ4e-mtp")


def local_file(name):
    path = Path(name).resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Cannot find local file {path}")
    return str(path)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/Volumes/T7"))
    commands = parser.add_subparsers(required=True, dest="task")
    commands.add_parser("list")
    archive = commands.add_parser("archive")
    archive.add_argument("name", choices=ARCHIVES)
    archive.add_argument("prompt")
    archive.add_argument("--tokens", type=int, default=64)
    archive.add_argument("--precision", required=True, choices=("q4", "fp16"))
    for name in PATHS:
        cmd = commands.add_parser(name)
        if name in ("vision", "jev"):
            cmd.add_argument("image", type=local_file)
        if name == "jev":
            cmd.add_argument("render", type=local_file)
            cmd.add_argument("text")
        elif name == "asr":
            cmd.add_argument("audio", type=local_file)
        elif name.startswith("d3-"):
            cmd.add_argument("state")
            cmd.add_argument("question")
            cmd.add_argument("options", nargs="+")
        else:
            cmd.add_argument("prompt")
            cmd.add_argument(
                "--tokens",
                type=int,
                default=8 if name in ("qwen38", "muse", "inkling") else 128,
            )
        if name == "lco":
            cmd.add_argument("--omni", type=Path, default=OMNI)
        if name == "qwen38":
            cmd.add_argument("--precision", choices=["q4", "q8", "bf16"], required=True)
        if name == "inkling":
            cmd.add_argument("--precision", choices=["original", "oq4e"], required=True)
    args = parser.parse_args(argv)
    if args.task == "archive" and (args.name == "verigen") != (
        args.precision == "fp16"
    ):
        parser.error("Use FP16 for VeriGen and Q4 for the other ZIP checkpoints.")
    if not 1 <= getattr(args, "tokens", 1) <= 512:
        parser.error("Select 1 to 512 output tokens.")
    if hasattr(args, "prompt") and not args.prompt.strip():
        parser.error("Supply a nonempty prompt.")
    if args.task.startswith("d3-"):
        if not 2 <= len(set(args.options)) == len(args.options) <= 255 or not all(
            o.strip() for o in args.options
        ):
            parser.error("Supply 2 to 255 unique options.")
    args.root = args.root.resolve()
    return args


def snapshot(root, dest):
    raw = (root / "MANIFEST.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Unexpected MiniCPM-V manifest. Check revision 379f120c.")
    manifest = json.loads(raw)
    for name, target in manifest["symlinks"].items():
        key = "blobs/" + Path(target).name
        blob = root / key
        info = manifest["files"][key]
        if blob.is_symlink() or blob.stat().st_size != info["size"]:
            raise ValueError(f"Invalid snapshot file {blob}")
        with blob.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Snapshot digest mismatch for {blob}")
        (dest / Path(name).name).symlink_to(blob.resolve())


def run_vision(path, args):
    import mlx_vlm

    with tempfile.TemporaryDirectory() as folder:
        snapshot(path, Path(folder))
        model, processor = mlx_vlm.load(folder)
        prompt = mlx_vlm.apply_chat_template(
            processor, model.config, args.prompt, num_images=1, enable_thinking=False
        )
        return mlx_vlm.generate(
            model,
            processor,
            prompt,
            image=[args.image],
            max_tokens=args.tokens,
            temperature=0,
        ).text


def run_jev(path, args):
    import mlx_vlm
    from mlx_vlm.models import minicpm_ocr_jev

    model, processor = mlx_vlm.load(str(path))
    if not isinstance(model, minicpm_ocr_jev.Model):
        raise ValueError("Expected the Jev classification head.")
    return minicpm_ocr_jev.score(model, processor, args.image, args.render, args.text)


def run_asr(path, args):
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.backends.mps.is_available():
        raise RuntimeError("This profile requires MPS.")
    model = Qwen3ASRModel.from_pretrained(
        str(path),
        dtype=torch.bfloat16,
        device_map="mps",
        local_files_only=True,
        max_inference_batch_size=1,
        max_new_tokens=512,
    )
    result = model.transcribe(args.audio)[0]
    return {"language": result.language, "text": result.text}


def lco_command(path, args):
    if path.stat().st_size != 9186770944:
        raise ValueError("Unexpected LCO checkpoint size.")
    return [
        str(args.omni.resolve()),
        "-m",
        str(path),
        "--offline",
        "--single-turn",
        "--simple-io",
        "--no-display-prompt",
        "--reasoning",
        "off",
        "--temp",
        "0",
        "--min-p",
        "0",
        "--no-warmup",
        "--moe-slot-bank",
        "32",
        "--moe-decode-window",
        "24",
        "-ngl",
        "99",
        "-c",
        "2048",
        "-b",
        "128",
        "-ub",
        "128",
        "-n",
        str(args.tokens),
        "-p",
        args.prompt,
    ]


def main(argv=None):
    args = arguments(argv)
    if args.task == "list":
        profiles = dict(PATHS)
        profiles["inkling/oq4e"] = INKLING_OQ
        profiles["qwen38/q4"] = Path("qwen38-q4-256k")
        profiles["qwen38/q8"] = Path("qwen38-q8-256k")
        for name, relative in profiles.items():
            path = args.root / relative
            status = "present" if path.exists() else "missing"
            print(f"{name:14} {status:8} {path}")
        for name, (filename, member) in ARCHIVES.items():
            path = args.root / filename
            status = "present" if path.is_file() else "missing"
            print(f"archive {name:14} ZIP {status:8} {path}  {member}")
        return 0
    path = args.root / (
        ARCHIVES[args.name][0] if args.task == "archive" else PATHS[args.task]
    )
    if args.task == "inkling" and args.precision == "oq4e":
        path = args.root / INKLING_OQ
    if not path.exists():
        raise FileNotFoundError(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    print(f"{args.task}  {path}", file=sys.stderr)
    if args.task == "lco":
        return subprocess.run(
            lco_command(path, args), stdin=subprocess.DEVNULL
        ).returncode
    if args.task == "archive":
        from m4_archive import generate

        result = generate(path, args)
    elif args.task == "asr":
        result = run_asr(path, args)
    elif args.task == "vision":
        result = run_vision(path, args)
    elif args.task == "jev":
        result = run_jev(path, args)
    elif args.task == "inkling":
        from m4_inkling import run

        result = run(path, args)
    elif args.task == "muse":
        from m4_muse import generate

        result = generate(path, args)
    else:
        from m4_layers import decide, generate

        result = generate(path, args) if args.task == "qwen38" else decide(path, args)
    print(
        result
        if isinstance(result, str)
        else json.dumps(result, ensure_ascii=False, allow_nan=False)
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        BadZipFile,
    ) as error:
        sys.exit(f"M4 inference failed. {error}")
