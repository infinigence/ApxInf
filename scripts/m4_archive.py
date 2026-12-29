"""Stream selected full checkpoints from T7 ZIP files."""

import hashlib
import io
import json
import math
from pathlib import Path
import sys
import struct
import tempfile
from zipfile import ZipFile


ARCHIVES = {
    "qwen3-4b": ("GRPO-RV.zip", "GRPO-RV/QWEN3-4B"),
    "qwen3-8b": (
        "LLM.zip",
        "LLM/ICCAD-ReasoningV/ModelTest/CKPTS/a100/QWEN3-8B/BASE-MODEL",
    ),
    "qwen3-3600": (
        "LLM.zip",
        "LLM/ICCAD-ReasoningV/ModelTest/CKPTS/qwen_fine_tuned/checkpoint-3600",
    ),
    "llama-verilog": ("LLM.zip", "LLM/model_llama3.2_3B_verilog"),
    "coder-665": ("LLM.zip", "LLM/data/Coder-3B/checkpoint-665"),
    "qwen2-1330": ("LLM.zip", "LLM/data/3B-checkpoint-1330"),
    "qwen2-6650": ("LLM.zip", "LLM/data/3B/checkpoint-6650"),
    "verigen": ("LLM.zip", "LLM/verigen/VeriGen"),
    "merged-8b": ("LLM.zip", "LLM/ICCAD-ReasoningV/Merged-8.2B-F16.gguf"),
}


def members(archive, suffix):
    matches = [
        p for p in archive.namelist() if p.endswith("/" + suffix + "/config.json")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one checkpoint for {suffix}.")
    base = matches[0].removesuffix("config.json")
    files = {}
    for info in archive.infolist():
        if info.filename.startswith(base):
            name = info.filename[len(base) :]
            if name and "/" not in name:
                if name in files:
                    raise ValueError(f"Duplicate archive member {name}")
                files[name] = info
    return files


def read_tensor(stream, size):
    if not 0 < size <= 1600 << 20:
        raise ValueError("Invalid tensor size.")
    data = bytearray(size)
    for start in range(0, size, 8 << 20):
        part = memoryview(data)[start : start + (8 << 20)]
        if stream.readinto(part) != len(part):
            raise ValueError("Incomplete tensor.")
    return data


def tensors(archive, files, index):
    for name in sorted(set(index.values())):
        if not name.endswith(".safetensors") or name not in files:
            raise ValueError(f"Missing or invalid archive shard {name}")
        print(f"Reading {name}", file=sys.stderr)
        with archive.open(files[name]) as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 2 <= size <= 16 << 20:
                raise ValueError("Invalid shard header.")
            header = json.loads(stream.read(size))
            header.pop("__metadata__", None)
            if set(header) != {k for k, v in index.items() if v == name}:
                raise ValueError("The archive index does not match the shard.")
            pos = 0
            for key, item in sorted(
                header.items(), key=lambda kv: kv[1]["data_offsets"][0]
            ):
                lo, hi = item["data_offsets"]
                width = {"BF16": 2, "F32": 4}[item["dtype"]]
                if lo != pos or hi - lo != width * math.prod(item["shape"]):
                    raise ValueError(f"Invalid tensor range for {key}")
                yield key, item["shape"], item["dtype"], read_tensor(stream, hi - lo)
                pos = hi
            if stream.read(1):
                raise ValueError("Unexpected bytes after the final tensor.")


def qwen_name(name):
    root = {
        "token_embd": "model.embed_tokens",
        "output_norm": "model.norm",
        "output": "lm_head",
    }
    parts = name.split(".")
    if parts[0] in root:
        return root[parts[0]] + ".weight"
    mapping = {
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
        "ffn_gate": "mlp.gate_proj",
    }
    return f"model.layers.{int(parts[1])}.{mapping[parts[2]]}.weight"


def merged_weights(archive, temp):
    # Only the pinned Qwen3 F16 export has this directory offset and tensor layout.
    for filename, digest in {
        "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "tokenizer_config.json": "5a7303fcb1a27ede63134a2cbd61d5282c247ca6d769ce4746d4ffa124aedd63",
        "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    }.items():
        if hashlib.sha256((temp / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Qwen3 companion file {filename}")
    matches = [
        p for p in archive.namelist() if p.endswith("/" + ARCHIVES["merged-8b"][1])
    ]
    if len(matches) != 1:
        raise ValueError("Expected one merged Qwen3 GGUF.")
    with archive.open(matches[0]) as stream:
        header = stream.read(5952160)
        if (
            hashlib.sha256(header).hexdigest()
            != "a0e881dc7f572828b64892f0594a8c33f4dbe38f89d43b3c2e0469a8d80d4364"
        ):
            raise ValueError("Unknown merged GGUF header.")
        directory = io.BytesIO(header)
        directory.seek(5928614)
        rows = []
        for _ in range(int.from_bytes(header[8:16], "little")):
            name = directory.read(int.from_bytes(directory.read(8), "little")).decode()
            rank = int.from_bytes(directory.read(4), "little")
            shape = struct.unpack("<" + "Q" * rank, directory.read(rank * 8))[::-1]
            kind, offset = struct.unpack("<IQ", directory.read(12))
            rows.append((offset, qwen_name(name), shape, kind))
        pos = 0
        for offset, key, shape, kind in sorted(rows):
            dtype, width = {0: ("F32", 4), 1: ("F16", 2)}[kind]
            if not 0 <= offset - pos < 32:
                raise ValueError("Unexpected GGUF padding.")
            stream.read(offset - pos)
            size = math.prod(shape) * width
            yield key, shape, dtype, read_tensor(stream, size)
            pos = offset + size
        if len(stream.read(32)) == 32:
            raise ValueError("Unexpected trailing GGUF payload.")


def run_mlx(config, tokenizer, weights, args):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models import qwen2, qwen3, llama
    from mlx_lm.generate import generate_step
    import numpy as np

    family = {"llama": llama, "qwen3": qwen3, "qwen2": qwen2}[config["model_type"]]
    mx.set_cache_limit(128 << 20)
    model = family.Model(family.ModelArgs.from_dict(config))
    params = {}
    for key, shape, dtype, data in weights:
        if key == "lm_head.weight" and config.get("tie_word_embeddings"):
            del data
            continue
        typ = {"BF16": "<u2", "F32": "<f4", "F16": "<f2"}[dtype]
        value = mx.array(np.frombuffer(data, dtype=typ).reshape(shape))
        del data
        value = (
            value.view(mx.bfloat16) if dtype == "BF16" else value.astype(mx.bfloat16)
        )
        if len(shape) == 2 and key.endswith(".weight"):
            w, s, b = mx.quantize(value, group_size=64, bits=4)
            mx.eval(w, s, b)
            params[key] = w
            params[key.removesuffix("weight") + "scales"] = s
            params[key.removesuffix("weight") + "biases"] = b
        else:
            mx.eval(value)
            params[key] = value
        del value
    nn.quantize(
        model,
        bits=4,
        group_size=64,
        class_predicate=lambda name, mod: name + ".scales" in params,
    )
    model.load_weights(list(params.items()), strict=True)
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [dict(role="user", content=args.prompt)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > 2048:
        raise ValueError("Use at most 2048 prompt tokens.")
    stops = config.get("eos_token_id", [])
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.add(tokenizer.eos_token_id)
    if config["model_type"] in ("qwen2", "qwen3"):
        # Some fine-tunes start another chat message without an end marker.
        stops.add(tokenizer.get_vocab().get("<|im_start|>"))
    output = []
    for token, _ in generate_step(mx.array(ids), model, max_tokens=args.tokens):
        if int(token) in stops:
            break
        output.append(int(token))
    return tokenizer.decode(output)


def run_verigen(config, tokenizer, weights, args):
    import torch
    from accelerate import init_empty_weights
    from transformers import CodeGenConfig, CodeGenForCausalLM

    if config["model_type"] != "codegen" or not torch.backends.mps.is_available():
        raise ValueError("Expected CodeGen on MPS.")
    with init_empty_weights(include_buffers=False):
        model = CodeGenForCausalLM(CodeGenConfig.from_dict(config))
    params = {}
    for key, shape, dtype, data in weights:
        if dtype != "F32":
            raise ValueError("Expected FP32 VeriGen weights.")
        params[key] = (
            torch.frombuffer(data, dtype=torch.float32).reshape(shape).half().to("mps")
        )
        del data
    model.load_state_dict(params, strict=True, assign=True)
    model.eval().to("mps")
    ids = tokenizer.encode(args.prompt, return_tensors="pt").to("mps")
    if ids.shape[1] + args.tokens > 2048:
        raise ValueError("Use at most 2048 tokens in total.")
    with torch.inference_mode():
        output = model.generate(
            ids,
            max_new_tokens=args.tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0, ids.shape[1] :].tolist(), skip_special_tokens=True
    )


def generate(path, args):
    from transformers import AutoTokenizer

    with ZipFile(path) as archive, tempfile.TemporaryDirectory() as temp:
        merged = args.name == "merged-8b"
        files = members(archive, ARCHIVES["qwen3-8b" if merged else args.name][1])
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "generation_config.json",
            "chat_template.jinja",
            "merges.txt",
            "vocab.json",
            "model.safetensors.index.json",
        ):
            if name in files:
                if files[name].file_size > 64 << 20:
                    raise ValueError(f"Unexpected size for {name}")
                (Path(temp) / name).write_bytes(archive.read(files[name]))
        config = json.loads((Path(temp) / "config.json").read_bytes())
        index = json.loads((Path(temp) / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]
        tokenizer = AutoTokenizer.from_pretrained(
            temp, local_files_only=True, trust_remote_code=False
        )
        run = run_verigen if args.name == "verigen" else run_mlx
        weights = (
            merged_weights(archive, Path(temp))
            if merged
            else tensors(archive, files, index)
        )
        return run(config, tokenizer, weights, args)
