"""Bounded layer reads for the D3 and Qwen3.8 text profiles."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile


def prepare_packed(weights, bits):
    # Q8 retains the two block RMSNorm offsets. Both packs contain absolute Q/K norms.
    if bits == 8:
        for key in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            weights[key] = weights[key] + 1
    elif bits != 4:
        raise ValueError("Expected Q4 or Q8.")


class Checkpoint:
    """Read BF16 tensors by name without loading entire shards."""

    def __init__(self, path, *, causal):
        from mlx_lm.models.qwen3_5 import TextModelArgs

        self.path = path
        self.prefix = "model.language_model." if causal else "language_model."
        self.index = json.loads((path / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]
        self.headers = {}
        config = json.loads((path / "config.json").read_bytes())["text_config"]
        self.config = TextModelArgs.from_dict(config)
        self.causal = causal
        for name in set(self.index.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid shard name.")
            shard = path / name
            with shard.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                if not 2 <= size <= 32 << 20:
                    raise ValueError(f"Invalid header length in {name}")
                header = json.loads(f.read(size))
                self.headers[name] = (size + 8, header)
                end = max(
                    t["data_offsets"][1]
                    for k, t in header.items()
                    if k != "__metadata__"
                )
                if end + size + 8 != shard.stat().st_size:
                    raise ValueError(f"Check the length of {name}")

    def read(self, key, rows=None):
        import mlx.core as mx
        import numpy as np

        name = self.index[key]
        start, header = self.headers[name]
        item = header[key]
        shape = item["shape"]
        lo, hi = item["data_offsets"]
        if item["dtype"] != "BF16" or lo < 0 or hi - lo != 2 * math.prod(shape):
            raise ValueError(f"Invalid BF16 layout for {key}")
        # Sequential reads avoid a page fault per small block on external storage.
        if rows is None:
            data = np.fromfile(
                self.path / name, dtype="<u2", offset=start + lo, count=math.prod(shape)
            ).reshape(shape)
        else:
            data = np.memmap(
                self.path / name,
                dtype="<u2",
                mode="r",
                offset=start + lo,
                shape=tuple(shape),
            )[rows]
        return mx.array(data).view(mx.bfloat16)

    def raw_layer(self, i):
        prefix = f"{self.prefix}layers.{i}."
        weights = {}
        for key in self.index:
            if key.startswith(prefix):
                value = self.read(key)
                if key.endswith("conv1d.weight"):
                    value = value.swapaxes(1, 2)
                if key.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")):
                    value = value + 1
                weights[key[len(prefix) :]] = value
        return weights

    def forward(self, ids, packed=None, bits=None):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.models.qwen3_5 import DecoderLayer

        if not 1 <= len(ids) <= 2048:
            raise ValueError("This profile accepts 1 to 2048 tokens.")
        x = self.read(self.prefix + "embed_tokens.weight", ids)[None]
        for i in range(self.config.num_hidden_layers):
            layer = DecoderLayer(self.config, i)
            if packed is None:
                weights = self.raw_layer(i)
            else:
                weights = mx.load(str(packed / f"layer{i:02}.safetensors"))
                prepare_packed(weights, bits)
                names = set(weights)
                nn.quantize(
                    layer,
                    group_size=64,
                    bits=bits,
                    class_predicate=lambda name, mod: name + ".scales" in names,
                )
            layer.load_weights(list(weights.items()), strict=True)
            # The full attention gate uses sigmoid. Only GDN uses Swish.
            mask = "causal" if self.causal and "self_attn" in layer else None
            x = layer(x, mask=mask)
            mx.eval(x)
            del weights, layer
        norm = self.read(self.prefix + "norm.weight") + 1
        return mx.fast.rms_norm(x[0, -1:], norm, self.config.rms_norm_eps)


def d3_prompt(path, tokenizer, args, codes):
    # The model package defines the exact prompt bytes. Accept only the reviewed formatter.
    source = (path / "d3_format.py").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "3badfbc70561bb3f5b8ec16a11d2c455b96ddb32caace0a8a54ca102eae1f3fa"
    ):
        raise ValueError("Unexpected D3 formatter revision.")
    with tempfile.TemporaryDirectory() as folder:
        module = Path(folder) / "d3_format.py"
        module.write_bytes(source)
        spec = importlib.util.spec_from_file_location("d3_format", module)
        formatter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(formatter)
        task = dict(
            type="choice",
            instructions=args.question,
            criteria=dict.fromkeys(args.options),
        )
        return formatter.render(tokenizer, args.state, task, codes)


def decide(path, args):
    import mlx.core as mx
    from transformers import AutoTokenizer

    config = json.loads((path / "decision_config.json").read_bytes())
    if (config["attention_mode"], config["pooling"], config["format_id"]) != (
        "noncausal_full_attention",
        "last",
        "d3-code-readout-v1",
    ):
        raise ValueError("Unexpected D3 readout.")
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    prompt = d3_prompt(path, tokenizer, args, config["codes"])
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    checkpoint = Checkpoint(path, causal=False)
    expected = {"d3-lite": (24, 1024), "d3-mini": (32, 2560)}
    if (checkpoint.config.num_hidden_layers, checkpoint.config.hidden_size) != expected[
        args.task
    ]:
        raise ValueError("D3 checkpoint dimensions do not match the selected model.")
    hidden = checkpoint.forward(ids).astype(mx.float32)
    head = mx.load(str(path / "readout.safetensors"))["weight"]
    logits = head[: len(args.options)] @ hidden[0]
    probabilities = mx.softmax(logits / config["temperature"]).tolist()
    return dict(zip(args.options, probabilities, strict=True))


def generate(path, args):
    import mlx.core as mx
    from transformers import AutoTokenizer

    checkpoint = Checkpoint(path, causal=True)
    if (
        checkpoint.config.num_hidden_layers != 64
        or checkpoint.config.hidden_size != 5120
    ):
        raise ValueError("Expected the Qwen3.8-27B text checkpoint.")
    packed = None
    bits = None
    if args.precision != "bf16":
        bits = int(args.precision[1:])
        packed = args.root / f"qwen38-{args.precision}-256k"
        print(packed, file=sys.stderr)
        for i in range(64):
            (packed / f"layer{i:02}.safetensors").stat()
        (packed / "lm_head.safetensors").stat()
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    prompt = tokenizer.apply_chat_template(
        [dict(role="user", content=args.prompt)],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) + args.tokens > 2048:
        raise ValueError("Use at most 2048 prompt and output tokens in total.")
    stops = json.loads((path / "generation_config.json").read_bytes())["eos_token_id"]
    output = []
    for _ in range(args.tokens):
        last = checkpoint.forward(ids + output, packed, bits)
        if packed:
            head = mx.load(str(packed / "lm_head.safetensors"))
            logits = mx.quantized_matmul(
                last,
                head["weight"],
                head["scales"],
                head["biases"],
                group_size=64,
                bits=bits,
            )
            del head
        else:
            logits = last @ checkpoint.read("lm_head.weight").T
        token = mx.argmax(logits).item()
        del logits
        if token in stops:
            break
        output.append(token)
        print(f"Generated token {len(output)}", file=sys.stderr)
    return tokenizer.decode(output)
