"""Run the complete Muse language tower without the vision checkpoint."""

import json
from pathlib import Path
import sys


def language_index(path):
    index = json.loads((path / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    result = {}
    for key, name in index.items():
        if key.startswith("language_model."):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid Muse shard path.")
            result[key.removeprefix("language_model.")] = name
        elif not key.startswith(
            ("vision_tower.", "vision_projection.", "vision_adapter.")
        ):
            raise ValueError(f"Unknown Muse tensor {key}")
    if not result:
        raise ValueError("Missing Muse language weights.")
    for name in set(result.values()):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    return result


def generate(path, args):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.muse_glimmer.language import (
        LanguageModel,
        DecoderLayer,
        TextConfig,
    )
    from transformers import AutoTokenizer

    config = json.loads((path / "config.json").read_bytes())
    if config["quantization"] != {"bits": 4, "group_size": 64, "mode": "affine"}:
        raise ValueError("Expected Muse affine Q4 with group size 64.")
    index = language_index(path)
    text = TextConfig.from_dict(config["text_config"])
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    prompt = tokenizer.apply_chat_template(
        [dict(role="user", content=args.prompt)],
        tokenize=False,
        reasoning_effort="low",
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(prompt + " to=user<|message|>", add_special_tokens=False)
    if len(ids) + args.tokens > 2048:
        raise ValueError("Use at most 2048 tokens in total.")

    def load(module, prefix, keys):
        files = {}
        weights = {}
        for key in keys:
            name = index[key]
            if name not in files:
                files[name] = mx.load(str(path / name))
            weights[key.removeprefix(prefix)] = files[name]["language_model." + key]
        nn.quantize(
            module,
            bits=4,
            group_size=64,
            class_predicate=lambda name, mod: name + ".scales" in weights,
        )
        module.load_weights(list(weights.items()), strict=True)
        module.eval()

    class DiskLayer(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i
            self.is_sliding = text.layer_types[i] == "sliding_attention"

        def __call__(self, *inputs, **kwargs):
            prefix = f"model.layers.{self.i}."
            layer = DecoderLayer(text, self.i)
            load(layer, prefix, [k for k in index if k.startswith(prefix)])
            result = layer(*inputs, **kwargs)
            mx.eval(result)
            return result

    mx.set_cache_limit(300 << 20)
    model = LanguageModel(text)
    model.model.layers = []
    load(model, "", [k for k in index if not k.startswith("model.layers.")])
    model.model.layers = [DiskLayer(i) for i in range(text.num_hidden_layers)]
    cache = model.make_cache()
    output = []
    stops = json.loads((path / "generation_config.json").read_bytes())["eos_token_id"]
    for _ in range(args.tokens):
        logits = model(mx.array([ids]), cache=cache).logits
        token = mx.argmax(logits[0, -1]).item()
        if token in stops:
            break
        output.append(token)
        ids = [token]
        print(f"Generated token {len(output)}", file=sys.stderr)
    return tokenizer.decode(output)
