"""Read Inkling-2-Mini routed experts from the selected T7 checkpoint."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
import sys


@dataclass(frozen=True)
class Row:
    offset: int
    nbytes: int
    shape: tuple
    packed: bool


class OriginalExperts:
    """Provide oMLX with byte ranges for one original ModelOpt layer."""

    def __init__(self, file, pool, header, base, layer):
        self.file = file
        self.pool = pool
        self.rows = {}
        formats = (
            (
                ("weight", "weight", "U8", 2),
                ("scales", "weight_scale", "F8_E4M3", 16),
            )
            if layer < 20
            else (
                ("weight", "weight", "F8_E4M3", 1),
                ("scales", "weight_scale", "U8", 32),
            )
        )
        for name, width in (("w13", 2304), ("w2", 1152)):
            for field, suffix, dtype, divisor in formats:
                key = f"model.llm.layers.{layer}.mlp.experts.{name}_{suffix}"
                item = header[key]
                shape = [128, 2304, width // divisor]
                start, end = item["data_offsets"]
                if (
                    item["shape"] != shape
                    or item["dtype"] != dtype
                    or start < 0
                    or end - start != math.prod(shape)
                    or base + end > os.fstat(file.fileno()).st_size
                ):
                    raise ValueError(f"Invalid expert layout for {key}")
                self.rows[name, field] = Row(
                    base + start,
                    math.prod(shape[1:]),
                    tuple(shape[1:]),
                    field == "weight",
                )

    def plan(self, name, field, expert):
        if not 0 <= expert < 128:
            raise ValueError("Invalid expert index.")
        row = self.rows[name, field]
        return Row(
            row.offset + int(expert) * row.nbytes, row.nbytes, row.shape, row.packed
        )

    def reader(self):
        return self, self.pool, 8

    def read(self, row):
        raw = os.pread(self.file.fileno(), row.nbytes, row.offset)
        if len(raw) != row.nbytes:
            raise OSError("Incomplete expert row.")
        return raw

    @staticmethod
    def to_mx(row, raw):
        import mlx.core as mx
        import numpy as np

        data = mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(row.shape))
        return data.view(mx.uint32) if row.packed else data


def attach_original(model, file, pool):
    from omlx.patches.inkling2.moe_offload import OffloadedInkling2Experts

    size = int.from_bytes(file.read(8), "little")
    if not 2 <= size <= 32 << 20:
        raise ValueError("Invalid Inkling header.")
    header = json.loads(file.read(size))
    for i, layer in enumerate(model.model.layers):
        view = OriginalExperts(file, pool, header, size + 8, i)
        layer.mlp.experts = OffloadedInkling2Experts(layer.mlp.experts, 16, view)
        layer.compile_around_experts()
    return len(model.model.layers)


def run(path, args):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from omlx.patches.inkling2.moe_offload import apply_inkling2_moe_expert_offload
    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    from transformers import PreTrainedTokenizerFast

    mx.set_cache_limit(200 << 20)
    mx.set_memory_limit(7000 << 20)
    maybe_apply_pre_load_patches(str(path))
    model, config = load_model(path, lazy=True)
    if config["model_type"] != "inkling2_loop":
        raise ValueError("Expected Inkling-2-Mini.")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [dict(role="user", content=args.prompt)],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    ids = tokenizer.encode(
        prompt + "<|message_model|><|content_text|>", add_special_tokens=False
    )
    if len(ids) > 512:
        raise ValueError("Use at most 512 input tokens.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.precision == "oq4e":
            count = apply_inkling2_moe_expert_offload(
                model, path, resident_fraction=0.125
            )
            return decode(model, tokenizer, count, ids, args.tokens)
        with (path / "model-00001-of-00001.safetensors").open("rb") as file:
            count = attach_original(model, file, pool)
            return decode(model, tokenizer, count, ids, args.tokens)


def decode(model, tokenizer, count, ids, limit):
    import mlx.core as mx

    if count != 24:
        raise ValueError(f"Expected 24 layers with disk access. Found {count}.")
    print(f"Streaming experts for {count} layers.", file=sys.stderr)
    cache = model.make_cache()
    output = []
    for _ in range(limit):
        logits = model(mx.array([ids]), cache=cache)
        token = mx.argmax(logits[0, -1]).item()
        if token in (200006, tokenizer.convert_tokens_to_ids("<|end_message|>")):
            break
        output.append(token)
        ids = [token]
    return tokenizer.decode(output)
