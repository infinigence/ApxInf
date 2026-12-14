"""MolmoAct2 preprocessing: raw observation -> prompt, patches and action scale.

L2 owns everything the checkpoint's own processor owns: the prompt template, the
discrete state encoding, the image resize and patch grid, the pooled-token
table, and the q01/q99 normalization. The Rust runtime reads the prompt and
derives the image spans from it, so the split between the layers is the prompt
string itself.

Every function here is a direct port of the reference processor, and each one is
checked against a dumped reference output (see
``tests/test_molmoact2_preprocessing.py``) rather than re-derived from
intuition. Four details are easy to get wrong and are called out where they
matter: the gate half of ``ff_proj`` is second, image tokens attend
bidirectionally, the pooling padding lands at the bottom/right of the patch
grid, and normalization clips to ``[-1, 1]``.

This module deliberately holds no wire keys and no model handle: an outer
adapter supplies the observation mapping, and the runner is the binding's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..registry import register_policy

# The reference's prompt vocabulary. These are the checkpoint's special tokens,
# which the runtime's config also carries; the two must agree.
IMAGE_TOKEN = "<|image|>"
IMAGE_START_TOKEN = "<|image_start|>"
IMAGE_END_TOKEN = "<|image_end|>"
# Note the bare angle brackets: these are the reference's spellings, and they
# are *not* the `<|...|>` form the image and turn markers use.
STATE_START_TOKEN = "<state_start>"
STATE_END_TOKEN = "<state_end>"
STATE_TOKEN_PREFIX = "<state_"
SETUP_START_TOKEN = "<setup_start>"
SETUP_END_TOKEN = "<setup_end>"
CONTROL_START_TOKEN = "<control_start>"
CONTROL_END_TOKEN = "<control_end>"
ACTION_OUTPUT_TOKEN = "<action_output>"
DEPTH_OUTPUT_TOKEN = "<depth_output>"


def discretize_state(state: np.ndarray, num_state_tokens: int) -> str:
    """Map `[-1, 1]` state values onto indexed state tokens.

    The reference's `_discretize_normalized_state` clamps to `[-1, 1]`, then
    picks `round((v + 1) / 2 * (bins - 1))`. Getting the rounding wrong shifts
    every state token by one bin, which is small per token and systematic
    across all of them.
    """
    values = np.clip(np.asarray(state, dtype=np.float32), -1.0, 1.0)
    bins = int(num_state_tokens) - 1
    indices = np.rint((values + 1.0) * 0.5 * bins).astype(np.int64)
    indices = np.clip(indices, 0, bins)
    return f"{STATE_START_TOKEN}" + "".join(
        f"{STATE_TOKEN_PREFIX}{int(index)}>" for index in indices
    ) + f"{STATE_END_TOKEN}"


def build_prompt_text(
    *,
    task: str,
    state_tokens: str,
    setup_type: str,
    control_mode: str,
    num_images: int,
    depth_reasoning: bool = False,
) -> str:
    """The reference's `_build_robot_text` for the `robot_action` style.

    `depth_reasoning=True` selects `robot_depth_action`, which is the only
    difference between the think and non-think prompts apart from the depth
    tokens the model then generates.
    """
    setup = f"{SETUP_START_TOKEN}{setup_type}{SETUP_END_TOKEN}"
    control = f"{CONTROL_START_TOKEN}{control_mode}{CONTROL_END_TOKEN}"
    state_clause = f" The current state of the robot is {state_tokens}." if state_tokens else ""
    if depth_reasoning:
        prompt = (
            f"The task is to {task}. The setup is {setup}.{state_clause} "
            f"The expected control mode is {control}. Given these, first predict the "
            "depth map of the main image and then predict the action the robot should "
            "take to complete the task?"
        )
        trigger = f"{DEPTH_OUTPUT_TOKEN}{ACTION_OUTPUT_TOKEN}"
    else:
        prompt = (
            f"The task is to {task}. The setup is {setup}.{state_clause} "
            f"The expected control mode is {control}. Given these, what action should "
            "the robot take to complete the task?"
        )
        trigger = ACTION_OUTPUT_TOKEN
    if num_images <= 0:
        image_prefix = ""
    elif num_images == 1:
        image_prefix = IMAGE_TOKEN
    else:
        image_prefix = "".join(f"Image {index + 1}{IMAGE_TOKEN}" for index in range(num_images))
    return f"{image_prefix}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{trigger}"


def normalize_task_text(text: str) -> str:
    """The reference's `_normalize_question_text`: lowercase, collapse
    whitespace, join sentences with `"; "`."""
    import re

    normalized = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    chunks = [chunk.strip() for chunk in re.split(r"[.!?]+", normalized) if chunk.strip()]
    return "; ".join(chunks) if len(chunks) > 1 else normalized


def resize_image(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize to `(height, width)`, returning F32 in `[-1, 1]`.

    The scale is `2·x - 1`, the processor's `image_mean = image_std = 0.5`
    normalization. Producing `[0, 1]` here instead is a silent error: the
    network still runs, on inputs a full 1.0 off the distribution it saw.

    The reference resizes with torchvision at `antialias=False`. Every LIBERO
    frame is upscaled (256 -> 378), where a filter with support at or below one
    source pixel is the plain triangle in either library, so Pillow's bilinear
    matches without the antialias prefilter. A downscale would not, and would
    have to be revisited.
    """
    from PIL import Image

    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    resized = np.asarray(
        Image.fromarray(array).resize((width, height), Image.BILINEAR)
    ).astype(np.float32) / 255.0
    return resized * 2.0 - 1.0


def patchify(images: Sequence[np.ndarray], patch_size: int) -> np.ndarray:
    """`(views, patches, patch_size² · 3)`, channel-last inside each patch.

    The reference's `batch_pixels_to_patches` reshapes
    `[n, h, p, w, p, c] -> [n, h*w, p*p*c]`, so the patch vector runs
    row-within-patch, then column-within-patch, then channel — the same order
    the checkpoint's `patch_embedding` weight was flattened in.
    """
    arrays = []
    for image in images:
        array = np.asarray(image, dtype=np.float32)
        height, width, channels = array.shape
        rows, cols = height // patch_size, width // patch_size
        reshaped = array.reshape(rows, patch_size, cols, patch_size, channels)
        arrays.append(
            np.transpose(reshaped, (0, 2, 1, 3, 4)).reshape(
                rows * cols, patch_size * patch_size * channels
            )
        )
    return np.stack(arrays, axis=0)


def pooling_table(patches_per_side: int, pool_side: int) -> np.ndarray:
    """`(pooled_side², pool_side²)` patch indices, `-1` where the grid ends.

    The reference pads the patch-index grid at the **bottom and right**
    (`np.pad` with `[0, 1]` for a 27-wide grid at pool 2) before the window
    reduction, so a window at the far edge covers the trailing patches and
    pads after them. The order inside a window is row-major, `(dy, dx)`.
    """
    windows = -(-patches_per_side // pool_side)
    padded = windows * pool_side
    grid = np.full((padded, padded), -1, dtype=np.int64)
    grid[:patches_per_side, :patches_per_side] = np.arange(
        patches_per_side * patches_per_side, dtype=np.int64
    ).reshape(patches_per_side, patches_per_side)
    return (
        grid.reshape(windows, pool_side, windows, pool_side)
        .transpose(0, 2, 1, 3)
        .reshape(windows * windows, pool_side * pool_side)
    )


@dataclass
class MolmoAct2Normalizer:
    """q01/q99 (or mean/std, or min/max) scaling, ported from the reference.

    `mask` marks the dimensions the checkpoint actually trained; unmasked ones
    pass through unchanged, which is why it is not simply applied to all.
    """

    mode: str
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    min_val: np.ndarray | None = None
    max_val: np.ndarray | None = None
    q_low: np.ndarray | None = None
    q_high: np.ndarray | None = None
    mask: np.ndarray | None = None
    zero_mask: np.ndarray | None = None

    EPS = 1e-6

    @classmethod
    def from_stats(cls, stats: Mapping[str, Any] | None, mode: str) -> "MolmoAct2Normalizer | None":
        if stats is None:
            return None
        mask = _mask_of(stats.get("mask"), _first_array(stats))
        if mode == "none":
            return cls(mode="none", mask=mask)
        if mode == "mean_std":
            return cls(mode=mode, mean=_arr(stats["mean"]), std=_arr(stats["std"]), mask=mask)
        if mode == "min_max":
            low, high = _arr(stats["min"]), _arr(stats["max"])
            return cls(mode=mode, min_val=low, max_val=high, mask=mask, zero_mask=low == high)
        if mode in {"q01_q99", "q10_q90"}:
            low_key, high_key = ("q01", "q99") if mode == "q01_q99" else ("q10", "q90")
            low, high = _arr(stats[low_key]), _arr(stats[high_key])
            min_val = stats.get("min")
            max_val = stats.get("max")
            return cls(
                mode=mode,
                min_val=None if min_val is None else _arr(min_val),
                max_val=None if max_val is None else _arr(max_val),
                q_low=low,
                q_high=high,
                mask=mask,
                zero_mask=(
                    None
                    if min_val is None or max_val is None
                    else (_arr(min_val) == _arr(max_val))
                ),
            )
        raise ValueError(f"unsupported MolmoAct2 norm_mode {mode!r}")

    def normalize(self, values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        if self.mode == "none":
            normed = array
        elif self.mode == "mean_std":
            normed = (array - self.mean) / np.maximum(self.std, self.EPS)
        elif self.mode == "min_max":
            normed = 2.0 * (array - self.min_val) / np.maximum(
                self.max_val - self.min_val, self.EPS
            ) - 1.0
        else:
            normed = 2.0 * (array - self.q_low) / np.maximum(
                self.q_high - self.q_low, self.EPS
            ) - 1.0
        if self.mode in {"min_max", "q01_q99", "q10_q90"}:
            normed = np.clip(normed, -1.0, 1.0)
        if self.mask is not None:
            normed = np.where(self.mask, normed, array)
        if self.zero_mask is not None:
            normed = np.where(self.zero_mask, 0.0, normed)
        return normed

    def unnormalize(self, values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        if self.mode in {"min_max", "q01_q99", "q10_q90"}:
            array = np.clip(array, -1.0, 1.0)
        if self.mode == "none":
            out = array
        elif self.mode == "mean_std":
            out = array * self.std + self.mean
        elif self.mode == "min_max":
            out = (array + 1.0) * (self.max_val - self.min_val) / 2.0 + self.min_val
        else:
            out = (array + 1.0) * (self.q_high - self.q_low) / 2.0 + self.q_low
        if self.mask is not None:
            out = np.where(self.mask, out, array)
        return out


def _arr(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _first_array(stats: Mapping[str, Any]) -> np.ndarray | None:
    for key in ("mean", "std", "min", "max", "q01", "q99"):
        if stats.get(key) is not None:
            return _arr(stats[key])
    return None


def _mask_of(raw: Any, like: np.ndarray | None) -> np.ndarray | None:
    if raw is None:
        return None
    mask = np.asarray(raw, dtype=bool)
    if like is not None and mask.shape != like.shape:
        mask = np.broadcast_to(mask, like.shape)
    return mask


def pad_action_dim(actions: np.ndarray, action_dim: int) -> np.ndarray:
    """Pad the trailing action dimensions the checkpoint's `action_dim` leaves.

    The runtime always produces `max_action_dim` (32) columns and masks the pad
    to zero; a caller that wants 7 real dimensions takes the leading slice
    after unnormalization.
    """
    array = np.asarray(actions, dtype=np.float32)
    if array.shape[-1] >= action_dim:
        return array[..., :action_dim]
    pad = np.zeros(array.shape[:-1] + (action_dim - array.shape[-1],), dtype=np.float32)
    return np.concatenate([array, pad], axis=-1)


# ---------------------------------------------------------------------------
# The policy: observation -> deployable action chunk
# ---------------------------------------------------------------------------

# The prompt's special tokens that the checkpoint's `tokenizer.json` does *not*
# register. The reference processor injects them as raw ids, which is why the
# span is assembled here rather than written into the text.
_TOKEN_IDS = {
    "bos": 151645,
    "image_start": 155648,
    "image_end": 155649,
    "image_patch": 155650,
}
_IMAGE_MARKER = "<|image|>"


# Raw-observation keys, the same friendly names Pi0.5 and GR00T use.
_IMAGE_KEYS = ("observation/image", "observation/wrist_image")
_STATE_KEY = "observation/state"
_PROMPT_KEY = "prompt"


@register_policy("molmoact2")
class MolmoAct2Policy:
    """MolmoAct2 observation -> unnormalized action chunk.

    L2 owns everything the checkpoint's processor owns: the prompt (with the
    discrete state the reference normalizes *before* discretizing), the image
    grid and pooled-token layout, and the action scale. The native runner owns
    the model; this class never reaches inside it.

    The image span is assembled as **ids**: the checkpoint's `tokenizer.json`
    does not carry `<|image_start|>`, `<|image_end|>` or `<|image_patch|>`, so
    the reference processor injects `155648 + 196 x 155650 + 155649` per view
    and prepends the BOS itself. Building the span from text instead would
    silently produce six plain tokens per marker.
    """

    def __init__(
        self,
        runner: Any,
        tokenizer: Any,
        *,
        config: Mapping[str, Any],
        norm_stats: Mapping[str, Any],
        norm_tag: str = "libero",
        pooling_side: int = 2,
        image_keys: Sequence[str] = _IMAGE_KEYS,
        state_key: str = _STATE_KEY,
        prompt_key: str = _PROMPT_KEY,
    ) -> None:
        self.runner = runner
        self.tokenizer = tokenizer
        self.image_keys = tuple(image_keys)
        self.state_key = state_key
        self.prompt_key = prompt_key
        vit = config["vit_config"]
        self.image_size = int(config.get("image_size", 378))
        self.patch_size = int(vit["image_patch_size"])
        self.pool_side = int(pooling_side)
        self.num_views = int(config.get("num_views", 2))
        self.patches_per_view = (self.image_size // self.patch_size) ** 2
        # Ceiling division written out: `-x ** 2` parses as `-(x ** 2)`, which
        # silently yields a negative token count.
        patches_side = self.image_size // self.patch_size
        pooled_side = -(-patches_side // self.pool_side)
        self.pooled_per_view = pooled_side * pooled_side
        self.num_state_tokens = int(config.get("num_state_tokens", 256))
        self.max_action_dim = int(config.get("max_action_dim", 32))
        stats = norm_stats["metadata_by_tag"][norm_tag]
        self.setup_type = str(stats.get("setup_type", ""))
        self.control_mode = str(stats.get("control_mode", ""))
        self.action_horizon = int(stats.get("action_horizon", config.get("max_action_horizon", 10)))
        self.action_dim = int(len(stats["action_stats"]["mean"]))
        # `mask_action_dim_padding: True` in the checkpoint config: the flow
        # state is `max_action_dim` wide while the tag only defines
        # `action_dim` real columns, and the reference zeroes the padded ones
        # on every step (`_mask_action_dim_tensor`: the start state, each
        # velocity and each Euler update). Without the mask the padded columns
        # carry noise through the action expert's input projection and move the
        # real columns -- measurably: the reference's own masked and unmasked
        # runs on one frame differ by cosine 0.95-0.96 on the real columns.
        self.action_mask = np.zeros(self.max_action_dim, dtype=np.float32)
        self.action_mask[: self.action_dim] = 1.0
        mode = str(norm_stats.get("norm_mode", "min_max"))
        self.action_normalizer = MolmoAct2Normalizer.from_stats(stats["action_stats"], mode)
        self.state_normalizer = MolmoAct2Normalizer.from_stats(stats["state_stats"], mode)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        *,
        model_runner: Any = None,
        tokenizer: Any = None,
        device: str = "cuda:0",
        norm_tag: str = "libero",
        image_keys: Sequence[str] = _IMAGE_KEYS,
        state_key: str = _STATE_KEY,
        prompt_key: str = _PROMPT_KEY,
        **runner_kwargs: Any,
    ) -> "MolmoAct2Policy":
        """Load a checkpoint directory into the registered policy.

        This is the entry `AutoPolicy.from_pretrained` dispatches to: it reads
        ``config.json``, ``norm_stats.json`` and ``processor_config.json``
        under ``model_dir``, then loads the native runner and HF tokenizer.
        ``model_runner`` and ``tokenizer`` override those loads (tests and
        embedders supply their own); nothing is downloaded.
        """
        import json
        from pathlib import Path

        root = Path(model_dir)
        config = json.loads((root / "config.json").read_text())
        norm_stats = json.loads((root / "norm_stats.json").read_text())
        processor_config = json.loads((root / "processor_config.json").read_text())
        image_processor = processor_config["image_processor"]
        if model_runner is None:
            import apxinf_py  # lazy optional native dependency

            model_runner = apxinf_py.ModelRunner.load(
                "molmoact2", str(root), device=device, **runner_kwargs
            )
        if tokenizer is None:
            import apxinf_py  # lazy optional native dependency

            tokenizer = apxinf_py.HfTokenizer.from_file(str(root / "tokenizer.json"))
        return cls(
            model_runner,
            tokenizer,
            config={**config, "image_size": int(image_processor["size"]["height"])},
            norm_stats=norm_stats,
            norm_tag=norm_tag,
            pooling_side=int(image_processor["pooling_size"][0]),
            image_keys=image_keys,
            state_key=state_key,
            prompt_key=prompt_key,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: str, **kwargs: Any) -> "MolmoAct2Policy":
        """Backward-compatible alias for :meth:`from_pretrained`."""
        return cls.from_pretrained(checkpoint, **kwargs)

    # -- preprocessing ------------------------------------------------------

    def build_token_ids(self, *, task: str, state: np.ndarray) -> list:
        """Prompt ids: text segments tokenized, image spans injected, BOS first."""
        normalized = self.state_normalizer.normalize(np.asarray(state, dtype=np.float32))
        text = build_prompt_text(
            task=normalize_task_text(task),
            state_tokens=discretize_state(normalized, self.num_state_tokens),
            setup_type=self.setup_type,
            control_mode=self.control_mode,
            num_images=self.num_views,
        )
        segments = text.split(_IMAGE_MARKER)
        if len(segments) - 1 != self.num_views:
            raise ValueError(
                f"prompt carries {len(segments) - 1} image markers for {self.num_views} views"
            )
        ids = [_TOKEN_IDS["bos"]]
        for index, segment in enumerate(segments):
            ids.extend(self.tokenizer.encode_with_special_tokens(segment, False))
            if index < len(segments) - 1:
                ids.append(_TOKEN_IDS["image_start"])
                ids.extend([_TOKEN_IDS["image_patch"]] * self.pooled_per_view)
                ids.append(_TOKEN_IDS["image_end"])
        return ids

    def build_patches(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """`[views * patches, 3 * p^2]` F32 patches in the checkpoint's grid."""
        if len(images) != self.num_views:
            raise ValueError(f"expected {self.num_views} images, got {len(images)}")
        resized = [resize_image(image, self.image_size, self.image_size) for image in images]
        return patchify(resized, self.patch_size).reshape(
            len(images) * self.patches_per_view, 3 * self.patch_size * self.patch_size
        )

    # -- inference ----------------------------------------------------------

    def infer(self, observation: Mapping[str, Any], *, noise: Optional[np.ndarray] = None) -> dict:
        """One raw observation dict -> the deployable chunk.

        The observation uses the same friendly keys as Pi0.5 and GR00T:
        ``observation/image``, ``observation/wrist_image`` (``num_views``
        images in ``image_keys`` order), ``observation/state`` and ``prompt``.
        """
        if not isinstance(observation, Mapping):
            raise TypeError(f"observation must be a mapping, got {type(observation)!r}")
        missing = [key for key in (*self.image_keys, self.state_key, self.prompt_key) if key not in observation]
        if missing:
            raise KeyError(f"MolmoAct2 observation is missing {missing}")
        images = [np.asarray(observation[key]) for key in self.image_keys]
        state = np.asarray(observation[self.state_key], dtype=np.float32)
        return self.predict(images, state, str(observation[self.prompt_key]), noise=noise)

    __call__ = infer

    def _runner_action_shape(self) -> tuple:
        """The runner's effective `(action_horizon, action_dim)`.

        A caller can override the chunk length at load time
        (`AutoPolicy.from_pretrained(..., action_horizon=5)`), and the native
        loader applies it, so the runner's action shape is `[5, 32]` while the
        tag's statistics still say 10. The mask and the returned chunk length
        follow the runner: built from the statistics, the mask reaches the
        binding as `[10, 32]` and every inference is refused
        (`action_mask expected shape [5,32], got [10,32]`).
        """
        horizon = int(getattr(self.runner, "action_horizon", self.action_horizon))
        width = int(getattr(self.runner, "action_dim", self.max_action_dim))
        return horizon, width

    def predict(
        self,
        images: Sequence[np.ndarray],
        state: np.ndarray,
        task: str,
        *,
        noise: Optional[np.ndarray] = None,
    ) -> dict:
        """Observation components -> the deployable chunk.

        `noise` fixes the flow's start trajectory; the reference draws it from
        a seeded generator, so an accuracy comparison has to pass the same
        tensor in rather than rely on two RNGs agreeing.
        """
        tokens = self.build_token_ids(task=task, state=state)
        patches = self.build_patches(images)
        kwargs = {}
        if noise is not None:
            kwargs["noise"] = np.ascontiguousarray(noise, dtype=np.float32)
        horizon, width = self._runner_action_shape()
        row = np.zeros(width, dtype=np.float32)
        row[: min(self.action_dim, width)] = 1.0
        mask = np.broadcast_to(row, (horizon, width))
        normalized = self.runner._infer_patches(
            np.ascontiguousarray(patches, dtype=np.float32),
            np.ascontiguousarray(tokens, dtype=np.uint32),
            action_mask=np.ascontiguousarray(mask, dtype=np.float32),
            **kwargs,
        )
        normalized = np.asarray(normalized, dtype=np.float32)
        horizon = min(horizon, normalized.shape[0])
        # The checkpoint's flow state is `max_action_dim` wide while the tag's
        # statistics cover only its real `action_dim`: unnormalizing the padded
        # columns would broadcast a (7,) scale against (32,) columns.
        live = normalized[:horizon, : self.action_dim]
        return {
            "actions": self.action_normalizer.unnormalize(live),
            "normalized_actions": live,
        }
