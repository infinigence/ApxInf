"""LIBERO-10 policy for the UltraFast GR00T N1.7 SM89 checkpoint."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ...processors.transforms import lookup_key
from ..registry import register_policy

_MODEL = "ultrafast_cuda_gr00t"
_VISION = [151652] + [151655] * 64 + [151653]
_PREFIX = [151644, 872, 198] + 2 * _VISION
_SUFFIX = [151645, 198]


def _state(value):
    if isinstance(value, Mapping):
        fields = []
        for key in ("x", "y", "z", "roll", "pitch", "yaw", "gripper"):
            x = np.asarray(value[key], dtype=np.float32).reshape(-1)
            if x.size != (2 if key == "gripper" else 1):
                raise ValueError(f"invalid state field {key}")
            fields.append(x)
        value = np.concatenate(fields)
    x = np.ascontiguousarray(value, dtype=np.float32)
    if x.shape != (8,) or not np.isfinite(x).all():
        raise ValueError("state must contain eight finite values")
    return x


def _noise(value):
    x = np.ascontiguousarray(value, dtype=np.float32)
    if x.shape == (1, 40, 132):
        x = x[0]
    if x.shape != (40, 132) or not np.isfinite(x).all():
        raise ValueError("noise must be finite with shape (40,132) or (1,40,132)")
    # Return the exact BF16 control tensor consumed by the native model.
    bits = x.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    result = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("noise overflows BF16")
    return result


@register_policy(_MODEL)
class UltraFastGr00tPolicy:
    """Two raw RGB views, eight raw state values and a LIBERO instruction.

    The Rust runtime owns cropping, normalization, the full four-step model
    and action decoding. Vision embeddings and KV are refreshed on every call.
    """

    action_dim = 7
    action_horizon = 16

    def __init__(
        self,
        model_runner,
        tokenizer,
        *,
        seed=0,
        noise_mode="stream",
        image_keys=("observation/image", "observation/wrist_image"),
        state_key="observation/state",
        prompt_key="prompt",
    ):
        if noise_mode not in ("fixed", "stream"):
            raise ValueError("noise_mode must be 'fixed' or 'stream'")
        if len(image_keys) != 2 or image_keys[0] == image_keys[1]:
            raise ValueError("expected two distinct image keys in front, wrist order")
        self.model_runner = model_runner
        self._tokenizer = tokenizer
        self._cached_prompt = None
        self._cached_ids = None
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._fixed_noise = (
            _noise(self._rng.standard_normal((40, 132), dtype=np.float32))
            if noise_mode == "fixed"
            else None
        )
        self.noise_mode = noise_mode
        self.image_keys = tuple(image_keys)
        self.state_key = state_key
        self.prompt_key = prompt_key
        self.metadata = {
            "model_type": _MODEL,
            "model_variant": "4090_best",
            "action_horizon": 16,
            "action_dim": 7,
            "model_action_horizon": 16,
            "model_action_dim": 7,
            "initial_latent_shape": [40, 132],
            "num_views": 2,
            "state_dim": 8,
            "image_keys": list(self.image_keys),
            "state_key": state_key,
            "prompt_key": prompt_key,
            "noise_mode": noise_mode,
            "seed": self._seed,
            "embodiment": "libero_sim",
        }

    @classmethod
    def from_pretrained(
        cls,
        model_dir,
        *,
        device="cuda:0",
        model_variant="auto",
        execution=None,
        tactics=None,
        autotune=False,
        seed=0,
        noise_mode="stream",
        image_keys=("observation/image", "observation/wrist_image"),
        state_key="observation/state",
        prompt_key="prompt",
        model_runner=None,
        tokenizer=None,
        action_dim=None,
        action_horizon=None,
        num_views=None,
        num_flow_steps=None,
        metadata=None,
    ):
        """Open a local pack produced by scripts/convert_ultrafast_gr00t.py."""
        if model_variant not in ("auto", "4090_best"):
            raise ValueError("ultrafast_cuda_gr00t supports only auto and 4090_best")
        if action_dim not in (None, 7) or action_horizon not in (None, 16):
            raise ValueError("expected LIBERO actions [16,7]")
        if num_views not in (None, 2) or num_flow_steps not in (None, 4):
            raise ValueError("expected two views and four denoising steps")
        path = Path(model_dir)
        if model_runner is None or tokenizer is None:
            import apxinf_py

            if model_runner is None:
                model_runner = apxinf_py.ModelRunner.load(
                    _MODEL,
                    str(path),
                    device=device,
                    model_variant=model_variant,
                    execution=execution,
                    tactics=None if tactics is None else str(tactics),
                    autotune=bool(autotune),
                    sampling_seed=seed,
                )
            if tokenizer is None:
                tokenizer = apxinf_py.HfTokenizer.from_file(path / "tokenizer.json")
        policy = cls(
            model_runner,
            tokenizer,
            seed=seed,
            noise_mode=noise_mode,
            image_keys=image_keys,
            state_key=state_key,
            prompt_key=prompt_key,
        )
        if metadata:
            policy.metadata = {**metadata, **policy.metadata}
        return policy

    def _tokens(self, prompt):
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if prompt != self._cached_prompt:
            # Match the LIBERO processor's formalize_language option.
            text = re.sub(r"[^\w\s]", "", prompt.lower())
            words = self._tokenizer.encode_with_special_tokens(text, False)
            if not 1 <= len(words) <= 23:
                raise ValueError(
                    f"SM89 LIBERO expects 1..23 instruction tokens, got {len(words)}"
                )
            self._cached_ids = np.asarray(
                _PREFIX + list(words) + _SUFFIX, dtype=np.uint32
            )
            self._cached_prompt = prompt
        return self._cached_ids

    def infer(self, observation, *, noise=None):
        if not isinstance(observation, Mapping):
            raise TypeError("observation must be a mapping")
        if self.model_runner is None:
            raise RuntimeError("policy is closed")
        start = time.perf_counter()
        ids = self._tokens(lookup_key(observation, self.prompt_key))
        frames = [np.asarray(lookup_key(observation, key)) for key in self.image_keys]
        if any(x.dtype != np.uint8 or x.shape != (256, 256, 3) for x in frames):
            raise ValueError("expected two uint8 RGB images of shape (256,256,3)")
        images = np.ascontiguousarray(np.stack(frames))
        state = _state(lookup_key(observation, self.state_key))
        if noise is not None:
            latent = _noise(noise)
        elif self._fixed_noise is not None:
            latent = self._fixed_noise.copy()
        else:
            latent = _noise(self._rng.standard_normal((40, 132), dtype=np.float32))
        model_start = time.perf_counter()
        actions = self.model_runner.infer_rgb(
            images, "nhwc", ids, noise=latent, state=state
        )
        model_ms = (time.perf_counter() - model_start) * 1000
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise ValueError("expected finite decoded LIBERO actions of shape (16,7)")
        return {
            "actions": actions,
            "noise": latent[None],
            "timing": {
                "model_ms": model_ms,
                "total_ms": (time.perf_counter() - start) * 1000,
            },
            "metadata": dict(self.metadata),
        }

    __call__ = infer

    def close(self):
        close = getattr(self.model_runner, "close", None)
        if callable(close):
            close()
        self.model_runner = None
