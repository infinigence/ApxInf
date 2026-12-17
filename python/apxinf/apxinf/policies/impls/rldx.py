"""RLDX RC365 policy with native CUDA inference and official CPU processing."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..registry import register_policy


def _numpy(value, dtype):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.ascontiguousarray(value, dtype=dtype)


def _load_processor(model_dir, processor_assets):
    from rldx.model.core.processing_rldx import RLDXProcessor

    class PackedImageProcessor(RLDXProcessor):
        def _apply_vlm_processing(self, images, language):
            packed = [np.ascontiguousarray(image.transpose(1, 2, 0)).transpose(2, 0, 1)
                      for image in images]
            return super()._apply_vlm_processing(packed, language)

    if processor_assets is None:
        raise ValueError("RLDX requires processor_assets pointing to local RLDX-1-VLM processor/tokenizer assets")
    config = json.loads((model_dir / "processor_config.json").read_text())["processor_kwargs"]
    config["statistics"] = json.loads((model_dir / "statistics.json").read_text())
    mapping = model_dir / "embodiment_id.json"
    if mapping.is_file():
        config["embodiment_id_mapping"] = json.loads(mapping.read_text())
    config["model_name"] = str(Path(processor_assets).resolve())
    config["transformers_loading_kwargs"] = {"local_files_only": True}
    processor = PackedImageProcessor(**config)
    processor.eval()
    return processor


@register_policy("RLDX-1")
@register_policy("rldx")
class RldxPolicy:
    """Batch-one RC365 policy accepting the official video/state/language schema."""

    action_dim = 12
    action_horizon = 16

    def __init__(self, model_runner, *, processor, seed=0):
        from rldx.data.embodiment_tags import EmbodimentTag

        self._runner = model_runner
        self._processor = processor
        self._embodiment = EmbodimentTag.GENERAL_EMBODIMENT
        self._modalities = processor.get_modality_configs()[self._embodiment.value]
        self._rng = np.random.default_rng(seed)
        if tuple(model_runner.initial_latent_shape) != (16, 64):
            raise ValueError("RLDX runner must accept initial noise [16,64]")
        if (model_runner.action_horizon, model_runner.action_dim) != (16, 64):
            raise ValueError("RLDX runner must produce normalized actions [16,64]")
        self._action_keys = tuple(self._modalities["action"].modality_keys)
        self.metadata = {"model_type": "RLDX-1", "model_variant": "bf16", "status": "experimental",
                         "action_horizon": 16, "action_dim": 12, "action_keys": self._action_keys,
                         "initial_latent_shape": (16, 64)}

    @classmethod
    def from_pretrained(cls, model_dir, *, device="cuda:0", model_variant="bf16", model_runner=None,
                        processor=None, processor_assets=None, seed=0, autotune=False, tactics=None):
        if model_variant not in ("auto", "bf16"):
            raise ValueError("RLDX supports model_variant=auto or bf16")
        model_dir = Path(model_dir)
        if processor is None:
            processor = _load_processor(model_dir, processor_assets)
        if model_runner is None:
            import apxinf_py

            model_runner = apxinf_py.ModelRunner.load(
                "RLDX-1", model_dir, device=device, model_variant=model_variant,
                sampling_seed=int(seed), autotune=bool(autotune),
                tactics=str(tactics) if tactics is not None else None,
            )
        return cls(model_runner, processor=processor, seed=seed)

    def infer(self, observation, *, noise=None):
        from rldx.data.types import VLAStepData

        started = time.perf_counter()
        images = {}
        for key in self._modalities["video"].modality_keys:
            frames = np.asarray(observation["video"][key])
            if frames.ndim != 5 or frames.shape[0:2] != (1, 4) or frames.shape[-1] != 3 or frames.dtype != np.uint8:
                raise ValueError(f"RLDX video {key} requires uint8 [1,4,H,W,3]")
            images[key] = frames[0]
        states = {}
        for key in self._modalities["state"].modality_keys:
            value = _numpy(observation["state"][key], np.float32)
            if value.ndim != 3 or value.shape[:2] != (1, 1) or not np.isfinite(value).all():
                raise ValueError(f"RLDX state {key} requires finite [1,1,D]")
            states[key] = value[0]
        language_key = self._modalities["language"].modality_keys[0]
        language = observation["language"][language_key]
        if len(language) != 1 or len(language[0]) != 1 or not isinstance(language[0][0], str):
            raise ValueError("RLDX language requires [[instruction]]")
        step = VLAStepData(images=images, states=states, actions={}, text=language[0][0], embodiment=self._embodiment)
        processed = self._processor([{"type": "episode_step", "content": step}])
        inputs = self._processor.collator([processed])["inputs"]
        pixels = _numpy(inputs["pixel_values"], np.float32)
        tokens = _numpy(inputs["input_ids"], np.uint32).reshape(-1)
        grids = _numpy(inputs["image_grid_thw"], np.uint32).reshape(-1, 3)
        mask = _numpy(inputs["attention_mask"], np.uint8).reshape(-1)
        state = _numpy(inputs["state"], np.float32).reshape(1, 64)
        if noise is None:
            noise = self._rng.standard_normal((16, 64), dtype=np.float32)
        else:
            noise = _numpy(noise, np.float32)
        if noise.shape != (16, 64) or not np.isfinite(noise).all():
            raise ValueError("RLDX noise requires finite [16,64]")
        model_started = time.perf_counter()
        normalized = _numpy(self._runner._infer_preprocessed(pixels, grids, tokens, mask, state, 0, noise), np.float32)
        model_ms = (time.perf_counter() - model_started) * 1000
        if normalized.shape != (16, 64) or not np.isfinite(normalized).all():
            raise ValueError("RLDX runner produced invalid normalized actions")
        batched_states = {key: value[None] for key, value in states.items()}
        decoded = self._processor.decode_action(normalized[None], self._embodiment, batched_states)
        action_fields = {key: _numpy(decoded[key], np.float32)[0] for key in self._action_keys}
        actions = np.concatenate([action_fields[key] for key in self._action_keys], axis=-1)
        if actions.shape != (16, 12) or not np.isfinite(actions).all():
            raise ValueError("RLDX processor produced invalid decoded actions")
        return {"actions": actions, "action_fields": action_fields, "normalized_actions": normalized,
                "timing": {"model_ms": model_ms, "total_ms": (time.perf_counter() - started) * 1000}}

    def close(self):
        self._runner = None
