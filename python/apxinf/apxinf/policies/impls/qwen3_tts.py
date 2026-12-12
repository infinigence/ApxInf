"""qwen3-tts base policy: 24 kHz mono voice-cloning TTS."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np

from ..registry import register_policy

__all__ = ["Qwen3TtsBasePolicy"]


@register_policy("qwen3_tts")
class Qwen3TtsBasePolicy:
    """Native BF16 Qwen3-TTS 1.7B-Base voice cloning policy."""

    sample_rate: int = 24_000

    def __init__(
        self,
        model_runner: Any,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ):
        self._runner = model_runner
        self.metadata = dict(metadata) if metadata is not None else {}

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Union[str, Path],
        *,
        device: str = "cuda:0",
        **kwargs: Any,
    ) -> "Qwen3TtsBasePolicy":
        from apxinf_py import SpeechRunner

        runner = SpeechRunner.from_pretrained(
            str(model_dir),
            device=device,
            model_name="cuda_qwen3_tts",
            **kwargs,
        )
        return cls(runner, metadata={"model_dir": str(model_dir), "device": device})

    def synthesize(
        self,
        text: str,
        *,
        ref_audio: Optional[np.ndarray] = None,
        ref_text: Optional[str] = None,
        seed: int = 0,
        max_new_tokens: Optional[int] = None,
    ) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Qwen3TtsBasePolicy.synthesize requires non-empty text")
        _ = (ref_audio, ref_text)
        result = self._runner.synthesize(
            text,
            seed=seed,
            max_new_tokens=max_new_tokens,
        )
        samples = result.get("samples", result) if isinstance(result, dict) else getattr(result, "samples", result)
        return np.asarray(samples, dtype=np.float32)
