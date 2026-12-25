"""Non-streaming Qwen3-TTS Base voice cloning (greedy profile)."""

from pathlib import Path

import numpy as np

from ..registry import register_policy


@register_policy("qwen3_tts")
class Qwen3TtsBasePolicy:
    def __init__(self, model_runner):
        self.model_runner = model_runner
        self.sample_rate = int(model_runner.sample_rate)
        self.metadata = {
            "model_type": "qwen3_tts",
            "sample_rate": self.sample_rate,
            "sampling": "greedy",
        }

    @classmethod
    def from_pretrained(
        cls,
        model_dir,
        *,
        device="cuda:0",
        precision="auto",
        autotune=False,
        tuning_dir=None,
    ):
        from apxinf_py import SpeechRunner

        runner_kwargs = {
            "device": device,
            "precision": precision,
            "model_name": "qwen3_tts",
            "autotune": autotune,
        }
        if tuning_dir is not None:
            runner_kwargs["tuning_dir"] = str(Path(tuning_dir).resolve())
        return cls(SpeechRunner.from_pretrained(Path(model_dir).resolve(), **runner_kwargs))

    def _waveform(self, reference_audio):
        if isinstance(reference_audio, (str, Path)):
            try:
                import librosa
            except ImportError as exc:
                raise ImportError(
                    "Loading reference audio from a file requires librosa; "
                    "alternatively pass 24 kHz mono samples."
                ) from exc

            reference_audio, _ = librosa.load(reference_audio, sr=self.sample_rate, mono=True)
        waveform = np.asarray(reference_audio, dtype=np.float32)
        if waveform.ndim != 1:
            raise ValueError("reference_audio must be mono")
        return np.ascontiguousarray(waveform)

    def prepare(self, text, reference_audio, reference_text, *, workspace_bytes,
                language="auto", max_seconds=30.0, repetition_penalty=1.05):
        """Capture reference encoding and the autoregressive generation loop for
        requests with the same token and waveform shapes (code2wav decodes
        eagerly in exact-length GPU chunks)."""
        return self.model_runner.prepare_qwen3_base(
            text, reference_text, self._waveform(reference_audio),
            workspace_bytes=workspace_bytes, language=language,
            max_seconds=max_seconds, repetition_penalty=repetition_penalty,
        )

    def clear_prepared(self):
        self.model_runner.clear_prepared()

    def synthesize(self, text, reference_audio, reference_text, *, language="auto",
                   max_seconds=30.0, repetition_penalty=1.05):
        """Clone a reference voice. Pass a file path or normalized 24 kHz mono samples."""
        return self.model_runner.synthesize_qwen3_base(
            text, reference_text, self._waveform(reference_audio), language=language,
            max_seconds=max_seconds, repetition_penalty=repetition_penalty,
        )

    # Alias matching the other policies' call verb.
    infer = synthesize
