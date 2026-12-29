"""whisper policy: 16 kHz mono waveform to transcribed text.

The native runtime (``apxinf_py.AsrRunner``) owns every neural computation
from the waveform upload to token ids — including the decoder prefix
(``<|startoftranscript|><|lang|><|task|><|notimestamps|>``), which it builds
internally from the language and task. This policy owns only the tokenizer:
text decoding of the generated ids. A non-empty ``prompt_token_ids`` is
rejected by the runtime.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from ..registry import register_policy

__all__ = ["WhisperPolicy"]


def _has_tokenizer_files(tokenizer_dir: Path) -> bool:
    return (tokenizer_dir / "tokenizer.json").is_file() or (
        (tokenizer_dir / "vocab.json").is_file()
        and (tokenizer_dir / "merges.txt").is_file()
    )


_WHISPER_TOKEN_COUNT = 51866
_WHISPER_SPECIAL_TOKENS = {
    "<|endoftext|>": 50257,
    "<|startoftranscript|>": 50258,
    "<|zh|>": 50260,
    "<|transcribe|>": 50360,
    "<|notimestamps|>": 50364,
}


def _token_id(tokenizer, token: str) -> Optional[int]:
    for method_name in ("convert_tokens_to_ids", "token_to_id"):
        method = getattr(tokenizer, method_name, None)
        if method is None:
            continue
        try:
            token_id = method(token)
        except Exception:
            continue
        if token_id is None:
            continue
        try:
            return int(token_id)
        except (TypeError, ValueError):
            continue
    return None


def _validate_tokenizer(tokenizer, source: str = "tokenizer"):
    vocab_size = getattr(tokenizer, "vocab_size", None)
    try:
        total_tokens = len(tokenizer)
    except TypeError:
        total_tokens = vocab_size
    if total_tokens is None:
        total_tokens = vocab_size
    if total_tokens is None or int(total_tokens) != _WHISPER_TOKEN_COUNT:
        raise ValueError(
            f"loaded tokenizer from {source} has "
            f"{total_tokens} tokens (vocab_size={vocab_size}); pass "
            f"tokenizer_dir= pointing at a valid Whisper tokenizer directory "
            f"(whisper-large-v3-turbo has exactly {_WHISPER_TOKEN_COUNT} "
            f"tokens including added special tokens)"
        )
    for token, expected in _WHISPER_SPECIAL_TOKENS.items():
        actual = _token_id(tokenizer, token)
        if actual != expected:
            got = "missing" if actual is None else str(actual)
            raise ValueError(
                f"loaded tokenizer from {source} maps {token} to "
                f"{got}, expected {expected}; pass tokenizer_dir= pointing at "
                f"a valid Whisper tokenizer directory"
            )
    return tokenizer


def _validate_runner(model_runner) -> None:
    model_type = getattr(model_runner, "model_type", None)
    if model_type != "whisper":
        raise ValueError(
            f"WhisperPolicy requires a 'whisper' model_runner, got "
            f"model_type={model_type!r}"
        )
    vocab_size = getattr(model_runner, "vocab_size", None)
    if vocab_size is None or int(vocab_size) != _WHISPER_TOKEN_COUNT:
        raise ValueError(
            f"WhisperPolicy requires a model_runner with "
            f"vocab_size={_WHISPER_TOKEN_COUNT}, got vocab_size={vocab_size!r}"
        )


def _check_checkpoint_family(model_dir: Path) -> None:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if model_type is not None and model_type != "whisper":
        raise ValueError(
            f"WhisperPolicy requires a whisper checkpoint "
            f"(model_type='whisper'), got {model_type!r} in {model_dir}"
        )


def _load_tokenizer(tokenizer_dir: Path):
    if not _has_tokenizer_files(tokenizer_dir):
        raise FileNotFoundError(
            f"WhisperPolicy requires tokenizer files (tokenizer.json or "
            f"the standard HF tokenizer files including vocab.json + "
            f"merges.txt) in {tokenizer_dir}; pass "
            f"tokenizer_dir= pointing at the Hugging Face/Whisper tokenizer "
            f"directory (the converted apxinf checkpoint carries weights and "
            f"config.json only)"
        )
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "WhisperPolicy requires transformers (AutoTokenizer) for "
            "text decoding"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir), local_files_only=True
    )
    return _validate_tokenizer(tokenizer, source=str(tokenizer_dir))


@register_policy("whisper")
class WhisperPolicy:
    """Transcribe speech with whisper-large-v3-turbo.

    The converted apxinf checkpoint carries weights and ``config.json`` only.
    ``from_pretrained`` therefore needs tokenizer files either in the
    checkpoint directory or in ``tokenizer_dir=`` (``tokenizer.json`` or
    ``vocab.json`` + ``merges.txt``). Tokenizer files are checked before
    importing ``transformers`` and before loading the model runner; the loaded
    tokenizer must be the Whisper large-v3-turbo vocabulary (exactly 51866
    tokens including added special tokens, with the expected Whisper
    special-token ids), and the runner must report ``model_type == "whisper"``
    and ``vocab_size == 51866``.
    """

    def __init__(
        self,
        model_runner,
        *,
        tokenizer,
        language: str = "en",
        metadata: Optional[Mapping[str, Any]] = None,
    ):
        _validate_runner(model_runner)
        _validate_tokenizer(tokenizer)
        self.model_runner = model_runner
        self.tokenizer = tokenizer
        self.language = str(language)
        self.task = "transcribe"
        self.sample_rate = int(model_runner.sample_rate)
        self.max_audio_samples = int(model_runner.max_audio_samples)
        self._languages = set(model_runner.languages)
        if self.language not in self._languages:
            raise ValueError(
                f"language {self.language!r} is not supported; choose one of "
                f"{sorted(self._languages)}"
            )
        self.metadata = {
            "model_type": "whisper",
            "sample_rate": self.sample_rate,
            "language": self.language,
            "task": self.task,
            **(dict(metadata) if metadata else {}),
        }

    @classmethod
    def from_pretrained(
        cls,
        model_dir,
        *,
        device: str = "cuda:0",
        autotune: bool = False,
        tuning_dir=None,
        language: str = "en",
        tokenizer_dir=None,
        model_runner=None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "WhisperPolicy":
        model_dir = Path(model_dir).resolve()
        tokenizer_dir = (
            model_dir
            if tokenizer_dir is None
            else Path(tokenizer_dir).resolve()
        )
        if model_runner is not None:
            _validate_runner(model_runner)
        else:
            _check_checkpoint_family(model_dir)
        tokenizer = _load_tokenizer(tokenizer_dir)
        if model_runner is None:
            from apxinf_py import AsrRunner

            runner_kwargs = {"autotune": autotune}
            if tuning_dir is not None:
                runner_kwargs["tuning_dir"] = str(Path(tuning_dir).resolve())
            model_runner = AsrRunner.load(model_dir, device=device, **runner_kwargs)
        return cls(
            model_runner,
            tokenizer=tokenizer,
            language=language,
            metadata=metadata,
        )

    def transcribe(
        self,
        waveform,
        *,
        language: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Mapping[str, Any]:
        """Transcribe one finite 16 kHz mono float32 waveform (<= 30 s).

        When ``max_new_tokens`` is ``None``, the runner's default budget is
        used (adapting to any active prepared plan). Explicit values are
        validated and forwarded verbatim.

        Returns ``{"text": str, "token_ids": list[int],
        "stopped_reason": str, "valid_tokens": int}``.
        """
        values = np.asarray(waveform, dtype=np.float32)
        if values.ndim != 1:
            raise ValueError(
                f"waveform must be one-dimensional mono audio, got shape "
                f"{values.shape}"
            )
        if values.size == 0:
            raise ValueError("waveform must not be empty")
        if values.size > self.max_audio_samples:
            raise ValueError(
                f"waveform has {values.size} samples; whisper accepts at "
                f"most {self.max_audio_samples} "
                f"({self.max_audio_samples / self.sample_rate:.0f} s at "
                f"{self.sample_rate} Hz)"
            )
        if not np.isfinite(values).all():
            raise ValueError("waveform contains non-finite values")
        language = str(language or self.language)
        if language not in self._languages:
            raise ValueError(
                f"language {language!r} is not supported; choose one of "
                f"{sorted(self._languages)}"
            )
        call_kwargs: dict[str, Any] = {
            "language": language,
            "task": self.task,
        }
        if max_new_tokens is not None:
            resolved_max = int(max_new_tokens)
            if resolved_max < 1:
                raise ValueError("max_new_tokens must be at least 1")
            call_kwargs["max_new_tokens"] = resolved_max
        # The runtime builds the full decoder prefix internally from the
        # language and task; no prefix is passed here.
        result = self.model_runner.transcribe(
            np.ascontiguousarray(values), **call_kwargs
        )
        token_ids = [int(token) for token in result["token_ids"]]
        # Special tokens (<|startoftranscript|>, <|notimestamps|>, ...) are
        # metadata, not content — the runtime's EOS id stays in token_ids for
        # parity work.
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        return {
            "text": text,
            "token_ids": token_ids,
            "stopped_reason": result["stopped_reason"],
            "valid_tokens": int(result["valid_tokens"]),
        }

    # Alias matching the other policies' call verb.
    infer = transcribe

    def __repr__(self) -> str:
        return (
            f"WhisperPolicy(device={self.model_runner.device}, "
            f"language={self.language!r})"
        )
