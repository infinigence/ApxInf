import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from apxinf import Qwen3AsrPolicy
from apxinf.policies.impls import qwen3_asr as qwen3_asr_mod


class ContiguousRunner:
    sample_rate = 16000
    max_audio_samples = 480000
    languages = ("Chinese",)

    def transcribe(self, waveform, **kwargs):
        assert waveform.dtype == np.float32
        assert waveform.flags.c_contiguous
        np.testing.assert_array_equal(waveform, np.arange(0, 320, 2, dtype=np.float32))
        return {"token_ids": [123], "stopped_reason": "eos", "valid_tokens": 1}


class ShortRunner:
    sample_rate = 16000
    max_audio_samples = 480000
    languages = ("Chinese",)

    def __init__(self):
        self.seen_lengths = []

    def transcribe(self, waveform, **kwargs):
        self.seen_lengths.append(int(waveform.size))
        return {"token_ids": [123], "stopped_reason": "eos", "valid_tokens": 1}


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens):
        assert ids == [123]
        return "转写"


def test_transcribe_accepts_a_strided_mono_waveform():
    interleaved = np.arange(320, dtype=np.float32).reshape(-1, 2)
    waveform = interleaved[:, 0]
    assert not waveform.flags.c_contiguous
    policy = Qwen3AsrPolicy(ContiguousRunner(), tokenizer=Tokenizer())
    assert policy.transcribe(waveform)["text"] == "转写"


def test_transcribe_accepts_short_non_empty_and_rejects_empty():
    runner = ShortRunner()
    policy = Qwen3AsrPolicy(runner, tokenizer=Tokenizer())
    with pytest.raises(ValueError, match="must not be empty"):
        policy.transcribe(np.zeros((0,), dtype=np.float32))
    assert policy.transcribe(np.ones((64,), dtype=np.float32))["text"] == "转写"
    assert runner.seen_lengths == [64]


def test_from_pretrained_rejects_checkpoint_without_tokenizer_files(tmp_path: Path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))
    with pytest.raises(FileNotFoundError, match="tokenizer_dir"):
        Qwen3AsrPolicy.from_pretrained(tmp_path, model_runner=ContiguousRunner())


def test_load_tokenizer_rejects_dummy_single_token_vocab(tmp_path: Path, monkeypatch):
    (tmp_path / "tokenizer.json").write_text("{}")

    class DummyTok:
        vocab_size = 1

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda *_args, **_kwargs: DummyTok(),
        )
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(ValueError, match="tokenizer_dir"):
        qwen3_asr_mod._load_tokenizer(tmp_path)
