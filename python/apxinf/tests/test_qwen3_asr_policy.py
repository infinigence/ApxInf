import numpy as np

from apxinf import Qwen3AsrPolicy


class ContiguousRunner:
    sample_rate = 16000
    max_audio_samples = 480000
    languages = ("Chinese",)

    def transcribe(self, waveform, **kwargs):
        assert waveform.dtype == np.float32
        assert waveform.flags.c_contiguous
        np.testing.assert_array_equal(waveform, np.arange(0, 320, 2, dtype=np.float32))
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
