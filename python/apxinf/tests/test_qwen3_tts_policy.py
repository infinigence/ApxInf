import numpy as np
import pytest

from apxinf.policies import Qwen3TtsBasePolicy


class _MockRunner:
    def synthesize(self, text, *, seed=0, max_new_tokens=None):
        assert text == "你好，世界"
        return {"samples": [0.1, -0.2, 0.3], "sample_rate": 24_000}


def test_qwen3_tts_base_policy_import_and_synthesize():
    policy = Qwen3TtsBasePolicy(_MockRunner())
    audio = policy.synthesize("你好，世界")
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.shape == (3,)
    assert np.allclose(audio, [0.1, -0.2, 0.3])


def test_qwen3_tts_base_policy_rejects_empty_text():
    policy = Qwen3TtsBasePolicy(_MockRunner())
    with pytest.raises(ValueError):
        policy.synthesize("   ")
