import numpy as np
import pytest

from apxinf import Qwen3TtsBasePolicy
from apxinf.policies import get_policy


class Runner:
    sample_rate = 24000

    def synthesize_qwen3_base(self, text, reference_text, waveform, **kwargs):
        assert text == "目标文本"
        assert reference_text == "参考文本"
        assert waveform.dtype == np.float32
        assert waveform.flags.c_contiguous
        assert waveform.tolist() == [0.0, 0.0, 0.0, 0.0]
        assert kwargs == {"language": "chinese", "max_seconds": 4.0, "repetition_penalty": 1.05}
        return {"samples": waveform, "sample_rate": self.sample_rate, "valid_length": 4, "complete": True}

    def prepare_qwen3_base(self, text, reference_text, waveform, *, workspace_bytes, **kwargs):
        assert workspace_bytes == 1024
        self.synthesize_qwen3_base(text, reference_text, waveform, **kwargs)
        self.prepared = True

    def clear_prepared(self):
        self.prepared = False


def test_qwen3_base_policy_prepares_and_clears():
    runner = Runner()
    policy = Qwen3TtsBasePolicy(runner)
    policy.prepare("目标文本", np.zeros(8)[::2], "参考文本", workspace_bytes=1024,
                   language="chinese", max_seconds=4.0)
    assert runner.prepared
    policy.clear_prepared()
    assert not runner.prepared


def test_qwen3_base_policy_forwards_reference_waveform():
    assert get_policy("qwen3_tts") is Qwen3TtsBasePolicy
    policy = Qwen3TtsBasePolicy(Runner())
    values = np.zeros(8)[::2]
    result = policy.synthesize("目标文本", values, "参考文本", language="chinese", max_seconds=4.0)
    assert result["valid_length"] == 4


def test_qwen3_base_policy_rejects_multichannel_array():
    policy = Qwen3TtsBasePolicy(Runner())
    with pytest.raises(ValueError, match="must be mono"):
        policy.synthesize("目标文本", np.zeros((2, 8)), "参考文本")


def test_qwen3_base_policy_forwards_tuning_dir(monkeypatch, tmp_path):
    calls = []

    class FakeSpeechRunner:
        @staticmethod
        def from_pretrained(model_path, **kwargs):
            calls.append((model_path, kwargs))
            return Runner()

    monkeypatch.setitem(
        __import__("sys").modules,
        "apxinf_py",
        type("FakeModule", (), {"SpeechRunner": FakeSpeechRunner}),
    )
    tuning = tmp_path / "recipes"
    policy = Qwen3TtsBasePolicy.from_pretrained(
        tmp_path, device="cuda:0", precision="bf16", autotune=True, tuning_dir=tuning
    )
    assert policy.sample_rate == 24000
    assert calls == [
        (
            tmp_path.resolve(),
            {
                "device": "cuda:0",
                "precision": "bf16",
                "model_name": "qwen3_tts",
                "autotune": True,
                "tuning_dir": str(tuning.resolve()),
            },
        )
    ]
