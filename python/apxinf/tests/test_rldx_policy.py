import sys
import types
from enum import Enum
from types import SimpleNamespace

import numpy as np
import pytest

from apxinf.policies import AutoPolicy, RldxPolicy


@pytest.fixture
def policy_parts(monkeypatch):
    class EmbodimentTag(Enum):
        GENERAL_EMBODIMENT = "general"

    for name in ("rldx", "rldx.data", "rldx.data.types", "rldx.data.embodiment_tags"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["rldx.data.types"].VLAStepData = SimpleNamespace
    sys.modules["rldx.data.embodiment_tags"].EmbodimentTag = EmbodimentTag

    class Runner:
        initial_latent_shape = (16, 64)
        action_horizon = 16
        action_dim = 64

        def _infer_preprocessed(self, *args):
            self.inputs = args
            return args[-1].copy()

    class Processor:
        def get_modality_configs(self):
            return {"general": {name: SimpleNamespace(modality_keys=keys) for name, keys in {
                "video": ["camera"], "state": ["position"], "language": ["instruction"],
                "action": ["arm", "base"],
            }.items()}}

        def __call__(self, messages):
            self.step = messages[0]["content"]
            assert messages[0]["type"] == "episode_step"
            return messages

        def collator(self, processed):
            assert len(processed) == 1
            return {"inputs": {"pixel_values": np.zeros((3072, 1536)), "input_ids": [[1, 2, 3]],
                               "image_grid_thw": [[1, 16, 16]] * 12, "attention_mask": [[1, 1, 1]],
                               "state": np.zeros((1, 64))}}

        def decode_action(self, normalized, embodiment, states):
            assert states["position"].shape == (1, 1, 3)
            return {"arm": normalized[..., :8] + 1, "base": normalized[..., 8:12] + 2}

    observation = {"video": {"camera": np.zeros((1, 4, 32, 32, 3), np.uint8)},
                   "state": {"position": np.zeros((1, 1, 3), np.float32)},
                   "language": {"instruction": [["open the cabinet"]]}}
    return Runner(), Processor(), observation


def test_auto_policy_dispatches_and_preserves_action_decode(tmp_path, policy_parts):
    runner, processor, observation = policy_parts
    (tmp_path / "config.json").write_text('{"model_type":"RLDX-1"}')
    policy = AutoPolicy.from_pretrained(tmp_path, model_runner=runner, processor=processor)
    noise = np.arange(1024, dtype=np.float32).reshape(16, 64) / 1024
    result = policy.infer(observation, noise=noise)
    np.testing.assert_array_equal(result["normalized_actions"], noise)
    np.testing.assert_array_equal(result["actions"][:, :8], noise[:, :8] + 1)
    np.testing.assert_array_equal(result["actions"][:, 8:], noise[:, 8:12] + 2)
    assert processor.step.text == "open the cabinet"
    assert processor.step.images["camera"].shape == (4, 32, 32, 3)
    assert all(value.flags.c_contiguous for value in runner.inputs[:5])
    assert runner.inputs[5] == 0
    assert result["timing"]["total_ms"] >= result["timing"]["model_ms"]
    assert policy.metadata["status"] == "experimental"


def test_policy_rejects_invalid_inputs_and_variants(tmp_path, policy_parts):
    runner, processor, observation = policy_parts
    policy = RldxPolicy(runner, processor=processor)
    for noise in (np.zeros((16, 12)), np.full((16, 64), np.nan)):
        with pytest.raises(ValueError, match="noise"):
            policy.infer(observation, noise=noise)
    with pytest.raises(ValueError, match="model_variant"):
        RldxPolicy.from_pretrained(tmp_path, model_variant="fp8", model_runner=runner, processor=processor)
    with pytest.raises(ValueError, match="autotune"):
        RldxPolicy.from_pretrained(tmp_path, autotune=True, model_runner=runner, processor=processor)
    observation["video"]["camera"] = np.zeros((2, 4, 32, 32, 3), np.uint8)
    with pytest.raises(ValueError, match="video"):
        policy.infer(observation)


def test_policy_generated_noise_uses_reproducible_advancing_rng(policy_parts):
    runner, processor, observation = policy_parts
    first = RldxPolicy(runner, processor=processor, seed=365)
    second = RldxPolicy(runner, processor=processor, seed=365)
    original = first.infer(observation)["normalized_actions"]
    np.testing.assert_array_equal(original, second.infer(observation)["normalized_actions"])
    assert not np.array_equal(original, first.infer(observation)["normalized_actions"])
