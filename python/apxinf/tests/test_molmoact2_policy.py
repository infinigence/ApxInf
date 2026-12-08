"""MolmoAct2Policy through the public AutoPolicy path, with fake devices.

The policy must be reachable the way deployments reach it: registered under
its checkpoint's model type, constructed by ``AutoPolicy.from_pretrained``,
and called through the observation-dict ``infer`` contract. The fake runner
and tokenizer keep the test offline and model-free.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from apxinf.policies.auto import AutoPolicy
from apxinf.policies.registry import available_policies, get_policy

ACTION_DIM = 7
ACTION_HORIZON = 10
MAX_ACTION_DIM = 32
NUM_VIEWS = 2


class FakeTokenizer:
    """One id per whitespace-separated word plus the surrounding markers."""

    def encode_with_special_tokens(self, text, add_special_tokens=False):
        return [1000 + i for i, _ in enumerate(text.split())]


class FakeRunner:
    """Returns a constant normalized chunk and records what it received."""

    action_horizon = ACTION_HORIZON
    action_dim = MAX_ACTION_DIM

    def __init__(self):
        self.calls = 0
        self.last_patches = None
        self.last_tokens = None

    def _infer_patches(self, patches, tokens, **kwargs):
        self.calls += 1
        self.last_patches = np.asarray(patches)
        self.last_tokens = np.asarray(tokens)
        return np.full((ACTION_HORIZON, MAX_ACTION_DIM), 0.25, dtype=np.float32)


def _checkpoint_dir(tmp_path: Path) -> Path:
    config = {
        "model_type": "molmoact2",
        "vit_config": {"image_patch_size": 14},
        "num_views": NUM_VIEWS,
        "num_state_tokens": 256,
        "max_action_dim": MAX_ACTION_DIM,
        "image_size": 378,
    }
    def stats(dim):
        return {
            "mean": np.zeros(dim).tolist(),
            "min": np.full(dim, -1.0).tolist(),
            "max": np.full(dim, 1.0).tolist(),
        }
    norm_stats = {
        "norm_mode": "min_max",
        "metadata_by_tag": {
            "libero": {
                "action_horizon": ACTION_HORIZON,
                "action_stats": stats(ACTION_DIM),
                "state_stats": stats(8),
            }
        },
    }
    processor_config = {
        "image_processor": {
            "size": {"height": 378, "width": 378},
            "pooling_size": [2, 2],
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "norm_stats.json").write_text(json.dumps(norm_stats))
    (tmp_path / "processor_config.json").write_text(json.dumps(processor_config))
    return tmp_path


def test_policy_is_registered():
    assert "molmoact2" in available_policies()
    assert get_policy("molmoact2").__name__ == "MolmoAct2Policy"


def test_auto_policy_constructs_and_runs_the_observation_contract(tmp_path):
    root = _checkpoint_dir(tmp_path)
    runner = FakeRunner()
    policy = AutoPolicy.from_pretrained(
        root, device="hip:0", model_runner=runner, tokenizer=FakeTokenizer()
    )

    rng = np.random.default_rng(0)
    observation = {
        "observation/image": rng.uniform(0, 1, (64, 64, 3)).astype(np.float32),
        "observation/wrist_image": rng.uniform(0, 1, (64, 64, 3)).astype(np.float32),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "open the drawer",
    }
    out = policy.infer(observation)

    assert runner.calls == 1
    assert out["actions"].shape == (ACTION_HORIZON, ACTION_DIM)
    assert out["normalized_actions"].shape == (ACTION_HORIZON, ACTION_DIM)
    # The prompt's image spans became ids (BOS + text + 2 x (start + 196 + end)).
    assert runner.last_tokens.ndim == 1 and runner.last_tokens.size > 2 * 196
    # Patches are [views * 27*27, 3 * 14 * 14] BF16-domain floats.
    assert runner.last_patches.shape == (NUM_VIEWS * 27 * 27, 3 * 14 * 14)


def test_infer_rejects_a_non_mapping_and_missing_keys(tmp_path):
    root = _checkpoint_dir(tmp_path)
    policy = AutoPolicy.from_pretrained(
        root, model_runner=FakeRunner(), tokenizer=FakeTokenizer()
    )
    try:
        policy.infer(np.zeros((2, 2, 3), dtype=np.float32))
    except TypeError:
        pass
    else:
        raise AssertionError("a non-mapping observation must be rejected")
    try:
        policy.infer({"prompt": "x"})
    except KeyError as error:
        assert "observation/image" in str(error)
    else:
        raise AssertionError("a missing observation key must be rejected")
