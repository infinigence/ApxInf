# SPDX-License-Identifier: Apache-2.0
"""Offline policy tests. No weights, CUDA, PyTorch or native extension needed."""

import json

import numpy as np
import pytest
from apxinf import AutoPolicy, Policy, UltraFastGr00tPolicy
from apxinf.policies import get_policy


class Tokenizer:
    def __init__(self):
        self.seen = []

    def encode_with_special_tokens(self, text, special):
        assert special is False
        self.seen.append(text)
        return list(range(len(text.split())))


class Runner:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.output = np.ones((16, 7), dtype=np.float32)

    def infer_rgb(self, images, layout, ids, *, noise, state):
        assert layout == "nhwc"
        assert images.flags.c_contiguous and images.dtype == np.uint8
        assert noise.flags.c_contiguous and noise.shape == (40, 132)
        assert state.shape == (8,) and state.dtype == np.float32
        assert ids.dtype == np.uint32
        self.calls.append((images, ids.copy(), noise.copy(), state))
        return self.output

    def close(self):
        assert not self.closed
        self.closed = True


@pytest.fixture
def obs():
    return {
        "observation/image": np.full((256, 256, 3), 7, dtype=np.uint8),
        "observation/wrist_image": np.full((256, 256, 3), 9, dtype=np.uint8),
        "observation/state": np.arange(8, dtype=np.float32),
        "prompt": "PUT the red cup on the left plate!",
    }


def test_dispatch_template_and_rebinding(tmp_path, obs):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "ultrafast_cuda_gr00t"})
    )
    runner, tokenizer = Runner(), Tokenizer()
    p = AutoPolicy.from_pretrained(tmp_path, model_runner=runner, tokenizer=tokenizer)
    assert get_policy("ULTRAFAST_CUDA_GR00T") is UltraFastGr00tPolicy
    assert isinstance(p, Policy)
    assert p.metadata["initial_latent_shape"] == [40, 132]
    a = p(obs)
    assert a["actions"].shape == (p.action_horizon, p.action_dim) == (16, 7)
    assert a["timing"]["total_ms"] >= a["timing"]["model_ms"] >= 0
    images, ids, noise, state = runner.calls[0]
    np.testing.assert_array_equal(noise, a["noise"][0])
    np.testing.assert_array_equal(images[:, 0, 0, 0], [7, 9])
    np.testing.assert_array_equal(state, np.arange(8))
    view = [151652] + [151655] * 64 + [151653]
    expected = [151644, 872, 198] + view + view + list(range(8)) + [151645, 198]
    np.testing.assert_array_equal(ids, expected)
    obs["observation/image"].fill(2)
    p.infer(obs)
    assert tokenizer.seen == ["put the red cup on the left plate"]
    assert runner.calls[-1][0][0, 0, 0, 0] == 2
    obs["prompt"] = " ".join(["cup"] * 23)
    p.infer(obs)
    assert len(tokenizer.seen) == 2 and runner.calls[-1][1].size == 160
    p.close()
    p.close()
    assert runner.closed
    with pytest.raises(RuntimeError, match="closed"):
        p(obs)


def test_fixed_stream_and_explicit_noise(obs):
    def policy(mode):
        return UltraFastGr00tPolicy(Runner(), Tokenizer(), seed=82, noise_mode=mode)

    fixed, stream = policy("fixed"), policy("stream")
    first = fixed(obs)["noise"]
    np.testing.assert_array_equal(first, stream(obs)["noise"])
    first.fill(0)
    assert np.any(fixed(obs)["noise"])
    control = np.zeros((1, 40, 132), np.float32)
    # BF16 ties go to even on either side of the midpoint.
    control[0, 0, :4] = [1 + 1 / 256, 1 + 3 / 256, -1 - 1 / 256, -1 - 3 / 256]
    got = stream.infer(obs, noise=control)["noise"]
    np.testing.assert_array_equal(got[0, 0, :4], [1, 1 + 1 / 64, -1, -1 - 1 / 64])
    np.testing.assert_array_equal(got, stream.infer(obs, noise=control[0])["noise"])
    other = policy("stream")
    a, b = other(obs), other(obs)
    assert not np.array_equal(a["noise"], b["noise"])
    np.testing.assert_array_equal(stream(obs)["noise"], b["noise"])


@pytest.mark.parametrize("count", [0, 24, 100])
def test_rejects_uncompiled_lengths(obs, count):
    p = UltraFastGr00tPolicy(Runner(), Tokenizer())
    obs["prompt"] = "cup " * count
    with pytest.raises(ValueError, match="instruction tokens"):
        p(obs)
    assert not p.model_runner.calls


@pytest.mark.parametrize(
    "key,value",
    [
        ("observation/image", np.zeros((256, 256, 3), np.float32)),
        ("observation/wrist_image", np.zeros((224, 224, 3), np.uint8)),
        ("observation/state", np.zeros(9)),
        ("observation/state", np.full(8, np.nan)),
        ("prompt", None),
    ],
)
def test_rejects_bad_observations(obs, key, value):
    runner = Runner()
    p = UltraFastGr00tPolicy(runner, Tokenizer())
    obs[key] = value
    with pytest.raises((TypeError, ValueError)):
        p.infer(obs)
    assert not runner.calls


def test_rejects_bad_controls_and_outputs(obs):
    runner = Runner()
    p = UltraFastGr00tPolicy(runner, Tokenizer())
    for noise in [
        np.zeros((16, 7)),
        np.full((40, 132), np.inf),
        np.full((40, 132), np.finfo(np.float32).max),
    ]:
        with pytest.raises(ValueError, match="noise"):
            p(obs, noise=noise)
    assert not runner.calls
    for output in [np.zeros((40, 132)), np.full((16, 7), np.nan)]:
        runner.output = output
        with pytest.raises(ValueError, match="actions"):
            p(obs)
    with pytest.raises(ValueError, match="4090_best"):
        p.from_pretrained(
            ".", model_variant="bf16", model_runner=runner, tokenizer=Tokenizer()
        )


@pytest.mark.parametrize("tune", [False, True])
def test_configuration_reaches_native_loader(tmp_path, monkeypatch, tune):
    import sys
    from types import SimpleNamespace

    def load(name, path, **options):
        assert name == "ultrafast_cuda_gr00t" and path == str(tmp_path)
        assert options["device"] == "cuda:0"
        assert options["model_variant"] == "4090_best"
        assert options["execution"] == "require-graph"
        assert options["tactics"] == str(tmp_path / "recipes")
        assert options["autotune"] is tune
        assert options["sampling_seed"] == 9
        return Runner()

    monkeypatch.setitem(
        sys.modules,
        "apxinf_py",
        SimpleNamespace(ModelRunner=SimpleNamespace(load=load)),
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "ultrafast_cuda_gr00t"})
    )
    options = {"autotune": True} if tune else {}
    p = AutoPolicy.from_pretrained(
        tmp_path,
        model_variant="4090_best",
        execution="require-graph",
        seed=9,
        tactics=tmp_path / "recipes",
        tokenizer=Tokenizer(),
        **options,
    )
    assert isinstance(p.model_runner, Runner)
    p.close()
