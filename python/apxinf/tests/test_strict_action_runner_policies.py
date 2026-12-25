"""Strict ActionRunner surface tests across all ActionRunner-backed policies.

The test double exposes *only* the narrowed 4-member L1 surface
(``contract``, ``prepare``, ``infer``, ``__repr__``) via ``__slots__``. Reading
removed direct attributes (``num_views``, ``image_size``, ``action_dim``,
``action_horizon``, ``max_token_len``, ``model_variant``,
``initial_latent_shape``, ``infer_rgb``, ``reset_sampling``) raises
``AttributeError``, preventing regressions when test doubles drift behind the
native binding.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from apxinf.policies.impls.cosmos3_edge import Cosmos3EdgePolicy, _LATENT_SHAPE as _EDGE_LATENT
from apxinf.policies.impls.cosmos_policy import CosmosPolicy, _LATENT_SHAPE as _COSMOS_LATENT
from apxinf.policies.impls.gr00t import Gr00tPolicy
from apxinf.policies.impls.molmoact2 import MolmoAct2Policy, _Q01Q99
from apxinf.policies.impls.pi05 import Pi05Policy
from apxinf.policies.impls.pi0fast import Pi0FastPolicy
from apxinf.policies.impls.smolvla import SmolVlaPolicy
from apxinf.policies.impls.walloss import WallossPolicy
from apxinf.policies.impls.xvla import XvlaPolicy
from apxinf.processors import ImageStack, ParseImage, Pipeline, ResizeWithPadNoAntialias


@dataclass(frozen=True)
class _StrictContract:
    device: str = "cpu"
    model_variant: str | None = "bf16"
    execution_mode: str = "eager"
    action_dim: int = 7
    action_horizon: int = 10
    initial_latent_shape: tuple[int, ...] = (10, 7)
    num_views: int = 2
    image_size: int = 16
    patch_size: int = 2
    patches_per_view: int = 64
    max_token_len: int = 64
    accepts_rgb_u8: bool = True
    action_token_shape: tuple[int, ...] | None = None


class StrictActionRunner:
    """Exact 4-member ActionRunner surface with zero legacy attributes."""

    __slots__ = ("_contract", "_return_tokens", "calls", "prepared_calls")

    def __init__(self, contract: _StrictContract, *, return_tokens: bool = False) -> None:
        self._contract = contract
        self._return_tokens = return_tokens
        self.calls: list[tuple] = []
        self.prepared_calls: list[tuple] = []

    def contract(self) -> _StrictContract:
        return self._contract

    def prepare(
        self,
        token_count: int | None = None,
        image_layout: str | None = "nhwc",
        policy: str = "prefer-graph",
    ) -> None:
        self.prepared_calls.append((token_count, image_layout, policy))

    def infer(self, rgb_u8, layout, token_ids, **kwargs):
        self.calls.append((rgb_u8, layout, token_ids, kwargs))
        if kwargs.get("return_action_tokens") or self._return_tokens:
            return {"action_tokens": np.asarray([10, 11], dtype=np.uint32)}
        return {
            "actions": np.zeros(
                (self._contract.action_horizon, self._contract.action_dim),
                dtype=np.float32,
            )
        }

    def __repr__(self) -> str:
        return "StrictActionRunner()"


def _install_fake_apxinf_py(monkeypatch, *, reset_log=None, preprocessed_fn=None):
    class _FakeDiagnostics:
        def __init__(self, runner):
            self._runner = runner

        def reset_sampling(self, seed=None):
            if reset_log is not None:
                reset_log.append((self._runner, seed))

        def infer_preprocessed(self, *args, **kwargs):
            if preprocessed_fn is None:
                raise AssertionError("unexpected infer_preprocessed call")
            return preprocessed_fn(*args, **kwargs)

    fake_mod = types.ModuleType("apxinf_py")
    fake_mod.ActionRunner = StrictActionRunner
    fake_mod._ActionDiagnostics = _FakeDiagnostics
    monkeypatch.setitem(sys.modules, "apxinf_py", fake_mod)


def _norm_stats(width: int) -> dict[str, list[float]]:
    return {"q01": [-1.0] * width, "q99": [1.0] * width}


def test_molmoact2_strict_action_runner_construct_and_infer():
    runner = StrictActionRunner(
        _StrictContract(
            action_dim=32,
            action_horizon=10,
            initial_latent_shape=(1, 10, 32),
            num_views=2,
            image_size=378,
            patch_size=14,
        )
    )

    class _Tok:
        bos_id = 1

        def encode(self, _text):
            return [1, 2, 3]

    policy = MolmoAct2Policy(
        runner,
        tokenizer=_Tok(),
        state_normalizer=_Q01Q99(_norm_stats(8), 8, "state"),
        action_normalizer=_Q01Q99(_norm_stats(7), 7, "action"),
        setup_type="s",
        control_mode="c",
        add_setup_tokens=False,
        add_control_tokens=False,
        image_keys=("cam0", "cam1"),
        image_transform=lambda img: img,
    )
    frame = np.zeros((378, 378, 3), dtype=np.uint8)
    out = policy.infer(
        {
            "cam0": frame,
            "cam1": frame,
            "observation.state": np.zeros(8, dtype=np.float32),
            "task": "pick cube",
        }
    )
    assert out["actions"].shape == (10, 7)
    assert len(runner.calls) == 1


def test_pi05_strict_action_runner_from_random_and_seed_reset(monkeypatch):
    reset_log = []
    _install_fake_apxinf_py(monkeypatch, reset_log=reset_log)
    runner = StrictActionRunner(_StrictContract(action_dim=7, action_horizon=10, num_views=2, image_size=16))

    policy = Pi05Policy.from_random(runner, seed=42, token_count=4, warn=False)
    assert reset_log == [(runner, 42)]
    assert policy.action_horizon == 10
    assert policy.metadata["model_variant"] == "bf16"

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    out = policy.infer({"base_0_rgb": frame, "left_wrist_0_rgb": frame, "prompt": "go"})
    assert out["actions"].shape == (10, 7)
    assert len(runner.calls) == 1


def test_pi05_from_pretrained_wrapped_runner_resets_seed(monkeypatch, tmp_path):
    reset_log = []
    _install_fake_apxinf_py(monkeypatch, reset_log=reset_log)
    (tmp_path / "config.json").write_text(json.dumps({"type": "pi05"}))
    (tmp_path / "tokenizer.model").write_bytes(b"unused")

    class _FakePromptTokenizer:
        discrete_state = False

        def __init__(self, *_args, **_kwargs):
            pass

        def tokenize(self, _prompt, state=None):
            del state
            return np.asarray([1, 2, 3], dtype=np.uint32)

        def __call__(self, _prompt, state=None):
            return self.tokenize(_prompt, state=state)

    monkeypatch.setattr("apxinf.policies.impls.pi05.PromptTokenizer", _FakePromptTokenizer)
    runner = StrictActionRunner(_StrictContract(action_dim=7, action_horizon=10, num_views=2, image_size=16))
    policy = Pi05Policy.from_pretrained(tmp_path, model_runner=runner, seed=123, discrete_state=False)
    assert reset_log == [(runner, 123)]
    assert policy.action_horizon == 10


def test_smolvla_strict_action_runner_construct_and_infer():
    runner = StrictActionRunner(
        _StrictContract(action_dim=6, action_horizon=10, num_views=2, image_size=16, max_token_len=32)
    )

    class _Tok:
        def encode(self, _text):
            return [1, 2, 3]

    policy = SmolVlaPolicy(
        runner,
        tokenizer=_Tok(),
        state_mean=np.zeros(6, dtype=np.float32),
        state_std=np.ones(6, dtype=np.float32),
        action_mean=np.zeros(6, dtype=np.float32),
        action_std=np.ones(6, dtype=np.float32),
        image_keys=("cam0", "cam1"),
    )
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    out = policy.infer(
        {
            "cam0": frame,
            "cam1": frame,
            "observation.state": np.zeros(6, dtype=np.float32),
            "task": "grasp",
        }
    )
    assert out["actions"].shape == (10, 6)
    assert policy.action_dim == 6
    assert policy.action_horizon == 10
    assert len(runner.calls) == 1


def test_xvla_strict_action_runner_construct_and_infer():
    runner = StrictActionRunner(
        _StrictContract(action_dim=7, action_horizon=8, num_views=2, image_size=16, max_token_len=32)
    )

    class _Proc:
        image_keys = ("image0", "image1")
        state_key = "proprio"
        prompt_key = "language_instruction"
        proprio_dim = 7

        def __call__(self, _obs):
            return (
                np.zeros((2, 16, 16, 3), dtype=np.uint8),
                np.asarray([1, 2], dtype=np.uint32),
                np.zeros(7, dtype=np.float32),
            )

    policy = XvlaPolicy(runner, _Proc(), domain_id=3)
    out = policy.infer({})
    assert out["actions"].shape == (8, 7)
    assert policy.action_dim == 7
    assert policy.action_horizon == 8
    assert len(runner.calls) == 1


def test_walloss_strict_action_runner_construct_and_infer():
    runner = StrictActionRunner(
        _StrictContract(action_dim=7, action_horizon=10, num_views=2, image_size=16, patch_size=4)
    )

    class _Proc:
        image_keys = ("observation/image", "observation/wrist_image")
        state_key = "observation/state"
        prompt_key = "prompt"
        state_bins = 256

        def __call__(self, _obs):
            return (
                np.zeros((2, 16, 16, 3), dtype=np.uint8),
                np.asarray([1, 2], dtype=np.uint32),
                np.ones((10, 7), dtype=np.float32),
            )

    policy = WallossPolicy(
        runner,
        _Proc(),
        action_min=np.zeros(7, dtype=np.float32),
        action_delta=np.ones(7, dtype=np.float32),
        action_dim=7,
        native_rgb=True,
    )
    out = policy.infer({})
    assert out["actions"].shape == (10, 7)
    assert policy.action_horizon == 10
    assert len(runner.calls) == 1


def test_gr00t_strict_action_runner_construct_and_infer(monkeypatch):
    def _preprocessed(*_args, **_kwargs):
        return np.zeros((16, 7), dtype=np.float32)

    _install_fake_apxinf_py(monkeypatch, preprocessed_fn=_preprocessed)
    runner = StrictActionRunner(_StrictContract(action_dim=7, action_horizon=16, num_views=2, image_size=16))

    class _Adapter:
        image_keys = ("cam0", "cam1")
        state_key = "state"
        prompt_key = "prompt"
        state_dim = 7

        def encode(self, _obs):
            return {
                "pixel_values": np.zeros((4, 12), dtype=np.float32),
                "image_grid_thw": np.asarray([[1, 2, 2]], dtype=np.uint32),
                "token_ids": np.asarray([1, 2], dtype=np.uint32),
                "attention_mask": np.asarray([1, 1], dtype=np.uint8),
                "state": np.zeros(7, dtype=np.float32),
                "embodiment_id": 0,
            }

        def decode(self, normalized, _encoded):
            return normalized

    policy = Gr00tPolicy(runner, processor=_Adapter(), seed=0)
    out = policy.infer({})
    assert out["actions"].shape == (16, 7)


def test_pi0fast_strict_action_runner_construct_and_infer():
    runner = StrictActionRunner(
        _StrictContract(
            action_dim=7,
            action_horizon=10,
            num_views=2,
            image_size=16,
            action_token_shape=(1, 16),
        ),
        return_tokens=True,
    )

    class _Tok:
        pipe_token_id = 99
        action_prefix_ids = [255]
        vocab_size = 256

        def prompt_ids(self, _text):
            return [1, 2, 3]

    class _FastTok:
        min_token = 0
        scale = 1.0

        def decode(self, _ids):
            return "a"

        def detokenize(self, _tokens, *, action_horizon, action_dim):
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

    pipe = Pipeline([("image_stack", ImageStack(Pipeline([("parse", ParseImage()), ("resize", ResizeWithPadNoAntialias(16))]), ("cam0", "cam1"), 16))])
    policy = Pi0FastPolicy(
        runner,
        tokenizer=_Tok(),
        fast_tokenizer=_FastTok(),
        state_mean=np.zeros(7, dtype=np.float32),
        state_std=np.ones(7, dtype=np.float32),
        action_mean=np.zeros(7, dtype=np.float32),
        action_std=np.ones(7, dtype=np.float32),
        image_pipeline=pipe,
        image_keys=("cam0", "cam1"),
        state_key="state",
        prompt_key="prompt",
        action_dim=7,
        action_horizon=10,
        fast_skip_tokens=1,
        max_state_dim=32,
        max_action_tokens=16,
    )
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    out = policy.infer({"cam0": frame, "cam1": frame, "state": np.zeros(7, dtype=np.float32), "prompt": "go"})
    assert out["actions"].shape == (10, 7)
    assert len(runner.calls) == 1


def test_cosmos_and_cosmos3_edge_strict_action_runner_construct_and_infer():
    cosmos_runner = StrictActionRunner(
        _StrictContract(
            action_dim=7,
            action_horizon=16,
            initial_latent_shape=_COSMOS_LATENT,
            num_views=2,
            image_size=224,
        )
    )
    cosmos = CosmosPolicy(
        cosmos_runner,
        tasks=("t0",),
        dataset_stats={
            "proprio_min": [-1.0] * 9,
            "proprio_max": [1.0] * 9,
            "actions_min": [-1.0] * 7,
            "actions_max": [1.0] * 7,
        },
        state_key="proprio",
        image_transform=lambda img: img,
    )
    cframe = np.zeros((224, 224, 3), dtype=np.uint8)
    out = cosmos.infer(
        {
            "wrist_image": cframe,
            "primary_image": cframe,
            "proprio": np.zeros(9, dtype=np.float32),
            "prompt": "t0",
        }
    )
    assert out["actions"].shape == (16, 7)
    assert len(cosmos_runner.calls) == 1

    edge_runner = StrictActionRunner(
        _StrictContract(
            action_dim=10,
            action_horizon=16,
            initial_latent_shape=_EDGE_LATENT,
            num_views=1,
            image_size=544,
        )
    )
    edge = Cosmos3EdgePolicy(edge_runner, prompts=("pick",))
    eout = edge.infer({"image": np.zeros((544, 736, 3), dtype=np.uint8), "prompt": "pick"})
    assert eout["actions"].shape == (16, 10)
    assert len(edge_runner.calls) == 1


def test_native_gpu_conftest_uses_action_runner_and_does_not_swallow_api_errors(monkeypatch):
    conftest_path = Path(__file__).resolve().parents[3] / "crates/apxinf-py/tests/conftest.py"

    class _BoomActionRunner:
        @staticmethod
        def load(*_args, **_kwargs):
            raise AttributeError("broken ActionRunner attribute")

    fake_mod = types.ModuleType("apxinf_py")
    fake_mod.ActionRunner = _BoomActionRunner
    monkeypatch.setitem(sys.modules, "apxinf_py", fake_mod)
    monkeypatch.setenv("APXINF_PI05_CHECKPOINT", "/unused/checkpoint")

    spec = importlib.util.spec_from_file_location("apxinf_py_gpu_conftest", conftest_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(AttributeError, match="broken ActionRunner attribute"):
        module.model.__wrapped__("bf16")
