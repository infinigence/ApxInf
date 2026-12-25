"""PyO3 binding smoke test: load + L0 + L1, shapes/dtypes, error handling.

Covers Phase 1 acceptance: load succeeds, L0 `_ActionDiagnostics.infer_patches`
(internal, private) and L1 `ActionRunner.infer` each run, return numpy float32
of shape [action_horizon, action_dim], contract snapshot properties are readable,
and bad inputs raise clear exceptions.
"""

import apxinf_py
import numpy as np
import pytest

from conftest import make_noise, make_tokens


def test_shape_contract(model):
    contract = model.contract()
    # All contract properties are positive ints readable without inference.
    assert contract.action_dim > 0
    assert contract.action_horizon > 0
    assert contract.num_views > 0
    assert contract.image_size > 0
    assert contract.patch_size > 0
    assert contract.patches_per_view == (contract.image_size // contract.patch_size) ** 2
    assert contract.max_token_len > 0


def test_l0_infer_patches(model):
    contract = model.contract()
    diag = apxinf_py._ActionDiagnostics(model)
    patch_rows = contract.num_views * contract.patches_per_view
    patch_width = 3 * contract.patch_size * contract.patch_size
    patches = np.zeros((patch_rows, patch_width), dtype=np.float32)
    tokens = make_tokens(model)
    noise = make_noise(model)

    action = diag.infer_patches(patches, tokens, noise)

    assert isinstance(action, np.ndarray)
    assert action.dtype == np.float32
    assert action.shape == (contract.action_horizon, contract.action_dim)
    assert np.all(np.isfinite(action))


def test_l1_infer_rgb(model):
    contract = model.contract()
    rgb = np.zeros(
        (contract.num_views, contract.image_size, contract.image_size, 3), dtype=np.uint8
    )
    tokens = make_tokens(model)
    noise = make_noise(model)

    action = model.infer(rgb, "nhwc", tokens, noise=noise)["actions"]

    assert action.dtype == np.float32
    assert action.shape == (contract.action_horizon, contract.action_dim)
    assert np.all(np.isfinite(action))


def test_bad_patch_shape_raises(model):
    diag = apxinf_py._ActionDiagnostics(model)
    bad = np.zeros((3, 4), dtype=np.float32)
    tokens = make_tokens(model)
    noise = make_noise(model)
    with pytest.raises(ValueError, match="patches expected shape"):
        diag.infer_patches(bad, tokens, noise)


def test_empty_tokens_raise(model):
    contract = model.contract()
    diag = apxinf_py._ActionDiagnostics(model)
    patch_rows = contract.num_views * contract.patches_per_view
    patch_width = 3 * contract.patch_size * contract.patch_size
    patches = np.zeros((patch_rows, patch_width), dtype=np.float32)
    noise = make_noise(model)
    with pytest.raises(ValueError, match="token_ids must be non-empty"):
        diag.infer_patches(patches, np.zeros(0, dtype=np.uint32), noise)


def test_bad_rgb_bytes_raise(model):
    rgb = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    tokens = make_tokens(model)
    noise = make_noise(model)
    with pytest.raises(ValueError, match="rgb_u8 expected"):
        model.infer(rgb, "nhwc", tokens, noise=noise)


def test_loaded_model_variant_is_resolved(model, model_variant):
    contract = model.contract()
    expected = model_variant
    assert contract.model_variant in {"bf16", "fp8_static", "int8_dynamic"}
    if expected != "auto":
        assert contract.model_variant == expected
