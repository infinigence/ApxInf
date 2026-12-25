"""Shared fixtures for the ``apxinf_py`` PyO3 smoke tests.

These GPU integration tests need a CUDA machine plus a pi05
checkpoint. They are gated on environment variables and skip cleanly when the
extension is not built with ``--features cuda`` or no checkpoint is provided:

  APXINF_PI05_CHECKPOINT   checkpoint dir (with config.json) or index file  [required]
  APXINF_PI05_DEVICE       device string, default "cuda:0"
  APXINF_PI05_MODEL_VARIANT auto|bf16|fp8_static|int8_dynamic, default "bf16"
  APXINF_PI05_CALIBRATION  FP8 calibration.json (only for model_variant=fp8_static)
  APXINF_PI05_TACTICS      FP8 tactics.json    (only for model_variant=fp8_static)
"""

import os

import numpy as np
import pytest

apxinf_py = pytest.importorskip("apxinf_py")


def _checkpoint() -> str:
    path = os.environ.get("APXINF_PI05_CHECKPOINT")
    if not path:
        pytest.skip("APXINF_PI05_CHECKPOINT not set; skipping CUDA smoke test")
    return path


@pytest.fixture(scope="session")
def model_variant() -> str:
    return os.environ.get("APXINF_PI05_MODEL_VARIANT", "bf16")


@pytest.fixture(scope="session")
def model(model_variant: str) -> "apxinf_py.ActionRunner":
    kwargs = {
        "device": os.environ.get("APXINF_PI05_DEVICE", "cuda:0"),
        "model_variant": model_variant,
    }
    calibration = os.environ.get("APXINF_PI05_CALIBRATION")
    tactics = os.environ.get("APXINF_PI05_TACTICS")
    if calibration:
        kwargs["calibration"] = calibration
    if tactics:
        kwargs["tactics"] = tactics
    try:
        return apxinf_py.ActionRunner.load("pi05", _checkpoint(), **kwargs)
    except RuntimeError as error:
        msg = str(error)
        if any(
            token in msg
            for token in (
                "CUDA support not compiled in",
                "requires CPU, CUDA",
                "No CUDA",
                "CUDA driver",
            )
        ):
            pytest.skip(f"pi05 CUDA runtime unavailable: {error}")
        raise


def make_tokens(model: "apxinf_py.ActionRunner", count: int = 16) -> np.ndarray:
    contract = model.contract()
    count = min(count, contract.max_token_len)
    return np.zeros(count, dtype=np.uint32)


def make_noise(model: "apxinf_py.ActionRunner", seed: int = 0) -> np.ndarray:
    contract = model.contract()
    rng = np.random.default_rng(seed)
    return rng.standard_normal(
        (contract.action_horizon, contract.action_dim), dtype=np.float32
    )
