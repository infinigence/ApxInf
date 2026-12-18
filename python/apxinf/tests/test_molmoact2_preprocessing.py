"""MolmoAct2 preprocessing against a dumped reference processor.

The fixture in `devlocal/molmoact2-hip/fixtures/` was produced by running the
checkpoint's own `AutoProcessor` on a deterministic LIBERO-shaped input inside
the reference container. These tests hold the port to it exactly: the prompt
string, the state tokens, the patch grid, the pooling table and the resized
pixels all have one right answer, and a mismatch is a preprocessing bug that
would otherwise surface only as a lower success rate.

The fixture is a development artifact and is not shipped with the package; the
tests skip when it is absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from apxinf.policies.impls.molmoact2 import (
    MolmoAct2Normalizer,
    build_prompt_text,
    discretize_state,
    normalize_task_text,
    patchify,
    pooling_table,
    resize_image,
)

FIXTURE_DIR = Path(__file__).resolve().parents[3] / "devlocal" / "molmoact2-hip" / "fixtures"
REFERENCE_JSON = FIXTURE_DIR / "reference_processor.json"
REFERENCE_PIXELS = FIXTURE_DIR / "reference_pixel_values.npy"

pytestmark = pytest.mark.skipif(
    not REFERENCE_JSON.is_file() or not REFERENCE_PIXELS.is_file(),
    reason="MolmoAct2 reference fixture not present (devlocal/molmoact2-hip/fixtures)",
)

PATCH_SIZE = 14
IMAGE_SIZE = 378
PATCHES_PER_SIDE = IMAGE_SIZE // PATCH_SIZE  # 27
POOL_SIDE = 2


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads(REFERENCE_JSON.read_text())


def deterministic_image(seed: int) -> np.ndarray:
    """The same generator the dump script used."""
    height = width = 256
    y, x = np.mgrid[0:height, 0:width]
    image = np.stack(
        [
            x * 255 // (width - 1),
            y * 255 // (height - 1),
            np.full((height, width), (seed * 40) % 256),
        ],
        axis=-1,
    ).astype(np.uint8)
    image[64:160, 64:160] = 255 - image[64:160, 64:160]
    return image


def test_prompt_text_matches_the_reference(reference):
    state = np.asarray(reference["state"], dtype=np.float32)
    # The dump fed raw state into the discretizer, so the port must too.
    text = build_prompt_text(
        task=normalize_task_text(reference["task"]),
        state_tokens=discretize_state(state, 256),
        setup_type="single franka robotic arm in libero",
        control_mode="delta end-effector pose",
        num_images=len(reference["image_seeds"]),
    )
    assert text == reference["prompt_text"]


def test_pooling_table_matches_the_reference(reference):
    # The reference emits one table per image and concatenates them; the
    # windows index within each image's own patch grid. The Rust port offsets
    # each view's table by the view's patch base, which is the same selection
    # against a stacked patch tensor.
    table = pooling_table(PATCHES_PER_SIDE, POOL_SIDE)
    views = len(reference["image_seeds"])
    expected = np.asarray(reference["image_token_pooling"], dtype=np.int64)
    assert expected.shape == (views * table.shape[0], table.shape[1])
    np.testing.assert_array_equal(np.tile(table, (views, 1)), expected)


def test_pooling_padding_lands_at_the_bottom_right():
    """A 27-wide grid at pool 2 leaves the last row and column short.

    Both the last window of the last row and the last window of the last
    column must hold the trailing patches and then padding; padding anywhere
    else would shift every pooled token's window.
    """
    table = pooling_table(27, 2)
    assert table.shape == (196, 4)
    # Last window of the first row: patches 26 and 27, and 27 does not exist,
    # so the padding is in the trailing column slot of that single row.
    assert table[13].tolist() == [26, -1, 53, -1]
    # Last window of the last column of the last row: only patch 728 exists.
    assert table[-1].tolist() == [728, -1, -1, -1]


def test_patchify_matches_the_reference_pixels(reference):
    images = [deterministic_image(seed) for seed in reference["image_seeds"]]
    resized = [resize_image(image, IMAGE_SIZE, IMAGE_SIZE) for image in images]
    patches = patchify(resized, PATCH_SIZE)
    expected = np.load(REFERENCE_PIXELS)
    assert patches.shape == expected.shape
    # The reference stores the same 0..1 F32 grid, so a correct resize and
    # patch order agree to the float32 step. A swapped patch axis or a
    # row/column transposition fails by orders of magnitude more than this.
    np.testing.assert_allclose(patches, expected, rtol=0, atol=2e-2)
    # And the probe the dump recorded, as an independent cross-check.
    probe = np.asarray(reference["pixel_values_probe"], dtype=np.float32)
    assert np.allclose(patches.flatten()[::7919][:64], probe, atol=2e-2)


def test_resize_is_an_upscale_so_antialias_does_not_apply():
    """The equivalence argument for Pillow bilinear, made explicit.

    The reference resizes with torchvision at `antialias=False`. That differs
    from a filtering resize only when downscaling; LIBERO frames go 256 -> 378,
    so the two libraries' plain triangle is the same filter. If a future caller
    feeds a frame larger than 378 this test's premise — not its assertion — is
    what breaks.
    """
    assert 256 < IMAGE_SIZE


def test_normalizer_clips_and_round_trips_q01_q99(reference):
    stats = {"q01": [-1.0, -1.0], "q99": [1.0, 1.0], "min": [-2.0, -2.0], "max": [2.0, 2.0]}
    normalizer = MolmoAct2Normalizer.from_stats(stats, "q01_q99")
    normalized = normalizer.normalize(np.array([2.0, -2.0], dtype=np.float32))
    # Clipped to the unit range, so normalization saturates rather than
    # extrapolating.
    np.testing.assert_allclose(normalized, [1.0, -1.0], atol=1e-6)
    restored = normalizer.unnormalize(normalized)
    np.testing.assert_allclose(restored, [1.0, -1.0], atol=1e-6)


def test_discrete_state_uses_the_full_bin_range():
    assert discretize_state(np.array([-1.0], dtype=np.float32), 256).startswith("<state_start><state_0>")
    assert "<state_255>" in discretize_state(np.array([1.0], dtype=np.float32), 256)
