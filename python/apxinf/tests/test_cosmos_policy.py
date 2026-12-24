import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from apxinf.policies import AutoPolicy, CosmosPolicy
from apxinf.policies.impls.cosmos_policy import _resize_crop


class Runner:
    action_horizon = 16
    action_dim = 7
    num_views = 2
    image_size = 224
    initial_latent_shape = [1, 16, 9, 28, 28]

    def __init__(self):
        self.calls = []
        self.output = np.zeros((16, 7), dtype=np.float32)

    def infer_rgb(self, rgb, layout, tokens, noise, *, state):
        self.calls.append((rgb.copy(), layout, tokens.copy(), noise, state.copy()))
        return self.output


@pytest.fixture
def stats():
    return {
        "actions_min": [-2.] * 7, "actions_max": [4.] * 7,
        "proprio_min": [-1.] * 9, "proprio_max": [3.] * 9,
    }


@pytest.fixture
def prepared_assets(tmp_path, stats):
    tasks = ["move the cup", "open the drawer"]
    (tmp_path / "config.json").write_text(json.dumps(
        {"model_type": "cosmos-policy", "profile": "libero-2b-direct-v1", "num_tasks": len(tasks)}))
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": tasks}))
    # The injected/mocked runner owns tensor validation. These bytes let the
    # policy's load-time integrity contract be tested without GPU weights.
    (tmp_path / "text.safetensors").write_bytes(b"cached embeddings in task order")
    (tmp_path / "libero_dataset_statistics.json").write_text(json.dumps(stats))
    _write_output_manifest(tmp_path)
    return tmp_path


def _write_output_manifest(root):
    manifest = {"output_sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("tasks.json", "text.safetensors", "libero_dataset_statistics.json")
    }}
    (root / "conversion.json").write_text(json.dumps(manifest))
    return manifest


@pytest.fixture
def observation():
    return {"wrist_image": np.full((256, 256, 3), 127, np.uint8),
            "primary_image": np.full((256, 256, 3), 64, np.uint8),
            "robot": {"state": np.ones(9)}, "prompt": "move the cup"}


def policy(runner, stats):
    return CosmosPolicy(runner, tasks=["move the cup", "open the drawer"],
                        dataset_stats=stats, state_key="robot/state")


def test_observation_to_action_and_joint_noise(stats, observation):
    runner = Runner()
    model = policy(runner, stats)
    noise = np.random.RandomState(1).standard_normal(runner.initial_latent_shape).astype(np.float32)
    result = model.infer(observation, noise=noise)
    rgb, layout, tokens, supplied, state = runner.calls[0]
    assert rgb.shape == (2, 224, 224, 3) and rgb.dtype == np.uint8
    assert layout == "nhwc"
    np.testing.assert_array_equal(rgb[0], 127)
    np.testing.assert_array_equal(rgb[1], 64)
    np.testing.assert_array_equal(tokens, [0])
    np.testing.assert_array_equal(supplied, noise)
    np.testing.assert_array_equal(state, np.zeros(9, dtype=np.float32))
    assert state.dtype == np.float32
    np.testing.assert_array_equal(result["actions"], np.ones((16, 7), dtype=np.float32))
    assert result["actions"].dtype == np.float32
    assert set(result["timing"]) == {"model_ms", "total_ms"}


def test_generated_noise_and_task_rebinding(stats, observation):
    runner = Runner()
    model = policy(runner, stats)
    model.infer(observation)
    observation["prompt"] = "open the drawer"
    model.infer(observation)
    assert runner.calls[0][3] is None and runner.calls[1][3] is None
    np.testing.assert_array_equal(runner.calls[1][2], [1])
    observation["prompt"] = "uncached task"
    with pytest.raises(ValueError, match="cached text"):
        model.infer(observation)
    assert len(runner.calls) == 2


@pytest.mark.parametrize("shape", [(16, 7), (1, 16, 7), (16, 9, 28, 28), (1, 16, 8, 28, 28)])
def test_action_only_or_incomplete_noise_rejected(stats, observation, shape):
    runner = Runner()
    with pytest.raises(ValueError, match="noise"):
        policy(runner, stats).infer(observation, noise=np.zeros(shape, np.float32))
    assert not runner.calls


def test_nonfinite_inputs_and_outputs_rejected(stats, observation):
    runner = Runner()
    model = policy(runner, stats)
    noise = np.zeros(runner.initial_latent_shape, np.float32)
    noise.flat[-1] = np.inf
    with pytest.raises(ValueError, match="noise"):
        model.infer(observation, noise=noise)
    observation["robot"]["state"][0] = np.nan
    with pytest.raises(ValueError, match="proprioception"):
        model.infer(observation)
    assert not runner.calls
    observation["robot"]["state"][0] = 1
    runner.output[0, 0] = np.inf
    with pytest.raises(ValueError, match="invalid actions"):
        model.infer(observation)


def test_retained_results_and_close(stats, observation):
    runner = Runner()
    model = policy(runner, stats)
    first = model.infer(observation)
    runner.output.fill(1)
    second = model.infer(observation)
    np.testing.assert_array_equal(first["normalized_actions"], 0)
    np.testing.assert_array_equal(first["actions"], 1)
    np.testing.assert_array_equal(second["actions"], 4)
    model.close()
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model.infer(observation)


def test_auto_policy_loads_prepared_assets_with_injected_runner(prepared_assets):
    runner = Runner()
    model = AutoPolicy.from_pretrained(prepared_assets, model_runner=runner, state_key="state")
    assert isinstance(model, CosmosPolicy) and model.model_runner is runner
    with pytest.raises(ValueError, match="load options"):
        AutoPolicy.from_pretrained(prepared_assets, model_runner=runner, state_key="state", precision="fp8")


def test_wrong_runtime_profile_and_stats_rejected(stats):
    runner = Runner()
    runner.initial_latent_shape = [16, 7]
    with pytest.raises(ValueError, match="joint latent"):
        policy(runner, stats)
    stats["proprio_max"][0] = stats["proprio_min"][0]
    with pytest.raises(ValueError, match="increasing bounds"):
        policy(Runner(), stats)


def test_image_transform_accepts_adapter_rgb_without_reference_preprocessing(stats, observation, monkeypatch):
    import apxinf.policies.impls.cosmos_policy as implementation

    def unexpected_reference_transform(_):
        raise AssertionError("adapter RGB must not be JPEG encoded or cropped again")

    monkeypatch.setattr(implementation, "_prepare_image", unexpected_reference_transform)
    rng = np.random.RandomState(4)
    observation["wrist_image"] = rng.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    observation["primary_image"] = rng.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    runner = Runner()
    model = CosmosPolicy(runner, tasks=["move the cup"], dataset_stats=stats,
                         state_key="robot/state", image_transform=lambda image: image)
    model.infer(observation)
    np.testing.assert_array_equal(runner.calls[0][0][0], observation["wrist_image"])
    np.testing.assert_array_equal(runner.calls[0][0][1], observation["primary_image"])


@pytest.mark.parametrize("value", [np.zeros((212, 212, 3), np.uint8),
                                    np.zeros((224, 224, 3), np.float32)])
def test_invalid_image_transform_output_is_rejected_before_runner(stats, observation, value):
    runner = Runner()
    model = CosmosPolicy(runner, tasks=["move the cup"], dataset_stats=stats,
                         state_key="robot/state", image_transform=lambda _: value)
    with pytest.raises(ValueError, match="image_transform"):
        model.infer(observation)
    assert not runner.calls


def test_from_pretrained_keeps_image_transform_out_of_native_load_options(prepared_assets, monkeypatch):
    runner = Runner()
    calls = []

    def load(*args, **options):
        calls.append((args, options))
        return runner

    monkeypatch.setitem(sys.modules, "apxinf_py", SimpleNamespace(ActionRunner=SimpleNamespace(load=load)))
    transform = lambda image: image
    model = CosmosPolicy.from_pretrained(prepared_assets, state_key="state", image_transform=transform,
                                         autotune=True)
    assert model.image_transform is transform
    assert calls[0][1] == {"device": "cuda:0", "autotune": True}
    injected = CosmosPolicy.from_pretrained(prepared_assets, state_key="state", model_runner=runner,
                                            image_transform=transform)
    assert injected.image_transform is transform
    assert len(calls) == 1


def test_close_releases_runner_once(stats):
    runner = Runner()
    closed = []
    runner.close = lambda: closed.append(True)
    model = policy(runner, stats)
    model.close()
    model.close()
    assert closed == [True]


def test_explicit_noise_overrides_observation_noise(stats, observation):
    runner = Runner()
    model = policy(runner, stats)
    observation["noise"] = np.zeros(runner.initial_latent_shape, np.float32)
    explicit = np.ones(runner.initial_latent_shape, np.float32)
    model.infer(observation)
    model.infer(observation, noise=explicit)
    np.testing.assert_array_equal(runner.calls[0][3], observation["noise"])
    np.testing.assert_array_equal(runner.calls[1][3], explicit)


def test_crop_resize_matches_torch_tensor_reference():
    torch = pytest.importorskip("torch")
    functional = pytest.importorskip("torchvision.transforms.functional")
    rng = np.random.RandomState(42)
    for _ in range(5):
        image = rng.randint(0, 256, (212, 212, 3), dtype=np.uint8)
        reference = functional.resize(torch.from_numpy(image).permute(2, 0, 1), [224, 224], antialias=True)
        np.testing.assert_array_equal(_resize_crop(image), reference.permute(1, 2, 0).numpy())

    # Smooth regions exercise half-integer ties which random images rarely hit.
    y, x = np.indices((212, 212))
    for image in [np.stack([x, y, (x + y) // 2], axis=-1).astype(np.uint8),
                  np.stack([x // 4, y // 3, (x * y) % 256], axis=-1).astype(np.uint8)]:
        reference = functional.resize(torch.from_numpy(image).permute(2, 0, 1), [224, 224], antialias=True)
        np.testing.assert_array_equal(_resize_crop(image), reference.permute(1, 2, 0).numpy())


def _gradient_observation():
    """Non-constant RGB so JPEG, resize and crop offsets are all observable.

    A flat fill survives every preprocessing mistake; the reference recipe's
    quality-95 JPEG, bicubic resize and 6-pixel crop are only checked by data
    that varies along both axes.
    """
    h = w = 256
    y, x = np.mgrid[0:h, 0:w]
    image = np.empty((h, w, 3), np.uint8)
    image[..., 0] = (x * 255 // (w - 1)).astype(np.uint8)
    image[..., 1] = (y * 255 // (h - 1)).astype(np.uint8)
    image[..., 2] = (((x // 8 + y // 8) % 2) * 255).astype(np.uint8)
    noise = np.random.RandomState(7).randint(-20, 21, image.shape)
    return (image.astype(np.int16) + noise).clip(0, 255).astype(np.uint8)


def test_default_preprocessing_preserves_gradient_direction_and_content(stats):
    import apxinf.policies.impls.cosmos_policy as implementation

    image = _gradient_observation()
    prepared = implementation._prepare_image(image)
    assert prepared.shape == (224, 224, 3) and prepared.dtype == np.uint8
    # A flipped, transposed or offset crop would break at least one of these.
    assert prepared[0, 0, 0] < prepared[0, -1, 0]
    assert prepared[0, 0, 1] < prepared[-1, 0, 1]
    assert len(np.unique(prepared.reshape(-1, 3), axis=0)) > 1000

    runner = Runner()
    model = policy(runner, stats)
    model.infer({"wrist_image": image, "primary_image": image,
                 "robot": {"state": np.ones(9)}, "prompt": "move the cup"})
    np.testing.assert_array_equal(runner.calls[0][0][0], prepared)
    np.testing.assert_array_equal(runner.calls[0][0][1], prepared)


def test_crop_resize_golden_is_stable_across_pillow_and_numpy_paths():
    """Pins the exact pixel values the reference recipe produces.

    The Torch reference test above is skipped when torchvision is absent; this
    one has no dependency and fails on any change to tap weights, rounding or
    the 212 -> 224 geometry.
    """
    h = w = 212
    y, x = np.mgrid[0:h, 0:w]
    image = np.stack([(x * 255 // (w - 1)).astype(np.uint8),
                      (y * 255 // (h - 1)).astype(np.uint8),
                      (((x // 7 + y // 7) % 2) * 255).astype(np.uint8)], axis=-1)
    output = _resize_crop(image)
    assert output.shape == (224, 224, 3) and output.dtype == np.uint8
    assert output[0, 0].tolist() == [0, 0, 0]
    assert output[112, 112].tolist() == [128, 128, 0]
    assert output[223, 223].tolist() == [255, 255, 0]
    assert output[100, 100:108, 0].tolist() == [114, 115, 117, 117, 118, 119, 121, 122]


def test_crop_rejects_geometry_outside_the_reference_recipe():
    with pytest.raises(ValueError, match=r"\[212,212,3\] uint8"):
        _resize_crop(np.zeros((224, 224, 3), np.uint8))
    with pytest.raises(ValueError, match=r"\[212,212,3\] uint8"):
        _resize_crop(np.zeros((212, 212, 3), np.float32))


def test_proprio_layout_documents_reference_order():
    from apxinf.policies.impls.cosmos_policy import PROPRIO_LAYOUT

    assert len(PROPRIO_LAYOUT) == 9
    assert PROPRIO_LAYOUT[:2] == ("gripper_qpos[0]", "gripper_qpos[1]")
    assert PROPRIO_LAYOUT[2:5] == ("eef_pos[0]", "eef_pos[1]", "eef_pos[2]")
    assert PROPRIO_LAYOUT[5:] == tuple(f"eef_quat[{i}]" for i in range(4))


def test_rejects_task_table_that_does_not_match_cached_embeddings(tmp_path, stats):
    (tmp_path / "config.json").write_text(json.dumps(
        {"model_type": "cosmos-policy", "profile": "libero-2b-direct-v1", "num_tasks": 40}))
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": ["move the cup"]}))
    (tmp_path / "libero_dataset_statistics.json").write_text(json.dumps(stats))
    (tmp_path / "conversion.json").write_text(json.dumps({"output_sha256": {}}))
    runner = Runner()
    with pytest.raises(ValueError, match="num_tasks"):
        AutoPolicy.from_pretrained(tmp_path, model_runner=runner, state_key="state")


def test_prepared_assets_verify_declared_hashes(prepared_assets):
    manifest = json.loads((prepared_assets / "conversion.json").read_text())
    runner = Runner()
    AutoPolicy.from_pretrained(prepared_assets, model_runner=runner, state_key="state")
    manifest["output_sha256"]["tasks.json"] = "0" * 64
    (prepared_assets / "conversion.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA256"):
        AutoPolicy.from_pretrained(prepared_assets, model_runner=Runner(), state_key="state")


@pytest.mark.parametrize("manifest", [None, {}, [], {"output_sha256": None},
                                      {"output_sha256": {}}, {"output_sha256": []}])
def test_prepared_assets_require_integrity_manifest_before_native_load(prepared_assets, monkeypatch, manifest):
    def unexpected_load(*args, **kwargs):
        raise AssertionError("native loading must not happen for unverified assets")

    monkeypatch.setitem(sys.modules, "apxinf_py", SimpleNamespace(ActionRunner=SimpleNamespace(load=unexpected_load)))
    path = prepared_assets / "conversion.json"
    if manifest is None:
        path.unlink()
    else:
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="conversion.json"):
        AutoPolicy.from_pretrained(prepared_assets, state_key="state")


@pytest.mark.parametrize("name", ["tasks.json", "text.safetensors"])
@pytest.mark.parametrize("digest", [None, "", "0" * 63, "g" * 64, 1])
def test_prepared_assets_require_valid_table_hashes(prepared_assets, name, digest):
    manifest = json.loads((prepared_assets / "conversion.json").read_text())
    if digest is None:
        del manifest["output_sha256"][name]
    else:
        manifest["output_sha256"][name] = digest
    (prepared_assets / "conversion.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=rf"SHA256.*{name}"):
        AutoPolicy.from_pretrained(prepared_assets, model_runner=Runner(), state_key="state")


def test_prepared_assets_reject_reordered_40_task_table(prepared_assets):
    tasks = [f"task {index}" for index in range(40)]
    (prepared_assets / "tasks.json").write_text(json.dumps({"tasks": tasks}))
    config = json.loads((prepared_assets / "config.json").read_text())
    config["num_tasks"] = 40
    (prepared_assets / "config.json").write_text(json.dumps(config))
    _write_output_manifest(prepared_assets)
    AutoPolicy.from_pretrained(prepared_assets, model_runner=Runner(), state_key="state")

    tasks[0], tasks[1] = tasks[1], tasks[0]
    (prepared_assets / "tasks.json").write_text(json.dumps({"tasks": tasks}))
    with pytest.raises(ValueError, match="SHA256 mismatch: tasks.json"):
        AutoPolicy.from_pretrained(prepared_assets, model_runner=Runner(), state_key="state")


@pytest.mark.parametrize("name", ["text.safetensors", "libero_dataset_statistics.json"])
def test_prepared_assets_reject_replaced_declared_output(prepared_assets, name):
    (prepared_assets / name).write_bytes(b"replacement")
    with pytest.raises(ValueError, match=rf"SHA256 mismatch: {name}"):
        AutoPolicy.from_pretrained(prepared_assets, model_runner=Runner(), state_key="state")


def test_prepared_assets_reject_missing_cached_embeddings(prepared_assets):
    (prepared_assets / "text.safetensors").unlink()
    with pytest.raises(ValueError, match="missing: text.safetensors"):
        AutoPolicy.from_pretrained(prepared_assets, model_runner=Runner(), state_key="state")
