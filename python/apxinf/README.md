# apxinf (Python frontend)

Python-first (NumPy/Pillow, optional CPU acceleration, and native Rust tokenizers) processor library + the **L2** policy
layer for the ApxInf VLA runtime. The bare-model L1 inference binding lives in
the [`apxinf-py`](../../crates/apxinf-py) PyO3 crate; `apxinf` re-exports it as
`apxinf.ModelRunner` so you never import `apxinf_py` directly.

## Layout

```
apxinf/
├── processors/   NumPy pre/post steps + optional CPU kernels (offline, no GPU)
├── policies/     the L2 layer — stable machinery + volatile per-model impls
│   ├── base.py       Policy + ModelRunnerProtocol contracts (structural Protocols)
│   ├── registry.py   model_type -> policy-class registry
│   ├── auto.py       AutoPolicy: checkpoint -> concrete policy by config type
│   └── impls/        concrete per-model policies (the part that grows)
│       ├── pi05.py       Pi05Policy (registered as "pi05")
│       └── walloss.py    WallossPolicy (registered as "walloss")
├── checkpoints/  read a checkpoint's layout, norm stats and metadata; the
│                 `.pth` sidecar reader here is tensor-only (no Torch import)
├── serving/      the L3 layer — the OpenPI-compatible websocket server
└── __init__.py   facade: ModelRunner (lazy), concrete policies, AutoPolicy, Policy, steps
```

**Adding a model:** drop `apxinf/policies/impls/<name>.py` following `pi05.py`
(decorate the class with `@register_policy("<name>")`), then re-export it from
`apxinf/policies/impls/__init__.py`. `AutoPolicy` picks it up automatically.

## Layers

- **Processor steps** (`apxinf.processors`) — each an independently-callable
  `ProcessorStep`: `ParseImage`, `ResizeWithPad`, `PromptTokenizer`,
  `Normalizer`/`Unnormalizer`, `GaussianNoise`, chained by `Pipeline`. The
  package remains importable without a GPU or native extension; built-in
  tokenization loads `apxinf-py` lazily when the tokenizer is constructed.
- **WallOSS processor** — its family-local policy reads `tokenizer.json`
  through `apxinf-py`. Pillow performs smart resize;
  the native runtime performs Qwen2.5-VL normalization and patchification in
  CUDA, while NumPy retains a compatible patch path for custom processors. Its
  legacy `.pth` normalizer sidecars are read by a restricted tensor-only loader,
  without importing Torch or Transformers.
- **L2 policies** (`apxinf.Pi05Policy`, `apxinf.WallossPolicy`, or
  `apxinf.AutoPolicy`) — own each model family's pre/post contract around a
  bare-model handle and return deployable actions from one
  `infer(obs_dict) -> {actions, timing, ...}` call. `import apxinf`
  stays CUDA-free; built-in tokenizer construction and model loading import
  `apxinf_py` lazily.

## Domains

L1 (the binding) returns **normalized-domain** actions; policies return
the **unnormalized-domain** chunk. `infer` also returns `normalized_actions`,
so the layering invariant `L2 minus unnormalize == L1` is directly checkable.

## Standalone steps

```python
from apxinf.processors import ResizeWithPad, PromptTokenizer, Unnormalizer

img224 = ResizeWithPad(224)(raw_hwc_uint8)
token_ids = PromptTokenizer("tokenizer.model")("pick up the block")
actions = Unnormalizer.from_norm_stats("model_dir", dims=7)(normalized[:, :7])
```

## Adding a processor implementation

Two layers of `ProcessorStep` live here, and they extend differently:

- **Natural-signature steps** (`resize` / `tokenize` / `normalize` / `noise`) —
  each `__call__` takes its natural input (an image, a prompt, an action array,
  nothing). This is where new *implementations* go.
- **dict→dict transforms** (`processors/transforms.py`: `ImageStack` /
  `Tokenize` / `SampleNoise` / `Trim` / `Unnormalize`) — thin adapters that read
  a few data-dict keys, **delegate to an injected natural step**, and write an
  output key. They define a *role* (which key they produce), not an
  implementation.

WallOSS also accepts a callable `processor=` in `WallossPolicy.from_pretrained`.
It must return `(patches_f32, token_ids_u32, action_mask_f32)` using the model's
canonical shapes (the default profile: two views, `18x18` patch grids). The built-in processor remains the checkpoint-compatible
default and sends resized RGB to runtimes that advertise that capability, so
normalization and patchification run in the CUDA graph. This seam lets Python
applications customize observation handling without forking the Rust runtime.

**A new implementation should not touch `transforms.py`.** The swap seam is
dependency injection at pipeline-assembly time, not the transform classes:

```python
# subclass the natural contract (same signature, e.g. noise: () -> [H, D])
class BetaNoise(ProcessorStep): ...

# inject it — the transform (SampleNoise) is unchanged
input_pipeline, output_pipeline = Pi05Policy.default_pipelines(model, ..., noise=BetaNoise(H, D))
# or insert/swap it on an existing pipeline (copy-on-write):
input_pipeline = input_pipeline.insert_after(
    "tokenize", ("sample_noise", SampleNoise(BetaNoise(H, D)))
)
input_pipeline = input_pipeline.override("sample_noise", ...)   # tweak PARAMS only
```

The default pipeline has no `sample_noise` step: omitting external noise lets
the runtime generate it directly in the stable device buffer.

**Organize growth by implementation family, not by transform key.** When a
category earns a second implementation, promote its file to a package
(`noise.py → noise/`, with `__init__.py` re-exporting so
`from apxinf.processors import GaussianNoise` keeps working) — do **not** create
directories named after the data-dict keys (`rgb` / `token_ids` / `actions`).
Keys are a runtime contract, not a taxonomy: `normalize` alone serves two roles
(action `Unnormalize` **and** state normalization inside `Tokenize`), `Trim` has
no natural-step backing at all, and `ImageStack` wraps a whole `parse → resize`
sub-pipeline — so keys map neither 1:1 to files nor to categories.

**Config-driven selection**, if it is ever needed (e.g. `config.json` naming
`noise.type = "beta"`), should add a per-category registry mirroring
`apxinf.policies.registry` (`@register_noise("gaussian")` / `get_noise(...)`) —
not a key-named directory tree. Like the policy registry, add it only once a
real second implementation and a real need to select it exist; do not abstract
ahead of the second example.

## Policy

The PR-era `compute_variant` keyword and `--compute-variant` CLI flag are replaced
by `model_variant` and `--model-variant`; callers must update.

PI0.5 selects its implementation with `model_variant`: `auto`, `bf16`,
`fp8_static` or `int8_dynamic`. Static FP8 uses calibrated activation scales;
dynamic INT8 uses per-row activation scales and fixed per-channel weight scales.
`ModelRunner.model_variant` and PI0.5 policy metadata report the resolved
implementation, including when loading with `auto`.
All six built-in VLA policies use `model_variant`; the public `precision` keyword
is not accepted. WallOSS passes the variant directly to its Rust loader. GR00T
and PI0-FAST adapt it to their legacy precision executors only inside Rust loading.

Two entry points, both returning something that satisfies the `Policy` contract:

```python
from apxinf import AutoPolicy, Pi05Policy

# Generic: read config.json's model type and dispatch to the right class.
policy = AutoPolicy.from_pretrained("model_dir", model_variant="bf16", action_dim=7)

# Concrete: when you need model-specific knobs.
policy = Pi05Policy.from_pretrained("model_dir", model_variant="bf16", action_dim=7)

result = policy.infer({
    "observation/image": base_rgb,
    "observation/wrist_image": wrist_rgb,
    "observation/state": state,   # currently dropped (see below)
    "prompt": "pick up the block",
})
result["actions"]   # unnormalized float32 [horizon, action_dim]
result["timing"]    # {"model_ms": ..., "total_ms": ...}
```

For bare-model (L1) use, the binding is reachable as `apxinf.ModelRunner`:

```python
from apxinf import ModelRunner
model = ModelRunner.load("pi05", "model.safetensors", model_variant="bf16")
model.infer_rgb(rgb_u8, "nhwc", token_ids)          # internal device sampling
model.infer_rgb(rgb_u8, "nhwc", token_ids, noise)   # exact external noise
```

Any default step is replaceable at construction (`image_pipeline=`,
`tokenizer=`, `unnormalizer=`, `noise=`) for a custom high-performance
implementation.

### FlashVLA streaming (pi05-flashvla)

A FlashVLA checkpoint — the LeRobot PI0.5 layout with `type: pi05-flashvla` and
`num_buffer_slots` in its `config.json` — dispatches to `Pi05FlashVlaPolicy`,
which decodes actions as a stream of staggered chunks instead of ten flow steps
(HIP only; see [PI0.5 on AMD](../../doc/hip-pi05.md)). The `infer` contract is
the same, with two streaming rules: call `policy.reset()` at every episode
boundary — the buffer of half-denoised chunks must not survive into the next
episode — and expect zero-delta chunks for the first `num_buffer_slots - 1`
inferences while the buffer fills.

### RLinf approximate RTC (pi05)

An ordinary (non-streaming) pi05 policy accepts optional RLinf-style
approximate RTC guidance through `rtc=`:

```python
result = policy.infer(
    obs,
    rtc={
        "prev_remaining": previous["normalized_actions"][delay_steps:],  # [rows, 32]
        "delay_steps": 3,
        "guidance_clip": 1.0,      # default
        "execution_horizon": 10,   # default: cap rows guided by RTC
    },
)
```

`prev_remaining` is the previous chunk's unexecuted suffix in the model's
normalized action space (at most `action_horizon` rows) and is required;
`delay_steps` is the number of leading rows constrained hard,
`execution_horizon` caps how many rows of `prev_remaining` take part in the
overlap (the soft mask fades to zero after it), and `guidance_clip` caps the
per-step guidance scale. The guidance update runs
inside the flow loop with no backward pass. The policy does not drive the async
replanning schedule: the caller decides when to request a chunk and what delay
to pass (see `scripts/eval_libero.py --rtc-mode emulated|async` for the RLinf
min-exec-horizon/delay-buffer loop, and [PI0.5 on AMD](../../doc/hip-pi05.md)
for commands and measurements). Streaming (FlashVLA) checkpoints reject `rtc=`.

### Cosmos Policy direct mode

`AutoPolicy` recognizes prepared `cosmos-policy` assets. The supported BF16
LIBERO profile consumes wrist/primary RGB, an explicitly named 9-value state
field and one of 40 cached task texts. It returns a 16×7 action chunk while the
native model jointly denoises actions, future state, images and value. Supplied
noise uses `ModelRunner.initial_latent_shape` (`[1,16,9,28,28]`), independently
of action shape. See [checkpoint preparation, usage and measured validation](../../doc/cosmos-policy.md).

### Cosmos3-Edge DROID direct mode

Prepare the NVIDIA DROID bundle offline with
`python -m apxinf.checkpoints.cosmos3_edge --assets SOURCE --output PREPARED`.
`AutoPolicy` recognizes the resulting `cosmos3-edge` config and loads
`Cosmos3EdgePolicy`. The four-step BF16 profile accepts one cached 126-token
instruction, one canonical `[544,736,3]` uint8 RGB image and optional standard
normal FP32 joint noise `[1,376384]`. Source-image resizing and camera
orientation belong to the caller's adapter. Returned `[16,10]` actions include
the native DROID gripper inversion; the caller maps them to its robot.

```python
policy = AutoPolicy.from_pretrained("PREPARED", image_key="camera/image")
result = policy.infer({"camera": {"image": canonical_rgb},
                      "prompt": "Pick up the banana and place it in the bowl."})
```

The converter requires `torch`, `safetensors` and `transformers`; inference
imports none of them. Asset hashes are verified before native loading.

### GR00T local assets

`AutoPolicy` dispatches GR00T by its checkpoint config and loads its local
configuration and processor resources from `model_dir/assets/cosmos/`.
Prepare these resources once from an existing compatible local snapshot:

```python
from apxinf import Gr00tPolicy

Gr00tPolicy.prepare_assets(
    "/models/GR00T-N1.7-LIBERO/libero_10",
    "/models/nvidia/Cosmos-Reason2-2B",
)
```

The preparation method copies configuration, tokenizer, image/video processor
and chat-template resources plus an `apxinf_assets.json` manifest. It does not
copy Cosmos weights. Then load with the model directory alone:

```python
policy = AutoPolicy.from_pretrained(
    "/models/GR00T-N1.7-LIBERO/libero_10",
    model_variant="bf16",
)
```

All backbone and action-head inference weights and NVIDIA's checkpoint
processor metadata remain in the GR00T checkpoint. `backbone=` is an optional
local override for existing deployments. Loading does not search environment
paths or checkpoint export paths, or download missing resources. See the
[GR00T loading contract](../../doc/gr00t-n1.7.md#loading) for the required assets
and an FP8 calibration bound to the selected model/processor metadata. Profiles
without the versioned GR00T processor identity require recalibration for both
prepared resources and explicit `backbone=` snapshots.
GR00T uses `model_variant="bf16"`, `"fp8_static"` or `"int8_dynamic"`.

## Policy contract

`apxinf.Policy` is a structural `typing.Protocol` every L2 policy satisfies:
`metadata`, `action_dim`, `action_horizon`, `infer(obs, noise=None) -> dict`, `close()`.
`infer` guarantees the `actions` and `timing` keys across all policies. It's the
anchor point for future models (a `GrootPolicy` satisfies the same contract),
for `AutoPolicy` dispatch, and for a future lerobot adaptor — no inheritance
required, structural typing only.

## lerobot interop

Not here: wrapping a `Policy` in lerobot's surface means translating *its*
robot/camera/dataset-feature vocabulary, which is a property of the robot stack
rather than of the checkpoint. An adaptor built one layer up wraps any `Policy`
satisfying the contract above, so a lerobot user keeps their robot, cameras,
feature plumbing and action dispatch and swaps only the policy.

Two notes that are the engine's to make, because they are about what this package
does and does not run:

**Whose pre/post runs: ours.** apxinf's `Pipeline` does resize, tokenize, and
unnormalize; the model runtime generates prior noise unless it is supplied
explicitly. lerobot splits the same work differently (resize and prior noise live
*inside* its policy; normalize lives in its processor pipeline), so pipelines from
its `make_pre_post_processors` are **not** interchangeable with ours — feeding
their output here would drop resize and double-normalize.

**No training path.** Fine-tuning / PEFT through this engine is structurally
impossible: there is no autograd behind `infer`. Train elsewhere, export, serve
here.

## Camera views

pi05 has `num_views` camera slots (3 for the LIBERO checkpoint), but a task may
supply fewer (LIBERO uses base + one wrist). The policy zero-fills the absent
slots — the openpi convention for masked/missing cameras — so 2 cameras drive a
3-slot model. Passing more keys than slots is an error; disable padding with
`pad_missing_views=False`.

## State injection

PI0.5 supports state injection with `discrete_state=True`. The policy normalizes
raw state using the checkpoint-selected transform, discretizes it and builds the
`Task/State/Action` prompt. This requires an explicit `state_key`; robot presets
may supply both settings. Direct policy construction leaves injection off by
default. Choose normalization dtype according to the checkpoint/reference:
rounding near a bin edge can change the prompt tokens.

## Built-in family contracts

Tokenizer execution is native, while prompt/state orchestration and action
postprocessing remain Python. The shared lifecycle and ownership rules are in
[Model Lifecycle and Contracts](../../doc/model-lifecycle.md).

| Contract | PI0.5 | WallOSS |
| --- | --- | --- |
| State encoding | optional 256-bin encoding, preserving underflow bin `-1`; normalization dtype is significant | required configured bins, clipping to range and selecting active state dimensions |
| Token sequence | SentencePiece BOS; without state, append a separately encoded newline | HF added tokens, camera labels, image placeholder expansion and action tokens |
| Image/model input | configured resized RGB views and token IDs | any number of views resized like wall-x (per-camera training `resolution` from `config.yml`, then smart_resize) to one shared size, sent with `image_grid_thw`; custom processor returns patches for the default two-view `18x18` profile, token IDs and action mask |
| Output | trimmed, checkpoint-transformed actions plus normalized model actions | trimmed, inverse-normalized actions plus normalized model actions |
| Customization | replaceable Python input/output pipelines | explicit `processor=` callable; custom processing does not implicitly select native RGB |

For WallOSS, each image placeholder expands to
`product(grid_thw) / merge_size^2` tokens. Camera order, labels and grid metadata
must agree. A one-dimensional DOF mask broadcasts to
`[action_horizon, action_dim]`; the active-state mask supplies its default.
For PI0.5, separately encoding the trailing newline is part of the non-state
sequence contract; concatenating it to the task before encoding is not an
established equivalent. Both models return checkpoint-domain policy actions;
external robot units, actuator ordering and command encoding remain adapter
responsibilities. These differences must survive a future native prompt builder.

## Tests

```bash
pip install -e '.[test]'
pytest tests/        # offline; tokenizer + real-model tests skip without a checkpoint
```

The `test` extra holds reference implementations, never runtime dependencies: the
native tokenizer differential tests need the Python `sentencepiece` reference and
a SentencePiece model (`APXINF_TOKENIZER` or `APXINF_PI05_MODEL_DIR`). Everything
else is checked against the definition or against itself — the π0-FAST inverse DCT
is compared with the textbook term-by-term sum, not with scipy. The real-model
layering test needs a CUDA `apxinf_py` build plus `APXINF_PI05_MODEL_DIR`.

The package optionally builds a C++17 CPU resize primitive with setuptools.
Cosmos Policy uses it for the reference 212→224 crop resize while preserving
separate FP32 passes and final nearest-even uint8 rounding. JPEG encoding,
cropping, camera order, and custom image transforms remain policy-owned. If
the accelerator is unavailable, the existing NumPy implementation remains
available without a compiler, GPU, or model runtime. No platform-specific
CPU instruction set is required by the distributed extension.
