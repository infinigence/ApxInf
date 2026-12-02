# RLDX-1 RC365 on Thor (experimental)

The `cuda_rldx` family integrates native BF16 inference for
[RLWRLD/RLDX-1-FT-RC365](https://huggingface.co/RLWRLD/RLDX-1-FT-RC365).
Rust `AutoModel` detects `model_type=RLDX-1`; explicit names `rldx`,
`rldx-1` and `cuda_rldx` select the same implementation. Python `AutoPolicy`
detects `RLDX-1` or accepts `model_type="rldx"`.

This is an experimental integration qualified on the three recorded inputs below.
It is not a claim of robot task success or universal checkpoint compatibility.
The checkpoint contains 6,912,894,784 parameters, approximately 6.913B.

## Supported profile

- NVIDIA Thor SM110, CUDA device 0, cuDNN9.19 headers/runtime;
  `model_variant="auto"` or `"bf16"`.
- GENERAL embodiment 0, batch one, three cameras with four frames each.
- Canonical BF16 patches `[3072,1536]`, normalized state `[1,64]`, unpadded
  token IDs (at most 2048), twelve `[1,16,16]` grids.
- 27 vision blocks, 18 language blocks, 64 cognition tokens, frame compression
  before language block 4, four double-stream and eight single-stream action blocks.
- Four Euler steps, supplied or generated F32 noise `[16,64]`, normalized F32
  actions `[16,64]`; the policy decodes twelve physical action dimensions.
- Whole-model CUDA Graph or explicit eager execution. `prepare_for` uses real
  tokens to establish rotary positions and the compression boundary. A token
  change requires a new plan, including when its length is unchanged. The
  implicit runtime caches one token profile; patches, state and noise rebind
  on every run. Explicit plans retain their model after the loader is dropped.
- Other embodiments, RTC, memory, motion, physics, shape
  overrides, quantization and raw RGB runtime input are currently unsupported.

BF16 refers to matrix computation/weights, not every intermediate tensor.
LayerNorm statistics and nonlinear evaluation use F32, with explicit BF16
rounding boundaries where the reference uses them. Compression means,
cognition residuals and Euler state retain F32.

## Python policy

Install the official RLDX processor dependencies from the pinned reference below.
The official package is used for CPU preprocessing and action decoding only;
its model inference engine is not called. Provide a local checkpoint and local
RLDX-1-VLM tokenizer/processor assets, or inject an already constructed official
processor. The VLM weights are not needed separately.

```python
from apxinf.policies import AutoPolicy

policy = AutoPolicy.from_pretrained(
    "/models/RLDX-1-FT-RC365",
    processor_assets="/models/RLDX-1-VLM-processor",
    device="cuda:0",
    model_variant="bf16",
    autotune=True,
    tactics="/models/rldx-tuning",
)
result = policy.infer(observation, noise=initial_noise)
actions = result["actions"]
```

`observation` uses the official schema: `video[camera]` is uint8
`[1,4,H,W,3]`, `state[field]` is F32 `[1,1,D]`, and
`language[language_key]` is `[[instruction]]`. Camera/state/language keys come
from the checkpoint processor's GENERAL modality configuration. Camera names
for this checkpoint are `robot0_agentview_left`, `robot0_agentview_right`,
and `robot0_eye_in_hand`. Action fields are concatenated in the processor's
configured action-key order, also exposed in policy metadata and `action_fields`.

`initial_noise` is optional F32 `[16,64]`. Compare reference implementations
with identical supplied noise; equal RNG seeds across frameworks do not imply
identical samples. Without supplied noise the policy generates noise using
its advancing NumPy RNG. Native Rust callers can generate noise on the GPU
using `InitialLatent::Generate`.

The result includes `actions` `[16,12]`, named `action_fields`,
`normalized_actions` `[16,64]`, and `timing.model_ms`/`timing.total_ms`.
The first inference includes preparation/capture and is not steady-state latency.
Native prepared outputs may be overwritten by the next invocation; copy or
download them before retaining values. Python results own their host arrays.

Online GEMM tuning is opt-in at load. Warm the intended token profile once with
`autotune=True`, then reuse the same `tactics` directory with `autotune=False`.
Preparation and tuning are excluded from steady-state timings. Dense weights
are uploaded in canonical KN layout to enable existing native GEMM bias fusion;
category linears preserve their separate BF16 GEMM/bias rounding boundary.

## Implementation and isolation

`weights/` owns checkpoint validation, category-zero slicing and device upload.
`model/blocks/bf16.rs` composes safe CUDA operators; `model/mod.rs` owns the
vision/language/action connection. `model_runner/` owns input validation,
provider workspace, graph arena, RNG and plan lifetime. Python owns official
observation processing and physical action decoding.

Backend additions are F32 plain normalization and explicitly selected stable
LayerNorm/staged BF16 RMSNorm, unfused softmax attention and stable implicit
convolution. Existing supported normalization arithmetic and the shared FA2
kernel are unchanged. The new attention translation unit uses separate F32
scale/subtract operations, double log2(e) scale conversion and ordinary CUDA
math; the model explicitly selects it. Canonical patches are rearranged into
a temporal THWC volume for native convolution, preserving the official
cuDNN accumulation order. Norm launch additionally retains backing
allocations for prepared/captured execution. No other model-family directory
is imported or modified.

## Reference and current evidence

- Reference: [RLWRLD/RLDX-1](https://github.com/RLWRLD/RLDX-1), v1.0.2,
  commit `cf67c31f7f168ebbca6d06e8c3c23914cb94435c`.
- Checkpoint revision: `c53d0bc01f723dd536fe505d9a3dac25bacbe78a`.
- Processor assets revision: `2c0960dfa27647c7f211ead942bec947ab10940a`.
- Reference environment on Thor: Python 3.12, Torch 2.11.0+cu130,
  Transformers 4.57.0, Diffusers 0.35.1, PEFT 0.17.1, SDPA attention.
  This differs from upstream's Python 3.10 / Torch 2.7 environment.
- The official reference loads with no missing/unexpected/mismatched keys.
  Repeated actions for three deterministic inputs are bitwise reproducible.
- The initial integration commit `46d644c` had one out-of-tolerance action
  element and intermediate drift. The alignment revision adds opt-in native
  attention/convolution numerical contracts. With identical canonical inputs
  and supplied initial noise, native whole-model replay now has bitwise exact
  patch/vision merger/cognition checkpoints for all three cases. All 27 vision
  block outputs were also checked bitwise on case 0. Final normalized actions
  have maximum errors 0.00390625, 0.00439453125 and 0.00390625, respectively;
  all elements satisfy `0.02 + 0.02*abs(reference)`. Subsequent canonical-KN
  GEMM tuning and fused half-split RoPE preserve bitwise exact patch, all 27
  vision block outputs, merger, cognition and encoded state on all three cases.
  Final action maximum errors are 0.003997803, 0.004486084 and 0.00390625;
  decoded physical actions also pass the same elementwise threshold.
- Product integration is checked through the complete Python policy and native
  registry, including decoded physical actions. Repeated graph actions are
  bitwise identical. The native device regression checks eager/graph equality,
  changed-input replay, generated noise, stale-token rejection and retained
  plan lifetime. Eleven policy/registry tests pass (one existing test skipped),
  and fourteen affected normalization tests pass. Model-family boundary checks pass.
- Twenty sequential warm public calls after preparation have mean model-call
  latency 202.51 ms (median 202.23 ms) and complete end-to-end latency 252.95 ms
  (median 252.34 ms, P95 255.79 ms). This includes official CPU preprocessing,
  transfers and action decoding; the model-call timer includes native input
  binding and output download, rather than timing CUDA kernels alone. A fresh
  process reused saved recipes with online tuning disabled. OMP/MKL/OpenBLAS
  each used one thread. The aligned baseline measured 412.16 ms model-call
  and 478.72 ms complete end-to-end under the same sequential workload.
  Fused RoPE removes permutation gathers and intermediate casts; matching-dtype
  text RMSNorm directly applies its learned affine with the existing explicit
  staged rounding. The approximately 100 ms BF16 end-to-end target is not met.
- These deterministic cases establish the stated numerical tolerance, not
  bitwise equality of every action-model intermediate or verified robot task success.

The native device regression loads through `AutoModel`, compares eager with
required whole-model graph execution, replays changed patches/state/noise,
checks generated-noise determinism, rejects stale tokens and retains plans
after clearing/dropping the loader:

```bash
RLDX_CHECKPOINT=/models/RLDX-1-FT-RC365 \
RLDX_FIXTURE=/fixtures/rldx/native-case-0.safetensors \
cargo test --release -p apxinf-model --features cuda \
  --test cuda_rldx_runtime -- --ignored --nocapture --test-threads=1
```

The fixture contains official canonical `input.inputs.pixel_values`,
`input.inputs.input_ids`, `input.inputs.state` and indexed
`action_encoder.input_latent` boundaries (the first is the initial noise).
Integer IDs are stored as exactly representable
F32 values for the current native SafeTensors loader. Generated captures,
checkpoints and timing logs remain ignored development artifacts.
