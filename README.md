<div align="center">
  <img src="https://media.githubusercontent.com/media/apxinf/apxinf.brand/refs/heads/main/logo.png" alt="apxinf-logo" width="512"/>
</div>

# ApxInf

ApxInf is a reimagined edge inference engine born of the agentic coding era,
combining high performance, reliability, and energy efficiency across devices
with an evolving agentic workflow that radically simplifies custom model development.

- implemented in Rust, with backend-specific native dependencies
- embodied AI is highest priority, VLA/WAM models on Jetson/DriveOS Thor/Orin
- Agentically optimized CUDA Kernels

The first version of ApxInf ships with highly optimized PI-0.5 VLA model on Jetson Thor &
Orin devices, and supports BF16, FP8 and INT8 precisions.

## What's NEW!
- [2026/10] 🔥 ApxInf supports Decision 3.0 mini and Qwen3.8-27B with image inference.
- [2026/10] 🔥 ApxInf supoorts SmolVLA, deployable on Jetson Xavier / Thor / Orin / RTX 4090.
- [2026/09] 🔥 ApxInf supports PI0-FAST, GR00T-N1.7, Qwen-Drive, Qwen3.8-27B.
- [2026/09] 🔥 Initial open-source release of ApxInf repo, with PI0.5 support. Backends: Jetson Thor / Orin / RTX 4090.

## Feature Matrix
<table width="100%" style="width: 100%; table-layout: auto; border-collapse: collapse;">
  <thead align="center" valign="bottom">
    <tr>
      <th style="min-width: 260px;">VLA</th>
      <th style="min-width: 260px;">VLM</th>
      <th style="min-width: 260px;">Decision</th>
      <th style="min-width: 260px;">Hardware</th>
    </tr>
  </thead>
  <tbody valign="top">
    <tr>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li>PI0.5 ✅</li>
          <li>PI0-FAST ✅</li>
          <li>GR00T-N1.7 ✅</li>
          <li>WALL-OSS-0.5 ✅</li>
          <li>Qwen-Drive ✅</li>
          <li>SmolVLA ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li>Qwen3.8-27B ✅</li>
          <li>Qwen3-VL ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li>Decision 3.0 mini ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li>NVIDIA CUDA ✅
          </li>
          <li>AMD HIP/ROCm
          </li>
          <li><a href="doc/dcu-pi05.md">Hygon BW (DCU), PI0.5 BF16</a></li>
          <li><a href="doc/maca-pi05.md">MetaX C550 (MXMACA), PI0.5 BF16</a></li>
          <li>Apple Metal
          </li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

## Quick start

Make sure you have ApxInf built and installed, see [Build ApxInf](#build-apxinf) for instructions.

### Native Apple Silicon text inference

The optional `mlx` feature runs `metal_qwen3`, `metal_minicpm5`, and
`metal_inkling2` (Inkling-2-Mini 26.4B looped MoE) through native Rust models
and the MLX C++/Metal runtime, without running a Python model. Existing CUDA
VLA families retain their own support scope.

```sh
export MLX_ROOT=/path/to/mlx-0.32.3
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
export CARGO_TARGET_DIR=devlocal/apxinf-mlx/cargo-target
cargo build --release --features mlx
"$CARGO_TARGET_DIR/release/apxinf" generate \
  --model /path/to/Qwen3-0.6B --model-name metal_qwen3 --device metal --dtype bf16 \
  --model-variant bf16-compiled --greedy --max-tokens 160 \
  --chat-options '{"enable_thinking":false}' --prompt 'Explain gravity briefly.'
```

#### Inkling-2-Mini (`metal_inkling2`) memory footprint & Mac selection guide

Measured on Apple M5 Ultra unified memory (`20.16 GB` checkpoint + `32 KiB/tok`
SWA Ring-KV; zero swap across all tiers up to 320K):

| Mode | Peak RSS (1K–16K) | Peak RSS (128K / 320K) | OpenCode Decode (M5 Ultra) | Fidelity | Recommended Mac RAM |
| --- | ---: | ---: | ---: | --- | --- |
| **Default-Lossless** (`BF16 + MTP`) | **19.57 GB** | **28.5 / 35.7 GB** | **195.8 tok/s** (`157–269 tok/s`) | 100% bit-exact | **36–48 GB+** (effortless up to 240K on 48 GB, 320K on 64–96 GB+) |
| `APXINF_INKLING2_DENSE_QUANT=q8` | **18.93 GB** | **27.8 / 35.0 GB** | **204.3 tok/s** (up to `356 tok/s`) | High-fidelity opt-in | **36–48 GB** or **96 GB+** wanting peak single-stream speed |
| `APXINF_INKLING2_DENSE_QUANT=q4` | **18.93 GB** | **27.8 / 35.0 GB** | **187.2 tok/s** (lowest `14.4–14.7 ms` cycle) | Opt-in Q4 dense | **36–48 GB** low-latency bursts |
| `+ APXINF_INKLING2_KV_QUANT=q8` | **19.57 GB** | **26.5 / 31.9 GB** | ~195 tok/s | 100% token-exact @ 128K–320K | **48 GB Mac** running full **320K** context with zero swap |

```sh
# 36–48 GB Mac (e.g. M5 / M4 Pro 48 GB — bit-exact lossless 195.8 tok/s!):
"$CARGO_TARGET_DIR/release/apxinf" generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 48 GB Mac @ extreme 320K long context (31.9 GB peak, zero swap, 100% token-exact):
APXINF_INKLING2_KV_QUANT=q8 "$CARGO_TARGET_DIR/release/apxinf" generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Summarize this repository architecture.'

# 48 GB or 96 GB+ Mac wanting maximum single-stream speed (204.3 tok/s mean, up to 356 tok/s):
APXINF_INKLING2_DENSE_QUANT=q8 "$CARGO_TARGET_DIR/release/apxinf" generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 96 GB+ Mac serving multi-turn coding agents (lossless BF16 + prefix cache):
APXINF_INKLING2_PREFIX_CACHE=1 "$CARGO_TARGET_DIR/release/apxinf" serve \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal
```

See the [MLX architecture and supported profiles](doc/mlx-backend.md),
[`metal_inkling2` guide](crates/apxinf-model/src/metal_inkling2/README.md), and
[native SDK setup](crates/apxinf-mlx/README.md) for build requirements and
all runtime switches.

### Serve an LLM/VLM over HTTP

Build with `--features server,cuda` and run `apxinf serve --model /path/to/checkpoint
--device cuda:0` to expose OpenAI Chat Completions and Anthropic Messages APIs.
The optional server supports streaming, Qwen3 XML tool calls, and inline PNG/JPEG
input for native vision-capable models through a bounded, serial worker.
See [LLM/VLM HTTP serving](crates/apxinf-serving/README.md) for CPU/Metal builds,
processor setup, request examples and supported protocol limits.

### Run a d3-mini text decision

Download the complete [`vllm-sr/d3-mini`](https://huggingface.co/vllm-sr/d3-mini)
package and build with CUDA. Construct `D3_SYSTEM_PROMPT`, `D3_USER_PROMPT` and
token IDs with the model's
[`d3_format.py`](https://huggingface.co/vllm-sr/d3-mini/blob/main/d3_format.py).

```bash
cargo build --release --features cuda
./target/release/apxinf decide \
  --model /path/to/d3-mini \
  --system "$D3_SYSTEM_PROMPT" --prompt "$D3_USER_PROMPT" --candidates 3 \
  --autotune
```

The Python binding exposes the same pre-tokenized runtime:

```python
import numpy as np
import apxinf_py

runner = apxinf_py.DecisionRunner.load("/path/to/d3-mini", autotune=True)
token_ids = np.asarray(formatted_d3_token_ids, dtype=np.uint32)
print(runner.decide(token_ids, 3))
```

### Quickly benchmarking PI-0.5

Benchmarking PI-0.5 with randomly generated weights.

```bash
python scripts/bench_pi05.py --random-weights --model-variant bf16 --layer l1 \
  --views 2 --token-count 10 --action-horizon 10 --num-flow-steps 10 \
  --warmup 10 --samples 100 --autotune
```

```bash
python scripts/bench_pi05.py --random-weights --model-variant fp8_static --layer l1 \
  --views 2 --token-count 10 --action-horizon 10 --num-flow-steps 10 --autotune
```

Reported latency is P50 over 30 samples after 10 warm-up iterations
(`--warmup` / `--samples`).

To use the released Thor SM110 FP8 recipes, run the benchmark from the
repository root with a calibrated checkpoint:

```bash
python scripts/bench_pi05.py --model-dir <path-to-model> \
  --model-variant fp8_static --layer l1 --action-horizon 10 \
  --warmup 10 --samples 50 --autotune
```

Prepare the checkpoint's `calibration.json` through the normal
[FP8 calibration workflow](doc/pi05-fp8-calibration.md). The released records
target the ordinary automatically detected SM110 build, CUDA 13.2 and cuBLASLt
13.4.1; see [recipe compatibility and measurements](configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/pi05-fp8-prefetch/README.md).
`--autotune` reuses matching records in the default hardware/toolkit directory
and tunes only missing or invalidated records. Pass `--autotune RECIPE_DIR`
to read and write a different directory.

### Run a policy through Python API

```python
import numpy as np
from apxinf import AutoPolicy

policy = AutoPolicy.from_pretrained("<path-to-model>", model_variant="bf16")

observation = {
    key: np.zeros((256, 256, 3), np.uint8)
    for key in policy.metadata["image_keys"]
}
observation[policy.metadata["prompt_key"]] = "put both moka pots on the stove"
if state_key := policy.metadata.get("state_key"):
    observation[state_key] = np.zeros(policy.metadata["state_dim"], np.float32)

result = policy.infer(observation)

result["actions"]   # (H, policy.action_dim) float32, unnormalized
result["timing"]    # model_ms / total_ms
policy.close()
```

`<path-to-model>` is a checkpoint directory (`model.safetensors`, `config.json`,
and that model's tokenizer/normalizer assets); none ships with this package.
Resize, tokenization, normalization, and the flow sampler all run inside `infer`
— pass raw frames.

### Run X-VLA

X-VLA checkpoints dispatch through the same `AutoPolicy` entry point
(`config.json` declares `model_type: "xvla"`).

```python
import numpy as np
from apxinf import AutoPolicy

policy = AutoPolicy.from_pretrained("<path-to-X-VLA-Libero>")

observation = {
    "image0": np.zeros((224, 224, 3), np.uint8),      # base camera, RGB
    "image1": np.zeros((224, 224, 3), np.uint8),      # wrist camera, RGB
    "proprio": np.zeros(20, np.float32),              # optional, zero-padded
    "language_instruction": "put both moka pots on the stove",
}

result = policy.infer(observation)
result["actions"]   # (30, 20) float32 ee6d chunk, raw model output
policy.close()
```

The checkpoint directory needs `model.safetensors`, `config.json`, `tokenizer.json`
(BART) and `preprocessor_config.json` (CLIPImageProcessor, bicubic 224); none ships
with this package. Pass raw `uint8` RGB frames: the policy resizes them to 224 with
PIL bicubic, and the runtime normalizes and patchifies on device.

- `image_keys` defaults to `("image0", "image1")`; one to three views are accepted.
  Views that are not supplied are zero-padded by the model.
- `proprio` is the end-effector state (20 values for LIBERO); shorter vectors are
  zero-padded.
- `domain_id` defaults to `3` (LIBERO); set it for another embodiment.
- The first call captures the vision tower, the language encoder and the 10-step
  flow loop into CUDA graphs; later calls replay them. If capture is unavailable
  the runtime reports the reason and runs eagerly.

### Serve it with OpenPI compatible websocket server

```bash
python python/apxinf/examples/openpi_server.py \
  --model-dir <path-to-model> --model-variant bf16 --port 8000 \
  --image-keys observation/image,observation/wrist_image \
  --state-key observation/state
```

An unmodified `openpi-client` connects to it:

```python
from openpi_client import websocket_client_policy

client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", 8000)
actions = client.infer(observation)["actions"]
```

## Performance

### d3-mini

Text decision model, BF16, batch 1. Public Jev Decision Index 0.3, 140,178
requests. See [reproduction details](doc/d3-mini-decision-index.md).

| Hardware | Precision | Public score | Coverage | P50 | P95 |
|---|---|---:|---:|---:|---:|
| Jetson AGX Thor | BF16 | **54.91** | **100%** | 128 ms | 1,165.7 ms |

### PI0.5

Two views, 224x224 NHWC `uint8`, 10 flow steps, `H=10`, batch 1. Latency is
steady-state CUDA Graph replay P50.

| Hardware | Precision | Latency | Throughput |
|---|---|---:|---:|
| Jetson AGX Thor | BF16 | 72.45 ms | 13.8 Hz |
| Jetson AGX Thor | FP8 | **41.16 ms** | **24.3 Hz** |
| Jetson AGX Orin | BF16 | 165.67 ms | 6.0 Hz |
| RTX 4090 | BF16 | 31.38 ms | 31.9 Hz |
| RTX 4090 | INT8 | 21.92 ms | 45.6 Hz |

With onestep action generation pruning.

| Hardware | Precision | Latency | Throughput |
|---|---|---:|---:|
| Jetson AGX Thor | BF16 | 44.05 ms | 22.7 Hz |
| Jetson AGX Thor | FP8 | 26.32 ms | 38.0 Hz |
| Jetson AGX Orin | BF16 | 119.05 ms | 8.4 Hz |
| RTX 4090 | BF16 | 20.36 ms | 49.1 Hz |

LIBERO-10, 10 tasks x 50 episodes, `H=10`, `replan=5`, seed 7. PI0.5 reference
is 92.4%.

| Hardware | Precision | Trials | Success | Rate |
|---|---|---:|---:|---:|
| Jetson AGX Thor | BF16 | 500 | 464 | 92.8% |
| Jetson AGX Thor | FP8 | 500 | 461 | 92.2% |
| Jetson AGX Orin | BF16 | 500 | 460 | 92.0% |

### PI0-FAST

Two views, 224x224 NHWC `uint8`, batch 1.

| Hardware | Precision | Prefix | Per Token |
|---|---|---:|---:|
| Jetson AGX Thor | BF16 | 33.1 ms | 17.16 ms |
| Jetson AGX Thor | FP8 | 31.0 ms | 9.68 ms |
| Jetson AGX Orin | BF16 | 117.3 ms | 25.34 ms |
| RTX 4090 | BF16 | 20.9 ms | 5.24 ms |

[Benchmark and task evaluation commands](doc/pi0-fast-benchmark.md).
For a benchmark without recorded inputs, use `--layer l1 --mode fixed` with the
survey-derived 12/16/20/28/32/40-token grid described there. It measures controlled
decode lengths; the historical table above uses the natural-stop measurement
and has not been replaced by results from this new mode.

### GR00T N1.7

One or two views, batch 1. Best recorded P50.

| Hardware | Precision | 1-view P50 | 2-view P50 |
|---|---|---:|---:|
| Jetson AGX Thor | BF16 | 51.834 ms | 54.216 ms |
| Jetson AGX Thor | FP8 | 32.557 ms | 35.436 ms |
| Jetson AGX Orin | BF16 | 75.778 ms | 84.864 ms |
| Jetson AGX Orin | W8A8 | 56.711 ms | 64.924 ms |

[Details](doc/gr00t-n1.7.md).

### Qwen3.8-27B-NVFP4

Text/image VLM, 48 Gated DeltaNet + 16 full-attention layers, mixed NVFP4/FP8.
2048-token prompt, 128 greedy tokens, batch 1, BF16 KV cache; prepared recipes,
two excluded warm-up generations and ten measured generations. Thor-1, CUDA 13.0,
2026-12-10; see [doc/qwen38-nvfp4.md](doc/qwen38-nvfp4.md) for inference, recipe
preparation and evaluation details. Accuracy below is complete
BLINK Multi-view_Reasoning validation (133 questions, greedy/no-thinking/max_tokens=32)
and GPQA Diamond (198 questions,
thinking/xhigh, 8192 total prompt+output tokens). GPQA has 98 length-limited
responses and 97 unfinished thinking spans; unfinished thinking scores zero.
A matched vLLM whole-model reference is still in progress; no reference score is
available yet. A separate CPU/CUDA preprocessing control used max_tokens=64 and
had identical predictions on all 133 BLINK questions. See the validation report
for exact budgets and scoring.

| Hardware | Precision | Prefill / TTFT (ms) | Decode (tok/s) | BLINK multi-view val | GPQA Diamond (thinking) |
|---|---|---:|---:|---:|---:|
| Jetson AGX Thor | NVFP4/FP8 | 447.3 | 13.07 | 42.86% (57/133) | 48.48% (96/198) |

Community references (different protocols): [NVIDIA's model
card](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/blob/482ca0f3832238542f8f5295dde86b5f22711d80/README.md#evaluation)
reports GPQA Diamond **88.01%** for NVFP4, with 262144-token context and up to 65536 output tokens.
For the same 133 BLINK validation IDs, our recount of the authors' saved predictions gives [GPT-4o
59.40%
(79/133)](https://github.com/zeyofu/BLINK_Benchmark/blob/529b0ba055416dea5df79d594e7f62a910d8a308/eval/saved_outputs/GPT4o/Multi-view_Reasoning.json)
and [Qwen-VL-Max 51.88%
(69/133)](https://github.com/zeyofu/BLINK_Benchmark/blob/529b0ba055416dea5df79d594e7f62a910d8a308/eval/saved_outputs/QwenVLMax/Multi-view_Reasoning.json).
Those cross-model results use different generation/answer-extraction settings; none is a matched
runtime comparison or an overall BLINK score.

```bash
cargo run -p apxinf-model --features cuda --release --example qwen38_bench -- \
    <path-to-Qwen3.8-27B-NVFP4> --prompt-len 2048 --max-new 128 --warmups 2 --repeats 10 \
    --tuning-path ./devlocal/qwen38-bench/recipes
```


### Qwen-Drive

Direct planning, BF16, batch 1, 10 flow steps and 12 input frames. Latency covers
the end-to-end request from resident decoded images to the host trajectory.

| Hardware | Precision | Latency | Throughput | PDM |
|---|---|---:|---:|---:|
| Jetson AGX Thor SM110 | BF16 | 482.60 ms | 2.07 Hz | 85.6786 |

[Test setup, reproduction steps and accuracy results](doc/qwen-drive-benchmark.md).


### SmolVLA

Two views, 512x512 NHWC `uint8`, batch 1.

| Hardware | Precision | Latency | Throughput |
|---|---|---:|---:|
| Jetson AGX Thor | BF16 | 29.7 ms | 33.7 Hz |
| Jetson AGX Orin | BF16 | 67.4 ms | 14.8 Hz |
| Jetson Xavier NX | FP16 | 312.38 ms | 3.2 Hz |
| RTX 4090 | BF16 | 13.47 ms | 74.2 Hz |


### X-VLA

Two views, 224x224 NHWC `uint8`, batch 1, `X-VLA-Libero` checkpoint. Latency is
steady-state CUDA-graph replay P50 over 30 samples after 10 warm-ups (3 runs);
the cold first inference, including eager warm-up and graph capture, is 482 ms.
The Python surface always selects `PreferGraph`. Reproduce with
`scripts/bench_xvla.py`; parity method and limits in [doc/xvla.md](doc/xvla.md).

These numbers were measured before the port moved from the removed legacy CUDA
runtime to `apxinf-cuda-new`; they are pending re-measurement.

| Hardware | Precision | Latency | Throughput |
|---|---|---:|---:|
| RTX 4090 | BF16 | 39.95 ms | 25.0 Hz |


### Qwen3-TTS

The native CUDA runtime synthesizes 24 kHz mono speech with Qwen3-TTS
1.7B Base from reference audio, its transcript and target text. See
[Qwen3-TTS Base](doc/qwen3-tts.md) for the Rust and Python APIs and benchmark procedure.


## Port a new model with an agent

`skills/model-port-workflow` drives the whole sequence.
Start with the [documentation index](doc/README.md) and
[current module responsibilities](doc/model-layer-architecture.md#current-module-names-and-responsibilities).
New VLA code separates Model forward computation, ModelRunner execution ownership,
and weights; reuse the existing native binding and policy registries. The
[integration guide](doc/adding-a-new-model.md#registration-and-public-integration)
identifies current contracts and family-specific option limits.

Install it once, from the repository root:

```bash
# Claude Code
mkdir -p .claude/skills && ln -s ../../skills/model-port-workflow .claude/skills/

# Codex
mkdir -p ~/.agents/skills && ln -s "$(pwd)/skills/model-port-workflow" ~/.agents/skills/
```

Then invoke it with the model, the target, and the acceptance bar:

```
/model-port-workflow port GR00T N1.7 from <path-to-reference-implementation> to
ApxInf, Jetson Thor, BF16, parity against the reference within 1e-2
```

It works from the same guides a human would follow:
- [porting workflow](doc/porting-workflow.md),
- [adding a new model](doc/adding-a-new-model.md),
- [model-layer architecture](doc/model-layer-architecture.md),
- [adding new kernels](doc/adding-new-kernels.md).

## Build ApxInf

```bash
git clone <repo-url> && cd ApxInf
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
CARGO_TARGET_DIR=target/wheel maturin build --release --features cuda --auditwheel skip -m crates/apxinf-py/Cargo.toml
pip install --force-reinstall target/wheel/wheels/apxinf_py-*.whl
pip install -e "python/apxinf[serving]"
```

Activate a venv or conda env before installing. The `serving` extra adds msgpack/websockets.

`--features cuda` is a Cargo feature, not a CUDA installation: it compiles the
CUDA backend into the binding for GPU inference. WallOSS requires CUDA.
PI0.5 also supports an eager [FP32 CPU reference](doc/pi05-cpu-reference.md):
build with `openblas` on Linux or macOS, then select `device="cpu"`
and `model_variant="fp32_reference"`.

The build queries the visible GPU for its compute capability and compiles the
kernels for exactly that architecture, so build on the machine you deploy to;
cross-compiling fails unless `APXINF_CUDA_ARCH` names the target (`sm_87` Orin,
`sm_101` Thor-U, `sm_110` Thor).

Confirm the binding imports and reaches the GPU:

```bash
python -c 'import apxinf_py; print(apxinf_py.__version__)'
python scripts/bench_pi05.py --random-weights --model-variant bf16 --layer l1 --samples 5
```

Needs a Linux host with an NVIDIA driver and a CUDA toolkit plus a stable Rust
toolchain. If `nvcc --version` or `cargo --version` fails, set them up first:

- [NVIDIA build environment](#nvidia-build-environment)
- [Rust toolchain](#rust-toolchain)


## Using ApxInf from Python

Three public layers, each wrapping the one before. Pick the outermost one that
still leaves you the control you need.

### L1 — native ModelRunner

You own resize, tokenization, noise, and unnormalization; the model takes
already-resized frames and returns a **normalized-domain** chunk.

```python
from apxinf import ModelRunner

model_runner = ModelRunner.load("pi05", "<path-to-model>/model.safetensors", model_variant="bf16")

# rgb: uint8 [views, H, W, 3] at model_runner.image_size; tokens: uint32; noise: float32
actions = model_runner.infer_rgb(rgb, "nhwc", token_ids, noise)   # (H, action_dim)
model_runner.action_horizon, model_runner.num_views, model_runner.image_size
```

### L2 — policy

Adds the pre/post pipelines and reads the checkpoint's tokenizer and
`norm_stats`, so it takes a raw observation dict and returns deployable actions
— the [Run a policy](#run-a-policy-through-python-api) snippet. Beyond that call
it exposes the serving contract, the pipelines, and the layer boundary:

```python
policy = AutoPolicy.from_pretrained(
    "<path-to-model>",
    model_variant="bf16",
    action_dim=None,        # default: infer the model's full vector from checkpoint weights
)

policy.metadata             # model_type, action_horizon, image_keys, state_key, ...

result = policy.infer(observation)
result["normalized_actions"]  # what L1 returned, before trim + unnormalize
```

The pipelines are ordered named steps — `image_stack -> tokenize` in, `trim ->
unnormalize` out — and every mutation returns a new one, so a custom step drops
in as a value: `policy.input_pipeline.replace("tokenize", MyTokenizeStep())`.
See [the frontend README](python/apxinf/README.md).

### L3 — websocket server

Wraps an L2 policy in the OpenPI wire protocol. See
[OpenPI-compatible serving](#openpi-compatible-serving).

## OpenPI-compatible serving

The server speaks OpenPI's websocket protocol, so an existing `openpi-client`
robot stack connects without a code change — swap the endpoint and keep the
observation dict you already send.

```python
from apxinf import AutoPolicy
from apxinf.serving import WebsocketPolicyServer

policy = AutoPolicy.from_pretrained(
    "<path-to-model>",
    model_variant="bf16",
    image_keys=("observation/image", "observation/wrist_image"),
    state_key="observation/state",
)
WebsocketPolicyServer(policy, "0.0.0.0", 8000).serve_forever()
```

`image_keys=` / `state_key=` / `prompt_key=` say what your client sends. Omit
`image_keys` and the policy falls back to the model's own view-slot names
(`base_0_rgb`, ...), published as `apxinf.CANONICAL_IMAGE_KEYS` — a fallback,
not a contract. `state_key` has no fallback at all, because the two failures are
not alike: a wrong camera key raises on the first inference, a wrong state key is
silent, so a policy that reads state refuses to be built without one.

The server keeps the checkpoint's native action width unless the user supplies
`--action-dim`. It publishes the resolved wire contract in connect-time metadata
so the client can assert it rather than guess.


## Precisions

`--model-variant` selects the PI0.5 implementation; the serving command is otherwise
unchanged.

```bash
python scripts/pi05_openpi_websocket_server.py \
  --model-dir <path-to-model> --model-variant bf16 --port 8000 \
  --image-keys observation/image,observation/wrist_image \
  --state-key observation/state
```

```python
policy = AutoPolicy.from_pretrained("<path-to-model>", model_variant="bf16")
```

| Precision | Where | Needs |
|---|---|---|
| `bf16` | every supported device; the default | the checkpoint alone |
| `fp8_static` | Thor only, where it is the fastest path — Orin has no FP8 Tensor Cores | per-tensor activation scales |
| `int8_dynamic` | W8A8, optimized for Orin (SM87) and Ada (SM89) | the checkpoint alone |

### FP8 calibration

Pass the calibration generated for the deployment data explicitly; when omitted,
ApxInf falls back to `<path-to-model>/calibration.json`:

```bash
python scripts/pi05_openpi_websocket_server.py \
  --model-dir <path-to-model> --model-variant fp8_static \
  --image-keys observation/image,observation/wrist_image \
  --state-key observation/state \
  --calibration <path-to-calibration.json> \
  --port 8000
```

```python
policy = AutoPolicy.from_pretrained(
    "<path-to-model>",
    model_variant="fp8_static",
    calibration="<path-to-calibration.json>",
)
```

If the checkpoint does not contain `calibration.json`, generate one from
representative Observations — a JSONL manifest, a directory of Observation NPZ
files captured wherever the environment already lives, or the native LIBERO10
simulator driven in this process:

```bash
python3 scripts/calibrate_pi05.py --model-dir <path-to-model> \
  --manifest <path-to-observations.jsonl>

python3 scripts/calibrate_pi05.py --model-dir <path-to-model> \
  --input-dir <path-to-observations>

python3 scripts/calibrate_pi05.py --model-dir <path-to-model> \
  --libero-suite libero_10
```

The NPZ form makes the calibration input a reviewable artifact rather than a side
effect of a rollout; `--libero-suite` drives MuJoCo here and needs the same
dependencies as [LIBERO evaluation](#libero-evaluation).

See [PI0.5 FP8 calibration](doc/pi05-fp8-calibration.md) for the Observation
format, native LIBERO sampling, and output options.


## LIBERO evaluation

Linux: [Get the checkpoint](#get-the-checkpoint), [Run](#run), and [Options](#options) below.
Native Windows: [Native Windows](#native-windows); details in [Windows + CUDA, LIBERO closed loop](doc/windows-cuda.md#libero-closed-loop).

### Get the checkpoint

The published accuracy is `pi05_libero_base`, π0.5 fine-tuned on LIBERO — an
arbitrary π0.5 checkpoint might not reproduce it.

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download lerobot/pi05_libero_base --local-dir <path-to-model>
curl -fL https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json \
  -o <path-to-model>/norm_stats.json
```

The `lerobot/pi05_libero_base` checkpoint lost its normalization statistics
during repository updates. To reproduce the officially reported performance,
download OpenPI's LIBERO `norm_stats.json` separately as shown above and pass it
explicitly with `--norm-stats`.

### Run

The rollout needs LIBERO and MuJoCo:

```bash
python -c 'from libero.libero import benchmark'
```

If that fails, install
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) from source
(`pip install -r requirements.txt && pip install -e .`, then `export
MUJOCO_GL=egl`, or `osmesa` if the machine has no EGL). Its `requirements.txt`
brings MuJoCo through robosuite and pins `numpy==1.22.4`, which predates Python
3.11 and so builds from source on a newer interpreter; `--no-deps` skips it.

`--backend websocket` additionally needs `openpi-client`, from an
[openpi](https://github.com/Physical-Intelligence/openpi) checkout
(`pip install -e packages/openpi-client`).

`scripts/eval_libero.py` builds the policy in-process — no server involved:

```bash
python scripts/eval_libero.py --backend in-process --model-dir <path-to-model> \
  --norm-stats <path-to-model>/norm_stats.json \
  --precision bf16 --action-horizon 10 \
  --suite libero_10 --tasks all --trials-per-task 50 \
  --results-jsonl <out-dir>/results.jsonl --summary-json <out-dir>/summary.json
```

That is the published protocol: all 10 LIBERO-10 tasks x 50 episodes at seed 7
(the default), 500 episodes in total.

### Options

- `--suite` picks the task suite, `--tasks` a comma list within it, and
  `--trials-per-task` the episode count; a smoke run is
  `--tasks 0 --trials-per-task 1`.
- The model flags — `--model-type`, `--norm-stats`, `--action-horizon`, `--action-dim`,
  `--discrete-state`, FP8 `--calibration` — belong to `--backend in-process`
  alone.
- `--backend websocket --host <h> --port <p>` evaluates a running
  [server](#openpi-compatible-serving) instead, on this machine or another. The
  model flags belong to the server there, and `--precision` only asserts what
  the server reports, so a mismatch fails at connect instead of skewing a run.
  Pass `--norm-stats <path-to-model>/norm_stats.json` to
  `scripts/pi05_openpi_websocket_server.py` when serving this checkpoint.
- `--image-keys` / `--state-key` override the LIBERO wire keys. Both backends
  read them, so an in-process and a websocket run stay comparable.
- Runs are resumable: completed task/trial rows in the JSONL ledger are skipped,
  and the summary reports success rate alongside per-segment latency.

### Native Windows

On native Windows the closed loop is:

1. `scripts\build-win.ps1 -Wheel -Libero` — build `apxinf_py` and install the pinned simulator
2. Download the checkpoint and `norm_stats.json` (same files as **Get the checkpoint**)
3. `scripts\run-libero-win.ps1 -ModelDir <path-to-model>` — wraps `eval_libero.py --backend in-process` with `MUJOCO_GL=glfw`

Full prerequisites, flags, and troubleshooting: [Windows + CUDA, LIBERO closed loop](doc/windows-cuda.md#libero-closed-loop).


## π0-FAST

π0-FAST is a **token** VLA: instead of a continuous flow-matching head it
autoregresses FAST discrete action tokens, and the policy layer detokenizes them
(BPE then an orthonormal DCT) before unnormalizing. L1 therefore has its own
entry point — the raw tokens — and L2 turns them into actions:

```python
from apxinf import AutoPolicy

policy = AutoPolicy.from_pretrained(
    "<path-to-model>", model_variant="bf16", state_key="observation/state",
)

# L1: raw FAST action tokens, uint32 [max_action_tokens]
tokens = policy.model.infer_action_tokens_rgb(rgb, "nhwc", token_ids)

# L2: tokens -> detokenized, unnormalized actions
result = policy.infer(observation)        # observation: 2 cameras + state + prompt
result["action_tokens"]                   # the ids behind result["actions"]
result["normalized_actions"]              # before unnormalization
```

At L1 the runtime embeds exactly the ids it is handed, so `token_ids` must end
with the PaliGemma BOS that triggers decoding — LeRobot concatenates it after the
prompt before prefill, and `Pi0FastPolicy` appends it for you. Without that
trailing BOS the model continues the prompt text (a caption) instead of emitting
the `Action: …|` stream.

The prompt is assembled from the task and the *discretized* state, so the state
is required and its width is a checkpoint property — `policy.metadata["state_dim"]`
(8 for LIBERO's `eef_pos + eef_axis_angle + gripper_qpos`). The two tokenizers are
read from the assets the checkpoint names (`text_tokenizer_name`,
`action_tokenizer_name`) and resolved offline: pass a local path with
`tokenizer_path`/`fast_tokenizer_path`, or set `APXINF_PALIGEMMA_TOKENIZER` /
`APXINF_FAST_TOKENIZER`, or let the local Hugging Face cache answer.

### Run

```bash
# the native binding then the frontend, as in "Build ApxInf" - no extra of its own
pip install --force-reinstall target/wheel/wheels/apxinf_py-*.whl
pip install -e python/apxinf
huggingface-cli download lerobot/pi0fast-libero-v044 --local-dir <path-to-model>

python scripts/eval_libero.py --backend in-process --model-dir <path-to-model> \
  --precision bf16 \
  --suite libero_10 --tasks all --trials-per-task 50 \
  --results-jsonl <out-dir>/results.jsonl --summary-json <out-dir>/summary.json
```

Unlike PI0.5 this checkpoint carries its own normalization statistics, so
`--norm-stats` is neither needed nor accepted (its use is an error, not a silent
no-op).

## Benchmark

`scripts/bench_pi05.py` times the concentric serving shells so a regression can
be attributed to the engine, the processors, or the transport.

```bash
python scripts/bench_pi05.py --model-dir <path-to-model> --model-variant bf16 --layer l1,l2
```

- `--layer` selects any subset of `l1` (bare model), `l2` (full policy), `l3`
  (websocket round trip). L3 attaches to a running server and needs no local
  weights.
- `--model-dir` runs a real checkpoint at its native horizon; `--random-weights`
  runs the engine with no checkpoint on disk, and the shape knobs (`--views`,
  `--image-size`, `--action-horizon`, `--num-flow-steps`, `--token-count`)
  select the synthetic workload.
- `--calibration` is FP8-only and synthetic-only; a checkpoint reads
  `calibration.json` from its own directory.
- `--action-horizon` also applies to a PI0.5 checkpoint — the horizon is a sequence
  length, not a weight dimension — which is what makes a real checkpoint
  comparable to a synthetic run.
- `--warmup` / `--samples` set the sampling protocol (default 10 and 30);
  `--out` writes the report as JSON.

The command above supports PI0.5 and WallOSS through `AutoPolicy` checkpoint
selection. `l1` measures `ModelRunner.infer_rgb`; `l2` measures `policy.infer`,
including preprocessing and postprocessing. These are benchmark labels, not
separate inference APIs. Both policies expose `prepare_rgb_inputs` so the
benchmark uses their normal preprocessing, including WallOSS grids and masks.
The legacy `l0` patch diagnostic remains PI0.5-only.

Use `--model-variant bf16` for either model, or `--model-variant fp8_dynamic`
for WallOSS dynamic FP8. All built-in policy loaders use `model_variant`;
unsupported variants fail explicitly. Its specialized shape/stage benchmark is
`scripts/bench_walloss.py --model-dir <path> --model-variant bf16`.
Other families' maintained benchmark commands are linked in their model docs;
registration alone does not guarantee compatibility with this script's
synthetic observation or measurement layers.

For one-step evaluation, please refer to `doc/run_warmstart_with_onestep.md`


## NVIDIA build environment

A complete CUDA toolkit is required: `nvcc`, CUDA headers and runtime, cuBLAS
and cuBLASLt development libraries, and NVTX (`libnvToolsExt` on Jetson,
`libnvtx3interop` on desktop CUDA). Also a C/C++ compiler, linker, `ar`, Git,
`pkg-config`, and Python 3. The CUDA kernels, CUTLASS, and FlashAttention
sources are vendored — no external checkout needed.

Install the driver and toolkit through the JetPack, DRIVE OS, or CUDA
distribution for the machine, then check `nvcc --version`. If CUDA does not live
at `/usr/local/cuda`, point `CUDA_PATH` at it.

| Device | Architecture | Validated toolkit |
|---|---:|---:|
| Jetson AGX Thor | `sm_110` | CUDA 13.0 |
| Thor-U | `sm_101` | CUDA 12.8 |
| Jetson AGX Orin | `sm_87` | CUDA 12.6, 13.2 |
| RTX 4090 | `sm_89` | CUDA 12.8 |


## Rust toolchain

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
rustup default stable
```

Built with Rust 1.95 and 1.96; no minimum supported version is declared.

## Acknowledgement

> [!TIP]
> <img src="https://media.githubusercontent.com/media/apxinf/apxinf.brand/refs/heads/main/vendor/drobotics/logo.png" alt="D-Robotics logo" width="128px" />
>
> We sincerely thank **D-Robotics** for its support and collaboration during the adaptation of APXInf-robo to the RDK S600. We look forward to jointly exploring further opportunities for efficient on-device AI deployment and applications at scale.
The development of APXInf has been inspired by, and benefits from, the ideas and tooling of the broader open-source community.
In particular, we would like to thank the teams and contributors behind
[FasterTransformer](https://github.com/NVIDIA/FasterTransformer),
[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM),
[llama.cpp](https://github.com/ggml-org/llama.cpp),
[FlashAttention](https://github.com/Dao-AILab/flash-attention),
[FlashRT](https://github.com/flashrt-project/FlashRT/tree/main),
[vLLM](https://github.com/vllm-project/vllm),
[sgLang](https://github.com/sgl-project/sglang),
and if we have inadvertently missed your project or contribution,
please open an issue or a pull request so we can properly credit you.


## License

Apache 2.0. Vendored third-party components retain their own licenses.


## Community


Scan the QR Code to join our Wechat Group

<div align="left">
  <img src="https://media.githubusercontent.com/media/apxinf/apxinf.brand/refs/heads/main/wechat.jpg" alt="wechat-group" width="256"/>
  <img src="https://media.githubusercontent.com/media/apxinf/apxinf.brand/refs/heads/main/qrcode.xhs.jpg" alt="xhs-account" width="256"/>
</div>
