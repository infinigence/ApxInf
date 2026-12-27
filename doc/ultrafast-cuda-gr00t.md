# UltraFast GR00T N1.7 on RTX 4090

The optional `ultrafast` Cargo feature adds the [UltraFast Embodied
`4090_best`](https://github.com/ultrafast-embodied/ultrafast-embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34/VLA/GR00T-N1.7/RTX-4090)
implementation for LIBERO-10. It uses ApxInf's existing CUDA device backend.
A converted pack selects `ultrafast_cuda_gr00t` through `AutoPolicy` and
`AutoModel`. An ordinary [GR00T checkpoint](gr00t-n1.7.md) keeps its existing
processor, precision choices and loader.

| Contract | Supported configuration |
| --- | --- |
| Target | Linux x86-64, CUDA SM89, batch 1. Tested on RTX 4090 |
| Checkpoint | GR00T-N1.7-LIBERO, `libero_10`, `libero_sim` category 2 |
| Model variant | `auto` or `4090_best`. BF16 vision, mostly INT8 language and conditioning, FP8 denoiser projections |
| Observation | Two raw RGB uint8 arrays `[256,256,3]`, eight raw state values, one instruction |
| Output | Decoded float32 actions `[16,7]` after four flow steps. No warm start |
| Execution | `require-graph` by default, `prefer-graph` with eager fallback, or `eager` |

## Build and convert

Run from the repository root. The tested toolchain used Rust 1.96, Python 3.12,
the CUDA 12.8 toolkit and Triton 3.5.0. Point `CUDA_HOME` at the toolkit and
make its runtime libraries available to the loader. Triton is a build-time
compiler. Release builds omit Triton source line tables to keep the images independent
of the checkout path. The Rust extension embeds SM89 cubins and uses the CUDA driver,
CUDA runtime and cuBLASLt at inference time.

```bash
export OUT="$PWD/devlocal/ultrafast-4090"
mkdir -p "$OUT/wheels"
export CUDA_PATH="$CUDA_HOME"
export APXINF_CUDA_ARCH=sm_89
export PYO3_PYTHON="$(command -v python)"
export APXINF_TRITON_PYTHON="$PYO3_PYTHON"
python -m pip install maturin triton==3.5.0
maturin build --release --locked --features ultrafast --auditwheel skip \
    -m crates/apxinf-py/Cargo.toml -i "$PYO3_PYTHON" --out "$OUT/wheels"
python -m pip install "$OUT"/wheels/apxinf_py-*.whl ./python/apxinf
```

Use local snapshots of [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO)
and [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).
The former needs the SafeTensors index and shards, config and LIBERO processor
assets. The latter supplies `config.json` and `tokenizer.json`. The converter
uses Python 3.11+, NumPy, SafeTensors and a CUDA build of PyTorch on SM89
(tested with torch 2.9.0+cu128). Use the pinned UltraFast tree for the two
calibration files, the held frames and the independent published measurements.
The converter verifies the calibration hashes and stages a new directory.

```bash
export UF=/path/to/ultrafast-embodied/VLA/GR00T-N1.7
export CHECKPOINT=/path/to/GR00T-N1.7-LIBERO/libero_10
export COSMOS=/path/to/Cosmos-Reason2-2B
export PACK="$OUT/libero10-sm89"
python scripts/convert_ultrafast_gr00t.py \
    --checkpoint "$CHECKPOINT" --cosmos "$COSMOS" \
    --calibration "$UF/RTX-4090/config/calibration" --output "$PACK"
```

The pack contains `config.json`, `model.safetensors` and `tokenizer.json`.
Keep these files together. The loader checks file hashes and the complete
format-1 tensor name, dtype and shape contract. Weights and calibration data
remain external. Inference needs only the pack, the two ApxInf packages and
their runtime dependencies. It does not import PyTorch, Triton, Transformers,
Isaac-GR00T or an UltraFast checkout.

## Run one observation

```python
import os
from pathlib import Path

import numpy as np
from apxinf import AutoPolicy

frame = Path(os.environ["UF"]) / "RTX-4090/config/held_frames/t00_i07_q00.npz"
with np.load(frame, allow_pickle=False) as data:
    obs = {
        "observation/image": data["images"][0],
        "observation/wrist_image": data["images"][1],
        "observation/state": data["state"],
        "prompt": data["prompt"].item(),
    }

policy = AutoPolicy.from_pretrained(
    os.environ["PACK"], device="cuda:0", execution="require-graph", seed=80504
)
try:
    result = policy.infer(obs)
    assert result["actions"].shape == (16, 7)
    repeat = policy.infer(obs, noise=result["noise"])
    np.testing.assert_array_equal(repeat["actions"], result["actions"])
    print(policy.model_runner.execution_mode, result["timing"])
finally:
    policy.close()
```

State order is end-effector XYZ, axis-angle vector and two gripper joint
positions. Supply policy-oriented images. The LIBERO evaluator rotates both
simulator views and converts the gripper action to simulator convention.
The policy lowercases the instruction and removes punctuation before tokenizing.
The two-view template contributes 137 tokens. Instructions outside 1–23 tokens
are rejected. `noise_mode="stream"` advances a seeded NumPy generator.
`noise_mode="fixed"` repeats the first draw. Passing `noise=` overrides either
mode for one call without advancing the generator. Float32 `[40,132]` and
`[1,40,132]` inputs are rounded to BF16. The returned `noise` contains the
rounded values in a float32 `[1,40,132]` array.

## Validate and measure

The following command checks input digests and compares each decoded action
chunk with the public reference. Each frame must pass max absolute error
≤ 0.10, RMSE ≤ 0.025 and relative L2 ≤ 0.05. PyTorch reproduces the public
CPU BF16 control noise with seed 20261212. The timed calls use the policy's
stream, with resident host observations and decoded host actions. The timer
excludes file I/O, loading and graph preparation. P50 and P95 use nearest
rank across all timed calls. Each frame records a digest of its source file
and the decoded control action. The benchmark rejects unexpected execution
modes, including a graph fallback during timing.

```bash
export FRAMES="$UF/RTX-4090/config/held_frames"
export REF="$UF/docs/results/4090/measurements.json"
python scripts/bench_ultrafast_gr00t.py --model-dir "$PACK" --frames "$FRAMES" \
    --reference "$REF" --execution require-graph --warmup 10 --rounds 100 \
    --out "$OUT/graph.json"
python scripts/bench_ultrafast_gr00t.py --model-dir "$PACK" --frames "$FRAMES" \
    --reference "$REF" --execution eager --rounds 0 --out "$OUT/eager.json"
```

Omit `--reference` to run the repeatability and timing checks without PyTorch.
That path uses the same seeded float32 NumPy control for all 20 frames.
For a standard in-process simulator smoke test, install the usual LIBERO
dependencies and run the shared evaluator. Its default noise stream differs
from the fixed control used for the published UltraFast rollout.

```bash
python scripts/eval_libero.py --backend in-process --precision mixed \
    --model-dir "$PACK" --suite libero_10 --tasks 0 --trials-per-task 1 \
    --seed 20261212 --max-attempts 1 --max-steps 520 --replan-steps 8 \
    --results-jsonl "$OUT/trials.jsonl" --summary-json "$OUT/summary.json"
```

**Optional GEMM tuning**

The two BF16 state projections and the first language down projection use
the existing cuda-new GEMM operator. A single sequence length has three
GEMM shapes. Additional lengths reuse the two state recipes and add one
down-projection shape each.
To tune missing recipes, pass `tactics=directory, autotune=True` to
`AutoPolicy.from_pretrained` or add `--tactics "$OUT/recipes" --autotune`
to the benchmark. A fresh process can use the same directory without
`--autotune`. Missing recipes use the provider default in that mode.
UltraFast attention and the remaining specialized kernels use their fixed
launch configurations. The runtime never tunes them during graph replay.

## Implementation and tests

The [CUDA catalog](../crates/apxinf-cuda-new/cuda-operator.md#fixed-sm89-signatures)
maps binding names to semantic IDs. The optional
`apxinf_cuda_new::ultrafast` module checks shapes, strides, devices, access
modes and alignment. A versioned C ABI guards the compiled registry and
embedded image. The native adapter owns module and cuBLASLt handles.
See [kernel provenance and changes](../crates/apxinf-cuda-new/native/kernels/ultrafast/VENDOR.md).

The port imports safe CUDA APIs through `backend.rs`. Shared `add_into`
consumes the last use of a vision or text residual, and the merger uses
`pointwise` with `GeluExact`. Format 1 still includes the exact GELU table.
The loader verifies the original schema and checksum but skips uploading
this unused table. GEMM consumes the state weights in KN order and the
language weight in NK order without a transpose.

The remaining fixed signatures preserve the source's rounding, packing,
intermediate outputs and SM89 launch characteristics. In particular, the
biased cuBLASLt projections require bias before conversion and a 1 MiB
workspace limit. The staged decoder rounds the dot product first. The
affine step normalization uses a single BF16 fused multiply-add. Reference
tests include a rounding boundary where an extra conversion changes the
FP8 output. Ordinary dense operations remain accessible through the shared
CUDA interfaces.

The standalone [Rust port](../crates/apxinf-model/src/ultrafast_cuda_gr00t)
owns pack validation and upload in `weights.rs`, forward order in `model/`
and request binding, workspace measurement, sampling and graph lifetime in
`model_runner/`. Each prepared shape executes preprocessing, 24 vision blocks,
16 language blocks, four conditioning blocks, four passes through 32 denoising
blocks, and action decode in a single graph. Each vision block releases
its temporary buffers before the next residual update. Only the image and
text KV buffers from the backbone and conditioning stages are kept for
denoising. The same workspace can serve both stages.

Each request uploads both RGB views together. The runtime packs the state,
token IDs and optional BF16 noise for a second transfer into disjoint views
of one allocation. It checks the rounded noise for overflow before upload.
With device sampling, the generator writes the noise view directly.
`clear_prepared` drops implicitly cached plans.
Explicit plans keep their resources alive. A borrowed device action can be
overwritten on the next run of its plan. `infer_host_f32` returns an owned
copy.

```bash
python -m pytest -q python/apxinf/tests/test_ultrafast_cuda_gr00t.py
bash crates/apxinf-cuda-new/test-new.sh test --release --locked \
    -p apxinf-cuda-new --lib operator_doc
bash crates/apxinf-cuda-new/test-new.sh test --release --locked \
    -p apxinf-cuda-new --features ultrafast --lib operator_doc
bash crates/apxinf-cuda-new/test-new.sh test --release --locked \
    -p apxinf-cuda-new --features ultrafast --test public_ops ultrafast
bash crates/apxinf-cuda-new/test-new.sh test --release --locked \
    -p apxinf-cuda-new --features ultrafast --lib ultrafast -- --test-threads=1
APXINF_ULTRAFAST_PACK="$PACK" cargo test --release --locked \
    -p apxinf-model --features ultrafast --lib ultrafast_cuda_gr00t \
    -- --include-ignored --test-threads=1
```

The checked-in CPU PyTorch fixture covers all 64 fixed signatures. To exercise
all 682 specializations in eager and graph modes, generate an extended fixture
in a new file and run the opt-in test. This step needs PyTorch and no model
assets. The catalog test also runs in a default build without Triton.

```bash
TESTS=crates/apxinf-cuda-new/src/ops/tests/precision
python "$TESTS/ultrafast_reference.py" --all-shapes "$OUT/all-shapes"
APXINF_ULTRAFAST_ALL_SHAPES="$OUT/all-shapes" \
    bash crates/apxinf-cuda-new/test-new.sh test --release --locked \
    -p apxinf-cuda-new --features ultrafast --lib all_compiled_shapes_match_torch \
    -- --ignored --test-threads=1
```

To intentionally regenerate the smaller fixture after changing an operator,
run `python "$TESTS/generate_torch_l3_fixtures.py" --ultrafast` and inspect the
diff. Keep expected values independent of accelerator outputs.

For an optional bitwise comparison with externally captured source tensors,
set `APXINF_ULTRAFAST_CASES` to a directory containing a `cases` text file.
Each line has `case_id Op rows exact`, with names and dimensions from
`Op::spec`. Store each input as a dense little-endian `case_id-binding`
file and each expected write as `case_id-binding.out` in physical layout.
Run the CUDA test command above with the filter `ops::ultrafast::tests::reference_cases`
and `--ignored`. It checks eager execution, graph replay, read-only inputs
and guard bytes. These external captures are optional and are separate from
the independently generated PyTorch fixtures.
