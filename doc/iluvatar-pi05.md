# PI0.5 on Iluvatar CoreX

The `iluvatar` Cargo feature enables single-device, batch-one BF16 inference
through `AutoModel`, Python `ModelRunner` and `AutoPolicy`. The tested target
is a 32 GiB BI-V150 on Linux with COREX 5.1.0 (`ivcore11`). Other model
families, FP8, INT8 and CUDA tuning files are unsupported on this path.

## Rust source compatibility

The public `Device` enum includes `Iluvatar(usize)` in every build, even when
the `iluvatar` feature is off. Downstream exhaustive matches must add a
`Device::Iluvatar(id)` arm and either dispatch to Iluvatar or return the
existing unsupported-device error. The feature controls runtime support; calls
to `AutoModel`, Python `ModelRunner` and `AutoPolicy` are unchanged.

## Build from a checkout

Use the CoreX SDK's `clang++`, a recent stable Rust toolchain, CMake, Python
and the [frontend dependencies](../python/apxinf/pyproject.toml). Set
`COREX_PATH` if the SDK is not installed under `/usr/local/corex`. The offload
architecture defaults to `ivcore11` and can be overridden with
`APXINF_ILUVATAR_ARCH`.

```bash
export COREX_PATH=${COREX_PATH:-/usr/local/corex}
export PATH="$COREX_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$COREX_PATH/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$PWD/devlocal/iluvatar-pi05/target"
cargo build --locked --release -p apxinf-py --features iluvatar,extension-module
ln -sfn "$CARGO_TARGET_DIR/release/libapxinf_py.so" "$PWD/devlocal/iluvatar-pi05/apxinf_py.so"
export PYTHONPATH="$PWD/devlocal/iluvatar-pi05:$PWD/python/apxinf:${PYTHONPATH:-}"
```

If the SDK is absent the crate builds a stub, and device creation reports the
missing runtime. Installing the SDK under the watched `COREX_PATH` triggers a
rebuild. Confirm card visibility and idle GPUs with `ixsmi` before setting
`CUDA_VISIBLE_DEVICES`.

## Run

Set `CKPT` to a PI0.5 checkpoint directory. The snippet below passes a fixed
initial latent for reproducible output and returns raw model actions. Use
`AutoPolicy.from_pretrained` with the matching SentencePiece tokenizer and
normalization statistics for robot-space actions.

```python
import os
import numpy as np
from apxinf import ModelRunner

model = ModelRunner.load("pi05", os.environ["CKPT"], device="iluvatar:0",
                         model_variant="bf16", num_views=2,
                         action_horizon=10, num_flow_steps=10)
rgb = np.zeros((2, 224, 224, 3), dtype=np.uint8)
tokens = np.array([2, 42, 1], dtype=np.uint32)
noise = np.random.default_rng(7).standard_normal((10, 32)).astype(np.float32)
actions = model.infer_rgb(rgb, "nhwc", tokens, noise)
assert actions.shape == (10, 32) and np.isfinite(actions).all()
```

### Layered latency benchmark

```bash
# Checkpoint-free synthetic floor (2 views, H=10, T=10)
python3 scripts/bench_pi05.py --device iluvatar:0 --model-variant bf16 \
  --layer l0,l1 --views 2 --token-count 10 --warmup 3 --samples 15

# Checkpoint L0/L1/L2 breakdown
APXINF_TOKENIZER="$TOKENIZER" python3 scripts/bench_pi05.py \
  --device iluvatar:0 --model-dir "$CKPT" --model-variant bf16 \
  --layer l0,l1,l2 --warmup 3 --samples 15
```

Measured on an idle BI-V150 (COREX 5.1.0, `ivcore11`, BF16 with CUDA Graph
replay and `cuinfer` FMHA):

- Synthetic 2 views, `H=10`, `T=10`: `L0_model` 73.87 ms p50, `L1_rust` 73.34 ms p50 (std 0.05 ms).
- Full 3B `pi05_base`, 3 views, `H=50`, `T=10`: `L0_model` 96.26 ms p50, `L1_rust` 97.87 ms p50, `L2_python_api` 100.89 ms p50 (15.1x faster than the 1463.80 ms portable attention path, with cosine 0.99987250 and max_abs 0.015625 between the two paths).

## Execution and checks

The [runner](../crates/apxinf-model/src/iluvatar_pi05/runner.rs) binds RGB
images or patches, token IDs and initial noise before execution. When noise is
omitted, the host Philox generator supplies it at the request boundary. Image
encoding, prefix KV caching and all denoising steps run on one stream inside a
captured graph by default; a shape change replaces the implicit plan. Callers
can select `ExecutionPolicy::Eager` or `ExecutionPolicy::RequireGraph`.

The [device crate](../crates/apxinf-iluvatar/) uses COREX cuBLAS (`cublasGemmEx`
with `CUDA_R_32F` accumulation) for BF16 linear projections. When `ixinfer.h`
and `libcuinfer.so` are present at build time, dense non-causal vision
attention (16 heads of width 72) and 8-to-1 multi-query attention (width 256)
dispatch to `cuinferFmhaFwdFp16UnpadEQLenFuncV2` using a persistent
`cuinferHandle_t` per context, including inside graph capture. Set
`APXINF_ILUVATAR_ATTENTION=apxinf` before the first attention launch (the setting
is cached once per process) to force the portable BF16 attention kernel for
debugging or A/B verification; the portable kernel also handles non-dense
layouts and small test geometries such as the tiny PyTorch fixture.

```bash
bash crates/apxinf-iluvatar/tests/sdk_rebuild.sh
cargo test --locked -p apxinf-iluvatar --lib
cargo test --locked --release -p apxinf-model --features iluvatar --lib iluvatar_pi05
cargo test --locked --release -p apxinf-model --features iluvatar \
  --test iluvatar_pi05 -- --ignored --nocapture
```

On BI-V150, `iluvatar_pi05` checks eager output, graph capture and graph replay
with rebound inputs against the tracked PyTorch FP32 fixture (`T=3` cosine
0.99999787, max_abs 0.004917; `T=2` cosine 0.99999700, max_abs 0.004259).

## Full-checkpoint reference gate

To run the pinned CPU FP32 vs BF16 eager/graph gate on BI-V150, build the
integration test with `--features iluvatar,openblas` (without `cuda` or `maca`)
and pass a run-local manifest via `APXINF_PI05_GATE_ARGS`, following the same
procedure as [the MACA reference gate](maca-pi05.md#full-checkpoint-reference-on-c550)
with `iluvatar:0` as the expected device.

Measured on BI-V150 (COREX 5.1.0, `ivcore11`) against the CPU FP32 OpenBLAS
reference on the pinned `pi05_gpu` two-view `H=50` inputs with the 3B
`pi05_base` checkpoint (`eager_vs_graph` max_abs `0.0` and
`repeat_bitwise_equal = true` in every case):

| Attention path | Case | Cosine vs CPU FP32 | Relative L2 | Max abs |
| --- | --- | --- | --- | --- |
| `cuinfer` FMHA (default) | `gradient-t10-normal-noise` | `0.99982986` | `0.026994` | `0.010404` |
| `cuinfer` FMHA (default) | `gradient-t21-normal-noise` | `0.99993751` | `0.020139` | `0.009639` |
| Portable BF16 (`APXINF_ILUVATAR_ATTENTION=apxinf`) | `gradient-t10-normal-noise` | `0.99991019` | `0.015689` | `0.004773` |
| Portable BF16 (`APXINF_ILUVATAR_ATTENTION=apxinf`) | `gradient-t21-normal-noise` | `0.99996154` | `0.008815` | `0.003537` |
