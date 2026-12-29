# PI0.5 on Hygon BW

Select `dcu:0` and build with `--features dcu`. With the standard DTK
build, PI0.5 uses BF16 matrix instructions for attention. Set
`APXINF_DCU_DAS_ROOT` at build time to use OpenDAS Flash Attention.

The [device crate](../crates/apxinf-dcu) owns DTK and the kernels.
[`dcu_pi05`](../crates/apxinf-model/src/dcu_pi05) loads the checkpoint,
prepares BF16 weights and runs the vision, prefix and action blocks.
`AutoModel` routes `pi05` and `pi05-dcu` on `Device::Dcu` to this module.
Both `auto` and `bf16` select BF16. The `dcu` feature builds independently
of `hip`. Rust callers matching every `Device` variant need a `Dcu(_)` arm
even if they leave the feature disabled.

## Build

Run from the ApxInf root on a Hygon BW (`gfx936`, wave64) host. The
following commands use DTK 26.04. The DCU build passes `DTK_PATH`
(default `/opt/dtk`) directly to the compiler so that a separate
`ROCM_PATH` cannot redirect it to an AMD installation.

```sh
export DTK_PATH=/opt/dtk
source "$DTK_PATH/env.sh"
```

For the standard build, skip to [Tests and inference](#tests-and-inference).
To add [OpenDAS](https://developer.sourcefind.cn/codes/OpenDAS/flash-attention),
generate its HIP headers once. The generator uses CMake, Python 3,
`hipify-perl` and Ninja or Make. The public CUTLASS mirror supplies the
submodule at the revision below.

```sh
export APXINF_DCU_DAS_ROOT="$PWD/devlocal/hygon-pi05/flash-attention"
src=https://developer.sourcefind.cn/codes/OpenDAS
git clone --no-recurse-submodules "$src/flash-attention.git" "$APXINF_DCU_DAS_ROOT"
git -C "$APXINF_DCU_DAS_ROOT" checkout --detach c38623ee0a2c4e37fc0a1e0b483d079190de1505
git clone -b feature/16x64-mmac-aicc "$src/cutlass_3.2.1.git" "$APXINF_DCU_DAS_ROOT/csrc/cutlass"
git -C "$APXINF_DCU_DAS_ROOT/csrc/cutlass" checkout --detach 8d3894084fe186442a6411b9df33d0f7f3eddb88
(cd "$APXINF_DCU_DAS_ROOT" && ROCM_PATH="$DTK_PATH" MHA_GPU_ARCHS=gfx936 MHA_CODEGEN_ONLY=1 bash compile.sh)
```

Keep `APXINF_DCU_DAS_ROOT` exported for Cargo and maturin. The build
instantiates two forward kernels directly from the generated headers.
Inference needs no PyTorch, Python attention package or separate OpenDAS
shared library. When distributing binaries with these kernels, include the
OpenDAS `LICENSE` and CUTLASS `LICENSE.txt` notices.

## Tests and inference

```sh
cargo test --release -p apxinf-dcu -- --test-threads=1
cargo test --release -p apxinf-model --features dcu --lib dcu_pi05:: -- --ignored
cargo tree -p apxinf-model --no-default-features --features dcu
```

The runner uploads current images or patches, token IDs and noise on each
call. Its prepared plan owns the buffers and captures RGB conversion,
vision, the language prefix and all denoising steps in one graph. A new
input shape replaces the cached plan. `--execution graph` requires capture
to succeed. `auto` permits eager execution if capture fails and the stream
is still healthy.

| `APXINF_DCU_ATTENTION` | Selection on BW |
| --- | --- |
| `auto` (default) | OpenDAS when built and eligible, then DTK MMA, then the portable kernel |
| `dtk` | Skip OpenDAS and use DTK MMA on supported shapes |
| `apxinf` | Force the portable kernel for diagnostics |

Set this variable before starting the process. OpenDAS handles unmasked
vision attention (16 heads of width 72) and prefix/action attention
(8 query heads sharing one KV head of width 256). Both use 64 × 64 tiles.
The vision kernel bounds its 96-wide tile to the 72 valid columns. The
prefix cache reserves rows for future actions, so the kernel receives
the valid key count and physical batch stride separately. DTK MMA also
supports other head counts at those widths. Masked attention uses the
portable kernel.

## Reproduce the fixed-input comparison

Set `MODEL_DIR` to the unpacked `lerobot/pi05_libero_base` checkpoint.
The [tracked fixture](../crates/apxinf-model/tests/fixtures/pi05_gpu)
pins the F32 SafeTensors SHA-256, two 224 × 224 images, token IDs and
noise. The run below takes the first ten action rows from the 21-token
case. It uses NumPy and system OpenBLAS to prepare inputs and run ApxInf's
CPU FP32 reference. The comparison used ten OpenBLAS threads. Use a fresh
output directory for each run.

```sh
export RUN="$PWD/devlocal/hygon-pi05/check-h10-t21"
python3 crates/apxinf-model/tests/fixtures/pi05_gpu/materialize.py --output "$RUN"
python3 - <<'PY'
import json, os, pathlib, numpy as np
r = pathlib.Path(os.environ["RUN"])
m = json.loads((r / "manifest.json").read_text())
c, = [x for x in m["cases"] if len(x["token_ids"]) == 21]
m.update(action_horizon=10, cases=[c])
c["latent"] = c["latent"][:10 * 32]
(r / "case.json").write_text(json.dumps(m))
np.array(c["token_ids"], "<u4").tofile(r / "tokens")
u = np.array(c["latent"], "<f4").view("<u4")
# Round the input noise to nearest BF16, ties to even.
((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2").tofile(r / "noise")
PY

export APXINF_PI05_GATE_ARGS=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' \
  "$MODEL_DIR/model.safetensors" "$RUN/case.json" cpu "$RUN/cpu.json")
OPENBLAS_NUM_THREADS=10 cargo test --release -p apxinf-model --features openblas \
  --test pi05_reference_gate -- --ignored --exact full_checkpoint_reference
python3 - <<'PY'
import json, os, pathlib
r = pathlib.Path(os.environ["RUN"])
row, = json.loads((r / "cpu.json").read_text())["cases"]
(r / "reference.json").write_text(json.dumps({"raw_actions": row["actions"]}))
PY
```

Use the OpenDAS build for both comparisons below. With the standard
build, `auto` and `dtk` both select DTK MMA on these inputs. The loop
measures one pair. Save each pair separately when repeating it.

```sh
for provider in auto dtk; do
  for mode in graph eager; do
    APXINF_DCU_ATTENTION="$provider" cargo run --release -p apxinf-model \
      --features dcu --example pi05_dcu_bench -- "$MODEL_DIR" --views 2 \
      --action-horizon 10 --token-count 21 --execution "$mode" --iterations 30 \
      --images-u8 "$RUN/gradient.rgb" --token-ids-u32le "$RUN/tokens" \
      --noise-bf16-u16le "$RUN/noise" --reference "$RUN/reference.json" \
      > "$RUN/$provider-$mode.json"
  done
done
```

The benchmark requires cosine similarity ≥ 0.999 and relative L2 ≤ 5%
when given a reference. It checks every timed action against the first
one and reports the SHA-256 of the final FP32 action bytes. Graph and
eager hashes should agree within a provider. A forward pass issues 224
attention calls (27 vision, 17 prefix and 10 × 18 action). The last
prefix layer only fills the KV cache. Warmup and capture therefore
issue 448 host dispatches, all under `das` in the OpenDAS run or `dtk`
in the standard run. Replaying the recorded graph adds no host dispatches.

## LIBERO-10

Build the binding in the Linux Python environment used for
[`eval_libero.py`](../scripts/eval_libero.py). The simulator uses PyTorch
to read its initial states. I used [LIBERO at `8f1084e`](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01),
MuJoCo 3.2.3 and robosuite 1.4.1. Set `TOKENIZER` to the PaliGemma
tokenizer and use the matching normalization statistics.

```sh
cargo build --release -p apxinf-py --features dcu,extension-module
cp "${CARGO_TARGET_DIR:-target}/release/libapxinf_py.so" "$RUN/apxinf_py.so"
export PYTHONPATH="$RUN:$PWD/python/apxinf:$PWD:${PYTHONPATH:-}"
for provider in auto dtk; do
  out="$RUN/libero-$provider"
  mkdir "$out"
  APXINF_DCU_ATTENTION="$provider" python3 scripts/eval_libero.py \
    --backend in-process --device dcu:0 --precision bf16 --model-dir "$MODEL_DIR" \
    --norm-stats "$MODEL_DIR/norm_stats.json" --tokenizer "$TOKENIZER" \
    --action-horizon 10 --num-views 2 --action-dim 7 --suite libero_10 \
    --tasks all --trials-per-task 50 --seed 7 --replan-steps 5 --max-steps 520 \
    --results-jsonl "$out/results.jsonl" --summary-json "$out/summary.json"
done
```

## Results on one 64 GB BW

For the 21-token case above I ran five pairs of graph benchmarks,
alternating which provider went first. Each process timed 30 calls.
The graph rows show the median of the five P50s and the median of the
five P95s. The eager rows use one run each. Timing starts before input
binding and ends after device synchronization, excluding checkpoint
loading, graph preparation, the first call and action readback.

| Attention | Execution | P50 | P95 | Relative L2 vs. CPU FP32 |
| --- | --- | ---: | ---: | ---: |
| DTK MMA | Eager | 52.56 ms | 52.76 ms | 3.77% |
| OpenDAS | Eager | 46.08 ms | 46.32 ms | 2.34% |
| DTK MMA | Graph | 51.39 ms | 51.48 ms | 3.77% |
| OpenDAS | Graph | 42.48 ms | 42.59 ms | 2.34% |

OpenDAS reduced graph latency by 17.3% comparing the two median P50s.
Across pairs the reduction ranged from 13.6% to 18.2%.

| Graph pair | First provider | DTK MMA P50 | OpenDAS P50 |
| --- | --- | ---: | ---: |
| 1 | OpenDAS | 49.98 ms | 43.16 ms |
| 2 | DTK MMA | 51.39 ms | 42.27 ms |
| 3 | OpenDAS | 51.82 ms | 42.41 ms |
| 4 | DTK MMA | 51.01 ms | 42.48 ms |
| 5 | OpenDAS | 51.54 ms | 42.98 ms |

Forcing `APXINF_DCU_ATTENTION=apxinf` on this input took 135.12 ms at
P50 and exceeded the BF16 limit at 6.25% relative L2. This reproduces
the portable control before the split. All attention calls for the
tested PI0.5 shapes use DTK MMA or OpenDAS under automatic selection.

For each provider, eager execution and graph replay produced identical
FP32 action bytes.
I also compared the Python `infer_rgb` outputs with the pre-split
[implementation](https://github.com/Yuanming-Wang/ApxInf/commit/944561a504f11e02ab7a059aeb96f95ea3c7e3ae).
Both matched their earlier outputs on the four fixed inputs (10 or 21
tokens, 10 or 50 actions) and the first observation from each LIBERO-10
task.

On the ten observations, the largest relative L2 error against CPU FP32
was 0.75% with DTK MMA and 1.13% with OpenDAS. The median of the ten
per-observation `infer_rgb` P50s fell from 49.85 ms to 41.66 ms. These
Python timings include action readback, with 10 warmups and 30 samples
per observation. The individual reductions ranged from 16.3% to 16.7%.

### LIBERO-10 rollouts

I ran all 50 initial states for each of the ten tasks with each provider.
Both runs used seed 7, ten settling steps, a 520-step action limit and
five actions per replan. All 1,000 episodes finished on the first attempt.

| Attention | Successes | Replans | Mean model time per replan |
| --- | ---: | ---: | ---: |
| DTK MMA | 466/500 (93.2%) | 27,571 | 50.31 ms |
| OpenDAS | 460/500 (92.0%) | 27,671 | 42.22 ms |

The mean is total model time divided by the number of replans. It excludes
rendering and action execution. OpenDAS reduced this time by 16.1%.

| Successes out of 50 by task ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DTK MMA | 47 | 49 | 48 | 50 | 49 | 49 | 48 | 49 | 29 | 48 |
| OpenDAS | 48 | 50 | 48 | 49 | 47 | 49 | 49 | 50 | 24 | 46 |

Task 8 asks the robot to put both moka pots on the stove. Both runs
succeeded on 14 initial states, DTK MMA alone on 15 and OpenDAS alone on
10. Both timed out on the remaining 11. The policy draws noise at each
replan from a stream seeded once per run. By the start of task 8, DTK MMA
had made 20,151 replans and OpenDAS 20,082, so the two runs reached the same
initial states with different noise.

To check the backend split, I matched episodes by task and trial ID against
the previous run of the same provider. All 500 episodes for each provider
matched on success, action steps, replan count and the sum of absolute
values in the first action chunk.
