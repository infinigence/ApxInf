# PI0.5 on MetaX MXMACA

The `maca` Cargo feature enables single-device, batch-one BF16 inference through
`AutoModel`, Python `ModelRunner` and `AutoPolicy`. The tested target is a 64 GiB
C550 on Linux with MXMACA 3.10.2.6. Other families, FP8, INT8 and CUDA tuning
files are unsupported on this path.

## Rust source compatibility

The public `Device` enum now includes `Maca(usize)` in every build, even
when the `maca` feature is off. Downstream exhaustive matches must add a
`Device::Maca(id)` arm. Dispatch to MACA if supported or return the existing
unsupported-device error. The feature controls runtime support. Calls to
`AutoModel`, Python `ModelRunner` and `AutoPolicy` are unchanged.

## Build from a checkout

Use the SDK's `mxcc`, a recent stable Rust toolchain, CMake, Python and the
[frontend dependencies](../python/apxinf/pyproject.toml). The following commands
keep the extension in a checkout-local directory. Set `MACA_PATH` if the SDK
is elsewhere. The target architecture defaults to `native` and can be set
with `APXINF_MACA_ARCH`.

```bash
export MACA_PATH=${MACA_PATH:-/opt/maca}
export PATH="$MACA_PATH/mxgpu_llvm/bin:$MACA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$PWD/devlocal/maca-pi05/target"
cargo build --locked --release -p apxinf-py --features maca,extension-module
ln -sfn "$CARGO_TARGET_DIR/release/libapxinf_py.so" "$PWD/devlocal/maca-pi05/apxinf_py.so"
export PYTHONPATH="$PWD/devlocal/maca-pi05:$PWD/python/apxinf:${PYTHONPATH:-}"
```

If the SDK is absent the crate builds a stub. Device creation then reports
the missing runtime. Installing the SDK under the same `MACA_PATH` triggers
a rebuild. Confirm the card is visible with `mx-smi`.

## Run

Set `CKPT` to a PI0.5 checkpoint directory. This example supplies a fixed
initial latent to make repeated inferences comparable. It returns raw model
actions. Use `AutoPolicy.from_pretrained` with the matching tokenizer and
normalization statistics for robot-space actions.

```python
import os
import numpy as np
from apxinf import ModelRunner

model = ModelRunner.load("pi05", os.environ["CKPT"], device="maca:0",
                         model_variant="bf16", num_views=2,
                         action_horizon=10, num_flow_steps=10)
rgb = np.zeros((2, 224, 224, 3), dtype=np.uint8)
tokens = np.array([2, 42, 1], dtype=np.uint32)
noise = np.random.default_rng(7).standard_normal((10, 32)).astype(np.float32)
actions = model.infer_rgb(rgb, "nhwc", tokens, noise)
assert actions.shape == (10, 32) and np.isfinite(actions).all()
```

## LIBERO with the published ApxInf checkpoint

Use [the checkpoint and statistics from the README](../README.md#get-the-checkpoint).
Set `CKPT` to the `lerobot/pi05_libero_base` directory and `TOKENIZER` to the
PaliGemma SentencePiece file. Pass the OpenPI statistics explicitly so the
LeRobot processor configuration cannot silently select identity normalization.
For the OpenPI LIBERO rollout, set the prediction horizon to 10 and replan
after 5 actions. Denoising takes 10 flow steps. The LeRobot release config
lists `chunk_size=50` (predictions), `n_action_steps=10` (actions taken from
the queue) and `num_inference_steps=10` (denoising steps). The frozen
numerical check below uses all 50 predictions.

```bash
python scripts/bench_pi05.py --device maca:0 --model-dir "$CKPT" \
  --model-variant bf16 --layer l0,l1,l2 --action-horizon 10 --action-dim 7 \
  --tokenizer "$TOKENIZER" --norm-stats "$CKPT/norm_stats.json"

# Requires LIBERO and MuJoCo. Use a fresh output directory for each protocol.
out=$(mktemp -d "$PWD/devlocal/maca-pi05/libero.XXXXXX")
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python scripts/eval_libero.py \
  --backend in-process --device maca:0 --model-dir "$CKPT" --precision bf16 \
  --tokenizer "$TOKENIZER" --norm-stats "$CKPT/norm_stats.json" \
  --num-views 2 --action-horizon 10 --action-dim 7 --replan-steps 5 \
  --suite libero_10 --tasks all --trials-per-task 1 --seed 7 \
  --results-jsonl "$out/results.jsonl" --summary-json "$out/summary.json"
```

One episode per task checks the integration. Use 50 episodes per task in
one process for the README evaluation. Keep results from different weights,
flow-step counts and sampling sequences separate.

## Execution and checks

The [runner](../crates/apxinf-model/src/maca_pi05/runner.rs) binds images or
patches, token IDs and initial noise before replay. If noise is omitted, the
CPU Philox generator supplies it at this boundary. Image encoding, prefix KV
and all flow steps run on one MACA stream. A shape change replaces the
implicit plan. Rust callers can request `ExecutionPolicy::RequireGraph` to
make a capture failure explicit. Copy results to the host before reusing
the same prepared output storage.

The [device crate](../crates/apxinf-maca/) uses mcBLAS for BF16 matrix
multiplication with FP32 accumulation. When the SDK includes mcFlashAttn,
the C API handles dense non-causal vision attention (16 heads of width 72)
and 8-to-1 multi-query attention (width 256). The prefix reads only valid
KV rows. Each action query sees the prefix plus the entire action chunk.
The generic MACA kernel covers the small reference model, other layouts
and shapes exceeding the stream's 16,384-entry log-sum-exp buffer.

MXMACA's mcFlashInfer activation kernel handles aligned packed GeGLU
projections. The C550 uses the elementwise kernel for 10 x 4096 action
projections because a single block per row underutilizes the card at this
size. The native normalization kernel handles ordinary and adaptive RMSNorm,
including the BF16 rounding of residuals before normalization. The extension
builds against the SDK with `mxcc`. Python inference needs neither PyTorch
nor the Python FlashInfer package.

```bash
bash crates/apxinf-maca/tests/sdk_rebuild.sh
cargo test --locked -p apxinf-maca --lib
cargo test --locked --release -p apxinf-model --features maca --lib maca_pi05
cargo test --locked --release -p apxinf-model --features maca \
  --test maca_pi05 -- --ignored --nocapture
APXINF_PI05_CHECKPOINT="$CKPT" APXINF_PI05_DEVICE=maca:0 APXINF_PI05_MODEL_VARIANT=bf16 \
  python -m pytest -q -rs crates/apxinf-py/tests/test_smoke_pi05.py
```

Check that the Python tests actually ran. The hardware test compares a tiny
checkpoint with independent PyTorch outputs and exercises repeated graph
replay with changed inputs. The SDK rebuild check uses a temporary Cargo
target and a compiler probe. It can also run on Linux without a device.

## Full-checkpoint reference on C550

Run from the repository root with the SDK environment above, Python 3,
multithreaded OpenBLAS and `CKPT` set to the published directory. The
[fixed requests](../crates/apxinf-model/tests/fixtures/pi05_gpu/) have two
views, 10 or 21 text tokens, identical provided noise across execution modes,
50 predicted actions and 10 flow steps. The Rust test checks the weight and
image hashes, computes CPU FP32 actions, then runs BF16 eager, a required
graph and another replay. Use the MACA-only GPU build below. The Thor/Orin
wrapper selects CUDA and supplies CUDA recipes.

The C550 limits below come from a pre-refactor run on MXMACA 3.10.2.6.
Across both inputs the lowest cosine was 0.99984576, the largest relative
L2 was 0.01764237 and the largest absolute error was 0.02918204. For each
of the three outputs require cosine ≥ 0.9998, relative L2 ≤ 0.02 and maximum
absolute error ≤ 0.03125 against CPU FP32. Eager and graph must have zero
maximum difference and consecutive graph outputs must match bit for bit.
Only the run-local manifest adds these limits. The tracked inputs and CUDA
acceptance policy are unchanged.

```bash
set -euo pipefail
: "${CKPT:?set CKPT to the lerobot/pi05_libero_base directory}"
mkdir -p devlocal/maca-pi05
run=$(mktemp -d "$PWD/devlocal/maca-pi05/reference.XXXXXXXX")
fixtures=crates/apxinf-model/tests/fixtures/pi05_gpu
python3 "$fixtures/materialize.py" --output "$run/inputs"
cmp "$fixtures/manifest.json" "$run/inputs/manifest.json"
python3 - "$run/inputs" <<'PY'
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = json.loads((path / "manifest.json").read_text())
manifest["limits"]["bf16"] = dict(min_cosine=0.9998, max_relative_l2=0.02,
                                  max_abs=0.03125, eager_graph_max_abs=0.0)
(path / "c550.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
export APXINF_PI05_GATE_ARGS
APXINF_PI05_GATE_ARGS=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' \
  "$CKPT/model.safetensors" "$run/inputs/c550.json" bf16 "$run/report.json")
cargo test --locked --release -p apxinf-model --features maca,openblas \
  --test pi05_reference_gate -- --ignored --exact full_checkpoint_reference --nocapture
python3 - "$run/report.json" <<'PY'
import json, sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
print(sys.argv[1], report["device"], report["limits"])
for case in report["cases"]:
    print(case["name"], "accepted", case["accepted"], "stable", case["repeat_bitwise_equal"])
    for key in ("eager_vs_cpu", "graph_vs_cpu", "repeat_vs_cpu", "eager_vs_graph"):
        print(key, case[key])
if report["device"] != "maca:0" or report["passed"] is not True:
    sys.exit("C550 check failed")
print("C550 PASS")
PY
```

A successful run prints `C550 PASS`. Inspect `$run/report.json` for the
per-case verdicts and `$run/report.json.cpu.json` for the CPU actions.
`input_sha256` identifies the checkpoint and requests independently of
limits. With `--measure` the verdict is null.
