# X-VLA (CUDA port)

X-VLA is a cross-embodiment VLA: a FLORENCE-2 vision-language stack with a
soft-prompted, domain-aware action transformer. This port lives in
`crates/apxinf-model/src/cuda_xvla/` as a backend-native CUDA port per the
[module rule](model-layer-architecture.md#where-backend-native-model-code-lives):
it talks to cuda-new through `crate::accelerator` and allocates through
`ops`, imports no other model module, and registers under the key `xvla-cuda`
(the checkpoint `config.json` declares `model_type: "xvla"`, which resolves
through the device suffix).

## Input contract

`AutoPolicy.from_pretrained("<path-to-X-VLA-Libero>")` with an observation dict:

- `image0`, `image1` — RGB camera views, `uint8`, any size (the processor
  resizes to the checkpoint's square size, bicubic, as the reference does);
  one to three views, missing trailing views are zero-padded
- `proprio` — `float32` vector, zero-padded to the checkpoint's proprio dim
- `language_instruction` — the task prompt (BART tokenization with explicit
  BOS/EOS and fixed-length padding)

Returns `result["actions"]`, shape `(action_horizon, action_dim)` `(30, 20)`
for the LIBERO checkpoint, unnormalized.

## Operators

BF16 end to end (vision tower, language stack, action head). The port adds two
kernels to cuda-new, in the `conv` family:

- `ops::conv::im2col` — patch-embedding taps, `(c * kh + ky) * kw + kx` order
- `ops::conv::depthwise_conv2d` — the DaViT channel-wise convolutions

Everything else is composed from operators cuda-new already owns: RGB
normalization and patchification through `ops::preprocess`, erf-GELU through
`ops::pointwise::gelu_exact`, the unmasked row softmax of channel attention
through `ops::attention::softmax`, window attention through one batched
`ops::attention` call, the gripper postprocess through
`PointwiseActivation::Sigmoid`, and the flow's action packing through
`concat_columns` (the reference's gripper-column zeroing is folded into the
encoder weight rows at load time). CPU-reference parity tests live in
`crates/apxinf-cuda-new/tests/conv_ops.rs`.

## Parity

Validated stage by stage against the checkpoint's own reference implementation
(`modeling_xvla.py`, shipped inside `X-VLA-Libero`) running fp32 on CUDA. Both
sides see the same raw frames, instruction, proprioception and initial noise, so
the only difference is the implementation. `scripts/xvla_reference_parity.py`
runs the comparison end to end; `scripts/xvla_oracle_dump.py` writes the stage
dumps that the `#[ignore]`d GPU harnesses read.

| Stage | Tolerance | Measured | |
|---|---|---|---|
| Vision tower (BF16 vs fp32) | max-abs 0.06, cosine > 0.9999 | max-abs 0.0488, cosine 0.99994 | pass |
| Language/VLM features | max-abs 0.3, cosine > 0.9999 | max-abs 0.2085, cosine 0.99994 | pass |
| Auxiliary view stream | max-abs 0.02 | max-abs 0.0084, cosine 0.999999 | pass |
| Runtime with CUDA graphs | max-abs 0.02 | max-abs 0.0131, cosine 0.99991 | pass |
| End-to-end pipeline (strict) | max-abs 0.01 | max-abs 0.0131, cosine 0.99991 | misses by 0.003 |
| Raw flow steps (before postprocess) | max-abs 0.01 | max-abs ~0.20, cosine 0.99999 | see below |

Measured on Jetson Thor (sm_110, CUDA 13.2), one observation case, two views.

The bottom two rows are precision floors, not defects, and cosine is the honest
signal for them:

- The raw-flow error sits entirely in the two gripper logits, which the ee6d
  action space stores unnormalized at magnitude ≈22.7. One BF16 rounding step at
  that magnitude is 0.125, so ≈0.20 is about 1.6 ulps; every other column is
  within 0.013. The postprocess applies a sigmoid to exactly those columns, which
  is why the returned action differs there by ~1e-10.
- The strict 0.01 end-to-end gate dates from the legacy runtime. The action head
  contributes ~0.013 on its own even when fed the reference's own VLM features,
  so the residual is BF16 accumulation over 24 blocks rather than the vision
  tower, which clears its own gate at 0.0488 of 0.06.

The harnesses are `#[ignore]`d GPU tests driven by `XVLA_VISION_CASE`,
`XVLA_VLM_CASE`, `XVLA_ACTION_CASE`, `XVLA_RUNTIME_CASE` and `XVLA_CKPT_DIR`
(defaults to `~/refs/checkpoints/X-VLA-Libero`).

## Measurements

Jetson Thor (sm_110, CUDA 13.2), batch 1, two views 224x224, `X-VLA-Libero`,
`python scripts/bench_xvla.py --warmup 10 --samples 30 --runs 3`:

- Steady-state (CUDA-graph replay) P50 **107.03 ms** (9.3 Hz); P95 107.4 ms;
  30 samples after 10 warm-ups, 3 runs: 107.01 / 107.03 / 107.23 ms
- Cold first inference (eager warm-up and three graph captures): 968 ms; model
  load 6.0 s

The 39.95 ms P50 and 482 ms cold figures previously recorded here were measured
on the removed legacy CUDA runtime on an RTX 4090 and are not comparable to the
numbers above.

The Python surface always selects `PreferGraph`. Each stage — vision tower,
language stack and the ten-step flow loop — is prepared and captured against its
own `ExecutionSession`, so a replay is three graph launches. The fixed device
buffers are refreshed before every replay, and nothing allocates or copies from
the host inside a capture.

## Limits

- Accuracy in a simulator (LIBERO-style rollouts) is not measured here; the
  acceptance bar is tensor parity against the fp32 oracle.
- Single embodiment domain per request (the checkpoint's domain-aware
  projections are selected by `embodiment_id`).
- Fixed-view contract (no variable image grids); at most three camera views.
