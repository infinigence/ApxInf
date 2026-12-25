# PI0.5 on AMD (HIP)

`crates/apxinf-model/src/hip_pi05/` is a second PI0.5 implementation, written
directly against `apxinf_hip::native` the way the CUDA one (`pi05/`) is written
against `apxinf-cuda-new`. It targets **gfx1151** (Radeon 8060S, Strix Halo) and
runs **BF16**, eager or captured. It follows the family's module layout:
`model/` (forward math), `model_runner/` (request validation, plan cache,
execution policy and graph capture), `weights/` (checkpoint mapping and the
device weight tree).

## Layout: a self-contained port

`hip_pi05` imports no other model module. It owns copies of everything above the
device as well as everything below it:

| File | Owns |
|---|---|
| `config.rs` | checkpoint `config.json` parsing (LeRobot/OpenPI aliases), defaults, validation |
| `math.rs` | the fixed flow-timestep sinusoidal embedding |
| `weights/host.rs` | SafeTensors reading, `[out, in]` → `[in, out]` transposes, Gemma `1 + w`, norm folding, synthetic weights |
| `weights/bf16.rs` | BF16 device weights, Q/K/V and gate/up packed into single GEMMs |
| `model/model.rs` | layer computations and stage methods |
| `model_runner/runner.rs` | `VlaRuntime` surface and the implicit plan cache |
| `model_runner/prepare.rs` | the prepared plan: fixed inputs, arena, warmup and graph capture |
| `load.rs` | loader |

The copies are deliberate: a change made for the CUDA implementation (its FP8
schedule, say) cannot alter HIP's results, and the reverse. Agreement between
the two comes from passing the same accuracy fixtures, not from shared code, and
`verification/checks/model_family_boundaries.sh` enforces that neither imports the
other. Frontend overrides arrive in `LoadOptions::config`, typed as
`pi05::Pi05Config` (Python passes view/horizon overrides through it); `AutoModel`
converts that into `hip_pi05::Config` before calling the port, so the conversion
lives outside both families.

The layers follow `pi05/model/blocks/bf16.rs` operator for operator, with the
same rounding points, so the two can be compared stage by stage. Differences
that do not change a value:

- Per-step modulation depends only on the fixed time schedule and is computed
  once at load, not every inference.
- Language layers write K/V straight into the prefix cache (which reserves the
  action rows), instead of copying them into it.
- Activations come from one `HipArena` per prepared plan, reset each run, so
  every run uses the same addresses. Inputs live in fixed buffers and nothing
  synchronizes mid-run — the preconditions graph capture will rely on.

`apxinf_hip::native` holds the operators (GEMM via hipBLAS; the norms and fused
residual norms, GeGLU, Euler step, gathers, QKV split with RoPE into a cache,
and non-causal attention). Each is tested against an F32 host reference at
pi05's shapes in `crates/apxinf-hip/tests/native.rs`.

Attention runs on Composable Kernel's flash-attention, vendored in
`crates/apxinf-hip/kernels/ck/`: CK forward for vision and the prefix (whose 8
query heads share one KV head and are folded into one head of 8x the rows), and
CK split-KV with 4 key splits for the action expert's 10 queries over the
prefix. `native::attention_kernel` makes that choice from the device architecture and
the geometry: the vendored CK dispatchers resolve on `gfx115*` only (split-KV on
`gfx11*`), so every other architecture, and any head dim CK does not cover, runs
apxinf's own kernel — which also remains the test reference. A CK call that
still finds no instance falls back to that kernel at run time instead of
failing. CK rounds
the attention probabilities to BF16 before the value product; apxinf's kernel
keeps them in F32.

## Use it

Every user path dispatches on the device: `AutoModel::load_model` routes
`pi05` with `Device::Hip` to `hip_pi05::load`. Model variant `auto` or `bf16`
is accepted; anything else is an error.

```sh
# Rust bench on fixture inputs (accuracy gate + eager latency + optional stage dump)
cargo run --release -p apxinf-model --features hip --example pi05_hip_bench -- \
  <checkpoint>/model.safetensors --views 2 --action-horizon 10 --token-count 10 \
  --images-u8 <fixtures>/task_08_first_replan-v2.nhwc-u8.raw \
  --token-ids-u32le <fixtures>/task_08_first_replan.tokens.u32le \
  --noise-bf16-u16le <fixtures>/task_08_first_replan-v2.noise-bf16.raw \
  --reference <fixtures>/task_08_first_replan-v2.reference.json \
  [--dump-stages <dir>]

# Python: build the extension with HIP, then device="hip:0" everywhere
cd crates/apxinf-py && maturin develop --release --features hip,extension-module
python scripts/eval_libero.py --backend in-process --device hip:0 --precision bf16 \
  --model-dir <checkpoint> --norm-stats <checkpoint>/norm_stats.json --action-horizon 10 ...
```

A FlashVLA checkpoint loads unchanged — its `config.json` says
`type: pi05-flashvla` and sets `num_buffer_slots` — and `AutoPolicy` routes it
to `Pi05FlashVlaPolicy`. `eval_libero.py` resets the streaming buffer at every
episode boundary:

```sh
python scripts/eval_libero.py --backend in-process --device hip:0 --precision bf16 \
  --model-dir <flashvla-checkpoint> --action-horizon 10 ...
```

An ordinary (non-streaming) pi05 checkpoint can run RLinf-style approximate
RTC guidance. It adds no backward pass: each flow step pulls the Euler iterate
toward the previous chunk's unexecuted suffix with a hard/soft mask and a
clipped guidance scale. `scripts/eval_libero.py` implements the RLinf async
scheduler in both deterministic and real-async modes:

```sh
# deterministic emulated delay (d = 3 steps)
python scripts/eval_libero.py --backend in-process --device hip:0 --precision bf16 \
  --model-dir <pi05-checkpoint> --norm-stats <checkpoint>/norm_stats.json \
  --action-horizon 10 --rtc-mode emulated --rtc-delay 3 \
  --rtc-min-exec-horizon 2 --rtc-guidance-clip 1.0 --rtc-execution-horizon 10

# real asynchronous replanning at 20 Hz
python scripts/eval_libero.py --backend in-process --device hip:0 --precision bf16 \
  --model-dir <pi05-checkpoint> --norm-stats <checkpoint>/norm_stats.json \
  --action-horizon 10 --rtc-mode async --control-hz 20 \
  --rtc-min-exec-horizon 2 --rtc-initial-delay-steps 3 --rtc-guidance-clip 1.0 \
  --rtc-execution-horizon 10
```

Add `--rtc-no-guidance` to run the same schedule without guidance (ablation),
and `--video-dir <dir>` to record per-episode agent+wrist mp4s. RTC applies only
to the non-streaming flow loop: a FlashVLA/streaming checkpoint rejects guided
inference instead of silently ignoring it. `APXINF_PI05_RTC_PRELOAD=0` turns
off the eager RTC graph capture at model load (default on) and falls back to
capturing on the first guided call.

`maturin develop --uv` is needed in a `uv` venv (no pip). The tokenizer crate
builds `sentencepiece-sys` with cmake; `pip install cmake` into the venv if the
host has none. ROCm 7.2's device linker on Ubuntu 26.04 needs the libxml2
workaround in `crates/apxinf-hip/README.md`.

## Comparing against CUDA

`pi05_stage_dump` (CUDA, `--features cuda`) and `pi05_hip_bench --dump-stages`
write the same stages as `.npy`: patches, vision tokens, prefix, every language
layer's K and V, the state after the first flow step, and the final actions.

```sh
python scripts/compare_pi05_stages.py <cuda-dump> <hip-dump>
```

prints cosine / relative L2 / max abs per stage in pipeline order; the first
stage whose agreement drops is where two implementations diverge.

## Status (2026-10-27)

Fixtures: the cross-backend bundle (`cross-backend-accuracy-20260922`), 2 views,
H = 10, 10 flow steps. Gate: `doc/pi05-cuda-regression.md` BF16 — cosine >= 0.999,
relative L2 <= 0.05 against the bundle's `reference.json`.

| | vs reference: cosine / rel. L2 | eager latency P50 |
|---|---|---|
| HIP BF16, T=10 | 0.999991 / 0.0050 | 159 ms |
| HIP BF16, T=21 | 0.999991 / 0.0046 | 161 ms |
| HIP BF16, T=10, apxinf's own attention kernel (2026-10-21) | 0.999992 / 0.0042 | 265 ms |
| CUDA BF16 (Thor), T=10, same fixtures | 0.999994 / 0.0034 | — |

Against the CUDA stage dumps: patches bit-exact; every later stage >= 0.9994
(the worst is a language layer's V, 0.99947). That is slightly further from CUDA
than apxinf's own attention kernel was (0.99968): CK's BF16 rounding of the
probabilities does not match CUDA's attention any more closely. Repeat runs are
bit-identical.

Where the 159 ms goes (rocprofv3, one steady-state run): the GPU is busy 152 ms.
GEMMs take 132 ms of that — the language MLP 55 ms, the action expert's M = 10
GEMMs 58 ms at a third of memory bandwidth, vision 13 ms — and attention 7 ms.
Submitting the run's 2,310 launches takes the host 150 ms, nearly as long as the
GPU runs, so further GPU speed-ups need graph capture to show.

Python: `crates/apxinf-py/tests/test_smoke_pi05.py` passes on `hip:0` (7 tests).
LIBERO: in-process `eval_libero.py --device hip:0` runs through `AutoPolicy`.

## Full LIBERO-10 regression (2026-11-17)

The published protocol — all 10 LIBERO-10 tasks x 50 trials, seed 7,
H = 10, replan 5, max 520 steps, in-process `--device hip:0`, BF16 — after the
autotune + GeGLU vectorization + graph capture + folded attention campaign
(P50 ~132.7 ms on the same machine):

| | result |
|---|---|
| **Task success** | **474/500 (94.8%)** |
| Official `pi05_libero_base` reference | 92.4% |
| CUDA Thor BF16, same protocol (100-episode historical) | 93% |
| Model time per inference call | 149.2 ms mean (27,424 calls) |
| Technical errors | 0 (zero machine faults across the whole run) |

Per task (successes / 50): 48, 49, 49, 49, 47, 49, 50, 49, 37, 47. Task 8's
13 failures are all 520-step timeouts on the hardest kitchen scene, not
numerics divergence. Artifacts: `devlocal/pi05-hip/eval/libero10-full.{jsonl,json}`
(launcher `run_libero10_full.sh`; the checkpoint's `norm_stats.json` and
PaliGemma `paligemma_tokenizer.model` are not distributed with it and were
fetched from OpenPI / big_vision once by hand).

## Graph capture (2026-11-16)

A prepared plan under `PreferGraph`/`RequireGraph` warms up once eagerly (the
libraries' first-touch work must not be recorded) and then captures the forward
as one `HipGraph` launch — 2,311 nodes; input upload and `rgb_to_patches` stay
outside the graph. Acceptance is `tests/hip_pi05_graph.rs`: a `RequireGraph`
plan and an eager plan must agree bit for bit under the captured inputs *and*
changed ones, replays are counted, and the implicit `infer` path must report
`graph` and match. The bench interleaves graph and eager runs in the same
window and checks bit-identity.

Measured (same-process interleaved A/B): **no wall improvement** — graph P50
170.4 ms against eager 170.1. The "host-bound" premise behind capture is
falsified: the host's ~160 ms submission fully overlaps the GPU's ~160 ms busy
span, so the wall was GPU-span-bound all along, and replay's own node
scheduling replaces the 6.3 ms of device-side gaps it was meant to remove.
Capture pays once the busy span drops below host submission (the autotune
work below is the path there). The warmup also exposed and fixed a real
correctness hole: it read the `token_ids` buffer before any upload, and the
embedding kernel gathers `table[ids[i] * width]` unchecked, so the ids are
zeroed at allocation.

A machine-level caveat, not a code defect: this gfx1151 stack (amdgpu-dkms
6.16.6 on kernel 6.8.0-138, ROCm 7.1) intermittently drops the device under
dense kernel submission — kernel-mode page faults in runtime-internal memory,
MES queue failures, MODE2 resets, latching `status 719` into the process. The
pre-capture binary hits it too (~1 in 4 runs on a bad day); first-touch bursts
and graph replays raise the odds. `HIP_LAUNCH_BLOCKING=1` never faults and is
the escape hatch for acceptance runs; otherwise retry the run. Building the
dkms module for 6.8.0-149 fails (`pci_resize_resource` signature change), so
GRUB is pinned to 6.8.0-138 until the driver is updated.

## GEMM recipe autotune (2026-11-17)

`APXINF_HIP_GEMM_AUTOTUNE=1` measured every pi05 shape the GR00T-era recipe
missed — all of them, since the recipe held only GR00T shapes — and wrote the
winners back to `configs/tuning/amd/gfx1151/rocm7.1-hipblaslt100100/gemm.recipe`
(now 51 entries). The M = 10 action-expert projections and the M = 1
time-conditioning projections route to hipBLASLt with serialized tactics; the
language and vision GEMMs stay on hipBLAS, which already runs them at the
measured roof.

Same-window interleaved A/B (one binary; the only variable is the routing —
`APXINF_HIP_GEMM_PROVIDER=hipblas` forces the baseline):

| window | recipe P50 | forced-hipBLAS P50 | recovered |
|---|---|---|---|
| 1 | 138.1 ms | 166.9 ms | −28.8 ms |
| 2 | 141.5 ms | 172.5 ms | −31.0 ms |

168 → ~140 ms (−17%). The 2026-11-17 kernel trace puts all of it in the
action expert's M = 10 family: 58.1 → 31.6 ms of GPU time, now 79–86% of
memory bandwidth on `MT64x16` hipBLASLt tiles. (The M = 1 entries are the
time-conditioning projections, which run once at load, not per inference.)
Correctness against the
forced-hipBLAS output on the same fixture: cosine 0.9999995, relative L2
9.9e-4, max-abs 9.8e-4 — the BF16 gate passes with two orders of magnitude of
margin (the difference is tile/reduction order, which is legitimate).
Graph-vs-eager stays bit-identical. The wall is now below the host's eager
submission cost, so graph replay and eager converge at ~140 ms; with the
GEMM floor within reach, the remaining levers are the pointwise/attention
residuals documented in the roofline.

## Pointwise vectorization: geglu (2026-11-17)

The geglu kernel carried the same disease the GR00T campaign cured in
`norm.hip`: scalar 2-byte loads plus a per-element div/mod. A uint4
variant (8 output elements per thread, the per-element F32 expression
unchanged), bit-identical. Shipped behind `inner % 8 == 0` + 16-byte
alignment; the scalar kernel stays as fallback. Interleaved binary A/B
(three clean windows per arm): 136.4 → 134.8 ms P50 (−1.6 ms). In the model
the gain is all on the action side (180 calls, 16.2 → 4.7 µs); the language
call (522 × 16384 out, 51 MB moved) was already at the bandwidth wall and
stays at 223 µs. A shared-frequency-table variant of `split_qkv_rope` probed
*slower* (0.87× at the language shape — the per-block `powf` table build
costs more than it saves at 128 pairs) and was discarded. The other action
pointwise (`ada_gate_residual_rms_norm`) was already vectorized by the
GR00T campaign's norm work.

## Where the time goes (2026-11-17)

rocprofv3, eager, steady state: GPU busy 131.8 ms per forward (GEMM 112.7,
attention 8.9, pointwise 10.2) plus 5.7 ms of device-side gaps; the
per-operator floor is ~115 ms. Language and vision GEMMs and the language
GeGLU run at the roof. The residuals, largest first:

- **Action attention, closed 2026-11-17: the folded flash-decoding pair.**
  The CK split-KV + combine pair it replaces cost 27.5 µs per call × 180
  calls. `kernels/folded_attention.hip` folds the 8 query heads (which share
  one KV head) into 80 rows, reads K/V about once, and lands the split
  reduction in a small combine kernel: 19.9 µs per pair warm (probe
  `devlocal/pi05-hip/perf/attention_probe.cpp`), and **−3.0 ms end to end**
  (same-process interleaved A/B, `APXINF_HIP_ATTENTION=ck` as the control:
  132.7–133.6 against 135.7–136.0 P50). F32 scores and probabilities — the
  reference kernel's numerics, unlike CK's BF16-rounded ones. Routed by
  `AttentionKernel::Folded` for one-batch small-GQA geometries on RDNA.
- **Split-K GEMMs, ~4–6 ms, closed at the library level.** `lang_down`
  (K = 16384) runs 80 workgroups at 25.6 TF/s; `act_down`/`act_out` run 16.
  hipBLASLt's tuner was offering zero workspace
  (`HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 0`), so split-K candidates
  were never measured; it now gets a 32 MiB buffer per handle and enumerates
  32 candidates. The 2026-11-17 re-tune of every pi05 shape found the
  workspace-using candidates do exist and all lose — `lang_down`'s best
  split-K runs 1.67x slower than its best plain tactic — and the re-tuned
  winners regress the end-to-end wall by ~1.2 ms against the committed
  tactics (same-process interleaved A/B, three windows), so the recipe keeps
  the tactics recorded before the change. The tuner now measures the full
  candidate set for whatever tunes next.
- **Language GeGLU into the gate/up GEMM, closed 2026-11-17 by measurement.**
  hipBLASLt has no epilogue that multiplies across halves, so the candidate
  was a hand-written WMMA kernel with the gate and up chains sharing A
  fragments and a half-compressing epilogue
  (`devlocal/pi05-hip/perf/geglu_fused_probe.cpp`). Its ablation arm —
  staging and barriers with the wmma chains stripped — runs 2256 µs, which
  is what hipBLAS charges for the entire GEMM *plus* the separate geglu
  kernel (2489 µs budget): on this RDNA3.5 part the feed-and-synchronize
  cost of an LDS-staged custom GEMM consumes the whole saving before a
  single unit of compute is paid for. Best full variant 3251 µs (31% over
  budget); it does beat hipBLASLt's best tactic (4594 µs cold) but not
  hipBLAS. Converges with the GR00T tall-skinny verdict: custom GEMM on
  gfx1151 cannot reach Tensile's 68% WMMA-peak utilization, in either the
  bandwidth-bound or the compute-bound form.

## Language MLP: k-major GeGLU and op(B)=T down projection (2026-11-18)

`lang_down` (522x16384x2048) ran at 25.6 TF/s on hipBLAS's NN pick — the same
128x128 Tensile kernel as `lang_gate_up`, but 80 workgroups: exactly two waves
on 40 CUs, and the wave tail is what the 4 ms "excess" against the language
roofline was. A full op-matrix census (`hipblaslt_ext::getAllAlgos`, 118
unique kernels per combination rather than the heuristic's top-32;
`devlocal/pi05-hip/perf/langdown_{census,tn,nt}.{cpp,log}`) found no
hipBLASLt tactic that beats hipBLAS on any of the four transpose
combinations — but with the activation stored k-major, hipBLAS's own op(B)=T
pick runs the same shape at 1086 vs 1330 us (32.3 vs 26.3 TF/s): a
differently-tiled `Alik`-family kernel that never sees the two-wave shape.

The activation comes from geglu, so k-major means the producer transposes. A
naive transposed store (each thread's eight results landing in eight
different rows) measured 2.4x slower than the m-major kernel; the kernel at
that point staged a [64 col x 32 row] tile in LDS and wrote each column's 32
rows as one contiguous 64-byte store per warp, keeping both sides coalesced
(probe: 118.4 vs 112.6 us, ~5%). The language
layer now writes its geglu output k-major and projects down through
`apxinf_hip_gemm_nt` (plain hipBLAS, op(B)=T, no recipe — the census put
every Lt candidate slower). The action expert keeps the m-major path: its
10x4096x1024 down projection did not win on NT in the same census.

Interleaved binary A/B, three windows, plus a stage differential
(prefix_forward delta minus denoise delta, which cancels machine state on
the fault-heavy evenings): **−1.3 ms per forward** (window graph P50s
132.79/143.41/135.55 against 131.96/134.56/134.23; stage differential
−1.29 ms). Output checksum unchanged; graph capture still 2,311 nodes and
bit-identical to eager. The LT axis for this shape is closed with evidence:
all four transpose combinations enumerated, no winner.


## split_qkv_rope: LDS trig table, one block per token (2026-11-19)

The split's (cosine, sine) pair depends only on (pair, position) — not on the
head — but the per-(token, head)-block form recomputed every token's 128 pairs
once per rotating head: the language side (522 tokens, 8 q + 1 kv heads)
paid for 601K trig evaluations per call, ~10 us of a 36.6 us kernel whose
traffic floor is 23.5 us. The restructured kernel launches one block per
token, builds the table in LDS once (the expressions verbatim, so every
value is bit-identical), and strides threads over the (head, pair) slots.
Measured on the language call, interleaved same-process: 37.6 -> 24.4 us,
essentially the traffic floor.

Model A/B, three interleaved windows: graph P50 132.94/132.76/144.79 against
131.69/131.24/132.52 (the third window's control arm fault-polluted; the two
clean windows give -1.25/-1.52 ms); output checksum unchanged at 19.138827 in
all six arms, graph capture still 2,311 nodes, bit-identical to eager. The
action expert's 180 split calls run the same kernel (10-token grids, too small
for the table to matter; denoise stage flat).

The same probe session closed the Lt-epilogue axis for the vision shapes:
hipBLASLt's BIAS(+GELU-tanh) epilogue loses to the model's hipBLAS-plain +
separate bias_activation path on (512,1152,4304) by 27 us and on
(512,1152,3456) by 20 us — Lt's plain GEMM is 22-30% slower than hipBLAS
there, which the ~37 us the fusion saves cannot cover (probe
`devlocal/pi05-hip/perf/epilogue_probe.cpp`, cold-ring weights).


## k-major GeGLU: 32-B-aligned strips (2026-11-19)

A re-profile of the full forward caught the transposed store's real cost:
the shipped kernel ran 484 us on the language shape (522x16384) — 106 GB/s
against the 232 GB/s streaming wall — where the 11-18 probe had measured
"~5% over m-major". Two stacked causes, found with a full-size cold-output
probe (`devlocal/pi05-hip/perf/geglu_t_probe.cpp`; a 16 x 17.1 MB output
ring cycled per iteration, so no output line is ever L2-resident):

1. **Sector misalignment (the main term)**. 522 rows x 2 B = 1044 B per
   column strip; 1044 mod 32 = 20, so every strip starts mid-sector and each
   64-B store straddles misaligned 32-B sectors. Write-allocate then turns
   every eviction of a partially-written line into a read-modify-write.
2. **Half-line writes (a secondary term, −80 us alone)**. One warp store
   covers 64 B = half a 128-B line; the other half is written by a different
   block later. Padding the stride makes this term vanish (the whole-line
   variant measured equal once aligned).

The fix is the row count padded to a multiple of 16 elements (522 -> 528,
+1.1% memory) with the strip stride passed to both the kernel and the down
GEMM's leading dimension, plus a wider [128 col x 64 row] tile. Probe:
484 -> 314 us (164 GB/s; the m-major kernel's 230 us is the remaining gap,
paid in the k-major tile reads' row-strided access). The half-size probe
that greenlit the 11-18 kernel was blind to both effects: at 522x8192 the
whole output lives in L2, so the RMW never happens. Lesson recorded:
a store-pattern probe must run the full size with an output ring whose
footprint dwarfs L2.

Model A/B, three interleaved windows: prefix_forward (the changed stage)
-1.85/-2.04/-2.15 ms with the denoise and vision control stages flat in
all three; graph P50 deltas -2.13/+10.54/-4.75 (the +10 window's gt arm
had its tail samples environment-polluted — its min was still the fastest
of the window) and min deltas -2.10 to -2.52. Output checksum unchanged at
19.138827 in all six arms; graph capture still 2,311 nodes, bit-identical
to eager. The padded stride rides through `Ops::geglu_transposed`
(`[inner, rows.next_multiple_of(16)]`), `apxinf_hip_gemm_nt`'s new `lda`
parameter, and the arena budget (+1.1% on the language mlp_dim line).

## FlashVLA streaming decode (2026-12-09)

z-lab's FlashVLA replaces pi05's ten-step flow loop with asynchronous chunk
streaming: one forward advances a ring of `num_buffer_slots` staggered chunks
instead of re-denoising a single chunk ten times. The published checkpoint
`z-lab/flashvla-pi05-libero` loads unchanged. The port is HIP-only — `AutoModel`
refuses `pi05-flashvla` on any other device rather than silently running the
ten-step loop under a streaming name.

Execution (`model/model.rs`, `model_runner/prepare.rs`):

- The ring holds `num_buffer_slots` (4 in the published checkpoint) chunks of
  `action_horizon` (10) rows. The QKV/O/gate/down GEMMs run once over all
  `slots * horizon` rows; attention and the two adaptive RMSNorm+gate launches
  split per slot, because each slot's KV window ends at a different position
  (`prefix.tokens + (s + 1) * horizon`).
- One forward replaces ten denoising steps, so the captured graph drops from
  2,311 to 877 nodes even though the per-pass action-expert launch count rises.
- Cold start (`reset`) writes the generator's noise into slot 0 and emits zero
  deltas until the first slot is clean (`cold_start_mode = zero_delta`); a
  steady step pops slot 0, shifts the rest down and appends a fresh noise chunk.
  `policy.reset()` is therefore mandatory at every episode boundary, and the
  first `num_buffer_slots - 1` inferences of an episode return no chunk.
- `folded_attention` gains a masked variant: `gap_pair` + `action_pos_offset`
  pick each row's KV window, which is what lets a padded prompt share one
  captured graph. The non-streaming call site keeps the old kernel with gap
  `(0, 0)` and offset `0`, bit-identical. `prefix_attention.hip` adds the prefix
  prefill the streaming graph needs.

Checkpoint plumbing:

- `config.rs` reads `num_buffer_slots` and `cold_start_mode` and validates what
  streaming assumes: `num_buffer_slots >= 2`, `flow_start_time == 1.0` (the slot
  times `(num_real - s) / slots` line up with the modulation schedule only when
  the flow starts at 1) and `cold_start_mode == "zero_delta"`.
- `state_cond: false` is mapped to discrete state in the prompt exactly as the
  official `FlashVLAPi05PrepareLanguageProcessorStep` does (`np.digitize` over
  `linspace(-1, 1, 257)`); `normalization_mapping` (MEAN_STD for state and
  action) comes from the checkpoint config. `Pi05FlashVlaPolicy` pads the prompt
  to a fixed rung (`pad_tokens`) so a discretized state never changes the token
  count and rebuilds the graph.

Results — LIBERO-10, 10 tasks x 50 trials, seed 7, H = 10, replan 5, max 520
steps, in-process `--device hip:0`, BF16 (500 episodes per model):

| | task success |
|---|---|
| **FlashVLA streaming** | **486/500 (97.20%)** |
| The same weights, non-streaming twin | 474/500 (94.80%) |
| Original `pi05_libero_base` | 474/500 (94.80%) |

The non-streaming twin symlinks the streaming checkpoint's `model.safetensors`
and differs only in `num_buffer_slots`, so the +12 episodes are attributable to
streaming alone. Indicative only: z = -1.94, p = 0.053, and task 8 alone
contributes 9 of the 12.

Latency (T = 64, H = 10): p50 **130.91 -> 96.80 ms (1.35x)** (3 alternating
rounds x 20 samples, median round p50). Stage probe (10 samples): vision
19.31 / 19.39 ms, prefix 73.47 / 73.64 ms, rgb_to_patches + embed_prefix
~0.06 ms; the action expert remainder (bench p50 minus the four stages)
~38.1 -> 3.7 ms. The whole win is the action expert going from ten passes
to one.

Numerical alignment — against the official PyTorch reference
(`modeling_pi05_flashvla.py`, no autocast, slot 0 noise aligned; 2026-12-09):
steady steps 3..19 **17/17 PASS** for both reference prompt encodings
(`unpadded_50`: cos 0.99912–0.99991, rel_L2 0.0132–0.0421; `padded_200`: cos
0.99936–0.99988, rel_L2 0.0152–0.0360). Pad bucket 64 is bit-identical to pad
200. `pi05_flashvla_check --token-count 64 --steps 12` reports 877 graph
nodes, `first_divergence_step: null`, 0 cold-start zero violations, and
`max_abs_diff = 0.0` across all 12 graph-vs-eager steps.

Not done:

- `pi05_hip_bench --dump-stages` covers only the non-streaming arm: its loop
  drives `denoise_step` over `num_flow_steps`, which a streaming checkpoint
  does not run; streaming stage timings come from `pi05_stage_probe`.
- The four probe examples (`gemm_probe`, `pi05_stage_probe`,
  `pi05_prefix_attn_probe`, `pi05_flashvla_check`) are measurement scaffolding,
  not product entry points.
- Only the *algorithmic* asynchrony is ported (staggered chunks inside one
  forward). Overlapping inference with action execution is a separate concern
  and is not part of this change.

## RLinf-style approximate RTC (2026-12-14)

RLinf's RTC guidance (`rlinf/models/embodiment/openpi/sampling/rtc_guidance.py`)
is training-free approximate real-time chunking: no backward VJP pass through
the action expert. Each flow step pulls the Euler iterate toward the previous
chunk's unexecuted suffix:

```
x_mean = x + dt * v
y      = x_mean + guidance_scale * (target - x_mean) * mask[row]
```

The mask is `1` on `[0, min(delay_steps, overlap))` and decays exponentially
(`c_i * expm1(c_i) / (e - 1)`) on `[delay_steps, overlap)`, with
`overlap = min(rows, action_horizon)` as in RLinf's
`build_rtc_target_and_mask`; ApxInf's optional `execution_horizon` (default
`10`; `None` keeps every remaining row) further caps the overlap and is
identical to `None` at H = 10. `guidance_scale` is
`min((1 - paper_tau) / max(paper_tau + 1e-4, 1e-4), guidance_clip)` with
`paper_tau = step / num_flow_steps`; the default clip is `1.0`, keeping the
update a convex pull toward the target (with `clip = 5` and a long horizon the
early-step scale extrapolates past the target and degraded LIBERO-10). The async scheduler follows
`rlinf/workers/env/rtc_env_worker.py`: replan when nothing is pending and the
current chunk index reaches `min_exec_horizon` (default 2), and on arrival use
`observed_delay` (the control steps actually elapsed during inference) as the
new chunk index. `eval_libero.py` implements both deterministic
`--rtc-mode emulated --rtc-delay d` and real 20 Hz `--rtc-mode async
--control-hz f`; the synchronous baseline is paced at the same `--control-hz`
so wall-clock comparisons include the same action-execution cadence. The
ledger also records `episode_time`, `step_total_time`, `wait_inference_time`,
`env_reset_time`, `rtc_bootstrap_time`, `final_drain_time` and `residual`.

Execution (`kernels/rtc_approx.hip`, `hip_pi05/rtc_approx.rs`,
`model_runner/prepare.rs`):

- `rtc_approx_euler` computes the guided Euler update in one elementwise
  kernel. `guidance_scale` is read from device memory, so one captured graph
  replays without re-capturing when the clip changes. `target`, `mask` and the
  per-step scale table live in fixed plan buffers; `clip = 0` is bit-identical
  to unguided inference.
- The RTC graph is captured eagerly during model load
  (`APXINF_PI05_RTC_PRELOAD`, default on), moving the one-time capture cost
  (~140 ms) off the first guided call; disabling it falls back to lazy capture
  on that call. The unguided graph and its latency are untouched.
- `HipPi05Model::denoise_step_with_rtc_approx` / `infer_rtc_approx` run the
  ordinary ten-step flow loop with guidance. Streaming models reject RTC.
- `Pi05Policy.infer(..., rtc={"prev_remaining", "delay_steps",
  "guidance_clip", "execution_horizon"})` forwards to
  `ModelRunner.infer_rgb_rtc_approx`; `prev_remaining` is the previous chunk's
  unexecuted suffix in the model's normalized action space (`[rows, action_dim]`,
  `rows <= action_horizon`).
- `--video-dir` with `scripts/libero_video.py` records agent+wrist side-by-side
  mp4s through ffmpeg (inert when `--video-dir` is omitted).

Results — LIBERO-Spatial, 100 episodes each (10 tasks x 10 trials), seed 7,
H = 10, BF16, in-process `--device hip:0`, sync baseline paced at 20 Hz
(2026-12-16):

| configuration | success | episode_time | step_total_time | wait_inference_time | env_reset_time | rtc_bootstrap_time | residual | model ms/call | mean delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync (replan 5) | 100/100 | 8.809 s | 4.521 s | 3.000 s | 1.264 s | 0 s | 0.024 s | 135.6 | — |
| RTC async 20 Hz, `clip=1.0, execution_horizon=10` | 99/100 | 7.068 s | 5.310 s | 0.053 s | 1.477 s | 0.183 s | 0.044 s | 136.2 | 3.01 steps |

`wait_inference_time` excludes the one-time `rtc_bootstrap_time`; of the
0.053 s RTC value, 0.0529 s is the episode-end `final_drain_time` and only
~0.00017 s is result retrieval inside the control loop. Earlier emulated
sweeps on Spatial (d = 3) were 100/100 for sync and RTC (async without
guidance 99/100); the real-async runs observed a mean delay of 3.01 steps and
no starvation.

On the harder LIBERO-10 suite (H = 20, 100 episodes), the original
`clip = 5` + full-overlap default degraded guidance (emulated d4 78/100, d6
59/100 vs sync 90/100, naive d6 86/100); with the `execution_horizon = 10`,
`guidance_clip = 1.0` defaults, a seeded 12-episode subset (tasks 0/4/9,
emulated delay 6) moved from 5/12 (old default) to 8/12, matching the naive
8/12 baseline. Real-async (mean delay 3.6 steps) scored 84/100 in the timed
run (85/100 in an earlier run) against the 90/100 sync baseline. Latency
(T = 64, clean machine, graph replay): sync vs RTC model p50 H = 10 129.10 /
129.10 ms, H = 20 142.87 / 142.96 ms, H = 50 174.05 / 173.84 ms. Preload A/B
(800 mixed iterations): no steady-state impact (sync-only p50 140.57 vs
140.65 ms; mixed RTC p50 140.57 vs 140.79 ms), while the first RTC call drops
from 273.53 ms to 134.04 ms with preload.

Numerical alignment — against the official RLinf approximate-RTC formula
(`rlinf/models/embodiment/openpi/sampling/rtc_guidance.py` and
`sampling/rl_sampler.py`, `RLinf/RLinf` @ `cc051e8`, using the LeRobot π0.5
PyTorch model on the same LIBERO task-0 frame, noise and previous chunk;
2026-12-25, H = 10, 10 flow steps). Unguided: cos 0.999989, rel_L2 0.00480,
max|diff| 0.00443. Guided cases (5 or 10 previous rows; delay 0/3/5; clip
1/5): cos 0.999995–0.999996 and rel_L2 0.00272–0.00319 on the first 7 action
dims (max|diff| 0.00290–0.00455); all 32 dims cos 0.999992–0.999995, rel_L2
0.00323–0.00390. `execution_horizon = 10` equals `None` at H = 10 (bit
identical). The reference loop matches LeRobot's own `sample_actions` to
max|diff| 8.94e-8 unguided. Fixture and scripts:
`devlocal/pi05-rlinf-rtc/parity/`.

Not done:

- The scheduler lives in `scripts/eval_libero.py`, not the policy; a real-robot
  runner must drive the same `min_exec_horizon` / delay-buffer loop.
- No real-robot environment/backend or WebSocket `rtc` support yet.
- The earlier gradient-guidance (VJP) RTC path is not part of this change.

## Next

The full LIBERO-10 regression above is the gate for the campaign's changes
(autotune + GeGLU vectorization + graph capture + folded attention): passed
at 474/500, above both the official 92.4% reference and the CUDA backend's
historical number. With the roofline's kernel-layer levers all closed
(action attention shipped; split-K and language-GeGLU-fusion closed by
measurement), the ~132.7 ms baseline is the ceiling of BF16 on this part —
anything below ~118 ms needs a precision (int8/quantization) project.

FlashVLA streaming decode (above) is the one measured route below that ceiling
— 96.8 ms at H = 10, T = 64 — on its own checkpoint, with a zero-delta cold
start and 17/17 steady-step PyTorch alignment passes.

RLinf-style approximate RTC (above) is a separate inference-time guidance route
for ordinary (non-streaming) pi05 checkpoints; it adds no measurable
steady-state latency over the sync graph and moves inference blocking off the
robot clock with the async scheduler.
