# Model Execution Wiring

Use this guide after model semantics are known and before composing the model
and its runner. Use the [module ownership table](model-layer-architecture.md#current-module-names-and-responsibilities)
for names and placement; this guide defines device execution and acceptance.
It bridges the model equation and ApxInf's safe device interfaces. The purpose is
to design the maintained hot path, not merely to find an implementation that
produces the right answer.

## Accelerator port acceptance

A completed new accelerator port uses ApxInf model code and safe model-neutral
operators as its inference path. Vendor math/kernel libraries belong behind
those APIs. External inference engines (TensorRT, ONNX Runtime, Torch execution,
OpenVINO or equivalents) may run as private references; model graphs, layers or
generated external plans are not a maintained ApxInf implementation.

After public inputs are uploaded, tensor computation stays on the target GPU
until the explicit public output transfer. The host may load/transform weights,
prepare static metadata, submit fixed control flow and receive results. CPU
intermediate computation and D2H/H2D round trips remain private correctness
scaffolds and must be replaced before port completion.

For native Qwen3-TTS CustomVoice, the requesting Metal maintainer accepted
a one-Boolean EOS stopping boundary on 2026-10-19. Its exact scope and unchanged
gates are defined in the [family decision](../crates/apxinf-model/src/metal_qwen3_tts/README.md#scoped-eos-control-boundary).
This permits no codec-id/history readback, CPU tensor computation, arbitrary
control exception or change to GPU/CUDA requirements for other families.

For CUDA Qwen3-ASR, review accepted a scoped host-controlled EOS stopping
boundary on 2026-12-15: single-card on-device ASR may check EOS per token on
the host, a full-GPU generation loop is not a merge requirement, the text
tokenizer may run on CPU after generation, and token readback only waits on
the runner stream that produced argmax. Its exact traffic, scope and timing
evidence are in the [Qwen3-ASR decision](qwen3-asr.md#execution-architecture--lifecycle).
This leaves GPU/CUDA requirements for other families unchanged.

A limited fixed-profile Clef GPU+ANE host-handoff exception is
[proposed separately](coreml-ane.md#scoped-host-handoff-decision).
The fork operator accepted that experimental scope on 2026-10-19; upstream
maintainer approval remains pending. Until approval and all placement, transfer,
numerical, performance, preparation, resource and lifetime gates are satisfied,
the proposal does not change this acceptance contract or qualify either
composition. GPU-only, CUDA and other families' requirements remain unchanged.

For CUDA targets, fixed profiles must support CUDA Graph acceleration. Prefer one graph from
canonical device inputs to outputs. For a VLA where concrete blockers prevent
one graph, the accepted fallback partition covers Vision, Language and Action
with captured graphs, stable device buffers and device-only handoff. Capture
the entire fixed-step action/denoising loop in the Action graph. Intermediate
readback, dynamic allocation and synchronization between segments are not a
completed port. An eager path remains useful for parity and explicit fallback;
it does not satisfy this capture gate by itself.

Native MiniCPM5 CUDA (`cuda_minicpm5/`) captures one decode Graph from the
token id through last-row logits, with stable KV, padded GEMM rows and
split-KV attention workspace allocated before capture. Prefill is eager: fused
RoPE writes head-major K/V, then FA2 (`sm_87`) or CUTLASS FMHA d128 (`sm_110`,
`Tq=Tk`) reads that cache with no host round trip. `APXINF_NO_GRAPH=1` replays
the same decode kernels without capture; it does not replace the Graph gate.
See the [family README](../crates/apxinf-model/src/cuda_minicpm5/README.md).

For Apple Silicon MLX ports, use the separate [prepared compiled execution
contract](mlx-backend.md#prepared-compiled-execution). Compiled functions are
not CUDA Graphs: report their actual scope and mode, retain device-resident
input/state/output handoff, verify changed inputs and all new state, and prove
bounded warm resource use. Fixed VLA profiles require the complete action loop
and a whole-model or justified prepared vision/language/action partition.
Local fusion or an eager-only path does not satisfy completed acceleration.
CUDA capture, allocation and fixed-address requirements above are unchanged.
The native backend provides Qwen3 BF16 local functions
plus decoder blocks, Qwen3 W8 local functions plus a Q/K Metal fusion,
MiniCPM5 BF16 whole decode steps plus packed residual/norm, and MiniCPM5 DSpark
compiled draft chains plus target verification. Their exact profiles and
selection rules are in the [MLX table](mlx-backend.md#implemented-text-selections).
The public variants are construction choices, not a new universal runtime class.
CUDA MiniCPM5 is a separate native family: its Graph scope is decode-only, as
above, and is not MLX compile evidence.

These are new-port acceptance requirements, not a statement that every existing
family has migrated. Record a missing device/capture path as a blocker. Once
these correctness, residency and capture gates pass, latency optimization is
best effort unless the task specifies a performance release gate. See
[current family coverage](model-layer-architecture.md#current-coverage-and-port-decisions).

## Start from an execution ledger

Write one row for every repeated block and every boundary operation:

| Reference computation | Tensor contract | Frequency | Preferred ApxInf call | Buffers and lifetime | Host traffic | Evidence |
|---|---|---:|---|---|---|---|
| semantic expression, including adjacent operations | shape, dtype, layout, broadcasting, rounding | per request, layer, or solver step | fused call, then primitive alternative | output, scratch, cache, stable address | expected transfer or `none` | replay fixture and tolerance |

The ledger is a design artifact and may stay in the
[private port workspace](porting-workflow.md#private-port-workspace). It must cover
preprocessing-to-output, not only transformer blocks. Update it when the
implementation differs from the plan.

Search for an implementation in this order:

1. the closest maintained model and layer implementation at the requested
   precision and hardware: for PI0.5, inspect `pi05/model/mod.rs` for forward
   order, `pi05/model/blocks/` for fusion, `pi05/model/model.rs` for precision
   dispatch, and `pi05/model_runner/` for preparation/resource ownership under
   `crates/apxinf-model/src/`. WallOSS/GR00T retain their actual runtime/executor
   filenames; locate them before copying patterns;
2. safe model-neutral interfaces under `crates/apxinf-cuda/src/kernels/`, with
   particular attention to `fused.rs`, `attention.rs`, `rope.rs`, `norm.rs`,
   `activation.rs`, `gemm/`, `cache.rs`, and `elementwise.rs`;
3. the portable `Backend` trait when the operation belongs in a portable path;
4. a new safe, model-neutral operator when required semantics really are absent.

Native Metal composition uses `metal_<family>` modules and the safe MLX array,
compiled-callable and fusion APIs directly. The provisional multi-backend
composition contract is not required for these performance-first paths.

The portable trait is the capability floor, not a catalog of every optimized
CUDA path. A missing `dyn Backend` method does not establish a kernel gap.
Model code may recover the concrete CUDA seam described in
[Adding a New Model](adding-a-new-model.md), but must not call raw FFI.

For Metal, inspect `apxinf-mlx` safe arrays and guarded fusions alongside the
actual Qwen3/MiniCPM5 family composition. `Compiled` is a pure callable owner,
not a model interpreter. Retain numerical differences explicitly: Qwen3
multiplies its norm affine weight in FP32 before the BF16 cast; MiniCPM5 rounds
the normalized value to BF16 first. Shared names do not make those fusions
interchangeable.

## Select compositions before primitives

Match sequences of semantics, not isolated framework nodes. Common candidates
include projection plus bias/activation, residual plus normalization, QKV split
plus positional encoding and cache write, gated MLP, adaptive normalization and
residual gating, and solver updates. Prefer an existing fused safe call when its
shape, layout, dtype, broadcast, mask, and intermediate-rounding contracts all
match.

Do not force a nearby fusion onto different semantics. Record why each repeated
sequence uses a fused call, an unfused device composition, or requires a new
operator. Validate a fused choice against the unfused/reference computation at
the fusion boundary as well as at final output.

Equivalent graph rewrites are encouraged. For example, separate Q, K, and V
linear projections may be replaced by one packed QKV GEMM followed by an
existing split, split-plus-RoPE, or split-plus-RoPE-plus-cache-write interface
when the concatenated weight/bias order, head grouping, layout, dtype, and
rounding are proven equivalent. In the current CUDA facade this commonly means
one packed `gemm` call followed by `attention::split_qkv_bias_*` or
`rope::split_qkv_apply_*`; it does not imply that GEMM and split are necessarily
one CUDA launch. Record both the semantic fusion and the actual launch boundary.

## Keep the hot path on the device

After the runtime's declared input representation has been uploaded,
intermediate tensors remain on the target device through the final model
output. The steady-state ledger must have:

- no intermediate device-to-host-to-device round trips;
- no host implementation of activation, indexing, interpolation, scatter,
  masking, positional encoding, or other layer mathematics;
- no synchronization introduced only to inspect or transform an intermediate;
- no per-layer or per-solver-step allocation that could have been prepared.

For MLX, bounded temporary lazy array outputs are distinct from new persistent
weights, kernels or callable caches. They require warm allocator and lifetime
evidence; they are never described as allocation-free CUDA replay. For text,
`forward` returns all `[seq_len,vocab_size]` rows, while generation `prefill`
may return only the final row after committing every prompt position. Avoid
materializing discarded prefix heads, but do not change the full-forward API.

Host work is appropriate for checkpoint loading, one-time weight conversion,
application/robot preprocessing outside the declared runtime contract,
explicit calibration, and final output transfer. If a runtime declares resized
RGB as an accepted representation, checkpoint-fixed pixel normalization,
patchification, merge ordering, and dtype conversion are part of the maintained
device path rather than host preprocessing. Prepare and capture them with the
fixed-shape model computation when their operators support CUDA Graph capture.
A CPU implementation inside a layer may be used briefly to establish numerical
evidence, but it is a **correctness scaffold**. Mark the affected ledger row,
profile its cost, and use it to validate the replacement boundary. Once the
semantics are established, resolve the row through an existing safe device
composition or the complete [Adding New Kernels](adding-new-kernels.md) path.
For an accelerator target, a steady-state host scaffold remains unfinished
implementation. If a correct device path is unavailable, record the concrete
operator blocker. Long CUDA build times, adapter rebuild scope, or the availability
of a numerically correct host path do not satisfy that blocker.
Ordinary optimization debt may cover an unfused
device composition or untuned tactic after the required device/capture contract
passes.

## Plan tensor lifetime and reuse

Classify each value by when it changes:

- checkpoint/loaded-model lifetime: transformed weights, constant position
  tables and fixed timestep embeddings when the schedule is load-time constant;
- prepared-profile lifetime: masks, index maps, shape metadata, graph workspace
  and precomputed `StepModulation` where the model permits it;
- request lifetime: encoded images and language prefix, reusable cross-attention
  keys and values;
- solver-step lifetime: noisy action state, step output and any conditioning
  that actually changes with the step's inputs;
- layer lifetime: transient projections and normalization scratch.

Compute or upload a value at the widest correct lifetime. In particular, audit
iterative VLA paths for prefix/cross-attention KV, masks, position data, and
timestep data that can be stored in fixed device buffers. A generic cache API
is not proof that the model uses the right cache lifetime.

## Prepare and capture fixed-shape execution

For a fixed target profile, query model/Blocks workspace requirements and let
the runner's preparation code allocate stable inputs and outputs. In cuda-new,
the runner owns a `ProviderWorkspace` for serial operator scratch and passes it
to each profile's `ExecutionSession::with_provider_workspace`, together with a
separate activation `GraphWorkspace`. Prepare the real traversal with
`session.prepare`, then use `session.run` during CUDA capture. PI0.5's
[`model_runner/prepare.rs`](../crates/apxinf-model/src/pi05/model_runner/prepare.rs)
implements this ownership. Persistent KV/state stays outside provider scratch;
see the [ownership contract](model-layer-architecture.md#repacked-gemm-weight-ownership).
This contract is cuda-new-specific; other backends own their workspace
preparation and lease APIs.

Fixed-profile cuda-new runners plan activation storage before allocating it.
Create the session with `ExecutionSession::with_virtual_capacity` (or a
`GraphWorkspace::new_virtual` arena) with a logical capacity bound, then call
`prepare_right_sized(device, operation)` before capture; it rejects a real
arena. The first traversal allocates synthetic-address views and submits no
device work: no kernels, no native selection or tuning, no readback. It records
allocation sizes and offsets, using lease lifetimes to measure the high-water
mark. The final arena is allocated once at the aligned high-water mark, with no
margin: its prepare and capture traversals bind every allocation to its
recorded offset and reject changed allocation sizes/order/count or reuse of a
region still held by a live lease. A request whose allocation sequence differs
from the measured one therefore fails instead of using spare capacity.

Upload persistent inputs, state and host-side caches before calling
`prepare_right_sized`. During measurement, device allocation, readback and host
uploads into real device memory are errors; device-side fills and copies are
skipped and repeated by the real traversal. Every cuda-new operator returns
after allocating its outputs when `workspace::is_measurement()` is true; native
entry points declared with `device_work_abi!` panic if a missing guard lets a
launch through (see [adding new kernels](adding-new-kernels.md)).

PI0.5 (graph and eager), WallOSS, GR00T, Qwen-Drive and Cosmos Policy use this
flow. Runners not yet migrated (for example Qwen3.8, D3, SmolVLA, PI0-FAST,
GPT-SoVITS and MiniMax H3 Image) still reserve a real `with_capacity` arena;
migrate them by the same steps when their fixed profiles are revalidated. Model precision/fusion paths must be fixed before measurement; provider
scratch is separate and selected on the real arena. Online tuning runs only on
real inputs/outputs during native preparation. Persistent model state must be
reset at the start of each traversal. The real prepare remains necessary for
pointer-bound native resources, followed by capture; sizing does not establish
GPU correctness. Validate replay, changed inputs and retained-output ownership.
Capture and eager call the same model semantics. Update captured input contents
in place and replay through the prepared object.

Preparation must exercise the real model computation. A method that only validates a
configuration object is not execution preparation. If graph capture is
unsupported for a required operation, record the exact operation and failure;
an eager fallback is observable but does not satisfy a required capture gate. Compare eager
and replayed outputs before relying on replay latency.

On MLX, use the family's fallible `prepare` and explicit compiled state rather
than CUDA `GraphWorkspace`. Qwen3 warms admitted prompt/chunk lengths and its
decoder block; MiniCPM5 warms its whole-step function; DSpark additionally warms
the draft-input and target-verification row counts. The caller must evaluate
every new state array before publishing it. Verify actual unchanged-shape input
rebinding, reset, invalidation and retained outputs. A zero trace-callback count
observes Rust tracing only; qualify native compilation/resource stability and
process-wide allocator peaks separately. The public replay example records
these observations without claiming that a partial replay qualifies a model.

Use `Compiled::prepare` for admitted callable shapes: it evaluates twice and
requires zero new Rust trace callbacks on the second invocation. Runtime calls
remain single executions. `MLX_DISABLE_COMPILE` must be absent, including a
setting of `0`; the backend rejects that environment instead of reporting an
eager callable as compiled readiness.

Inspect `LlmTrait::preparation_status()` alongside those measurements. Its
`TextPreparationStatus` identifies the current state, variant, successful
compile scopes, prepared lengths, KV capacity and retained failure. It is an
observable preparation snapshot, not an independent numerical or hardware gate.

## Wiring review

Before reporting the port, provide evidence for all of the following:

- every ledger row resolves to a safe device call, a named correctness
  scaffold that is still being replaced, or an explicit blocker;
- every repeated adjacency has a documented fused-versus-unfused decision;
- the steady-state host-transfer and synchronization list is empty except for
  public input/output boundaries;
- stable buffers and reusable KV/state are owned by the runtime at the correct
  lifetime;
- the fixed-shape path completes prepare, capture, input update and replay;
  unresolved required capture paths are reported as blockers;
- operator/layer replay, eager end-to-end, captured end-to-end, and public API
  checks pass their declared tolerances;
- wall-clock and graph-replay latency are reported separately, with any gap to
  the stated target attributed to measured operations where possible.

Report two independent outcomes:

- **functional acceptance** requires the reference tolerance, maintained public
  path, native device/capture gates and clear unsupported-case behavior;
- **optimization status** is `target met`, `best effort with performance debt`,
  or `blocked`, with remaining host escapes, unfused hot sequences, missing
  reusable state and measured impact listed explicitly. Device-residency or
  required capture gaps remain blocked rather than best-effort completion.

Optimization is best effort unless the task explicitly defines it as a release
gate. The agent must investigate and attempt the applicable existing paths, but
an honest, measured performance gap does not erase a functionally correct port.
Best effort does not waive the device-residency rule for repeated accelerator
model computation.

Only after this review should a genuinely missing row be handed to
[Adding New Kernels](adding-new-kernels.md). That guide explains how to add a
kernel vertically; this guide decides which safe interface the model should
call and how those calls form the execution path.
