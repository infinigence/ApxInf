# apxinf-model Layer Architecture

This document defines ownership and dependency rules for
`crates/apxinf-model/`. Read it when adding a model, adding a precision path, or
changing model execution topology. For model-instance, session and request lifetimes,
stage contracts and their source ownership, see
[Model Lifecycle and Contracts](model-lifecycle.md).

## Responsibility

The model layer turns a checkpoint into a repeatedly callable inference
function. It owns:

- model structure and layer ordering;
- checkpoint interpretation and device weight layout;
- schedules, caches, workspaces, and execution preparation;
- selection among valid precision and fusion paths.

It does not own raw device kernels, arbitrary application observations, robot
adapter semantics, or policy-level prompt, normalization, and action contracts.
It may own checkpoint-fixed conversion from a declared model input
representation to the tensors consumed by the model.

```text
Policy / application adapter
  container decode, robot field mapping, resize to the declared profile,
  prompt/token construction, policy normalization and action postprocessing
                         |
                         v
apxinf-model
  declared tensor/RGB input, checkpoint-fixed tensor canonicalization,
  architecture, weights, schedules and execution orchestration
                         |
                         v
apxinf-cpu / apxinf-cuda-new / apxinf-hip / apxinf-dcu / apxinf-mlx
  model-neutral operators, kernel APIs
                         |
                         v
apxinf-core
  tensors, devices, backend and sampling contracts
```

Dependencies flow downward. Backend crates never import model concepts.
The [MLX backend contract](mlx-backend.md) applies these owners to Apple Silicon.
Its native arrays, opaque storage and family-selected compiled execution are
implemented. The selection table defines each family's supported geometry,
precision and compilation scopes; a compiled callable alone does not establish
hardware or workload acceptance.

Within the CUDA backend, safe Rust L3 operators call private `src/ffi/`
declarations. The C/C++ L1 boundary in
[`native/adapters/`](../crates/apxinf-cuda-new/native/adapters) selects and
launches in-tree L0 kernels from `native/kernels/`. These are backend
implementation details, not additional model-layer interfaces.

## Runtime contracts

`LlmTrait` is the shared autoregressive LLM/VLM process. A VLM extends prefill
semantics but continues through the common categorical generation pipeline.
`forward(token_ids, start_pos)` returns full `[seq_len, vocab_size]` logits.
Generation-oriented `prefill(LlmInput)` may consume every prompt position and
return its final `[1, vocab_size]` row. The common sampler selects the last row
through `NextTokenLogits::last`; specialized schedules such as DSpark override
the request-level generation hook without weakening `forward`.

The optional `LlmTrait::token_sequence` hook changes token production while the
shared driver retains publication, EOS, budget and cancellation. Its default is
synchronous. `mlx_decode.rs` owns the one-step greedy cursor used by compiled
Qwen3 and MiniCPM5; each family builds its own lazy step and drains/trims its KV.
The backend owns array operations and greedy selection, not the request schedule.
`LoadedModel::generate_streaming_cancellable` accepts a sticky
`GenerationCancellation` handle. Cancellation is cooperative at token boundaries;
DSpark's specialized schedule rejects this new entry explicitly.

`decision.rs` defines the non-generative Decision category and two request
protocols. A family implements the one it supports, and loading wraps it in
`DecisionModel`, so `LoadedModel::Decision` states the protocol at load time.

- `CodeDecisionRuntime` (`d3`): `decide(DecisionInput)` scores a caller-encoded
  prompt over the package code table and returns `DecisionOutput`;
  `code_names()` and `token_ids()` describe that table. `DecisionRuntime`
  remains its name in the `d3` and root exports, with the existing input and
  output types.
- `SchemaDecisionRuntime` (`metal_clef`): `decide_schema(DecisionSchema)`
  encodes the state and typed questions inside the family and returns
  `SchemaDecisionOutput`: question IDs and option scores, without package
  token IDs.

`LoadedModel::decide` and `decision_code_names` reject a schema model, and
`decide_schema` rejects a code model, with an error naming the protocol the
model does take.

`LlmTrait::preparation_status` exposes `TextPreparationStatus` as data only:
state, selected implementation/variant, prepared compilation scopes and shape
profiles, capacity and retained error. Only successful preparation reports
`Ready`; legacy `RuntimeManaged` proves no readiness. This text contract is
independent of VLA `PreparationStatus` and owns no executable resources.

`VlaRuntime` is the observation-to-action process. It owns continuous action
generation, stochastic inputs, schedules, and prepared inference contracts that
do not fit token sampling.
`initial_latent_shape()` declares supplied-noise geometry independently of
`action_shape()`. Its default preserves action-matrix noise; joint diffusion
families override it with the full latent shape. The native binding validates
that shape without parsing family config. The family runner binds it, precision
and the sampling schedule to its prepared profile and validates every request.

The contracts may share model-neutral tensor or RNG facilities. They should not
be unified merely because both accept language or images.

## Current module names and responsibilities

Use this table when assigning new model code. The source links show the PI0.5
implementation; they are examples to inspect, not cross-family imports. A small
family may combine files while preserving these owners. Add a trait, enum or
wrapper only when the implementation needs it; matching PI0.5's file count is
not a port requirement.

| Owner / name | Inputs and output; responsibility | PI0.5 or shared source |
| --- | --- | --- |
| Python policy (`<Family>Policy`) | Public observation → canonical native inputs → decoded actions; prompt, tokenizer, state/action normalization and output context | [Pi05Policy](../python/apxinf/apxinf/policies/impls/pi05.py) |
| Native binding (`ModelRunner`) | NumPy/Rust conversion, public shape validation, default sampling keys, host result conversion; delegates family computation to `VlaRuntime` | [PyO3 ModelRunner](../crates/apxinf-py/src/lib.rs) |
| Loading factory (`AutoModel`) and result (`LoadedModel`) | Resolve a registry entry, invoke its loader, return `Text`, `Vla`, `Decision`, `Image`, `Video`, `Tts` or `Asr`; these do not add another inference loop | [auto.rs](../crates/apxinf-model/src/auto.rs), [registry.rs](../crates/apxinf-model/src/registry.rs) |
| `config.rs`, `load.rs` | Validate family config; select a supported implementation, materialize weights and fixed embeddings, construct the runner through its constructor | [load.rs](../crates/apxinf-model/src/pi05/load.rs) |
| `model_runner/` (`<Family>ModelRunner`) | Implements `VlaRuntime`; validates requests, owns preparation policy, input/RNG binding, bounded cache and invalidation | [runner.rs](../crates/apxinf-model/src/pi05/model_runner/runner.rs) |
| `model_runner/prepare.rs` and prepared inference | Query requirements, allocate stable inputs/output/workspace, warm up, capture and retain resources; compatible `run` executes without capture/autotune | [prepare.rs](../crates/apxinf-model/src/pi05/model_runner/prepare.rs) |
| `model/` (`<Family>Model<B>`) | Canonical tensors → model-domain result; shared forward order, modality connections and fixed flow schedule | [model/mod.rs](../crates/apxinf-model/src/pi05/model/mod.rs) |
| `model/model.rs` (`ModelVariant`) | Private dispatch among constructed precision-specific models and fixed time embeddings; does not own graph/cache policy | [model.rs](../crates/apxinf-model/src/pi05/model/model.rs) |
| `model/blocks/` (`Blocks`, `PrepareBlocks`) | Backbone/layer composition, physical intermediate representations and precision-specific fusion; reports workspace needs without allocating the graph workspace | [blocks/mod.rs](../crates/apxinf-model/src/pi05/model/blocks/mod.rs) |
| `weights/` | Checkpoint mapping, model-local packing, device weight trees and fixed calibration scales; fixed weight operations stay with their physical representation | [weights/mod.rs](../crates/apxinf-model/src/pi05/weights/mod.rs) |
| `backend.rs` | Concentrates imports/type aliases for safe CUDA resources and operations; it is not an execution engine or provider abstraction | [backend.rs](../crates/apxinf-model/src/pi05/backend.rs) |
| `math.rs` (when needed) | CUDA-independent helpers/reference semantics; PI0.5 loading uses its time embedding, while prompt/Euler helpers are CPU references | [math.rs](../crates/apxinf-model/src/pi05/math.rs) |
| `apxinf-core` | Tensor/storage data and backend, KV cache and sampling contracts; no concrete CPU operators or BLAS linking | [Core crate](../crates/apxinf-core/src/lib.rs) |
| `apxinf-cpu` | Synchronous CPU operators, concrete KV storage and sampling; owns optional OpenBLAS calls and linking | [CPU crate](../crates/apxinf-cpu/README.md) |
| `apxinf-cuda-new` | Model-neutral operations, dispatch, allocation and CUDA Graph mechanisms; kernel implementations and vendor calls remain behind safe APIs | [CUDA crate](../crates/apxinf-cuda-new/src/lib.rs) |
| `apxinf-mlx` | Owned thread-affine arrays/streams, native operations, pure compiled callbacks and shape-guarded Metal fusions; no family schedule or checkpoint interpretation | [MLX crate](../crates/apxinf-mlx/README.md) |

`model_variant` is the shared loading field and CLI option `--model-variant`.
`ModelVariantChoice` is a configuration choice; `ModelVariant` is a loaded private
enum; `LoadedModel` is the cross-family loading result. They have different
lifetimes and are not three names for a model. A single-implementation family
does not need a precision-dispatch enum. `StepModulation` is computed per-step
scale/shift/gate data, distinct from learned modulation weights. Keep model
semantics such as `prefix` and `denoise`; flow steps are not token decode steps.

`ImageRuntime` ([image.rs](../crates/apxinf-model/src/image.rs)) is the shared
text-to-image contract. A request carries the prompt, size, seed and step count;
the result is caller-owned row-major RGB8. Each family documents the sizes and
step counts it supports, rejects others before device work, and keeps guidance,
scheduler and file encoding out of the request.

`VideoRuntime` ([video.rs](../crates/apxinf-model/src/video.rs)) is the
text-to-video-and-audio counterpart. A request carries the prompt, canvas size,
frame count, seed and step count; the result is caller-owned row-major RGB8 frames
plus interleaved `f32` audio with its sample rate and channel count. A family
documents the sizes and frame counts it accepts, rejects values outside that range
before device work, and keeps encoding and muxing out of the request. Whether an
accepted size fits in device memory is a separate limit that the family documents.

`TtsTrait` ([tts_trait.rs](../crates/apxinf-model/src/tts_trait.rs)) is the shared
text-to-speech contract. A request carries the text and seed, optional sampling
knobs (voice, language, an optional style instruction, sampling and a length
limit; unset knobs fall back to the family's own defaults) and one typed
per-family extension; the result is caller-owned interleaved `f32` samples
with their sample rate and channel count, and whether generation reached its end
token. The family owns its random stream: the seed resets it per request. Each
family documents its extension, voices and languages and rejects others before
device work. Streaming output is not part of this contract.

`AsrTrait` ([asr_trait.rs](../crates/apxinf-model/src/asr_trait.rs)) is the shared
automatic speech recognition contract. A request carries the canonical 16 kHz mono
`f32` waveform, explicit language, optional task and token bound; the result
returns generated token ids and stop metadata (`AsrStopReason`), leaving tokenizer
decoding to the Python policy layer (`Qwen3AsrPolicy`). Fixed-profile preparation
uses `AsrTrait::prepare` with `AsrSpec` / `PreparedAsr`.

The native binding and the family runner are existing language-boundary and
execution owners. `apxinf.ModelRunner` re-exports `apxinf_py.ModelRunner`; there
is no separate Python `Pi05Model` or Python `AutoModel`. Python `AutoPolicy`
selects a policy; that policy calls the binding, which invokes Rust `AutoModel`.
Reuse these entry points for a new family instead of adding a factory/runner
wrapper merely to reproduce the names in this table.

Python policies declare the runner capabilities they consume. The minimal
`ModelRunnerProtocol` covers RGB/token inference;
`StateConditionedModelRunnerProtocol` adds the optional continuous `state=`
input and an `initial_latent_shape` independent of action geometry. These are
language-boundary contracts, not shared model implementations. Model families
retain independent preprocessing recipes and native topology. An application
adapter may replace a family's image transform with already canonical resized
RGB; it must not silently apply or skip checkpoint-profile transforms based
only on image dimensions.

### Repacked GEMM weight ownership

PI0.5 BF16 host preparation borrows an already-BF16 CPU tensor for a single
projection or direct upload. Fused QKV and gate/up projections concatenate their
output columns directly in BF16, after the same elementwise rounding for F32 or
F16 inputs. These conversions read typed host slices directly instead of cloning
an F32 staging vector. This avoids an intermediate F32 concatenation and redundant
native BF16 conversion. The CUDA upload still creates and owns its device allocation;
host borrowing does not extend into prepared executions or graph lifetimes.

PI0.5 device linear weights retain cuda-new `RepackedWeight` layout state next
to their allocation. INT8 row/channel W8A8 loading uses
`RepackedWeight::upload_row_channel`: the backend checks compiled device capabilities and
K/N geometry, converts canonical CPU bytes to fixed NK layout when supported,
and uploads only that representation. Otherwise it uploads canonical bytes.
The layout is committed before any execution exists and does not depend on M;
prepare only selects compatible execution recipes. GR00T's separate W8A8 path
already generates output-major weights during loading.

Other PI0.5 weights initially upload canonical bytes and create layout state.
The first native GEMM preparation selects a recipe, then repacks through a local
RAII temporary, copies back to the original weight address, and frees the temporary
before returning. There is no separate commit call and no packed-weight buffer,
borrowed packed pointer, or ownership flag in the W8A8/GeGLU Execution. Its kernel
reads `bindings.b` directly. Autotuning and candidate validation own isolated
trial weights; they never rewrite model weights while evaluating candidates.

Layout participates in recipe and execution keys. Every consumer of a repackable
allocation must use the same state. cuda-new registers the allocation owner and
address range when adopting it: a second independent state is rejected, as is a
canonical GEMM binding to that allocation (including tensor/buffer views). Clone
the existing state instead. Registration lasts until the allocation dies, even
if the public state handle is dropped; it does not retain device memory. This
check protects GEMM preparation, not arbitrary raw readback/export or other
tensor operations, which must still respect the prepared representation.
Later IO addresses and shapes may create new
Executions and select different kernels, but only implementations compatible with
the prepared layout are eligible. Canonical choices are fixed too, protecting
existing graph readers. The cuBLAS baseline can read prepared layouts for shape
or semantic changes. A failed writeback invalidates the weight; reload it rather
than retrying partially overwritten bytes. Weight replacement requires new
storage/state and retiring the old graph readers.

Ordinary Tensor/`WeightVersion` arguments stay canonical: they do not authorize
in-place packing and cannot select kernels requiring packed weights. Callers
wanting these kernels must attach `RepackedWeight`. Provider computation scratch
is managed separately from weights and activations.
PI0.5's runner owns a cuda-new `ProviderWorkspace`, shared by its prepared
profiles on the same stream. Each session owns its activation `GraphWorkspace`;
persistent KV/state remains model/request storage. Serial GEMM vendor scratch
(workspace, unpack/dequantization and projection) and attention temporary
probabilities/LSE/partials borrow aligned slices of a per-stream block. Different
streams/devices use distinct blocks. Blocks are rounded up to a fixed
granularity, so growth never rewrites an old binding and per-block overhead stays
bounded; executions and captured graphs retain the actual block they reference.
Constants such as cuBLASLt zero bias and output scale remain private. The opaque
prepared NVFP4 GEMM workspace and the segmented FA2 LSE buffer remain private
until their embedded launch state supports external rebinding.

Tuning candidates use private scratch. Final prepared executions borrow runner
storage after selection and retain the actual block for graph lifetime.
Repeated `ExecutionSession::prepare` reuses matching cached executions and
retains them until session drop by default. Variable-length eager runners such
as PI0FAST keep later decode executions warm across multiple early stops.
Runner authors may opt in with `ExecutionSession::retire_stale_bindings()` before
cloning the session when changing bindings should be discarded: executions
unused for two prepare traversals are retired after a successful traversal.
Captured graphs retain their own executions and storage. Retirement is separate
from provider scratch sharing; stable eager arena bindings remain cache hits
across repeated preparation without enabling CUDA Graphs.

Kernel weight layout is an explicit property of each native `Implementation`
registry entry. Implementation IDs are local to a semantic registry and must
not be used to infer layout across registries; in particular CUTLASS ID 4 means
different implementations for GEMM and GeGLU.

### Shared layouts for heterogeneous consumers

`RepackedWeight::new` commits one layout for consumers known to share a physical
representation. Every weight retains CPU profile choices independently of any
GPU layout-copy budget. The key covers the full logical Spec and policy and
normalizes layout discovery, so committing canonical layout 0 to 4 does not
retune the same operation for later IO bindings. Rebinding preserves the full
implementation identity, configuration and effective resource limit. This
prevents later denoising steps from switching providers and retaining different
per-execution workspaces merely because the first binding committed a layout.

`RepackedWeight::with_layout_cache` additionally permits independently selected
physical layouts for heterogeneous profiles. PI0.5 BF16/FP8 language gate/up uses this
mode: fixed two-view input with T=10 has M=522 (fused GeGLU), whereas T=11 has
M=523 (plain GEMM plus pointwise). Camera count remains fixed per instance.

The base allocation can change layout during preparation only when no live
execution leases it. Default inference synchronizes and retires the previous
plan before preparing another shape, so it can reuse the original address for
the new representation without retaining a second full weight. A temporary
bit-preserving permutation completes before the new execution is published;
failed writeback invalidates the state.

When an older execution/graph still leases the base, preparation selects on a
private canonical trial. An extra layout is allocated only if concurrent
consumers need it and the budget permits it. Consumers selecting the same layout
share its allocation. Each Execution owns a physical-storage lease; the weight
state holds only weak entries for extra layouts. Retiring the last consumer
reclaims that extra allocation even while the model remains loaded. One capture
can contain multiple layouts, and explicitly retained older graphs remain valid.

The model retains CPU selection metadata separately: semantic/provider/implementation/
version/configuration, physical layout and the effective resource limit. Rebinding
new IO rebuilds the exact provider resources from this metadata; a heuristic
configuration must retain the resource limit under which it was chosen. Metadata
owns no native execution or GPU buffer. Native operation descriptors must not
retain pointers to discarded trials. Leases, rather than Tensor alias reference
counts, determine whether changing base bytes is safe.

PI0.5 BF16/FP8 permits at most one extra live layout per language gate/up weight
by default, allocated lazily only for concurrent incompatible consumers. `LoadOptions` and native
Python `ModelRunner.load` expose `weight_layout_budget_bytes`; the policy frontend
forwards this load-time option. The budget covers additional leased weight
allocations, not graph arenas, provider workspace or prepare-local trial storage.
A zero budget fixes canonical at adoption, eliminating first-call dependence
without an extra copy, but may slow a fixed fused-GeGLU profile. Partial budgets
are assigned deterministically in layer order, not by whichever request arrives
first. INT8 and unrelated BF16/FP8 weights retain the single-layout path.

Evaluate fixed profiles, mixed profiles, both prepare orders, prepare cost,
steady latency, live/peak allocations and precision together. A per-kernel timing
winner is not automatically an end-to-end memory/latency optimum. Benchmark
shared layouts against canonical-only when choosing a deployment budget rather
than embedding a universal speedup threshold in the backend.

### Dependency direction within a family

```text
load → weights + model construction + model_runner constructor
model_runner → model interface / ModelVariant → Blocks → weights
model_runner, Blocks, weights → safe backend resources / operations
```

The model does not depend on `VlaRequest`, `InferenceSpec`, graph policy or
runner types. Weights do not depend on model/runner types. The runner invokes
the model interface and typed dispatch; precision-specific matches and concrete
Blocks construction stay in the model construction/variant module. It allocates
from model-reported requirements rather than encoding a second workspace-size
formula. Config and resource descriptions are leaf data. PI0.5 enforces these
directions with [check_pi05_module_boundaries.py](../verification/checks/model_boundaries/check_pi05_module_boundaries.py).
That guard checks PI0.5 only; a new family must enforce its own declared boundaries.

### Where backend-native model code lives

A model written directly against one backend's native API (cuda-new, MLX, HIP),
rather than through `dyn Backend`, is a **port**. Ports follow one rule, whether
or not another backend already implements the same family:

1. **A port is a top-level module `<backend>_<family>/`** in `apxinf-model/src/`,
   named by the target `Device` (`cuda_`, `hip_`, `dcu_`, `maca_`, `metal_`, `cpu_`). For
   example `metal_qwen3/` is the Metal port of Qwen3; a CUDA port of the same
   family would be `cuda_qwen3/`, beside it rather than inside it.
2. **A port is self-contained.** It depends only on the core crates
   (`apxinf-core`, `apxinf-loader`), its backend crate, and the cross-model
   interfaces (`vla`, `llm_trait`, `auto`/`registry`, `LoadOptions`). It never
   imports another model module, including a port of the same family to another
   backend.
3. **Copy instead of sharing.** Config parsing, checkpoint interpretation,
   weight packing and model math are duplicated into each port that needs them.
   A copy belongs to its port, which may simplify or change it; there is no
   obligation to keep copies in sync.
4. **What ports of one family share is acceptance, not code**: the same accuracy
   fixtures, independent reference outputs and gates. A copy is correct when it
   passes them.
5. **The user-facing contract is defined once**: registry and CLI names, the
   meaning of shared load options, the Python policy and `VlaContract`. Ports
   honor it; tests enforce it.

The rule is what lets several agents work on different backends at once. Code
shared between ports accumulates whatever its most active user needs — a
checkpoint loader that folds norms "before FP8 quantization", a config that
carries one backend's workspace sizing — and a change made for one backend then
silently changes another's results. With one copy per port, a change stays in
the port that made it, and the shared fixtures catch a copy that is wrong.
Coding is cheap; redundancy here is a feature.

Paths are independent of user-facing names: moving or adding a port never
changes a registry name or CLI option. Existing CUDA families (`pi05/`,
`gr00t/`, `walloss/`, …) predate the rule and keep their paths; they are not
renamed as part of unrelated work.

### Current coverage and port decisions

| Family / contract | Current organization and limits |
| --- | --- |
| PI0.5 / `VlaRuntime` | CUDA: `model/`, `model_runner/`, `weights/`; explicit preparation policy/status, stale-plan checks and retained-resource tests; `model_variant` selects `auto`, `bf16`, `fp8_static`, `int8_dynamic` |
| PI0.5 CPU / `VlaRuntime` | Independent `cpu_pi05/{config,weights,model,runner,load}.rs`; concrete `CpuPi05Model` and `CpuPi05Runner`, FP32 eager reference. See [CPU contract](pi05-cpu-reference.md). |
| PI0.5 / `VlaRuntime`, HIP | Independent `hip_pi05/` (`config.rs`, `math.rs`, `load.rs`, `model/`, `model_runner/`, `weights/`); BF16 only, `model_variant` `auto`/`bf16`; explicit preparation policy with warmup-then-capture and graph replay verified bit-identical to eager. See [HIP port](hip-pi05.md). |
| Cosmos Policy / `VlaRuntime` | `cuda_cosmos_policy/`; single `model/blocks/bf16.rs` behind `Bf16Blocks`, `weights/{host,bf16}`, and `model_runner/{runner,prepare}`; BF16 LIBERO direct profile, full joint action/future-state/image/value denoising, FP64 solver state and family-owned fixed-profile preparation. [Scope and validation status](cosmos-policy.md) |
| Cosmos3-Edge / `VlaRuntime` | Self-contained `cuda_cosmos3_edge/{model/blocks,model_runner,weights}`; fixed BF16 DROID domain-8 profile, one canonical 544×736 RGB view and cached 126-token prompt, four-step joint UniPC denoising, whole-model Graph. [Scope and measurements](cosmos3-edge.md). |
| MolmoAct2 / `VlaRuntime` | `cuda_molmoact2/`; `MolmoAct2Model::flow` in `model/mod.rs` owns the fixed forward Euler schedule (step count, size and order); `model/blocks/bf16.rs` owns the context adapter, expert velocity, masking and separately rounded BF16 scale/add with their buffers. Host-only `math.rs`, `weights/{host,bf16}`, `model_runner/{runner,prepare}`; BF16 LIBERO continuous-action profile (two 378×378 views, state in prompt tokens, `[10,32]` normalized actions), one whole-model CUDA Graph by default (`PreferGraph`; `RequireGraph` fails instead of falling back) or prepared eager (`ExecutionPolicy::Eager`: the same traversal enqueued from the host on reused executions, no capture), accepted only after the config confirms the action-expert profile; central `model_variant` admission accepts `bf16` and the family loader owns its meaning. [Scope and validation status](molmoact2.md) |
| MiniMax-H3-Image / `ImageRuntime` | `cuda_minimax_h3_image/`; `model/blocks/{int8,text,vae,refiner}`, `weights/{host,bf16,text,vae}`, and `model_runner/{runner,prepare}`; INT8 ConvRot DiT with graph-captured six-step PDD denoise, Qwen3-VL text encoder streamed by DMA from the page-locked checkpoint, and tiled ViT VAE decode. [Scope and validation status](minimax-h3-image.md) |
| MiniMax-H3 / `VideoRuntime` | `cuda_minimax_h3/`; `model/blocks/{int8,text,vae,audio_vae,refiner}`, `weights/{host,bf16,text,vae,audio_vae}`, and `model_runner/{runner,prepare,video,audio}`; INT8 ConvRot DiT over a packed text/audio/video sequence with a graph-captured denoise, the Qwen3-VL text encoder streamed by DMA from the page-locked checkpoint, a ViT video VAE decoder streamed block by block and a BigVGAN audio decoder on the cuda-new FP32 `conv1d` vocoder operators; text-to-video-and-audio only. [Scope and validation status](minimax-h3.md) |
| SmolVLA / `VlaRuntime` | `smolvla/`; native BF16 default with optional FP16 tensor-core GEMMs over a BF16 residual stream, two resized RGB views, native HF tokenizer in the Python policy, eager preparation and a 10-step flow schedule |
| Qwen38 / `LlmTrait`, CUDA | `qwen38/`; native NVFP4/FP8 language model and BF16 vision tower, ordered independent attention spans for up to 16 still images; shared checkpoint input policy in `vision_preprocess.rs`, CUDA canonicalization in `vision_preprocess/cuda.rs`. `auto` uses CUDA for eligible RGB normalization; `cpu_preprocess` retains the CPU comparison path. See [scope and validation](qwen38-nvfp4.md). |
| Qwen3.5/3.6-35B-A3B visual component, CUDA | `cuda_qwen35moe/`; standalone BF16 vision weights/math, fixed-profile CUDA Graph and2048-wide image features. Uses the shared boundedLRU policy; no35B language/serving registration. Native Final parity passes; external CPU reference alignment remains failed. See [component scope](qwen35-vision-encoder.md). |
| Qwen-Drive / `VlaRuntime` | Planning-only `model/`, `model_runner/`, `weights/`; one BF16 Blocks file; direct planning prepares the whole model and replays a captured graph, while variable-length reasoning stays eager with local GDN graphs. See [benchmark and runtime notes](qwen-drive-benchmark.md). |
| WallOSS / `VlaRuntime` | `model/` (`WallossModel` + `ModelVariant` over BF16 and dynamic FP8, `blocks/`), `model_runner/` (`WallossModelRunner`, `prepare.rs`: explicit preparation policy/status, capture during preparation, one implicit plan replaced on shape change), `weights/`; per-request grids via `VlaMetadata::image_grid_thw` kept in the family's plan key; model-reported workspace backed by the config-only `workspace.rs` budget; rejected host requests preserve the cached plan; `check_walloss_module_boundaries.py`. See [WallOSS](walloss.md). |
| PI0.5 on DCU / `VlaRuntime` | `dcu_pi05/` owns the checkpoint, BF16 weights, model blocks and prepared runner. `apxinf-dcu` owns DTK buffers, graph capture and attention selection on Hygon BW. See [PI0.5 on DCU](dcu-pi05.md). |
| PI0.5 on MXMACA / `VlaRuntime` | In [`maca_pi05/`](../crates/apxinf-model/src/maca_pi05/), `model.rs` sequences vision, prefix KV and flow steps. `model/blocks/bf16.rs` implements the layers. `runner/prepare.rs` sizes and allocates fixed buffers and `runner.rs` owns capture and replay. [`apxinf-maca`](../crates/apxinf-maca/) owns streams, buffers, mcBLAS, mcFlashAttn and MACA kernels. See [build and checks](maca-pi05.md). |
| GR00T / `VlaRuntime` | Existing `vla_runtime.rs`, `executor.rs`, precision runtime/executor files and private `backbone/`; not migrated to PI0.5's explicit preparation contract |
| GR00T on HIP / `VlaRuntime` | `hip_gr00t/` in the PI0.5 layout (`model/`, `model_runner/`, `weights/`); `ModelVariant` dispatch over a `Blocks` seam, audited workspace requirements, `EmbodimentSource` outliving upload, execution-policy-driven capture with graph replay; `check_hip_gr00t_module_boundaries.py` applies the PI0.5 rule set. See [HIP port](hip-gr00t.md) |
| Llama, Qwen3-VL / `LlmTrait` | Existing `general.rs` and family-specific state/decode graph paths; shared autoregressive generation remains in `LlmTrait`, not the VLA runner |
| Qwen3-ASR / `AsrTrait`, CUDA | Self-contained `cuda_qwen3_asr/{config,weights,model,model_runner}`; Qwen3-ASR-1.7B BF16 with GPU log-mel frontend (`frontend.rs` reusing `apxinf-cuda-new` `whisper_frontend` helpers), 3× Conv2D + 24-layer windowed audio tower (`encoder.rs`), and 28-layer Qwen3 decoder (`decoder.rs`, `decode_step.rs`) with `KV_CAPACITY = 1024`. Eager `transcribe` caches only the most recent stage `ExecutionSession` per `(padded_samples, valid_frames)` and runs the captured `DecodeGraph` per step; explicit `AsrTrait::prepare` (`Qwen3AsrPrepared`) captures both the full `frontend -> encoder -> prefill` stage (`PreparedPhase`) and single-step decode (`DecodeGraph`) as CUDA Graphs. Decode hands off the next token ID on device (`ws.index -> ws.token` D2D inside the captured step; first token D2D from prefill's argmax); the host only reads the 4-byte argmax via stream-ordered `copy_to_host_on` for EOS stopping and writes the 4-byte position loop counter plus 8-byte mapped attention metadata per step (see accepted scoped host EOS boundary in [Qwen3-ASR](qwen3-asr.md)). Chinese (`task="transcribe"`) v1. See [Qwen3-ASR](qwen3-asr.md). |
| Qwen3-TTS Base / `TtsTrait`, CUDA | `cuda_qwen3_tts/`; `load.rs` owns the shared request adapter and prepared plan, `base.rs` composes the reference encoders, Talker, predictor and codec. BF16 greedy with eager synthesis and CUDA 13+ prepared profiles (single CUDA Graph for reference encoding and the autoregressive loop, followed by eager exact-tail `code2wav`). See [Qwen3-TTS Base](qwen3-tts.md). |
| Whisper large-v3-turbo / `AsrTrait`, CUDA | Self-contained `cuda_whisper/{config,load,weights,frontend,encoder,decoder,generation,decode_graph,model,ops,shape}`; F16 weights/activations with F32 frontend/GEMM intermediates, 128-mel log-mel frontend (`frontend.rs`, reusing `apxinf-cuda-new` `whisper_frontend`), 32-layer pre-norm encoder, 4-layer decoder with cross-attention K/V bind, and greedy decoding with checkpoint-driven suppression masks and a runtime-built 4-token prefix (`[SOT, language, task, notimestamps]`). Default direct path keeps one relaxed `ExecutionSession` plus persistent scratch/workspaces and captures the decode loop lazily as a CUDA 13 conditional `WHILE` graph (per-step/block variants via `DECODE_WHILE`/`UNROLL`); explicit `AsrTrait::prepare` (`WhisperPrepared`) captures the `frontend -> encoder -> cross-attention bind` stage graph and the decode graph once, while the per-request language/task 4-token prelude stays eager with stream-ordered first-token readback. No language auto-detection, no timestamps, 30 s window; tokenizer files are supplied to `WhisperPolicy` separately. See [Whisper](whisper.md). |
| Qwen3 / `LlmTrait`, MLX | Independent `metal_qwen3/{config,weights,model}.rs`; exact 0.6B geometry/total context 40960, request-sized KV/RoPE and 256-token decode attention buckets; `bf16-public`, `bf16-compiled` (local functions and decoder blocks), `mixed-w8` (scoped projections, packed tied table, local functions and Q/K Metal fusion). |
| MiniCPM5 / `LlmTrait`, MLX | Independent `metal_minicpm5/` with `model.rs`, `math.rs`, `weights.rs` and `dspark.rs`; official 2B/ordinary total context 65792, admitting 65536 prompt tokens plus 256 output tokens; request-sized KV/RoPE and 512-token long prefill; DSpark total context 4096; `bf16-public`, `bf16-compiled` (whole decode step and packed residual/norm), explicit `dspark` (compiled draft chain plus target verification). |
| MiniCPM5 / `LlmTrait`, CUDA | Independent `cuda_minicpm5/` with `config.rs`, `weights.rs`, `model.rs`, `prefill.rs` and `decode_graph.rs`; official 2B BF16, nested RoPE θ=5e6, Q width `n_heads*head_dim`, last-row generation `prefill`. Decode is a fixed-profile CUDA Graph (`flash_split` GQA attention, M=8 GEMM pad). Prefill is eager: fused RoPE+head-major KV append, FA2 on `sm_87` and CUTLASS FMHA d128 on `sm_110` (`Tq=Tk`), fused SwiGLU on tile-aligned M with packed `silu_mul` fallback. Total context 65792. Official 2B `model_type=llama` is detected as `minicpm5`; aliases `cuda_minicpm5` / `minicpm5-cuda` remain. See its [README](../crates/apxinf-model/src/cuda_minicpm5/README.md). |
| Qwen3 / `LlmTrait`, MLX | Independent `metal_qwen3/{config,weights,model}.rs`; exact 0.6B geometry/context 2048; `bf16-public`, `bf16-compiled` (local functions and decoder blocks), `mixed-w8` (scoped projections, packed tied table, local functions and Q/K Metal fusion). |
| MiniCPM5 / `LlmTrait`, MLX | Independent `metal_minicpm5/` with `model.rs`, `math.rs`, `weights.rs` and `dspark.rs`; official 2B/context 4096; `bf16-public`, `bf16-compiled` (whole decode step and packed residual/norm), explicit `dspark` (compiled draft chain plus target verification). |
| Clef Flash / `SchemaDecisionRuntime`, MLX | Independent `metal_clef/{config,encode,weights,model}.rs`; affine Q4 Qwen3.5 hybrid backbone and BF16 joint schema head, up to 16384 tokens. `auto` (default) selects the composition qualified on the device: on `applegpu_g13s`, optimized GPU kernels (gate GEMM with SwiGLU epilogue, wm1/wn2 split projections, causal convolution and eight-lane recurrence), which passed quality and paired latency gates there; elsewhere the reference. With `coreml`, explicit `gpu-ane-columns` selects 6656 GPU columns and 5632 ANE INT8 columns per MLP in 512-token tiles; this is not device-qualified by the GPU path's evidence. `reference` is the stock MLX-VLM composition. The decision CLI owns its 1 GiB process cache limit; loading the library model leaves the caller's limit unchanged. All compositions prepare the local shapeless decay/beta callable at load for lengths 1, 2 and 16384; this is not whole-backbone/head or Core ML preparation. |
| d3 / `CodeDecisionRuntime`, MLX | Independent `metal_d3/{config,weights,model,profiles,vision,preprocess}.rs`; d3-lite geometry only (18 GatedDeltaNet + 6 non-causal full attention, FP32 255-code readout), no decode or KV cache, plus the `visual.*` tower and multimodal wiring for one still image; `bf16` (also `auto`). Whole-request `Compiled` profiles per prompt length (and image-token count), bounded and evicted under `d3_text_profile_limit`/`d3_text_profile_token_budget`. Registered as `metal_d3`; `capabilities() == VISION`. Video and multi-image requests are not wired. See its [README](../crates/apxinf-model/src/metal_d3/README.md). |

New VLA code should use `Model` for forward computation and `ModelRunner` for
execution ownership. Existing family symbols remain their actual names until
separately migrated; do not rename or import them as part of an unrelated port.
`VlaRuntime` default preparation-policy methods return unsupported, and default
`PreparedInference::status` is `RuntimeManaged`. A successful legacy `prepare`
does not prove graph readiness or PI0.5-equivalent guarantees.

The common loader accepts `model_variant` for all six built-in Python VLA
families and D3, and for every Metal request. Metal admission reaches only a
registered `metal_` factory, and each MLX family parses its variants locally;
the common loader does not infer quantization from a shared CUDA precision
choice. A new Metal family needs no central *variant* admission edit; a name
already claimed by a device-specific intercept does (the d3 family's CUDA
intercept in `AutoModel` is gated to non-Metal devices so `metal_d3` can
resolve). Supporting a new non-Metal family requires updating that admission
check and implementing family-local parsing/validation; registration alone is not
enough. `LoadOptions.config`, Python `config_json`/shape overrides and
`ModelRunner.random` are currently PI0.5-specific. A new family's config belongs
in that family and its loader; use existing named assets where applicable and
extend a shared option only for a demonstrated contract, not by copying
`Pi05Config` or adding unrelated fields to it.

Metal model composition is performance-first and independent of the provisional
cross-backend design. With the `mlx` feature, Metal selection resolves the
registered `metal_<family>` factory: `metal_qwen3`, `metal_minicpm5`,
`metal_clef` and `metal_d3`.
Qwen3 checkpoint detection uses `model_type=qwen3`. Official MiniCPM5-2B is
detected from its 2B geometry even though `model_type=llama`; explicit aliases
remain valid. A `d3-code-readout-v1` package detects as `d3` and resolves to
`metal_d3` on Metal while keeping the CUDA loader for non-Metal devices.
Unsupported families fail instead of silently moving work to CPU. See the
[implemented MLX selection table](mlx-backend.md#implemented-text-selections)
for profiles, compilation scopes and CLI options.

See [Adding a New Model](adding-a-new-model.md#registration-and-public-integration)
for the exact integration sequence and
[PI0.5 preparation](model-lifecycle/lifecycle.md#implemented-pi05-preparation-contract)
for implemented signatures and output-lifetime rules. Capture acceptance for a
new accelerator port is defined in
[Model Execution Wiring](model-execution-wiring.md#accelerator-port-acceptance);
it is not a claim that every existing family has already passed those gates.

## VLA input seam and preprocessing ownership

Separate application and policy preprocessing from model tensor
canonicalization. They have different interfaces, owners, and lifecycle
requirements.

The policy or application adapter owns:

- decoding arbitrary image containers and observation objects;
- mapping robot-specific fields, cameras, joint order, units, and masks into
  the policy's canonical observation;
- image resize or padding when it is not part of the runtime's declared input
  representation;
- experimental and user-defined transforms;
- prompt/token construction, state normalization or discretization, and other
  checkpoint policy semantics; and
- trimming, unnormalizing, and adapting model actions for the caller or robot.

The model runtime owns validation and execution after its declared input seam.
A VLA may declare precomputed patches, resized RGB `u8`, or both as supported
vision representations. If it advertises resized RGB through `VlaContract`,
the input is already decoded and resized to the declared profile. The runtime
may then own checkpoint-fixed pixel normalization, temporal duplication,
patchification, spatial merge or ordering, layout conversion, and dtype
conversion. Keeping those operations on the device allows them to share fixed
buffers and CUDA Graph lifecycle with the model.

This ownership does not turn `VlaRuntime` into a high-level policy. In
particular, image normalization that converts declared RGB into model patches
may be runtime-owned, while state/action normalization, prompt construction,
tokenization, robot mapping, and action postprocessing remain policy- or
adapter-owned. PI0.5 and WallOSS both use this distinction: their native RGB
paths perform model tensor canonicalization in Rust/CUDA, while their Python
policies still construct the model inputs and interpret the model actions.

Autoregressive VLMs expose `LlmTrait::vision_contract`: decoded RGB is the
application seam, while the model owns checkpoint-fixed canonicalization,
image-placeholder expansion and pixel dtype. `vision_preprocess` shares the
pure CPU algorithm used by Qwen3-VL/Qwen38 and the Metal d3 frontage; it is not
an image-container decoder or a backend selector. Text and image chat rendering
share `apxinf-tokenizer`. Registered vision loaders validate local preprocessor
assets before returning a capability. `sequence_capacity` reports allocated KV
capacity (or the admitted bound of a dynamic request allocator), so callers can
reject prompt + generation overflow before inference.

## Five responsibilities inside a model

These are structural responsibilities within the model layer, not sequential
lifecycle stages. The temporal stages are defined in
[Model Lifecycle and Contracts](model-lifecycle.md#seven-stages). Use these roles
to understand a directory rather than requiring a fixed file recipe:

1. **Frontage and contract** — registration, configuration, public runtime
   implementation and capability declaration.
2. **Weight pipeline** — checkpoint keys, transformations, device upload,
   precision-specific representations and tied storage.
3. **Model composition** — model mathematics, layer ordering, residuals,
   attention, conditioning and schedules.
4. **Model runner** — caches, workspaces, prepared shapes, graph capture
   and repeated invocation.
5. **Specification and budget** — derived dimensions, static limits, workspace
   sizing and dispatch invariants.

Files may combine responsibilities in a small first implementation. Split them
when a responsibility becomes independently changeable, not to satisfy a
template.

## Per-model isolation

Each architecture lives under `src/<model>/`. A new model may copy the nearest
implementation to establish a correct vertical slice. It must not grow inside
another model's directory.

Treat a model-family directory as a private architecture module, not as a reuse
library. During an initial port, dependencies follow this matrix:

| Dependency | Allowed |
|---|---|
| `<new_model>` → `apxinf-core` contracts | yes |
| `<new_model>` → safe `apxinf-cuda-new` kernel interfaces | yes |
| `<new_model>` → explicitly shared top-level model modules | yes |
| `<new_model>` → another model-family directory | no |
| another model-family directory changed to accommodate `<new_model>` | no by default; requires a separate shared-seam design and review |

Use another maintained model implementation as evidence for layer ordering, fusion choices,
workspace lifetimes, and safe CUDA calls. Copy the architecture-specific code
needed by the new model and rename its concepts locally. Reusing an optimized
runtime means reusing those proven patterns and model-neutral interfaces; it
does not mean importing the other family's config, weights, model, runner,
backend seam, cache, or graph modules.

Extract a shared architecture module only after both model implementations are
maintained, independently tested, and demonstrate the same stable semantics and
lifecycle. Make that extraction a separately reviewable design change. A new
port alone is not evidence for moving code out of either family.

When a family already has `backend.rs`, import its concrete CUDA resources
and safe operations through that file. PI0.5 uses it as a re-export/type-alias
module, not an abstract backend provider. A new family need not add a wrapper
with forwarding methods to satisfy this convention. This keeps
accelerator changes from rewriting the directory topology.

## Model/backend boundary

The backend exposes tensors, device movement, and model-neutral operations. The
model composes them into an architecture.

If a name describes a device operation or kernel API, it may belong in the
backend. If it describes a layer, residual path, decode step, action head,
schedule, or model family, it belongs in the model layer.

Portable models use `dyn Backend`. Optimized runtimes may use concrete backend
facilities for fusion, graph capture, or transfers that should not enlarge the
portable trait. Trait is the floor; concrete types are the ceiling.

ApxInf currently concentrates on CUDA backends, and the maintained model set
does not yet provide enough repeated fusion cases to justify a stable abstract
interface for every high-performance composition. Following YAGNI, broadly
useful primitive operations may live on `Backend`, while optimized CUDA model
paths call safe model-neutral fused functions through the model directory's
CUDA seam. This direct safe call is intentional; raw FFI remains forbidden.

Revisit that boundary when multiple maintained models or hardware backends need
the same semantic fusion and lifecycle contract. At that point, extract the
smallest common interface supported by those implementations instead of
forecasting variants through optional flags today. Moving a proven fusion
behind a trait later is an architectural evolution, not a prerequisite for its
first correct optimized use.

A fused mega-kernel still lives in the backend as a kernel implementation, but
the model chooses when its semantics match. The backend does not import the
model type.

## Dependency rules

- Registration may assemble configuration, weights, model, and runtime.
- Weight code may depend on configuration and model-neutral transfer or
  quantization facilities; it does not depend on model/runner types.
- Model composition reads weights and dimensions; it does not depend on a
  runner or capture implementation.
- Model runners invoke a narrow model interface or model-owned function;
  they do not recreate model mathematics.
- Shape and budget definitions remain leaf concepts.
- Debugging and profiling may cross these responsibilities without owning
  correctness semantics.

## YAGNI boundary

One implementation is evidence for a model, not evidence for an abstraction.
Prefer local duplication while architecture, shapes, precision behavior, or
lifecycle are still moving.

Refactor after repeated maintained implementations demonstrate an identical
seam. The extracted module must be model-neutral, reduce dependency surface,
and avoid family switches. If callers need many options to recover their old
behavior, the commonality is not stable enough.

## Review checks

- The new architecture has its own directory.
- The product diff neither imports nor modifies another model-family directory
  for the new architecture. Any exception points to an explicitly shared module
  and a separately approved extraction design.
- No backend crate imports model types or model-family concepts.
- Model code reaches CUDA through its declared seam.
- Weight transformations occur at load time where possible.
- Model mathematics has one owner.
- Prepared execution binds every allocation/dispatch-relevant shape.
- Shared code is backed by repeated maintained use, not a forecast.

Run `verification/checks/model_family_boundaries.sh` to reject direct Rust references
from one model-family directory into another. The check complements review: it
cannot determine why an existing family was modified. The
`apxinf-model` integration test runs the same check during the normal Rust test
suite.

## PI0.5 migration pilot

`LoadOptions.autotune` controls cuda-new GEMM and Attention tuning on recipe misses;
the standalone `pi05_bench --autotune` controls the same behavior through its
context. Both default to cache reuse/fallback without benchmarking. With no
explicit recipe directory, the backend uses the shared hardware/toolkit tuning
directory alongside legacy `tactics.json`, but never reads that JSON. Directory
selection is independent of the JSON's existence. See `configs/tuning/README.md`.

Static-FP8 preparation preserves the legacy quantization sequence: compute one
absmax scale on the original host values for each packed projection group,
round those values to FP16, upload them, then call cuda-new's
`FixedScaleE4m3` GPU operator. Do not replace it with direct host F32-to-FP8
encoding: that changes the rounding contract. The model-owned regression
`gpu_weight_quantization_matches_legacy_bytes` checks this boundary against
the legacy GPU implementation; the legacy dependency is test-only here.

PI0.5 uses one statically dispatched `Pi05Model` with bf16/fp8_static/int8_dynamic
Blocks. `load.rs` selects model_variant and materializes fixed assets;
`model_runner/runner.rs` owns private request state and plan validity;
`model_runner/prepare.rs` owns the shared
warmup/capture path and graph resources. `weights/` groups checkpoint mapping,
parallel device representations and fixed calibration data. Runtime compatibility
files and aliases have been removed. Typed computation dispatch and BF16 calibration
are private to `model/`. Preparation resource contracts also belong to `model`;
`model_runner` owns allocation/capture and invokes calculation without a reverse
model-to-runner dependency. Python Policy retains encode/decode context and holds
the native `ModelRunner` binding. `AutoPolicy` and Rust `AutoModel` are separate
construction entry points; `LoadedModel` remains the Rust loading-result enum.
See the [implemented component view](model-lifecycle/architecture.md#implemented-pi05-pilot-stage-2),
[callable lifecycle contract](model-lifecycle/lifecycle.md#implemented-pi05-preparation-contract)
and [migration tracker](model-lifecycle/migration.md) for qualification and scope.
WallOSS follows the same model/, model_runner/ and weights/ split ([WallOSS](walloss.md)).
GR00T retains its previous implementation pending its own stage.

## Public VLA variant selection

All six Python VLA policies accept `model_variant` and pass it unchanged to
`ModelRunner.load` / `LoadOptions.model_variant`. Python policy `precision`
is rejected. PI0.5, SmolVLA, Qwen-Drive and WallOSS select their implementations
in their model-local loaders. WallOSS selects BF16 or dynamic FP8 directly;
it does not convert through `ModelPrecision`. GR00T and PI0-FAST keep a single
family-local `config::load_precision` adapter for their legacy executors.
The generic loader only admits model names; it does not interpret variant names.

| Family | Public variants |
| --- | --- |
| PI0.5 | auto, bf16, fp8_static, int8_dynamic |
| WallOSS | auto, bf16, fp8_dynamic |
| SmolVLA | bf16, fp16 |
| Qwen-Drive | auto, bf16 |
| GR00T | auto, bf16, fp8_static, int8_dynamic (hardware restrictions still apply) |
| PI0-FAST | auto, bf16, fp8_static |

CPU CI exercises each policy through AutoPolicy up to the actual native load
signature and tests the Rust selection/adaptation rules. It does not establish
GPU numerical or performance parity.
