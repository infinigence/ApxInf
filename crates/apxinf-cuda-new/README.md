# `apxinf-cuda-new` Architecture Contract

`apxinf-cuda-new` provides stable CUDA L3 semantic interfaces to the model layer and selects and prepares a provider kernel for the same semantic in the native layer. GEMM and Attention are the two operator families currently integrated, not the full set of types supported by the framework.

Preparation and graph capture have different owners. GEMM and Attention may own persistent native executions because they select providers and configurations. Fixed operators enqueue directly on the active stream. A model or execution phase owns the CUDA Graph; use `PreparedPhase` when a phase contains both direct fixed operators and persistent GEMM/Attention executions.

- Current public interfaces and mathematical semantics: [L3 operator catalog](cuda-operator.md)
- Workflow for adding or extending a kernel: [Adding New Kernels](../../doc/adding-new-kernels.md)

The norm family exposes exactly three caller-owned L3 entries:
`ops::norm::norm(ctx, NormArgs)`, `ops::fused_add_norm(ctx, FusedAddNormArgs)`,
and `ops::residual_add(ctx, ResidualAddArgs)`. RMS/Layer statistics, affine
form, gating, rounding order, numerical compatibility and optional quantization
are fields rather than additional function names. Norm Spec version 10 carries
the common operation/statistic/affine/gate/quantization axes directly; the
previous nine-value combination semantic is rejected. Grouped adaptive affine and gated residual layouts use explicit group geometry and staged BF16 numerical policy; legacy vector styles retain their existing dispatch. `fused_add_norm` also composes grouped gates with independent grouped adaptive LayerNorm, retaining both BF16 outputs and the staged reduction/rounding order. For 16-byte-aligned 2048-column inputs, four independent warp rows share a CTA; other alignment uses the existing packed or staged fallback. Tail rows and group boundaries retain the same contract. The warp path uses separate rounded BF16 pair multiply/add instructions for gates and affine transforms, preserving every staged BF16 boundary. The planning-compatible
weighted-adaptive and unit-offset-gate implementations are selected behind the
same three L3 entries while their remaining private launch ABIs are retired.
GEMM Spec version 10 adds the mixed-input `BlockScaledWeight` contract:
BF16 activations, canonical output-major NVFP4 weights and row-major block
scales, with a device F32 global multiplier. The model calls ordinary `gemm`;
the native zero-workspace SIMT candidate decodes weight blocks while reading
and leaves activations in BF16. Selection, recipes, preparation, sessions and
Graph ownership use the existing GEMM lifecycle. Older Specs are rejected;
`GemmNumerics` remains part of the execution and recipe key.
The weight-only candidate exposes thread geometry only as internal GEMM
configurations: one/two-row tiles can use four, eight or sixteen cooperating
lanes per output column when K permits. The existing autotuner selects and
persists the configuration; other tiles use smaller thread blocks. Weight
decoding and geometry stay below the GEMM API. Weights and scales remain live
device bindings on every launch, including Graph replay; no immutable-weight assumption or device
workspace is introduced. Candidate version 2 invalidates its earlier recipes.

The fixed-sm110 staged exact GELU registry includes an independent CUTLASS
lookup candidate (implementation 12, six configurations). Preparation builds a
128 KiB device table from the original erf formula for every BF16 input bit
pattern. The epilogue indexes it after the same BF16 accumulator rounding and
returns the same rounded BF16 result. Each prepared execution owns its table;
its resource requirement includes the table and any kernel workspace. Capture
retains that execution, and enqueue performs no table allocation or generation.
The original implementation 11 remains available with zero workspace.
Selection uses the normal recipe fingerprint and autotuning path; on a recipe
miss the fallback tries the CUTLASS candidates newest-first so the lookup-table
epilogue is the untuned default for this semantic.

Plain BF16 cuBLASLt includes an independent 128x224 / 2x1x1 tile family
with stable configurations 72–79 on CUDA 13. The provider validates algorithm
capability, descriptor legality, alignment and workspace during preparation.
The extended sweep (configurations 8–79: per-heuristic custom options plus the
explicit tile) is gated on the M=1764 plain-BF16 geometry that only the Cosmos
Policy joint-latent family produces. Every other family keeps the eight
heuristic ranks, so first-run autotuning cost and its previously validated
accumulation orders are unchanged. Existing heuristic configurations retain
their identities.

## Operator Layers: L3 to L0

L0-L3 here describe only the CUDA operators inside `apxinf-cuda-new`, not the model, policy, and serving layers in the repository root documentation.

| Layer | Responsibility | Input → Output | Main Interfaces and Directories |
| --- | --- | --- | --- |
| L3 Semantic (Rust) | Define the complete model-visible mathematical semantic and tensor contract | `CudaContext + Args` → `Result<()>` | `ops::<semantic>`; `src/ops/<operator>/` |
| L2 Execution (Rust) | Validate and normalize tunable L3 calls; manage persistent execution state when the operator needs it | L3 Args → `Spec + Policy + Bindings` → opaque native handle, or direct stream enqueue for fixed kernels | `normalize`, `prepare/execute`, Rust FFI declaration; `src/ops/`, `src/workspace.rs`, `src/graph.rs` |
| L1 Native operator (C++) | Implement the C ABI; perform recipe lookup, kernel selection, autotune, fallback, candidate/provider prepare, and enqueue | `Spec + Policy + Bindings` → native `Execution` | `*_prepare/*_enqueue/*_destroy`, registry and candidate callbacks; `native/adapters/`, `native/framework/` |
| L0 Kernel | Perform the actual GPU computation | provider launch arguments → GPU work | custom CUDA, FA2, CUTLASS, cuBLAS/cuBLASLt; `native/kernels/` or vendor API |

```text
L3 Rust → L2 Rust │ C ABI │ L1 C++ → L0 CUDA

L3: no provider       L2: no candidate selection
L1: owns selection    L0: no recipe/fallback/model logic
```

Not every GPU primitive is a public L3 semantic. Fixed model-building blocks
may remain direct stream enqueues and are captured by the model/phase graph.
Only operators with persistent native state use `ExecutionSession`.

## Call Chain

```text
L3  Rust semantic API
L2  normalize → ExecutionKey/session cache → Rust FFI call
                     ───── C ABI boundary ─────
L1  recipe/selection → candidate/provider prepare → native Execution
L0  CUDA kernel or vendor API
```

```text
prepare: L2 → L1 *_prepare → recipe/selection → native Execution
run:     L2 → L1 *_enqueue ───────────────────→ L0 launch
capture: prepare_with_session once → capture/with_session reuses Execution
```

## Six Core Objects

| Object | Layer | Composition | Relationship to Other Objects |
| --- | --- | --- | --- |
| Semantic | L3 | Public mathematical semantic, tensor contract, and semantic ID | One Semantic has one independent candidate registry; L3 exposes it publicly |
| Provider | L1 (adapts L0) | Implementation-stack identity, such as FA2, CUTLASS, cuBLAS, or custom CUDA | One Provider can supply multiple Candidates; the Provider name does not enter the L3 API |
| Candidate / Implementation | L1 | Provider ID + implementation ID/version + capability attributes + callbacks | Registered under one Semantic; can enumerate multiple Configurations |
| Configuration | L1 | A stable configuration number defined by the Candidate | Has meaning only under its owning Candidate |
| Recipe | L1 | The Candidate's stable identity + one Configuration | Value in the recipe cache; records the winner but does not store pointers, handles, or provider state |
| Prepared Execution | L1; L2 holds an opaque handle | Current `Spec + Bindings + device + Candidate + Configuration + policy-derived limits + provider state/resources` | Prepared again from a Recipe or the current selection result; can be enqueued multiple times and is valid only in the current process |

Composition:

```text
Semantic → Registry<Candidate>
Provider + implementation identity + callbacks → Candidate
Candidate identity + Configuration → Recipe
Recipe key → Recipe
Current Spec + Policy + Bindings + resolved Recipe → Prepared Execution
Prepared Execution → Candidate enqueue → Provider → L0 kernel
```

```text
Registry = Candidate container          # not a seventh core object
Recipe   = winner identity              # not executable
Recipe hit → resolve Candidate → validate → prepare → Execution
```

## Three Kinds of Cross-Layer Data

| Data | Contents | Bound to the Current Call |
| --- | --- | --- |
| `Spec` | Normalized problem description: semantic, shape, dtype, mask, layout, alignment class, and so on | No; equivalent calls can share it |
| `Policy` | Constraints such as workspace, graph-safe, deterministic, and whether tune/fallback is allowed | Some fields affect selection or prepared state |
| `Bindings` | Addresses, stream, and actual dynamic values for this call, such as `alpha` and attention scale | Yes |

## Key Interfaces

| Interface | Layer | Responsibility |
| --- | --- | --- |
| `ops::<semantic>(ctx, args)` | L3 Rust | The only model entry point; expresses the complete mathematical semantic without exposing a provider |
| `normalize(ctx, args)` | L2 Rust | Validate the L3 contract, produce `Spec + Policy + Bindings`, and keep storage alive |
| Rust `prepare/execute` | L2 Rust | Look up the execution cache; create or enqueue an opaque native execution through FFI |
| `*_prepare(..., &execution)` | L1 C++ | Perform recipe/selection and create all provider state/resources outside capture |
| `*_enqueue(execution)` | L1 C++ | Submit only prepared work to the bound stream; must not select, allocate, or synchronize |
| `*_destroy(execution)` | L1 C++ | Release provider state and resources |
| `registry(spec.semantic)` | L1 C++ | Return the candidates eligible for the semantic |
| `supports(spec)` | L1 C++ | Declare the candidate's correctness domain, not a performance hint |
| `alignment_requirements/resource_requirements` | L1 C++ | Declare address and resource constraints before prepare |
| `enumerate_configs` | L1 C++ | Return every configuration that requires independent selection or benchmarking |
| `framework::autotune(problem, report)` | L1 C++ | Only iterate, time, and return a winner; does not interpret semantic or fallback |

```text
*_prepare → *_enqueue [0..N] → *_destroy
```

## Keys and Caches

| Cache | Layer | Key → Value | Lifetime |
| --- | --- | --- | --- |
| Execution cache | L2 Rust | `ExecutionKey → Rc<Execution wrapper>` | One `ExecutionSession` |
| Recipe cache | L1 C++ | `exact recipe key → Recipe` | Native runtime memory; optional disk persistence |

### Execution Key

| Component | Attention | GEMM |
| --- | --- | --- |
| Problem | Complete normalized `Spec` | Complete normalized `Spec` |
| Device and execution location | device, Q/K/V/offsets/output addresses, stream | device, A/B/bias/scales/output addresses, stream |
| Actual dynamic values | Bit patterns of `scale` and `output_scale` | Bit patterns of `alpha` and `output_scale`; B version/immutable flag |
| Policy affecting prepared state | workspace limit, graph-safe, deterministic | workspace limit, graph-safe, deterministic |
| Excluded from key | `online_tune`, `allow_fallback`, `cache_dir` | `online_tune`, `allow_fallback`, `cache_dir` |

### Exact Recipe Key

| Component | Contents |
| --- | --- |
| Cache/build namespace | recipe schema version, operator build fingerprint, compiled CUDA toolkit |
| Runtime environment | GPU compute capability, SM count; compatible CUDA runtime/driver version; GEMM also includes the cuBLASLt version |
| Attention equivalence class | semantic, input/output dtype, mask, batch, Q/K tokens, key capacity, Q/KV heads, head dim, query start, segments/max segment, default-scale predicate |
| GEMM equivalence class | semantic, M/N/K, A/B/accumulation/output dtype, quantization, B immutable, unit-alpha/unit-output-scale predicates |
| Candidate eligibility | Alignment class for each binding, workspace limit, graph-safe, deterministic |
| Excluded from key | Raw pointers, stream, input contents, actual scale, B version, device UUID, cache dir, tune/fallback switches, Attention offsets contents |

### Other Identities Are Not a Second Recipe Key

| Name | Purpose |
| --- | --- |
| Build fingerprint | One field of the recipe key; changes to candidate/kernel/ABI/framework build inputs make old recipes miss |
| Recipe value | `(provider_id, implementation_id, implementation_version, configuration)`, the winner, not a key |
| `.recipe` filename | FNV-1a hash of the exact recipe key, used only to locate the file; the complete key is still stored and compared inside the file |
| Typed cache `TypeId` | Separates different Rust `ExecutionKey/Execution` types; does not express operator equivalence classes |
| Prepared sequence identity | Verifies that prepare and capture use the same operator order; does not participate in recipe lookup |

### Recipe Hit Rules

| Condition | Behavior |
| --- | --- |
| Key mode | Exact key only; no compatible/bucket key |
| hit and identity, supports, configuration, policy, and prepare are all valid | Create the execution directly without benchmarking |
| miss, corruption, or failed validation after a hit, with context tuning enabled and `online_tune=true` | Fully benchmark every legal candidate/configuration |
| no usable recipe and fallback allowed | Use the baseline explicitly marked for the semantic; do not persist it as a tuned winner |
| no usable recipe and both tune/fallback unavailable | Return cache miss/unsupported |
| Persistence condition | Real prepare of the tune winner succeeds |

### Default Persistence and Autotune

GEMM and Attention resolve `Policy.cache_dir=None` to
`configs/tuning/nvidia/<device-family>-sm<version>/cuda<major.minor>-cublas<major.minor>/`,
relative to the working directory. This is the legacy hardware/toolkit directory:
new `.recipe` files coexist with `tactics.json`, but do not read, convert, or depend
on that file. Explicit directories override the default; `Some("")` disables disk
persistence. Recipe writes remain best-effort, so the directory must be writable
for reuse across processes.

`CudaContext::new` continues to allow per-operator online tuning.
`CudaContext::new_with_autotune(device, false)` disables benchmarking for the entire
context, even when individual operator policies allow it; valid recipes still load.
PI05 production uses `LoadOptions.autotune` (Python `autotune=True`), and
`pi05_bench --autotune` enables the same miss-triggered tuning. Both production and
benchmark default to cache-only/fallback, not tuning. Tuning occurs at first eager
execution or prepare, never inside graph capture or steady-state replay. A warm
cache does not retune just because `--autotune` is present.

## Session / CUDA Graph State Machine

| Stage | Entry Point | Allowed | Forbidden/Failure Conditions | Result |
| --- | --- | --- | --- | --- |
| Prepare traversal | `prepare_with_session(&session, forward)` | recipe lookup, autotune, native prepare, provider resource creation, execute and record order | nested session | session typed execution cache + prepared sequence |
| Capture traversal | `capture(&ctx, || with_session(&session, forward))` | Hit executions in the same order and enqueue | cache miss, order change, device/stream change, native prepare | `CapturedGraph` |
| Eager reuse | `with_session(&session, forward)` | Reuse the same executions outside capture | cache miss or order change | asynchronous enqueue |
| Replay | `CapturedGraph::replay()` | Launch the instantiated graph | changing the captured structure | GPU work |

The graph retains the executions and storage used during capture. The recipe key does not contain raw pointers; fixed addresses and the stream belong to the Rust execution cache key.

## Directory Responsibilities

| Layer | Path | Sole Responsibility |
| --- | --- | --- |
| L3 Rust | `cuda-operator.md`, public APIs in `src/ops/<operator>/` | semantic, Args, and model-visible contract |
| L2 Rust | normalize/execution in `src/ops/<operator>/`, `src/workspace.rs`, `src/graph.rs` | ABI lowering, execution cache, session and CUDA Graph lifecycle |
| L2/L1 ABI | `src/ffi/abi/`, `native/include/apxinf_cuda/` | Stable Rust/C boundary and opaque execution handle |
| L1 C++ | `native/adapters/<operator>/` | recipe key, registry, selection, fallback, candidate/provider state, and prepared execution |
| L1 Shared | `native/framework/` | Operator-independent registry, autotune, recipe I/O, and error boundary |
| L0 | `native/kernels/` | Kernel source, template instances, and vendor tree |
| Build | `build_support/`, `build.rs` | Build target, build fingerprint, and native compilation |

## Change Matrix

| Change Type | Required Changes | Possible Changes | Must Not Change |
| --- | --- | --- | --- |
| Reuse an existing semantic | Model call site | Args/policy | registry, framework, ABI |
| Extend a candidate shape/dtype | candidate `supports`; provider/kernel; all-candidate tests | alignment/resource/config; build inputs | add a semantic, framework |
| Add a candidate | identity/version; all callbacks; correct semantic registry; tests | provider file, kernel, build.rs/fingerprint inputs | Rust L3 API, common autotune |
| Add a provider | provider callbacks/state; dependency and build integration; candidate registration | vendor provenance/patch | framework provider branch, model provider branch |
| Add a semantic | Rust Args/normalize/export; ABI enum/Spec; independent registry; fallback; catalog/tests | new fields, provider/kernel, ABI version; exact key/autotune when tuning is required | reuse another semantic's selection domain |
| Change candidate behavior/performance | implementation version or a build fingerprint covering the change; regression tests | recipe schema/key version | continue reusing old recipes that are no longer equivalent |

Every candidate must be tested on the inputs it claims to support, not only when it becomes the final autotune winner. See [Adding New Kernels](../../doc/adding-new-kernels.md) for complete testing and acceptance steps.

### FP8 GeGLU migration coverage

For `GemmGeglu`, public weights remain row-major `[K, 2N]` (gate, then up).
The SM100-family registry includes the legacy three-view shape
`M=778, 2N=32768, K=2048`: `cublasLt+cutlass-split-geglu` first writes
the FP16 gate projection with a **32768-element row stride**, then invokes the
existing CUTLASS up-projection/GeGLU/E4M3 epilogue. Its recipe identity is
`(3, 5, 1)`; configuration `3 * heuristic_rank + schedule` combines eight
cuBLASLt heuristic ranks and the three legacy CUTLASS schedules. The gate
allocation is `M * 2N * sizeof(F16)` plus any cuBLASLt workspace.
The split candidate requires positive alpha; prepare rejects non-positive
alpha so the normal recipe/fallback policy can select another implementation.

The native FP8 GEMM plus standalone GeGLU candidate remains in the same
competition; the model does not force a fused provider. E4M3-output vendor
GeGLU uses the legacy FP16 projection rounding and packed epilogue, including
the non-tuned cuBLAS fallback. This also keeps the M778 fallback within the
default 256 MiB resource budget. M522/M533 retain their dual-GeGLU candidate;
M789 has no legacy split candidate and PI0.5 retains its decomposed route.

`gemm_geglu_three_view_all_candidates_match_torch` covers eager and graph
outputs with unit and non-unit scales. The framework regression covers recipe
restoration, all three split schedules, resource rejection, and unsupported
M789/configuration rejection. Changing these adapter sources invalidates old
recipes through the normal operator build fingerprint.

### Prepared volume convolution

`Conv3d` extends the volume family beyond `Unfold3d`: it owns the full BF16
cross-correlation, not just neighborhood extraction. Its ABI v1 embeds the
Unfold3d v1 geometry and adds output channels, immutable weight binding and a
total workspace limit. `PreparedConv3d::new` defaults to no online tuning and
allows the deterministic baseline. `with_policy` accepts a provider-neutral
`Conv3dPolicy` with tuning, fallback and cache-directory controls. The baseline
uses optional legacy cuDNN, then tiled lowering/GEMM when direct convolution is
unsupported. Opt-in tuning compares that baseline with explicit cuDNN backend
engine/knob configurations through the common framework autotuner. Backend
configurations currently require sm110 and actual cuDNN 9.20; unsupported
plans are rejected at prepare. FP32 accumulation, deterministic operation and
Graph-safe enqueue remain mandatory.

Exact recipes include the Conv3d build fingerprint, geometry, alignment classes,
resource limit and GPU/toolkit/library identity. A hit reconstructs and validates
the selected configuration. A miss tunes only when both policy and context allow
it; otherwise it uses the explicit baseline if fallback is allowed. Untuned
fallbacks are not written as winners. Recipes live in the requested directory;
with an empty directory, each preparation tunes or follows its fallback policy.
A Conv3d-owned mutex serializes preparation and persistent writes. Selection
state therefore leaves the shared runtime and unrelated operator fingerprints
unchanged. Tuning uses isolated output, while each
execution owns its packed weights, transformed input, workspace, descriptors
and variant pack. All resources are prepared before capture and bound to one
stream; enqueue errors propagate without switching implementations.

cuDNN is an optional system dependency, not vendored: Linux builds with
`cudnn.h` discover `libcudnn.so.9` via `dlopen`; builds without the header or
runtime library retain the lowering baseline. This adapter uses unmodified
NVIDIA cuDNN 9 C API declarations (validated against 9.20 on Thor); installing
cuDNN is subject to NVIDIA's cuDNN license. No third-party implementation source
is copied into the repository. Packed weights and asymmetric padding are owned
by this operator. The CUDA build tracks its native adapter/kernel/header inputs;
there are no persisted convolution recipes requiring a separate fingerprint.


`rms_norm_apply_precomputed` combines per-head BF16 RMSNorm with a precomputed
FP32 rotary table. Its dedicated fixed ABI v1 leaves the general RoPE v6 ABI
unchanged. The native adapter selects the 128-dimensional fused implementation
or the explicit existing Norm-then-RoPE baseline. Both retain the intermediate
BF16 rounding; neither allocates or tunes during enqueue. Graph capture retains
input, weight, table and output storage. This fixed selection does not use
recipes or change the common tuning framework.

The additive GEMM semantic `gemm_gelu_exact` retains the Spec v10 layout and
existing semantic IDs. ID 6 explicitly rounds the FP32 accumulator to BF16
before exact erf GELU and rounds the activation to BF16. Its independent
registry provides a cuBLAS baseline and prepared SM110 CUTLASS epilogues.
The CUTLASS epilogue declares no source matrix (`ElementSource = void`),
matching its accumulator-only computation and allowing the builder to select
the corresponding shared-memory and store pipeline. Existing tanh GELU
semantics are unchanged.

The SM110 BF16 d384 single-head dense attention candidate preserves full FP32
probabilities and FP32 V accumulation, with separately tunable serial/parallel
softmax. Its owned cuBLAS resources are prepared before capture; the exact
recipe key includes the runtime cuBLAS version. That added key component
intentionally invalidates every previously written Attention recipe, so the
first run after upgrading re-selects instead of restoring a choice that was made
under a different cuBLAS. See the operator catalog for
geometry, workspace and numerical constraints. Thor Cosmos BF16 five-step
model and graph/lifetime qualification passes.

The persistent-scheduler FMHA candidate (`cutlass-fmha-persistent-sm100`,
provider 3 / implementation 2) is pinned to the same 1764-token joint-latent
geometry. It is a distinct identity from the per-tile CUTLASS candidate, so a
recipe never crosses between them, and a recipe miss prefers it explicitly
before falling back to FA2. Without that preference the untuned path would
select FA2 and silently lose the persistent 2-CTA cluster.

`channel_l2_norm_silu` composes staged BF16 channel-L2 normalization and
SiLU through the Norm family (additive operation 3, unchanged Spec layout).
The normalized result rounds to BF16 before SiLU, retaining the separate
operator rounding boundary. It accepts the same `ChannelL2NormArgs`, including
exact input/output aliasing, and supports only unquantized weighted BF16
channel-L2. For at least 1024 rows, the 96/192-channel fused BF16 paths uses eight-element
loads/stores and four lanes per row when input, weight and output are 16-byte
aligned. Other alignments retain the warp kernel, as do large 384-channel
rows; other shapes use the generic fused kernel. All preserve the existing
reduction tree, BF16 boundaries and exact input/output aliasing.
No preparation allocation, tuning, or graph replay allocation is introduced.
Thor Cosmos full-model qualification passes with bitwise unchanged VAE and
full-joint outputs. Real AutoPolicy pooled median is 445.39 ms; the full
backend suite reports 202 passed, 0 failed, 20 ignored.

### BF16 plain GEMM cuBLASLt custom options

The existing plain-GEMM cuBLASLt candidate retains configurations 0–7 as
heuristic ranks. Unquantized BF16 input/output with FP32 accumulation additionally
exposes configurations `8 + 8 * rank + option` for ranks/options 0–7. These are
model-independent selection candidates, not an override of a known shape.
Preparation checks the algorithm's custom-option capability, sets the option,
runs `cublasLtMatmulAlgoCheck`, and verifies total resource usage before device
allocation. Unsupported configurations are rejected; enqueue uses only the
prepared algorithm. Other semantics, quantized paths and output types retain
their existing configuration set. The GEMM build fingerprint invalidates old
recipes normally, and baseline fallback behavior is unchanged.

Independent periodic CPU references cover every executable configuration at
small and real square/downprojection sizes, in eager and Graph execution.
A Thor regression checks configuration51 restoration, zero workspace,
unsupported-output/configuration rejection and graph resource retention.

### Bias/residual channel normalization

`fused_add_channel_l2_norm_silu(FusedAddChannelL2NormArgs)` materializes both
`hidden = bf16(bf16(input + bias) + residual)` and its staged channel-L2
normalization followed by SiLU. An absent bias or residual omits that addition;
all existing BF16 normalization boundaries are retained. Matrices are contiguous
BF16 `[rows, cols]`; weight and optional bias are `[cols]`, and epsilon is finite
and positive. The two outputs must be disjoint. Either may exactly alias input
or residual; partial activation overlap and output overlap with weight/bias are
rejected by both the safe API and native adapter.

The stateless Norm backend fuses aligned 96/192-channel rows when `rows >= 1024`.
Other legal sizes and alignments use the staged pointwise update followed by the
existing channel normalization kernel. No scratch allocation or persistent
state is required. CUDA Graph callers retain all bound storage through replay.
The Norm Spec version is 10; its layout and the GEMM recipe contract are unchanged.

### Provider scratch lifetime

`ProviderWorkspace` is a runner-owned pool, separate from each profile's
activation `GraphWorkspace` and persistent KV/state. Construct sessions with
`ExecutionSession::with_provider_workspace` to share temporary storage between
serial profiles. The pool partitions by device and stream; one operator's
simultaneous temporaries receive disjoint 256-byte-aligned slices. Growing a
block preserves all previous graph bindings. Executions retain borrowed storage
but do not allocate a permanent scratch copy per operator. Standalone operators
without a session keep their own temporary storage.

Vendor GEMM workspace/unpack/dequantization/projection and custom/FA2/CUTLASS
FMHA attention scratch participate. Constants, the opaque NVFP4 GEMM workspace,
and the segmented FA2 LSE buffer remain private. Candidate tuning uses isolated
temporary allocations. If the shared block cannot be allocated for lack of
device memory, the execution keeps the private scratch its native prepare
already allocated instead of failing. A new `prepare` traversal reuses matching
cached executions. Sessions retain them until drop by default, allowing
variable-length eager runners such as PI0FAST to reuse later decode steps after
multiple shorter requests. Runner authors can opt in with
`ExecutionSession::retire_stale_bindings()` before cloning the session; then
bindings unused for two prepare traversals are retired after a successful
traversal. This policy does not change provider scratch sharing. Old captured
graphs retain the executions and buffers they actually reference.

The fixed routed-MoE baseline (`ops::moe`) provides softmax/top-k dispatch,
NVFP4-weight/BF16-activation experts (W4A16), shared experts and weighted combine.
It has no autotuning or AOT dependency and enqueues on the context stream with
caller-owned buffers. It is a correctness path, not the Final branch's fused
W4A4 performance path. See the catalog for supported domains and test commands.
