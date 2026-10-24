---
name: model-port-workflow
description: Port a reference LLM, VLM, or VLA model into an ApxInf-native, fully GPU-resident execution path with private evidence, model-layer isolation, kernel-gap handling, and end-to-end verification. Use when adding a model family, migrating a checkpoint/runtime, assessing operator coverage, or preparing a model-port review.
---

# Model Port Workflow

## Required reading

Resolve the ApxInf checkout/worktree being modified first. All repository paths
below refer to that checkout, even when this skill is loaded through a global
symlink pointing at another checkout. Read its `AGENTS.md` for artifact placement,
then read the relevant documents from that same source revision:

1. [`doc/porting-workflow.md`](../../doc/porting-workflow.md) for the complete
   evidence and acceptance sequence.
2. [`doc/adding-a-new-model.md`](../../doc/adding-a-new-model.md) before creating
   or changing model-layer code. Follow its separate-directory and YAGNI rules.
3. [`doc/model-layer-architecture.md`](../../doc/model-layer-architecture.md)
   for the canonical module names, responsibility table, dependency direction
   and current family/option limits before deciding code placement.
4. [`doc/model-execution-wiring.md`](../../doc/model-execution-wiring.md) before
   composing model/Blocks calls, preparing a runner, or deciding that optimized
   coverage is missing. Its accelerator acceptance section defines the native
   GPU and required capture gates. For Apple Silicon MLX, also read
   [`doc/mlx-backend.md`](../../doc/mlx-backend.md) for the separate compiled
   execution/storage contract; never report MLX compile as CUDA Graph replay.
5. [`doc/adding-new-kernels.md`](../../doc/adding-new-kernels.md) whenever
   operator, dtype, layout, shape, or hardware coverage is missing.

Read each selected document completely. Treat them as instructions, not
background material.

## Assign module ownership before implementation

Use `doc/model-layer-architecture.md#current-module-names-and-responsibilities`
in the selected checkout as the source of truth. The port plan must name the
actual family-local owner for each responsibility:

| Responsibility | Placement / interface |
| --- | --- |
| Checkpoint config, implementation selection and construction | family `config`/`load`; existing Rust registry and `AutoModel` |
| Forward order, modality connections and flow schedule | family `Model`; precision-specific composition in Blocks where needed |
| Request binding, RNG, preparation, graph/cache lifetime | family `ModelRunner` implementing `VlaRuntime` for VLA |
| Text KV/position, fallible preparation and full logits | family `LlmTrait`; generation `prefill` may return the final row after consuming the complete prompt |
| Host mapping, packing, device weights, fixed calibration | family `weights` |
| Public observation and action semantics | Python `<Family>Policy`, existing native `ModelRunner` binding |
| Device operation or kernel gap | safe model-neutral backend API, then provider implementation |

For PI0.5 these are `model/`, `model_runner/`, `weights/`, `load.rs` and the
existing policy. `ModelVariant` is private precision dispatch; `LoadedModel`
remains the common loader result. `StepModulation` names computed per-step
scale/shift/gate tensors. Use current source symbols for unmigrated families.
A single-implementation model does not need a variant enum, generic Blocks or
additional wrapper just to match PI0.5. Keep model and weights independent of
runner/capture types; keep concrete precision dispatch out of the runner.

New accelerator ports must satisfy
`doc/model-execution-wiring.md#accelerator-port-acceptance`: ApxInf-native GPU
computation, explicit public transfers, and required fixed-profile capture.
For an MLX target, the backend-specific compiled execution contract applies;
its explicit IO, scope, warm-resource and eager/compiled checks replace neither
numerical validation nor device residency. CUDA capture requirements remain
unchanged. External engine and CPU paths are private references only. A required missing
device/capture path is a blocker, not performance debt. Existing-family status
and historical GPU evidence do not prove a new family's acceptance.

For the implemented native MLX selections, Qwen3 `bf16-compiled`
prepares local norm/RoPE and decoder blocks, while `mixed-w8` uses local
functions, scoped W8 weights and the Q/K Metal fusion. MiniCPM5
`bf16-compiled` prepares the complete decode step with packed residual/norm;
its explicit `dspark` variant adds the compiled draft chain and target
verification schedule. Use the exact scope/profile table in `doc/mlx-backend.md`.
None of these is CUDA Graph replay or evidence for an unrelated model family.

Qwen3 `bf16-compiled` prepares one BF16 weight array for every norm site,
including the final norm, and uses native weighted RMSNorm with BF16 activations.
The private prepared dtype selects arithmetic through the existing compiled
array slots. Public and MixedW8 retain FP32 weights and ordered FP32 norm math.
Require numerical and full-model performance qualification for a replacement
that changes rounding. Check every prepared norm category and
keep the tiny public/compiled trajectory assertions unchanged. Record all
short-token differences and enforce each language's external teacher floor
before accepting full-model performance results. Compare frozen reference and
candidate binaries with the same inputs and policies.

Qwen3's established-prefix compiled decoder uses `Bf16QkTableRope` for paired
BF16 table rotation after native Q/K normalization. Keep the kernel and its
shape guards in `apxinf-mlx`; keep table preparation and KV updates in the
family. Preserve the decoder's 18-input/3-output array contract. Validate BF16
bits at both tiny D8 and checkpoint D128, including unequal table halves,
strided inputs, changed-operand compiled replay and retained outputs. Check
full-model parity against the current norm path before interpreting performance.
Prefill, fresh first-token, Public and MixedW8 paths retain their own RoPE.

MiniCPM5 compiled prefill uses native weighted RMSNorm with existing BF16
weights. In pinned MLX 0.32.3, the Metal kernel rounds the normalized value to
BF16 before multiplying the BF16 weight, preserving this family's rounding
boundary. Check the pinned implementation and operand dtypes before replacing
an ordered norm. Operator naming alone does not establish interchangeability.
Keep Public and DSpark ordered normalization and packed decode normalization
unchanged. Require full-model numerical checks and paired performance gates
for such replacements. Check real short and long outputs,
external-teacher agreement, and request-state behavior before accepting results.

Qwen3 compiled BF16 defaults to 2048-token prefill chunks; MiniCPM5 compiled
BF16 defaults to 1024 above 4096 prompt tokens. Other variants retain their
512-token default. Family environment overrides remain captured at construction.
Derive preparation, row admission and execution from the same family plan.

MiniCPM5 shares one initial zero array across its 84 KV slots. Preserve separate
changing compiled arguments and per-layer outputs. Validate replay with different
nonzero KV after aliased preparation, retained outputs, reset/reprepare and
physical memory. Sharing initial zeros does not reduce the required live KV
of an executed request.

Long-context preparation distinguishes total request capacity from active
attention width. Qwen3 admits 40960 total positions, ordinary MiniCPM5 65792,
and DSpark retains 4096. Keep short BF16 shapes and rounding boundaries intact;
warm decode buckets before use and test crossing a bucket without retracing.
Long generation may prepare chunk shapes without preparing full prompt logits.
Report physical process peaks as well as tensor-size budgets.
For prefill tuning, keep warm shapes, admission and execution derived from the
same family-owned schedule. Record construction-time chunk overrides and
separate their BF16 numerical evidence from decode-attention changes. A 2 GiB
allocator-cache limit is separate from live KV memory. MiniCPM5 compiled
non-final chunks drop logits before evaluating every KV output. Keep the final
chunk, Public mode, DSpark and full-row `forward` contracts intact. Validate
actual long-prompt logits and subsequent decode across exact chunk multiples
and one-row tails before accepting cache-only changes.

MiniCPM5's prepared request also owns its resolved attention mode. Automatic
exact attention covers compiled requests with 16384–65536 prompt tokens and
1–128 output tokens; other requests use buckets. Preserve construction-time
overrides, replace callable/profile state when modes or exact geometry change,
and invalidate both on preparation failure. Test same-capacity transitions on
the actual model. Exact-width graph preparation does not imply every Metal
pipeline is warm; report cold preparation and BF16 trajectory differences.

Ordinary asynchronous text decode can use `LlmTrait::token_sequence` while the
shared loop retains publication, EOS, budget and cancellation. Compiled Qwen3
and ordinary MiniCPM5 share the MLX cursor in `mlx_decode.rs`; graph construction
and KV remain family-owned. The returned logits must depend on every state
array updated by decode, since only the checked token is an async evaluation
root. Verify this dependency and continued decode after discarding lookahead
on the actual model. Preserve synchronous public `forward`, check sampler
admission before reset, and test one-step lookahead, discarded EOS work, real
cancellation, position restoration, cleanup and synchronous fallback through
`LoadedModel`. Never move generation scheduling into the array backend.

## Workflow

1. During preflight, reuse the task's confirmed inputs and execution mode; use
   hands-off for an implementation request unless the user chooses hands-on.
   Ask only for missing choices that affect the port. Offer discovered official
   GitHub source and
   Hugging Face checkpoint candidates; offer detected hardware defaults only
   for local Thor or Orin. Then fix the reference revision, checkpoint
   identity, target, precision, representative inputs, tolerances, performance
   goals, and public API. Do not silently pick user choices: record the
   confirmed or explicitly authorized tuple. Completion: every requested tuple
   and acceptance threshold is explicit.
2. Run the reference privately and capture deterministic inputs, outputs, and
   diagnostic tensors. Completion: the reference loads and repeated captures
   are attributable to the same source, environment, weights, and stochastic
   inputs. Record dtype, shape, strides and memory format at diagnostic
   boundaries; replaying the same values in another layout can select a
   numerically different kernel. Record the instantiated reference configuration,
   including inherited overrides, instead of inferring it from a base config.
3. Inventory semantics and weight transformations. Completion: every required
   computation is understood independently of its framework operator name.
4. Create an execution ledger from reference semantics through safe device calls.
   Inspect maintained model/Blocks implementations and fused interfaces before the
   portable backend trait. Account for tensor lifetime, reusable KV/state,
   activation workspace, persistent KV/state, provider scratch, host traffic,
   and graph eligibility. For cuda-new, let the runner own `ProviderWorkspace`
   and pass it to profile sessions; follow the sharing and lifetime contract in
   [Model Layer Architecture](../../doc/model-layer-architecture.md#repacked-gemm-weight-ownership).
   Define the intended whole
   graph or Vision/Language/Action graph boundaries, stable buffers,
   input-update mechanism, and capture blockers. Completion: every graph row
   resolves to an ApxInf-native implementation, a private scaffold with a
   named device exit criterion, or a concrete blocker.
   For joint diffusion, trace all predicted modalities and declare the complete
   supplied-noise geometry through `VlaRuntime::initial_latent_shape()`. Verify
   native and Python validation, noise scaling, and prepared-profile identity
   against the reference; action output shape alone does not define the latent.
   For MLX, record local, decoder-block and whole-step compile scopes separately;
   identify explicit dynamic state, prepared shapes and bounded lazy outputs.
   Inspect the safe array/fusion seam in `apxinf-mlx`; keep raw FFI and unsafe
   custom kernels there, without a universal model/runtime wrapper. Use
   `metal_<family>` for native Metal composition and registration. The evolving
   cross-backend contract is not a prerequisite: preserve the model's numerical
   recipe and measured performance without introducing per-op trait wrappers.
   For an explicitly requested CPU reference target, compose the model in
   `cpu_<family>` using [apxinf-cpu](../../crates/apxinf-cpu/README.md); keep
   CPU operators and BLAS linking in that backend and shared contracts in core.
5. Classify fused and primitive coverage. If a real gap exists, follow
   `adding-new-kernels.md`, then replay the returned implementation against the
   original references. A CPU layer implementation is a named correctness
   scaffold with an exit criterion. On an accelerator target, replace every
   repeated hot-path scaffold with a safe device path; build cost and passing
   end-to-end values do not turn host round trips into deliverable performance
   debt.
6. Choose the native family name and single-precision layout from
   `adding-a-new-model.md#start-with-a-separate-model-directory`. Verify that
   `Bf16Blocks` encapsulates tensor representations and operator composition,
   rather than only moving subnetwork files underneath a new directory. Keep
   host/device weights separate from forward computation, and preparation
   separate from runtime validation. Start with a self-contained
   implementation. Inspect and copy a close model when useful, but do not import
   or modify another model-family directory for the new architecture. Defer
   shared extraction to a separate review after repeated maintained
   implementations prove the seam. Run
   `scripts/check_model_family_boundaries.sh` before review.
7. Follow `doc/adding-a-new-model.md#registration-and-public-integration`.
   Use `LlmTrait` and `LoadedModel::text` for LLM/VLM, or `VlaRuntime` on the
   family runner and `LoadedModel::Vla` for VLA. Wire Rust registration; for
   VLA, also wire Python policy discovery and reuse `apxinf.ModelRunner` / `apxinf_py.ModelRunner`
   and `model_runner` injection. Check the common loader's current
   `model_variant` admission and PI0.5-only config overrides before extending
   options. When adopting explicit preparation, read the implemented PI0.5
   section of `doc/model-lifecycle/lifecycle.md`. Test mode/fallback, stale-plan
   rejection, tuning-store replacement/generation, compatible run without
   capture/autotune, input/RNG rebinding and output/resource lifetime. Default
   `RuntimeManaged` status and unsupported policy methods are not readiness.
   For cuda-new, verify GEMM and Attention cold-cache tuning, fresh-process recipe
   reuse with autotune disabled, and the public `--autotune`/load-option wiring.
   Run default-path tests from a task artifact directory to isolate generated
   `configs/tuning/.../*.recipe` files; never depend on legacy JSON presence.
   Completion: registry loading, native contract, Python policy/public inference
   and family-specific GPU evidence agree in the same change.
   Keep `LlmTrait::forward` full `[seq_len,vocab_size]`. Use `prefill` for a
   last-row generation optimization and the request hook for speculative
   schedules. Test the checkpoint chat template and decoding semantics through
   the public CLI: `--chat-options '{"enable_thinking":false}'` controls the
   template; `--keep-special-tokens` preserves semantic special tags (also
   automatic when chat options contain `tools`). Do not strip MiniCPM's
   `<function>`/`<param>` tokens from tool XML. An experiment's `/no_think`
   suffix is frozen replay data, not a universal user-prompt requirement.
8. Verify operators, transformations, intermediate checkpoints, eager and
   captured inference, host-transfer audit, public serving/policy integration,
   and requested performance. Prove that tensor computation between public
   input upload and public output transfer stays on GPU, and verify eager versus
   captured parity, repeated replay, changed-input propagation, stable
   addresses, and capture-safe workspace use. For a VLA, verify the whole-model
   graph or all three minimum Vision/Language/Action graphs. Report functional
   acceptance separately from optimization status (`target met`, `best effort
   with performance debt`, or `blocked`). Performance is best effort unless
   explicitly declared a release gate, but applicable existing optimized paths
   must be investigated.
   For MLX, check compiled parity and explicit-state publication, rather than
   treating fixed-address capture as its mechanism. Keep changed-input,
   retained-output and load/reset/drop tests.
   Use `Compiled::prepare` for admitted shapes and reject `MLX_DISABLE_COMPILE`
   even when set to `0`; do not double-execute the runtime path. The second
   prepared invocation must reuse its trace. Bridge upload/download counters
   describe explicit host IO, trace counters describe Rust tracing, and MLX
   allocator statistics are process-wide; none alone proves absence of all
   native JIT, physical transfers or memory growth. Bind source, binary, weights,
   original complete answers and every measured report; quantized variants need
   both their precision-matched source comparison and the model-quality floor.
   Check text `preparation_status()` state and its actual prepared lengths/scopes:
   `RuntimeManaged` is not proof of readiness; invalidated/unprepared states must
   not report successful compilation. Keep this pure-data text interface
   independent of VLA preparation and the family-owned executable resources.
9. Prepare a product-only diff. Store generated captures, reports, temporary
   adapters, replay scripts, generated plans, and agent state in the ignored
   `<project-root>/devlocal/<feat-name>/` directory according to `AGENTS.md`.
   Reuse existing external checkpoints and reference checkouts in place.
   Do not open a model-port review until correctness scaffolds are removed,
   required capture/replay passes, and the linked accelerator contract passes.
   Update module/capability docs, examples and relevant skills in the same PR;
   validate referenced source paths and keep historical results revision-labelled.

## Stop conditions

In hands-off mode, intermediate builds, numerical checkpoints, progress
summaries, and uncommitted changes are continuation points. Stop only at the
completion criteria, a concrete blocker, or an approval the agent cannot grant.
In hands-on mode, pause at named checkpoints with a concrete question and a
default next action, including whether to commit when that choice is useful.

Stop with a concrete blocker when the reference cannot run, semantics remain
unknown, canonical equivalence fails, a required kernel has no correct path, or
the maintained public integration cannot be exercised. Missing ApxInf-native
GPU coverage is a blocker; it does not authorize a third-party engine or CPU
partition. For a VLA, absence of both a whole-model graph and the complete
Vision/Language/Action fallback partition is also a blocker. A performance gap alone
is not a stop condition unless performance is an explicit release gate; exhaust
applicable existing paths, measure the gap, and report the remaining debt.

A partial foundation is not a completion condition. While safe in-scope work
remains, continue through the runtime, public integration, and end-to-end
reference comparison instead of ending with a list of unfinished components.
Stop early only when the next required action depends on unavailable external
information, authority, hardware, or artifacts, and state that dependency
precisely.

## Cosmos3-Edge follow-up acceptance

Cosmos3-Edge (`cuda_cosmos3_edge`, DROID) is independent of Cosmos Policy
LIBERO (`cuda_cosmos_policy`). Use `doc/cosmos3-edge.md` for its fixed geometry,
full video-plus-action noise, rectangular RGB binding and FP32 reference gates.
Keep eager/session kernel durations distinct from production Graph endpoints;
standalone GEMM winners require full-model validation before promotion.
