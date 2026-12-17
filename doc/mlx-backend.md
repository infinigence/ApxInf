# MLX backend and Apple Silicon model migration

The optional `mlx` backend supports native Apple Silicon macOS inference.
See the [selection table](#implemented-text-selections) for supported model
geometry, precision and compilation scopes. Other Metal platforms require
a separate backend implementation.

ApxInf owns model mathematics, checkpoint interpretation and request state.
The MLX backend supplies model-neutral array operations and prepared compiled
execution on Metal. Python MLX/MLX-LM implementations are reference and migration
tools; an external model provider is not the maintained inference path.

## Performance-first Metal scope

The cross-backend composition contract is still under construction. This Metal
port does not depend on that proposal or require a shared model graph. The
`metal_qwen3` and `metal_minicpm5` modules own their native MLX composition,
precision choices, state and compilation boundaries. Optimize these concrete
paths against their reference outputs and measured workload performance.

`MlxBackend` adapts the existing public `Tensor`, `Backend` and sampling APIs at
the application boundary. It is not a per-layer dispatch requirement. Model
layers call safe `Array`, `Compiled` and fused Metal operations directly;
there is no provisional `PortableOps`/`AttentionPlan` prerequisite. A future
multi-backend design can revisit this seam with evidence from working paths.

The [CUDA operator layers](../crates/apxinf-cuda-new/README.md) retain their own
APIs and execution design. The Metal implementation keeps native FFI, resource
ownership and unsafe custom kernels behind the safe Rust MLX API.

## Module ownership and public integration

```text
Rust application / existing Python policy
  -> AutoModel / existing native ModelRunner
  -> family LlmTrait or VlaRuntime implementation
  -> metal_<family> native model composition
  -> safe native Array / Compiled / fused Metal operations
  -> private C ABI / MLX arrays and compiled functions
  -> Metal
```

`apxinf-mlx` is a sibling of the CUDA and future HIP crates. It uses core
tensor and sampling types, without CUDA implementation or model-family dependencies. A Cargo
`mlx` feature selects its dependency closure without enabling CUDA. Builds
without that feature do not require MLX or Python. Unsupported OS/device/feature
combinations fail at construction with an explicit error.

| Owner | Responsibility |
| --- | --- |
| `apxinf-core` | Device identity, public tensor/storage ownership and sampling interfaces |
| `apxinf-mlx` safe Rust API | MLX array ownership, explicit transfers, supported operators, KV storage, prepared callable and stream lifetime |
| `apxinf-mlx` native bridge | MLX C++ adaptation, status/error conversion, array/closure handles and custom Metal operator implementation |
| Family `config`/`load`/`weights` | Checkpoint key mapping, canonical transformations, backend construction and immutable prepared weights |
| Family model/Blocks | Forward order, rounding recipe, attention/position semantics and model-local fused composition |
| Family runner/generation | Request state, preparation, supported profiles, cache invalidation, EOS or flow schedule |
| Existing Python policy / binding | Observation mapping and public input/output conversion, without a second Python network |

`LlmTrait::forward` retains its full `[seq_len, vocab_size]` logits contract.
The generation-oriented `prefill(LlmInput)` hook may consume the whole prompt
and return only `[1, vocab_size]`. Qwen3 uses cache-only prefix chunks of at
most 2048 in compiled BF16 mode followed by a final-token forward. MiniCPM5
uses 1024-token chunks above 4096 prompt tokens in compiled mode and projects
the last row of the final chunk. Other variants retain the 512-token default.
Experimental family-specific `APXINF_QWEN3_PREFILL_CHUNK` and
`APXINF_MINICPM5_PREFILL_CHUNK` overrides select 512/1024/2048 at construction.
Each family derives preparation and execution from the same private range plan;
Mini's override preserves whole prompts through 4096 and all DSpark behavior.
Long preparation advertises bounded chunk shapes, not a full prompt-sized
forward. Call `forward` on an admitted shape for every input row's logits. Ordinary
generation uses the shared sampler/EOS loop; DSpark overrides the request-level
generation schedule. The infallible `reset`/`prewarm_decode` hooks cannot
swallow MLX failures: use a fallible family preparation method, or retain an
invalidated error returned by the next fallible call.

Compiled Qwen3 and ordinary compiled MiniCPM5 use one-step greedy lookahead.
`greedy_token_arrays` produces an in-vocabulary device ID and a checked ID with
an invalid-logits sentinel. `mlx_decode.rs` submits only the next checked ID
with `async_eval` before reading the current checked ID with
`to_bytes_ready`. The latter waits only for that array. Stop/error cleanup drains
the stream; EOS/cancellation then trims the unused logical position. No KV
snapshot is retained. `APXINF_MLX_SYNC_DECODE=1` selects the synchronous fallback.
Async generation profiles include callback wall time and the final drain, since
callbacks can overlap GPU execution. Other variants keep their existing schedule.

Keep `LlmTrait` and `VlaRuntime` distinct. A small text model may retain the
existing `config.rs`, `weights.rs`, `general.rs` organization. A VLA uses its
own Model and ModelRunner responsibilities. Do not import another family's
model, config or cache merely because equations are similar.

Backend selection is resolved during construction/preparation. Models call
safe mathematical APIs, not raw MLX FFI. Provider/kernel choices stay below
those APIs; family-specific compilation composes those operations rather than
placing a model-name switch in the backend. Reuse the existing registry,
`LoadedModel::text`/`LoadedModel::Vla` and public CLI/binding.

### Implemented text selections

The `mlx` Cargo feature registers `metal_qwen3`, `metal_minicpm5`, `metal_clef`
and `metal_d3` with `AutoModel`. `Device::Metal(N)` resolves a `metal_<family>`
implementation; the CLI accepts `metal[:N]` and `mlx[:N]`, and displays `metal:N`;
native MLX currently accepts only index 0 and rejects other indices before
creating a stream. A missing feature, unsupported device or absent family
implementation fails explicitly. Existing CPU/CUDA models do not silently
execute a Metal request on CPU.

Metal admission requires a registered `metal_` factory and is resolved before
device construction or checkpoint loading. It does not fall back to a legacy
generic model factory; CPU/CUDA registry fallback remains unchanged. Explicit
`--model-name metal_qwen3` and `--model-name metal_minicpm5` select these
implementations, as does `--model-name metal_d3_lite` for the d3-lite port (the
detected `d3` name already resolves to `metal_d3`). The original
`qwen3`/`minicpm5` and `qwen3-mlx`/`minicpm5-mlx` selectors remain aliases on
Metal; Qwen3 checkpoint detection still works.

| Family selection | Profile admitted by current code | Actual prepared execution |
| --- | --- | --- |
| Qwen3 `bf16-public` | Qwen3-0.6B BF16, B1, up to 40960 total positions | Ordered device composition; source public SwiGLU remains locally compiled |
| Qwen3 `bf16-compiled` | Same profile | Native weighted RMSNorm with prepared BF16 weights; local norm/RoPE compilation plus explicit-state B1/L1 decoder blocks after prefix state exists; no whole-step callable |
| Qwen3 `mixed-w8` (default, also `auto`) | Same profile; affine W8/group 64 | Transformer projections use W8 at M1 and BF16 for larger M; fused gate/up; the tied input/output table is packed at every M; local norm/RoPE and fixed Q/K norm-to-RoPE Metal fusion; no BF16 decoder-block callable |
| MiniCPM5 `bf16-public` | Official 2B BF16 geometry, B1, up to 65792 total positions, including 65536 prompt + 256 output | Ordered device composition; source public SwiGLU remains locally compiled |
| MiniCPM5 `bf16-compiled` (default) | Same profile | KV-only evaluation of non-final prefill chunks, native weighted prefill RMSNorm with BF16 rounding before weight multiplication, local RoPE and complete decode-step compilation with packed residual/RMSNorm |
| MiniCPM5 `dspark` | Same target plus the pinned official BF16 drafter; 1–256 output tokens within a separate 4096-total-position limit | Compiled five-layer draft and sequential Markov-head proposal chain, plus compiled target verification for up to eight rows; explicit accept/trim/pending-token schedule |
| d3-lite `bf16` (default), also `auto` / `bf16-compiled` | `vllm-sr/d3-lite` BF16 text path: hidden 1024, 24 layers (18 GDN + 6 non-causal full attention), B1, up to 262144 positions, 255-code FP32 readout; image requests add the `visual.*` tower (12 × 768 blocks + merger to 1024) over **one still image** per request | Text: whole-request `Compiled` forward (`ids [1,L]`, `candidate_count [1]` → masked FP32 probabilities); one `(length, candidate_count)` profile traced on first use and replayed without retracing; eager lazy graph retained for the compiled/eager acceptance test. Image: eager checkpoint-fixed preprocess (`preprocess.rs`) + eager vision tower (`vision.rs`), then a second `Compiled` forward (`ids`, `[3,L]` mRoPE positions, `candidate_count`, merged features, one placeholder-run start) with one `(length, candidate_count, image_tokens)` profile; the text callable and its profiles are untouched. Video and multi-image requests are rejected by name |
| Inkling-2-Mini `nvfp4-mixed` (default, also `auto`) | `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`): 26.4B looped MoE (24 physical → 48 visits, 128×top-8 experts, SWA Ring-KV `32 KiB/tok`), up to 320K verified. Peak RSS: `19.57 GB` (1K–16K) / `28.5 GB` (128K) / `35.7 GB` (320K, `31.9 GB` with `APXINF_INKLING2_KV_QUANT=q8`), **36–48 GB+ Mac** lossless | Compiled 48-visit verify envelope, adaptive 3-layer DSpark MTP + n-gram copy drafter, hoisted-`xstats` certified Q6/g64 Cauchy-Schwarz LM-head screen zero-copy shared with draft head, exact Gumbel-Max speculative sampling, atomic prefix-cache snapshots, and ragged continuous batching (`B=1..8`); see [`metal_inkling2/README.md`](../crates/apxinf-model/src/metal_inkling2/README.md) |
| Inkling-2-Small `oq4e-stream` (explicit, experimental) | Non-looped `inkling2` oQ4e, B1 text example, NVFP4 and affine Q4 experts | Eager MLX with a host index download per layer and synchronous Metal I/O into selected rows. Runtime-managed preparation, no block or step capture. [Inspection and example](../crates/apxinf-model/src/metal_inkling2/README.md#inkling-2-small-with-disk-streaming). Device validation pending. |

These rows describe implemented scopes, not qualified targets. The maintained
owners are [Qwen3](../crates/apxinf-model/src/metal_qwen3/README.md) and
[MiniCPM5](../crates/apxinf-model/src/metal_minicpm5/README.md), with model-neutral
arrays and guarded fusions in [apxinf-mlx](../crates/apxinf-mlx/README.md).
Qwen3 reads `head_dim` explicitly (128, although hidden/heads is 64). MiniCPM5's
official `model_type` is `llama`, so select `--model-name metal_minicpm5` explicitly.
DSpark requires the named `draft` asset and is never selected by default.

`Bf16QkTableRope` is a safe backend operation for BF16 Q `[1,Hq,1,D]`, K
`[1,Hk,1,D]` and tables `[1,1,1,D]`, with positive heads and positive even D.
It accepts array views and rounds each half-split product and sum to BF16.
Qwen3 selects it only inside established-prefix `bf16-compiled` decoder blocks,
after native Q/K normalization. Local prefill RoPE, `bf16-public`, and
`mixed-w8` retain their existing operations. The backend owns launch geometry
and bounds checks; Qwen3 owns table preparation, position and KV updates.

The MLX allocator cache budget is process-wide and belongs to the embedding
application, applied once before model loading. A cache limit does not cap
active tensors or physical process memory. MiniCPM5 64K qualification on the
16 GiB M4 uses `2147483648` bytes with the external 12 GiB physical-memory guard.
Family modules do not change process-wide allocator policy.

```sh
cargo run --features mlx -- generate --model /path/to/Qwen3-0.6B \
  --device metal --dtype bf16 --model-variant bf16-compiled --greedy \
  --chat-options '{"enable_thinking":false}' --max-tokens 80 \
  --prompt 'Explain gravity briefly.'

cargo run --features mlx -- generate --model /path/to/MiniCPM5-2B \
  --model-name metal_minicpm5 --device metal --dtype bf16 --model-variant dspark \
  --asset draft=/path/to/official-DSpark --greedy \
  --chat-options '{"enable_thinking":false}' --max-tokens 80 \
  --prompt 'Explain gravity briefly.'

cargo run --features mlx -- decide --model /path/to/d3-lite-9c10703 \
  --device metal:0 --prompt 'Which option is correct?' --candidates 255
```

The CLI renders the checkpoint chat template with the supplied options.
Use `--keep-special-tokens` when special-token text carries application meaning;
chat options containing `tools` enable this behavior automatically. MiniCPM's
`<function>`/`<param>` tags must survive decoding for valid tool XML.

### Implemented image selection

[`metal_qwen_image`](../crates/apxinf-model/src/metal_qwen_image/README.md)
runs Qwen-Image-2.1 text-to-image from the mflux 4-bit
export (affine Q4 DiT, BF16 text encoder, F32 VAE decoder) and follows the
mflux f0bf9cf0 txt2img path with `--low-ram`. The export has no top-level
`config.json`; detection reads the transformer index. The family admits 40
linear steps at guidance 1, batch 1, and positive sides that are multiples of
16 up to 32768, with at most 174762 image tokens. The family README derives
this execution bound; it is not a memory-capacity guarantee. The family
returns RGB8 through `ImageRuntime`; the CLI writes binary PPM, so no image
codec dependency is added.

- Loading reads the tokenizer, checks every text-encoder tensor header, and
  loads the DiT and VAE decoder with complete key, shape and dtype checks.
- A request reads the text encoder one layer at a time and frees each layer.
  The DiT computes the text-prefix K/V once and then runs one compiled image
  forward per step. On `applegpu_g16g` (M4), the architecture where they were
  qualified, the default `auto` variant runs each image block as seven fused
  kernels for 1024..=4096 aligned image tokens; these round differently from
  mflux, so `auto` images there are not bit-identical to `reference`. For
  other aligned counts of at least 1024 tokens it uses the MPP GEMM for image
  projections after a load-time probe of the three projection shapes at 1024
  rows; matching that probe does not qualify all weights, shapes or image
  outputs. Other architectures use quantized matmul.
  `model_variant=reference` skips MPP and uses quantized matmul for all Q4
  projections, without changing the scheduler or other execution paths. The DiT
  is released before the tiled VAE decode (512 px tiles, 128 px overlap) and
  read again by the next request, as `--low-ram` does.
- The pure image-forward callable prepares the request's exact first-step
  inputs twice and supplies its second output to the first solver update.
  Later steps execute once each; all 40 original BF16 updates are unchanged.
  This is request-local velocity compilation, not a compiled scheduler or
  rollout. Local activations are prepared separately. VAE overlap accumulation,
  normalization and final channel rounding use safe device arrays; the final
  download contains completed integer channels for RGB8 serialization.
- The checkpoint weights are under the Qwen Research License, which permits
  non-commercial use only. APXinf ships no weights.

```sh
cargo run --features mlx -- generate-image --model /path/to/Qwen-Image-2.1-MLX-4bit \
  --width 1024 --height 576 --seed 42 --prompt 'A lighthouse at dusk' \
  --output lighthouse.ppm
```

Add `--model-variant reference` to select the quantized-matmul reference path.
Omitting it or using `--model-variant auto` preserves the optimization target.

### Implemented speech selection

[`metal_qwen3_tts`](../crates/apxinf-model/src/metal_qwen3_tts/README.md) runs
Qwen3-TTS-12Hz-1.7B-CustomVoice through `SpeechRuntime`: batch one,
non-streaming, the checkpoint's voices and languages, an optional style
instruction and a seed. AutoModel detects it from `model_type` `qwen3_tts`.
It follows the EngineTailor MLX parity path (mlx-audio 70f4add with reference
cast seams) operation by operation, so a seed reproduces that path's codes and
waveform. The CLI `speak` command writes 32-bit float WAV. The default
`auto` variant runs the code predictor MLPs on the EngineTailor `SwigluMlpGemv`
kernels only on the measured `applegpu_g16g` architecture. Other architectures
keep the composed reference until their numerical and timing gates pass.
`--model-variant reference` keeps the composed parity SwiGLU on every device.

- Sampling depends on the pinned MLX version: MLX 0.32.3 samples one row of
  logits by inverse CDF, where 0.31.2 used Gumbel-max.
- The [family-scoped EOS decision](../crates/apxinf-model/src/metal_qwen3_tts/README.md#scoped-eos-control-boundary)
  permits only a stopping Boolean on host. First-code ids and repetition
  membership remain device arrays. Top-k/categorical vocabulary profiles and
  local GELU/RoPE prepare explicitly; request-length RoPE prepares before the
  Talker. The selected predictor fusion evaluates each retained layer on
  materialized one/two-row scratch inputs at load. The decoder prepares the
  exact GELU profiles derived from its actual chunk lengths and loaded widths
  before waveform execution. This is local compilation, not a prepared full
  speech loop, and does not establish numerical, resource, native-JIT or
  performance qualification. Warm calls remain in complete load/request timing.
- As in mlx-audio, the waveform decoder's transformer uses a full causal mask;
  the checkpoint's `sliding_window` of 72 frames is not applied.
- The checkpoint ships no `tokenizer.json`; the family builds the tokenizer
  from `vocab.json` and `merges.txt` as Transformers 5 does.

```sh
cargo run --features mlx -- speak --model /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --voice Vivian --language English --seed 46 \
  --text 'Hello, could you close the window for me? Thank you.' --output hello.wav
```
## Clef decision preparation

`auto` selects only GPU execution. Core ML splitting requires an explicit
`gpu-ane-columns` or `gpu-ane-neurons` model variant and the `coreml` feature.
An architecture name does not qualify a new OS, checkpoint, or execution profile.
The declared placement and complete-request qualification requirements still apply.

With `coreml`, Clef checks its selected fixed input/output profile before
compilation and matches the inspected expected plan to the generated source
graph. Typed literals and bounded weight blobs establish static dependencies;
all other operations require known ANE support and preference. Unknown graph
rewrites or unacceptable placement fail loading rather than selecting CPU.
This checks anticipated placement, not actual or exclusive ANE execution.

Before returning a GPU+ANE runner, construction warms the actual retained
programs in two complete layer-ordered passes through their native prediction
entry points. Neuron batches use the declared maximum tile depth where that
composition is implemented. Warmup failures abort construction. This does not
replace complete-request, artifact-identity, transfer, lifetime or native trace
qualification in [the Core ML contract](coreml-ane.md).

The `metal_clef` decision family prepares its existing shapeless decay/beta
callable during loading, before returning the runner. Its disposable BF16
operands match the admitted 32 value heads and token lengths 1, 2 and 4096;
`Compiled::prepare` evaluates both outputs and verifies Rust trace reuse for
each warm profile. Preparation errors fail loading. Real requests retain the
original single lazy invocation with their actual layer weights and values.

This is local callable preparation, not a whole-backbone or schema-head
compiled graph. Other admitted lengths remain valid; the three warm profiles
do not certify native shader/JIT behavior for every length. Qualification must
separately check changed operands, unseen lengths, Metal parity, retained
outputs and warm resources. The non-generative `SchemaDecisionRuntime` does not
borrow the text runtime's readiness status or advertise a fabricated `Ready`.

## d3-lite decision execution

The `metal_d3` family compiles the **whole request** rather than a local seam:
the forward is a single one-shot graph (embedding, 24 layers, final norm, FP32
readout, masked softmax) with no decode and no KV cache, so there is no smaller
repeated unit to qualify. `Compiled::prepare` traces and warms one exact
`(length, candidate_count)` profile on first use; later requests with the same
profile replay without a Rust trace callback, and a new length traces exactly
once. The same body is available eagerly (`Model::eager_probabilities`) and the
maintained ignored test compares the two, verifies replay stability and changed
input propagation. Whole-request compilation is a new scope for this family —
it is not inherited from Clef or Qwen3 — and is qualified by that test and by
the 48-case gate rather than by those families' evidence.

Image requests (P1b) keep the text callable intact and add a second one-shot
graph. The caller passes one still image through `DecisionInput::with_vision`
(`pixel_values [N,1536]`, `grid_thw [1,h,w]`); the port runs its own
checkpoint-fixed preprocess (`preprocess.rs`: smart_resize with Python
banker's rounding, PyTorch's int16 bicubic, fused `(u8−127.5)/127.5`,
merge-block patchify), the eager 12-block vision tower with its spatial merger
(`vision.rs`), and then the compiled image callable
`(ids [1,L], positions [3,L], candidate_count [1], features [1,M,1024], run_start [1])`
under mRoPE. `(length, candidate_count, image_tokens)` profiles are traced on
first use and replay without retracing; the features are evaluated before the
call so the profile stays concrete. `multimodal_layout` reproduces the
reference's `get_rope_index` positions from the placeholder runs. See the
[P1b vision report](d3-lite-metal-vision.md) and the
[P1a port report](d3-lite-metal.md) plus the reusable
[`d3_lite_bench`](../crates/apxinf-model/examples/d3_lite_bench.rs) entry
(`--set image` / `--images SUITE`).

## Native serving preparation lifetime

The opt-in [prepared-code profile](serving/native-prepared-v0.1.md) separates model-owned code from request KV.
It retains one complete MiniCPM5 preparation key and reports memory after cleanup.
The existing native profiles retain release-all settlement.
This lifetime policy does not add a model arithmetic variant.
Only the worker owner sets process-wide allocator cache limits.
The ordinary public forward output contract remains unchanged.

## Native dependency and ABI

The implemented bridge wraps the **MLX 0.32.4** C++ SDK with a small C ABI.
`MLX_ROOT` identifies the matching `include/mlx/` and `lib/` distribution;
headers are checked at build time and the linked version at stream construction.
Do not combine arbitrary system headers with another wheel's library. A wheel
may supply native SDK assets without embedding Python in the inference process.
Native execution requires Apple Silicon macOS. On other targets the feature
is inert: no SDK is linked and no Metal factory is registered. This keeps
Linux builds with unified CUDA/MLX features independent of the Apple SDK;
it does not provide Metal execution on Linux. See the backend README for
SDK and library-search configuration. No `mlx-c` dependency is currently used.

Opaque handles own MLX arrays, streams and compiled closures. The bridge uses
fixed-width ABI fields, checked shape conversion and status/error returns;
C++ exceptions and Rust panics cannot cross the ABI. RAII covers partial
construction, callback ownership, asynchronous completion and teardown.
Thread ownership is explicit; do not add `Send`/`Sync` to an opaque handle
without proving the linked MLX runtime and wrapper permit it. Adding a
non-`Send` opaque variant changes the automatic thread traits of every
`Tensor`, including CPU/CUDA tensors; that public compatibility effect requires
an explicit strategy and compilation coverage, not only an MLX-handle test.
The implemented strategy is core's opt-in `opaque-storage` feature, enabled by
the native backend: its owner is `Rc<dyn Any>`, making `Tensor` thread-affine
on Apple Silicon macOS in that feature combination (including CPU tensors).
Default CPU/CUDA builds and all non-Apple targets retain `Send + Sync`, even
when Cargo unifies `opaque-storage` into a Linux build. The core compile test
covers the latter property on supported CI hosts.
The existing Python `ModelRunner` stays `#[pyclass(unsendable)]`; no wrapper
introduces an unsafe thread-transfer guarantee.

Because `Backend` also implements `SamplingBackend`, the MLX backend must
provide the supported categorical sampler on device. A greedy initial profile
may read back only the selected token scalar; unsupported penalties, random
sampling or normal generation must fail rather than run a hidden CPU path.

Ordinary same-process Rust calls may construct a lazy MLX expression. They must
not convert intermediate arrays to host values or evaluate each primitive.
Repeated execution uses prepared block/step closures, avoiding per-token
Rust-to-Python or subprocess calls. Custom Metal kernels are registered once
during preparation and invoked through the same safe operator boundary.

## Device architecture and kernel policy

Apple GPUs differ in generation, core count and memory bandwidth, so the fastest
launch geometry or implementation can differ between them, as it does between
CUDA architecture families. `MetalDeviceCaps`, reached through
`Stream::metal_caps()`, holds the MLX architecture string and its parsed
generation and device class. It contains no policy.

A policy that reads these facts lives beside its kernel in `apxinf-mlx`, as
CUDA launch policies live beside their kernels. A model family branches on
architecture only for a structural choice, such as which device runs a stage,
and states the reason. Each architecture's values come from measurement on a
device of that architecture, recorded with the policy. An unrecognized or
unmeasured architecture keeps the existing default.

A choice that keeps each output's reduction order and rounding, such as output
tiling, threadgroup shape or independent column splits, needs the paired timing
gate on that architecture. A choice that changes reduction order or rounding
also needs the family's numerical qualification on that architecture. Stock MLX
output already differs between devices, so references are recorded per device.

## Tensor ownership and model-specific numerical semantics

`Device::Metal(usize)` is the distinct Metal device identity. Physical device identity and backend
implementation identity are separate: an MLX handle cannot be consumed by a
different Metal implementation solely because both report `metal:0`.

The current `GpuStorageHandle::from_raw_parts` requires a live device allocation
at `ptr..ptr+len`. A lazy MLX array is not that pointer. `Storage::Opaque` and
`Tensor::from_opaque_parts` retain a tagged owner with a recorded logical extent,
not an allocation capacity. That constructor checks Metal device metadata and
requires the recorded byte count to equal shape times element size. Core cannot
inspect the owner's native dtype/device/extent, and the legacy raw-parts APIs
can rebuild metadata without these checks. The constructor check is advisory;
`MlxBackend::array()` authoritatively validates the recorded extent, native
representation and owner identity before every use. Existing CPU/CUDA storage
and its accessible-byte safety contract remain intact; opaque owners instead
retain a matching native array. Foreign or forged metadata must not reach a
native kernel.

Public tensors remain dense, contiguous, row-major. `MlxBackend::from_array`
materializes that boundary; internal `Array` views retain MLX layout semantics.
The backend reconciles public reshape metadata with the native array geometry
and checks owner, device, dtype and extent before accessing it. Native array
operations do not require a public Tensor wrapper or an extra materialization.

Each Metal model owns its checkpoint's numerical recipe: intermediate casts,
normalization rounding, attention masking, weight packing and fused selection.
For example, cast-before-affine and cast-after-affine norms cannot share a fused
candidate just because both are called RMSNorm. The compatibility adapter's
existing Backend methods do not define the native models' layer arithmetic.

MLX-format affine checkpoints store packed weights as U32, which core `DType`
does not represent. Load them with `apxinf_mlx::load_safetensors` over
`apxinf_loader::safetensors::safetensors_files`, not through `Tensor`, and
keep only the keys the family uses. The family owns the key map, group size,
bit width and every shape check.

This native loader depends on the pinned MLX 0.32.4 SDK (retaining 0.32.3+'s
lazy payload-read error propagation). Matching function signatures in 0.31.2
do not establish that guarantee. Native CPU regression tests cover failure
after header validation, before payload evaluation completes.

Qwen3 `bf16-compiled` retains BF16 checkpoint norm weights and uses native
weighted RMSNorm for all input, post-attention, Q, K, and final norms in prefill
and decode. Its private norm helper selects arithmetic from the prepared weight
dtype. BF16 weights require BF16 activations; FP32 weights retain the ordered
FP32 expression used by `bf16-public` and `mixed-w8`. This changes 222 of 1024
text-fixed tokens relative to b2d58ea. External-teacher agreement is 221/222
with no per-language regression. Five clean 1K blocks improve total time
against ordered normalization; the full MLX matrix remains pending.

MiniCPM5 compiled prefill uses native weighted RMSNorm with its existing BF16
weights. The pinned MLX 0.32.3 Metal kernel casts the normalized value to BF16
before multiplying the weight. Public and DSpark retain ordered normalization,
and compiled decode retains packed residual/RMSNorm. Short-token, teacher and
eight long logits/state checks match the unweighted path. Five clean 1K blocks
give a median total-time ratio of 0.9961 against that path; the full matrix
remains pending.

Keep structural checks at preparation where possible, preserve safe operand and
resource checks at invocation, and compare the actual compiled/fused path with
its pinned reference. No implicit CPU fallback, reduced precision or changed
masking is justified by a planned cross-backend abstraction.

## Prepared compiled execution

MLX compilation and CUDA Graph replay are different execution mechanisms.
The existing `Graph`, `RequireGraph` and `ExecutionMode::Graph` retain their
capture/replay meaning; MLX must return unsupported from a requested CUDA-style
capture instead of fabricating a no-op graph.

The current text implementations select compiled execution through explicit
family variants and fallible family `prepare` methods. `Compiled` owns the pure
Rust callback; `call` is lazy and `call_and_eval` completes all returned arrays.
`Compiled::prepare` evaluates twice and rejects any Rust trace callback on the
second invocation. `Compiled::prepare_trace` checks graph reuse without evaluation.
The opt-in MiniCPM5 exact-attention path evaluates its first and last
widths and uses graph-only preparation for intermediate widths. Their first
device evaluation can still compile shaders and allocate buffers; cold-request
timing includes that work. Callable construction rejects
the presence of `MLX_DISABLE_COMPILE`, even when its value is `0`; that MLX
setting otherwise disables compilation silently. The reuse check observes
Rust tracing, not all native shader compilation.

`LlmTrait::preparation_status()` returns a pure-data `TextPreparationStatus`:
`RuntimeManaged`, `Unprepared`, `Ready` or `Invalidated`, implementation/variant,
successfully prepared compilation scopes and sequence lengths, optional prompt
profile, KV capacity, maximum decode rows and a retained error. Qwen3 reports
its actual sorted set of prepared lengths rather than inventing one prompt
profile. Invalidated/unprepared states do not advertise successful scopes.
The default legacy status is `RuntimeManaged`, which proves no preparation.
`TextCompilationScope` distinguishes local subgraphs, decoder block, decode step
and draft proposal; readiness never substitutes for hardware qualification.
The VLA preparation contract remains independent. No universal runtime class
or generic `ExecutionMode::Compiled` is introduced. A future generic
prefer/require interface must extend the existing owner, with explicit profile
and fallback reporting; a required compiled path cannot silently become eager.

For an MLX target, report each applicable scope independently: local subgraph,
complete decoder block, complete decode/solver step and fixed rollout. A local
norm/RoPE kernel is not proof that full-step compilation was assessed.

| Phase | Required behavior |
| --- | --- |
| Construct | Bind device/runtime identity, weights, public semantics and supported profiles |
| Prepare | Validate structural contracts; materialize immutable weights; create kernels/closures; trace/compile/warm supported profiles; establish memory bounds |
| Run | Check live operands; bind explicit state; call the prepared closure without new Rust graph traces; include deferred device JIT/allocation in cold timing when preparation was graph-only |
| Complete | Evaluate required outputs and new state on the correct stream; publish state only after successful completion |
| Reset / invalidate | Make old request state unreachable; preserve retained resources or invalidate dependents before replacing them |
| Release | Retain resources until dependent asynchronous work is complete; release partial preparations on failure |

Compilation keys include callable/build/runtime identity, captured immutable
weights and constants, semantic precision, mask/position rules and all shape
facts that affect tracing. Executable identity also binds the device/stream.
Changing mask kind or fixed causal offsets rebuilds the semantic plan. Dynamic
position/length values are array inputs only where the traced computation
actually consumes them dynamically; otherwise they are specialization facts.

Use exact keys. A documented shape bucket represents an explicitly padded
problem with validity masks, not an approximate recipe hit. `shapeless` is not
proof that a closure is independent of its first observed shape or control flow.
Persistent selection recipes, if later introduced, use implementation/version/
configuration identities and full exact keys; they never store live pointers or
streams. Keep runtime-bound executable caches separate from recipe caches.

CUDA enqueue's allocation-free capture contract is unchanged. MLX compiled
execution may produce temporary array values through its allocator; it must
not be labelled fixed-address or allocation-free replay. Its qualification must
establish bounded transient residency, stable warm memory behavior and no new
long-lived resources, retracing or JIT compilation in the measured hot path.
A latency result does not waive retained-memory growth or stale-state errors.

`Stream::counters` records explicit bridge upload/download bytes and Rust trace
callbacks. It does not count every internal MLX pipeline compilation or physical
DMA. `memory_stats` is the process-wide MLX allocator, not process RSS.
Synchronize before reading allocator statistics, and measure preparation
separately from warm requests. Keep numerical, semantic and performance
validation independent of these diagnostic counters.

## State and output lifetime

Weights and constants belong to the loaded model. A prepared object retains
every model/closure/stream resource it uses, even if the original runner is
released. Request state belongs to one request/session; cache eviction,
request reset and model unload are distinct operations.

LLM state includes KV, position, sampling history and any recurrent state.
Append does not independently advance global sequence length in each layer;
the model commits position once after all required layer outputs are complete.
Compiled functions take changing arrays as explicit inputs and return the new
arrays. Failure before completion must discard tentative state or invalidate
the session, never silently reuse a partially updated cache.

VLA state includes observation prefix, latent/noise, conditioning and solver
position. Reuse an observation encoding within its valid request lifetime;
equal shape alone cannot justify reusing it for a new camera frame. Prefix
branching and speculative rollback are explicit capabilities, not consequences
of having a KV container.

Public results state whether they own their data or borrow storage overwritten
by a later call. `Tensor::clone` is not assumed to deep-copy. Tests cover two
live engines, repeated reset/load/unload, retained outputs, cancellation/error
cleanup and capacity exhaustion. Unified memory does not remove ownership,
copy, device-residency or synchronization obligations.

## Migration sequence and acceptance

Follow the [porting workflow](porting-workflow.md) for source/checkpoint
identity, independent numerical and complete-answer checks, public integration
and performance validation. Keep references and captures in `devlocal/`.

MLX ports additionally check explicit-state eager/compiled parity, changed-input
propagation, reset and shape invalidation, retained outputs, failure cleanup and
bounded warm memory. Quantized selections need a precision-matched reference
and the declared model-quality floor. Speculative modes require their own
proposal, verification, stopping and rollback checks.

For fixed VLA profiles, compiled coverage includes the complete action loop and
device handoff from vision/language, through a whole-model callable or a
justified prepared stage partition. Measure construction/compilation separately
from warm inference, evaluate actual outputs and state at the timing boundary,
and avoid per-layer host synchronization introduced only for measurement.

## Required review evidence

| Boundary | Evidence |
| --- | --- |
| Core compatibility | Existing CPU tests and feature builds; CUDA/HIP regressions when their shared contract changes |
| Storage/ABI | Invalid extent/device/dtype rejection, alias/lifetime checks, failure cleanup and thread policy |
| Operators | Independent references for every advertised shape/precision/mask domain, including all-masked attention |
| Prepared execution | No hot retrace/tune; input rebinding; eager/compiled parity; shape invalidation and bounded memory |
| Model | Exact checkpoint load, important intermediate tensors, full real-input gate and state regressions |
| Public path | Registry/CLI or existing binding invocation, real decoded outputs and supported options |
| Performance | Raw paired samples and exact source/environment binding, including the Metal architecture string; no cross-run speedup arithmetic |

Temporary references, captures and reports stay in ignored `devlocal/` per
[AGENTS.md](../AGENTS.md). Product code, focused maintained tests, capability
docs and dependency/license provenance belong in their corresponding PRs.

## Shared tokenizer compatibility

`apply_chat_template` retains the upstream environment and normalization.
Only `apply_chat_template_with_options` installs the Transformers-compatible
`tojson` and `raise_exception` helpers and exact HF whitespace policy.
The tokenizer still enables `serde_json/preserve_order` and MiniJinja's
`preserve_order` to retain tool-schema key order. Cargo unifies these features:
other JSON maps in the same build also retain insertion order rather than
sorting keys. Consumers must compare JSON values, not serialized map order.
CUDA tuning records are explicitly sorted after parsing; CUDA hardware
regressions remain to be run on a CUDA host. This PR does not claim those
hardware checks from Metal-only testing.
