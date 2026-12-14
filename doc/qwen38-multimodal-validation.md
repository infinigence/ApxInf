# Qwen27B ordered-image validation — 2026-12-10

This validates the native `qwen38` family with the existing
`Qwen3.8-27B-NVFP4` checkpoint on Thor-1, SM110. The checkpoint's visual
weights and inputs are BF16; language weights remain NVFP4/FP8 and KV remains
BF16. Greedy generation is used for latency comparisons. No MTP, reduced image
budget, changed resize resolution or relaxed numerical thresholds are used.

The changes start from upstream `3146b51bf6902621682fa84522b1ecca5726274c`.
The benchmark binary SHA256 is
`6d14a3f14ef740500d6a547f6ba050d2ef1b07dba46fc8d4a82f738805104ca8`.
CPU and CUDA preprocessing are selected in that same binary by
`--model-variant cpu_preprocess` and `--model-variant auto` respectively.
Preparation/autotuning runs separately; measured processes use an explicit prepared
recipe directory with online tuning disabled. All measured processes retain the same 83 records, aggregate SHA256
`9fd8a351cc03ca6fb405b4daf3e7590751d1940aaf809cf613d316fa3047dd1b`.

The 2026-12-10 CUDA implementation commit is `70798e54`. Its rebuilt binary is
`51b597dbe19169b0ef7b413204e5ca5e4f04853cfa5fb7c8ba80255dc026a417`;
all 12 final HTTP smoke responses/usage match the measured binary, and the
maintained HTTP tool passes against it. Since the timing build, the final source
adds invalidation when a cached resize plan belongs to a different device;
that condition is false in this single-device benchmark. Rejection wording,
tests, comments and formatting also changed. The rebuilt binary is identified separately, rather
than represented as the identical measured artifact.

## Review corrections — 2026-12-11

The review of `979f06a` identified valid copy-boundary, stream-ordering,
prepared-state recovery, error-classification and profile-reuse issues. The
corrected source copies only checked logical tensor bytes; orders RGB, resize
coefficients, LUT and legacy pixel uploads on the consuming context stream;
validates patch inputs before session changes; and publishes a fresh session
only after successful preparation. Ordered per-image patch counts identify
compatible visual profiles; current height/width still determine positions.
CUDA/device failures during image preparation now return server errors rather
than client input errors.

On Thor-2 / CUDA 13.2 / SM110, serving and CPU fixture suites pass, the BF16
oversized-storage copy test preserves destination canaries, and repeated
same-shape/different-content CUDA preprocessing remains elementwise equal to
CPU. Qwen38 unit checks, the benchmark example compile check and existing
GEMM/grouped-normalization copy callers pass.

Corrected source `9a2e1c51ec572371ec5ef26a12024df1106a59e7` also passes
the real-weight checks on Thor-1 / CUDA 13.0 / SM110. The packed/independent,
prepared replay, reversal and transposed-profile/fresh-profile visual checks
pass on two synthetic cases and eight original BLINK image pairs. A separate
complete-model regression passes invalid-input rejection, valid retry after
reset, preservation of an existing profile after rejection, transposed-grid
workspace reuse and exact fresh/replay logits. The test binary SHA256 is
`629c7acaf707143bd306ff4c874bcb19c5f5428025311947397baa750f1e01f9`.

Paired HTTP/max32 BLINK and fixed-clock retiming remain pending. Their Thor-1
controller stopped at its memory admission check (about 57 GiB available,
below its 80 GiB model-load headroom requirement), before starting a server or
changing clocks. No timing samples or new task score were produced. A separate
Thor-3 attempt lost SSH connectivity during the legacy retry test; its result
and cleanup are unconfirmed. Neither condition establishes a model regression
or a cause for the device/connection failure. Whole-model vLLM reference
inference had not started at the last confirmed status.
These checks do not claim to reproduce the old stream race on hardware.

The latency tables below retain the frozen pre-correction observations. They
are **not performance qualification of the corrected source**. In particular,
the old preprocessing test waited only for the context stream, which did not
establish that default-stream H2D DMA was included. Corrected timing explicitly
orders and completes uploads in both arms; its fixed-clock results are pending.
The independent pure-text benchmark is unaffected by these image-path fixes.

The example now accepts `--warmups`; `--warmups 2 --repeats 10` directly
reproduces the text table's sampling rule. BLINK protocols remain separate:
the original CPU/CUDA preprocessing control used max64, while visual-source
controls and the matched whole-model comparison use max32.

## Functionality and preservation checks

- Real visual weights: ordered two-image outputs equal concatenated original
  single-image outputs elementwise, including prepared replay with changed input
  addresses, image reversal, and small merge-aligned grids. Tested packed patch
  counts are 640 and 12; projection width remains 5120.
- CPU/CUDA preprocessing: expanded token IDs, grids and BF16 patch values are
  elementwise equal. Cases cover non-square images, up/downscaling, retained
  outputs after profile replacement, bad RGB extents, prompt overflow and
  unsupported normalization/dtype rejection.
- Real HTTP service: one, two, four and sixteen images; color order and reversed
  order; ordinary/SSE equivalence; seeded sampling repeatability; seventeen-image
  and malformed-image rejection, followed by successful recovery.
- CPU/CUDA HTTP response text and token usage agree in the paired cases.

These preservation checks compare with the existing native execution. They do
not establish parity with a separate framework.

## HTTP latency

Two warmups and ten measured requests per configuration; medians below include
HTTP, warmed RGB decoding/cache handling, image preparation, visual execution,
language prefill and generation. Checkpoint load and online tuning are excluded.
MAXN clocks are fixed during A/B: GPU 1575 MHz, CPU 2601 MHz, EMC 4266 MHz.
The prior board configuration is restored afterwards.

| Input | CPU preprocessing | CUDA preprocessing | Interpretation |
|---|---:|---:|---|
| Two 256×256 images | 353.26 ms | 352.79 ms | No material end-to-end change |
| Four 256×256 images | 695.03 ms | 695.44 ms | No material end-to-end change |
| 1280×720 + 720×1280 images | 918.01 ms | 877.92 ms | Latency reduced 4.37%, 1.046× speedup |

The two-color prompts produce four completion tokens; the four-color prompt
produces eight. A subsequent CPU check agrees within 0.41% on these cases.
The single-image baseline drifts by 15.3%, so its apparent improvement is not
accepted. Earlier dynamic-clock runs also are not used as accepted speedups.
These are short synthetic requests, not long-dialogue or TensorRT comparisons.

## Preprocessing latency

The measured boundary is decoded RGB to GPU-ready BF16 patches, including host
uploads and synchronization in both arms. Two images are processed per request;
the second has transposed dimensions. Two warmups, ten measured samples, same
fixed clocks. Plan reuse is allowed in both the resident model and this test.

| Source dimensions | CPU → GPU-ready | CUDA → GPU-ready |
|---|---:|---:|
| 256×256 | 1.762 ms | 0.171 ms |
| 1024×768 | 24.828 ms | 0.402 ms |
| 1920×1080 | 102.623 ms | 0.978 ms |

These stage timings are not model speedups. Visual encoding and language
execution remain the larger end-to-end costs for the tested requests.

Separate paired Nsight Systems traces confirm that CUDA adds the existing
uint8 bicubic and rectangular BF16 patch kernels. For each large two-image
request, the input host-to-device transfer changes from 21,626,880 bytes of
CPU-prepared patches to two 2,764,800-byte RGB uploads (plus a 512-byte LUT).
The stable device-to-device patch staging remains in both paths. These traces
explain which work moved; summed kernel durations are not treated as a
critical-path fraction or used as the HTTP timing result.

## Decoded RGB cache

The serving router retains at most 32 entries / 64 MiB, keyed by original
encoded content SHA256. Hits still recheck each request's limits and return
owned RGB buffers. No model tensors, resize policy, KV state or credentials are
cached. PNG/JPEG limits and aggregate pixel accounting include repeated images.

An isolated CPU comparison of two identical PNGs, two warmups and ten measured
requests, gives the following median decoding/cache stage times. This is a
resident warm-cache comparison at the board's restored frequency policy,
not an end-to-end model speedup.

| Image side | Uncached decode | Cached RGB lookup/copy |
|---|---:|---:|
| 256 | 1.338 ms | 0.027 ms |
| 1024 | 14.320 ms | 0.639 ms |
| 2048 | 58.124 ms | 3.043 ms |

## Public quality benchmark

Dataset: [BLINK](https://huggingface.co/datasets/BLINK-Benchmark/BLINK), revision
`a3666eb249237ba3d5eca8db21176cc47967e040`, complete
`Multi-view_Reasoning` validation subtask: 133 questions, 266 original JPEGs.
Original prompts/choices are retained, with an instruction to return A or B.
Greedy generation, thinking disabled, maximum 64 completion tokens.

| Path | Correct | Accuracy |
|---|---:|---:|
| Native multi-image + CPU preprocessing | 57/133 | 42.86% |
| Native multi-image + CUDA preprocessing | 57/133 | 42.86% |

All 133 per-question predictions match. This is a low score and cannot establish
acceptable task quality. It is one complete subtask, not the overall BLINK score
or a comparison against published full-precision Qwen scores. No TensorRT or
other engine is measured here.

## Unresolved independent-reference discrepancy

The same packed synthetic input and checkpoint visual weights were also compared
against Transformers 5.3.0 `Qwen3_5VisionModel`, PyTorch 2.10.0. The historical
BF16 measurements below used a whole-module `.to(BF16)` cast, including the
nonpersistent RoPE frequency buffer; they are not standard `from_pretrained`
loading. The diagnostic
criteria were fixed at finite outputs, cosine ≥ 0.999 and relative L2 ≤ 0.02.
This diagnostic **does not pass**:

| Packed patches | FP32 reference relative L2 | Historical all-buffer BF16 CUDA relative L2 |
|---|---:|---:|
| 12 | 0.01576 | 0.02294 |
| 640 | 0.02642 | 0.04480 |

The BF16 640-patch cosine is approximately 0.998999 and also misses the
criterion. Running each image independently in the reference gives the same
discrepancy. The new multi-image traversal remains bit-exact with the original
native single-image traversal, and CUDA input patches remain bit-exact with
CPU. Thus this evidence separates native-regression preservation from the
existing native/reference disagreement; its root cause is not established.
No threshold was relaxed. Framework parity and production task quality remain
unqualified.

### Reference triangulation and correction attempts

The 2%/0.999 criteria above are investigation thresholds, not Qwen's official
quality standard. Transformers is a reference implementation whose version,
dtype and attention path must be recorded. FP32 arithmetic with the same stored
BF16 weight values is a useful roundoff reference; casting the weights to FP32
does not recover any lost checkpoint precision. End-to-end task labels remain
necessary to assess practical quality.

Using identical weights and the 640-patch input, additional comparisons give:

| Actual output | Reference output | Relative L2 |
|---|---|---:|
| Historical all-buffer BF16 eager | Transformers FP32 CPU | 4.162% |
| Historical all-buffer BF16 SDPA | Transformers FP32 CPU | 3.937% |
| Historical all-buffer BF16 eager | Historical all-buffer BF16 SDPA | 5.124% |
| Native original path | Transformers FP32 CPU | 2.642% |
| Native original path | Historical all-buffer BF16 eager | 4.480% |
| Native original path | Historical all-buffer BF16 SDPA | 4.169% |

Relative L2 is directional: the reference is the denominator. PyTorch documents
that [SDPA kernels can produce different floating-point outputs](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html).
The reference/reference variation here exceeds the original native/eager gap;
that gap alone is not proof of an implementation bug. The original diagnostic
still fails and is not relabeled as a quality pass.

Layer probes identify different BF16 rounding boundaries in patch Conv3d bias,
learned-position interpolation, and fused linear/GELU. A candidate that stages
patch bias and linear/GELU rounding improves those local comparisons, but worsens
the complete tower's FP32-relative L2 from 2.642% to 4.000%. Substituting reference
position embeddings alone also fails to resolve the complete discrepancy.
These numerical candidates are rejected; the production arithmetic is retained.
The PR includes diagnostic probes; a three-reference checker is retained locally,
not a claim that a visual numerical bug has been fixed.

The checker also ran on eight original BLINK image pairs, in addition to the two
synthetic cases. Native packed/independent outputs, prepared replay and image
reversal are elementwise identical on all ten cases. On the eight real pairs,
native/FP32 relative L2 ranges from 1.753% to 2.848% (2/8 meet the original
diagnostic criteria); native/historical all-buffer BF16 eager ranges from 2.532% to 5.537%, and
native/historical all-buffer BF16 SDPA from 2.138% to 5.670%. These results do not establish framework
parity or production task quality.

### Reference loading and identical-input operator checks (2026-12-10)

A CPU loading audit used `Qwen3_5VisionModel.from_pretrained(None, config,
state_dict=original_visual_weights, dtype=torch.bfloat16)` and verified every
checkpoint weight element. This standard loading keeps
`rotary_pos_emb.inv_freq` in FP32. The original checker instead cast an already
constructed module with `.to(BF16)`, changing this buffer and its trigonometric
computations too. The local checker now uses standard loading and records buffer
dtypes; the historical evidence is retained under its explicit all-buffer label.

The corrected checker ran standard BF16 loading with device-only CUDA transfer
on both synthetic cases and all eight original BLINK pairs. All checkpoint
weights are verified elementwise and the FP32 buffer dtype is recorded:

| Packed patches | Native / standard BF16 eager | Native / standard BF16 SDPA |
|---|---:|---:|
| 12 | 1.337% | 1.455% |
| 640 | 4.368% | 3.030% |

On the eight real pairs, relative L2 is 2.106–3.139% for eager (0/8 pass the
original diagnostic) and 1.904–3.237% for SDPA (1/8 pass). Correcting reference
loading fixes the test setup; the whole-tower numerical diagnostic still fails.
The unchanged native/FP32 results also remain part of the evidence.

A single-model control held weights, inputs and all other settings fixed.
Replacing the standard CPU-initialized FP32 frequency buffer with the same
formula evaluated on CUDA changed its largest value by only `5.96e-8`, yet changed
the 640-patch BF16 eager output by 2.446% relative L2. Casting only that buffer
to BF16 changed output by 3.780%. Restoring the original buffer restored output
**bit-exactly**. Thus BF16 whole-tower output is sensitive to small arithmetic
changes even within one reference implementation. This explains why local
operator agreement does not guarantee smaller final feature L2; it does not
waive the original diagnostic or substitute for task-label accuracy.

Further CPU FP64 oracles consume **identical captured native BF16 inputs** and
the stored BF16 weights, isolating local computation from propagated feature
differences. For the 384-patch span, relative L2 after rounding the oracle to BF16
is 0.00745% for QKV projection, 0.000453% for LayerNorm, 0.000792% / 0.00117%
for axial Q / K RoPE, and 0.1056% for attention. V splitting is exact. Attention
versus an eager BF16-materialization oracle differs by 0.4696% on those same
Q/K/V inputs. These checks narrow the investigation; they are not whole-model
quality acceptance.

The BF16 GEMM/GELU vendor path materializes the matmul in BF16 **before** its
bias/GELU postprocess. An oracle reproducing that boundary has 0.0168% local L2,
versus 0.3207% for a once-rounded FP64 affine/GELU oracle. This is a specific
rounding difference, rather than evidence of an incorrect activation function.
A private native prototype retained the matmul in FP32 until bias/GELU.
Packed/independent execution and replay passed, but its FP32-relative whole-tower
L2 changed from 1.576% to 1.153% on 12 patches and **worsened from 2.642% to
3.655% on 640 patches**. The prototype was rejected, its source restored, and
no expensive performance/quality matrix was run for this negative candidate.
The GPQA server binary was verified unchanged. No production visual arithmetic
or diagnostic threshold is changed.

### Task impact of the visual-feature differences (133 paired questions)

A private diagnostic binary held the native language runtime, checkpoint,
preprocessing, image/text order, mRoPE, BF16 KV and generation fixed. Only the
visual feature source changed. Requests use all 133 original BLINK
Multi-view_Reasoning validation questions, greedy decoding, thinking disabled,
and a 32-token output limit. The exact native BF16 patch bytes and grids were
recorded; each reference processes images independently with identical stored
BF16 visual weights. Standard Transformers loading retains FP32 RoPE buffers.
FP32-computed features are rounded to BF16 only at the language-model interface.
These are **visual-source comparisons with a fixed native language model**, not
Transformers whole-model accuracy scores.

| Visual feature source | Correct / 133 | Accuracy | Predictions changed vs native |
|---|---:|---:|---:|
| Original native tower | 57 | 42.86% | — |
| Saved native features replayed | 57 | 42.86% | 0 |
| Transformers FP32 CPU | 54 | 40.60% | 11 |
| Transformers BF16 CUDA SDPA | 53 | 39.85% | 14 |

All 133 native-feature replay responses and token-usage values match the original
run exactly. Oracle inputs are checked byte-for-byte, grids/shapes and finite
features are validated, and copies target stable native storage with explicit
synchronization. No missing reference silently falls back to native features.
All arms have zero invalid answers. The diagnostic source is restored and the
GPQA binary SHA256 is verified unchanged; no feature override is added to the PR.

For the primary FP32 comparison, native is correct/reference wrong on 7 questions
and reference correct/native wrong on 4; exact two-sided McNemar p = 0.5488.
For BF16 SDPA the counts are 9 and 5, p = 0.4240. Thus these data show answer
changes in both directions and **no observed native accuracy decrease**. They do
not demonstrate statistical equivalence, native superiority, general production
quality, or correctness of the fixed native language runtime. All three scores
remain low on this one subtask.

The numerical diagnostic is still failed. On the complete 133 pairs,
native/FP32 relative L2 ranges from 1.402% to 7.240% (29/133 satisfy the original
2%/cosine criteria); native/standard BF16 SDPA ranges from 1.593% to 8.026%
(20/133 satisfy them). Therefore the old 4.48% synthetic result is not a bound on
real-image discrepancies. Task-label results do not relabel this tensor check as
passed or remove the remaining reference-alignment limitation.

An additional reference/reference control compares the exact BF16-serialized
features supplied to the fixed language interface. Native versus FP32-computed
features has median/max L2 2.597% / 7.243%; Transformers BF16 SDPA versus its
FP32-computed features has median/max 2.570% / 7.382%. Native is closer to this
FP32 interface reference on 73/133 pairs. Thus the native discrepancy is on the
same scale as this reference implementation's own BF16/FP32 spread; that supports
a rounding-sensitivity explanation without proving absence of every native bug.

Further localization covers all 27 blocks at four synthetic sizes (108 controls).
Each block is fed its exact captured native BF16 input; a CPU FP64 oracle uses
the stored weights and the native rounding boundaries, with ideal full softmax
rather than FA2 tile reductions. Local relative L2 has median 0.1801% and maximum
0.3510%, all finite. Separately, independent unrounded FP64 block equations agree
with actual Transformers FP32 blocks 0/13/26 within 2.24e-6 relative L2 (a distinct
1e-5 equation-check tolerance). These controls find no isolated large block error;
they are not a relaxation of the whole-tower diagnostic.

Native mRoPE indices and prompt/decode deltas exactly match Transformers for the
actual BLINK prompt/grid pattern and CPU fixtures with 0/1/2/4/16 images,
asymmetric grids, order reversal and interleaved text. This narrows the remaining
investigation toward accumulated low-precision numerical differences; it does
not prove every input or model component correct. Standalone diagnostic scripts
and feature tensors remain local acceptance evidence, retained through 2027-01-09.

### GPQA response-finalization audit

The thinking evaluation exposed an evaluator issue: this serving path
returns thinking and answer text together in `content`. A raw first-`Answer:`
regex can count a provisional answer from a length-truncated, unclosed thinking
span. Result finalization now applies the same answer regex after `</think>`
(or to answer content when reasoning is supplied separately); unfinished thinking
has no final answer and scores zero. Raw compatibility scores are retained for
audit; the completed native full-run result appears below. Five extraction boundary
cases pass. Requests, per-item seeds/budgets and model arithmetic are unchanged;
this is an evaluator correction, not a native-model precision fix.

This PR does not implement visual-feature/KV reuse, add MTP to the Qwen27B
runtime, or fix the Final branch's image/MTP row-verification decode issue.

## Reproduction

Start the server using the [model instructions](qwen38-nvfp4.md#ordered-image-and-text-requests).
Prepare the union of request shapes with `--autotune` in a separate process;
restart without it for measurements. Audit selection with
`APXINF_GEMM_REPORT=1` and `APXINF_ATTENTION_REPORT=1`: restored selections
should report `source=recipe` or `source=memory-recipe`; reject a timed run
that selects tuning or fallback.
Keep checkpoint, image bytes, recipe set, generation settings and clocks fixed.

```bash
APXINF_PREPROCESS_REPEATS=10 cargo test --release -p apxinf-model \
    --features cuda --test vision_preprocessing -- --ignored --nocapture

APXINF_QWEN38_MODEL=<checkpoint-directory> cargo test --release \
    -p apxinf-model --features cuda --lib \
    packed_images_equal_independent_prepared_visual_encoding -- --ignored --nocapture
```

For the visual test, `APXINF_VISION_EVIDENCE_DIR` exports input patches,
features and grid metadata. Optional `APXINF_VISION_REFERENCE_IMAGES` points to
a JSON array of local image filenames grouped in pairs; the test downloads no
checkpoint or image data. Independent reference measurements use the same
checkpoint visual weights and exported patches, with the Transformers version,
dtype and attention implementation recorded above.

HTTP/BLINK replay, dataset preparation and reference-checker scripts are local
acceptance tools under `devlocal/qwen27b-multi-image/scripts/` and are excluded
from this PR. Their reports retain image hashes and raw answers. GPU/build commands
on shared Thor boards must run under the board's canonical lease. The local
task evidence retains raw responses, samples, recipe identities and failure
logs under `devlocal/qwen27b-multi-image/`; raw tensors/traces expire after
2027-01-09. Accepted summaries and reproduction inputs are retained.

## Whole-model accuracy and community references

The native GPQA Diamond run completed on 2026-12-11: **96/198 (48.48%)**, all
198 questions, thinking enabled with the checkpoint's xhigh template. That run's
runtime capacity was 8192 total prompt+output tokens, not 8192 output tokens.
All native rendered prompts/token IDs match Transformers; exact prompt lengths
are 138–2841, leaving 5351–8054 output tokens per question. One repeat, serial
requests, frozen per-item seeds from base seed 42, temperature 1.0, top_p 0.95,
top_k 20, min_p 0, presence penalty 1.5, frequency penalty 0, repetition penalty 1.0.

There are **98 length-limited responses, 97 unfinished thinking spans and
98 unparsed final answers**. Only finalized answer content is graded using the
same case-insensitive `Answer: A-D` regex; unfinished thinking scores zero.
A provisional answer inside thinking is not counted. Raw responses and the
legacy raw-thought regex counters remain local audit evidence. The low score
must be read with these budget/extraction limits; its cause cannot be settled
from a community score with a different protocol.

The dataset SHA256 is
`fdd6e95117cdf87075f56bf673a5bae4680b143bc2d29b486470810122c33f39`;
plan SHA256 is `52d18dcb577e557054417ebb71fd1c36ab8c8464643b188213a284dcdb536509`.
Evaluated source: `cad9d757e5e88159977929f398b8da36dacf07f7`; binary SHA256:
`f9ea4e567f6d473a5e369e1d166cce911ab7e42da85c33ccca73f7a9aa3bdbd7`. Full sample SHA256:
`54c29770f0fc3f064187cd13c7ff0ba117e79000fdb2fad128d0eac6bf1f17d9`. Every item’s seed, answer mapping,
output budget, native prompt-token count and total usage were validated. The
server exited cleanly and its pre-run clock settings were restored.

The historical CPU/CUDA preprocessing BLINK controls remain **57/133 (42.86%)**
with identical predictions. New whole-model controls completed on 2026-12-14
use main `dd08b96d` plus the explicit context-capacity option, 73728 total
capacity, the same pinned NVIDIA checkpoint bytes and original 266 JPEGs,
BF16 KV / FP32 GDN state, no MTP, greedy/no-thinking/max_tokens=32.
Actual rendered prompt IDs match the reference processor for all 133 examples.
These are one complete subtask, not the overall BLINK benchmark.

| Engine | Original correct | Original A / B / invalid | Swapped correct | Swapped A / B / invalid |
|---|---:|---:|---:|---:|
| ApxInf, Thor-1 / CUDA 13.0 | 53/133 (39.85%) | 124 / 8 / 1 | 72/133 (54.14%) | 130 / 2 / 1 |
| vLLM full visual+language model, Thor-3 / CUDA 13.2 | 55/133 (41.35%) | 124 / 8 / 1 | 71/133 (53.38%) | 128 / 3 / 2 |

Only the option meanings and gold labels are flipped in the swap arm; images,
order and question text are retained. Gold labels change from A59/B74 to
A74/B59, while both engines keep choosing A. The same semantic option is kept
on only 10/133 native and 11/133 reference pairs. Swapped accuracy is a bias
diagnostic, not an improvement. Original predictions agree on 121/133 items;
4 are native-only correct and 6 reference-only correct (exact McNemar p=0.7539,
not an equivalence test). The reference's complete no-thinking max_tokens=8192
control retains every max_tokens=32 prediction: the short cap does not explain
this baseline's A bias. Thinking-mode controls are still running.

The immutable vLLM image digest is
`4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b`.
Startup logs confirm `FlashInferCutlassNvFp4LinearKernel` and
`FlashInferFP8ScaledMMLinearKernel`, without a weight-only/emulated fallback.
Native context-only binary SHA256 is
`64e9e366e9ab11fdabf6e081c8ed65d07cb25c6c9134a708717bf5a57dffa4de`.
The subsequent explicit-stream candidate
`bbefb91a3cb6c442ef49faea3747da3e8dad9500338b97f1a9525d4f0d5c92d3`
has identical content, predictions and usage in all 266 controls; it hardens
stream ordering but is not a measured accuracy or performance gain.
Original-arm sample SHA256 values are
`e2cee14bc2d79ad6147f0d29711146493c71f72fd0f235239bf995fa8ed1a04e`
(native context-only) and
`01a2c3e695ed4d5cdf21f8ba7b4ee5981104865a34c42ec38d9ea96b786c4449`
(vLLM). Raw answers, swapped arms, image/weight manifests and configuration
hashes remain local acceptance evidence.

Longer GPQA controls use the same 198 prompts, answer mapping, per-item seeds
and final-answer rules with up to 65536 output tokens. Native presence penalty
includes prompt as well as generated tokens; the full-model reference adapter
matches that rule and stable top-k/top-p filtering rather than using vLLM's
different defaults. Full GPQA reference and longer-budget scores are pending;
partial runs are not published as benchmark results.

Our frozen BLINK engine comparison requires strict A/B in finalized content.
The authors' [official extraction code](https://github.com/zeyofu/BLINK_Benchmark/blob/529b0ba055416dea5df79d594e7f62a910d8a308/eval/test_benchmark.py)
also aligns prose answers with GPT-3.5 when simple choice extraction is
ambiguous. That protocol difference is retained when comparing to community
scores; unfinished thoughts or a post-hoc extraction rule do not replace the
frozen primary score.

Community references (different protocols): [NVIDIA's model
card](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/blob/482ca0f3832238542f8f5295dde86b5f22711d80/README.md#evaluation)
reports GPQA Diamond **88.01%** for NVFP4, with 262144-token context and up to 65536 output tokens.
For the same 133 BLINK validation IDs, our recount of the authors' saved predictions gives [GPT-4o
59.40%
(79/133)](https://github.com/zeyofu/BLINK_Benchmark/blob/529b0ba055416dea5df79d594e7f62a910d8a308/eval/saved_outputs/GPT4o/Multi-view_Reasoning.json)
and [Qwen-VL-Max 51.88%
(69/133)](https://github.com/zeyofu/BLINK_Benchmark/blob/529b0ba055416dea5df79d594e7f62a910d8a308/eval/saved_outputs/QwenVLMax/Multi-view_Reasoning.json).
Those cross-model results use different generation/answer-extraction settings; none is a matched
runtime comparison or an overall BLINK score.

The original visual relative-L2 diagnostic still fails its frozen 2% gate on
some inputs. Completed native task scores and pending reference work do not waive
that gate or establish full numerical/quality acceptance.
