# Qwen27B vision encoder embedding cache

This change is based on PR #226 (`976b2982`). It adds per-image native encoder
feature reuse; it does not add multimodal KV reuse or change preprocessing or
vision arithmetic. The family is named `qwen38` in the repository.

## Ownership and behavior

`bounded_cache.rs` contains the payload-neutral LRU policy extracted from the
Final branch's Qwen image cache: entry and retained-byte limits, recency,
eviction and fallible admission. A model defines its keys, payloads and byte
cost. It can be reused without sharing different families' vision networks.

`qwen38/image_encoder.rs` owns the Qwen27B encoder, prepared scratch/session and
feature cache. Each loaded instance is a checkpoint/device namespace. An entry
stores an independently allocated BF16 encoder output, never a view into
reusable vision scratch. Features have the checkpoint's 5120-wide output.

Keys hash each image's **actual processed pixel bytes**, grid and dtype with
SHA256. They do not use URLs or image positions. CPU inputs are hashed directly;
CUDA preprocessing currently requires a synchronized pixel readback for content
identity. That overhead must be included in any latency claim. If preprocessing
changes an old image's pixels/resolution under a new global pixel budget, it
correctly misses even though the source image is unchanged.

| Request | Encoder work, assuming all entries fit |
| --- | --- |
| First `[A, B]` | Encode A and B; retain separate features |
| Repeat `[A, B]` | Reuse both features |
| Then `[A, B, C]` | Encode only C; assemble A, B, C in request order |
| Then `[C, A, C, B]` | Reuse and reorder features, including repeated C |

A partial hit deduplicates equal missing images. A completely cold request
preserves #226's existing packed traversal, including any duplicates. Media
container decoding and model preprocessing still run; a feature hit skips the
vision tower. Language prefill still runs: this cache is independent of KV.

## Capacity and controls

The default is **64 images / 128 MiB of retained BF16 features**. LRU evicts
until both limits fit. An oversized image is returned uncached. Any zero limit
disables caching, including identity hashing/readback. In-flight tensor handles
remain valid after eviction. Language sequence reset preserves the cache; model
unload drops it. These limits exclude weights, encoder scratch, preprocessing
buffers and in-flight feature assembly; they are not a whole-device memory cap.

Rust callers can use `Qwen38::{set_encoder_cache_limits, encoder_cache_info,
clear_encoder_cache}`. Loading accepts `LoadOptions.encoder_cache_budget_bytes`;
other model/device families reject this option instead of silently ignoring it.
The serving CLI exposes the same control:

```bash
apxinf serve --model /path/to/checkpoint --model-name qwen38 \
  --encoder-cache-budget-bytes 0
```

Omit the flag for the default budget. Use an explicit absolute `--tuning-dir`
for a reproducible model experiment, as in #226.

## Validation and reporting

```bash
cargo test -p apxinf-model --lib bounded_cache::
cargo test -p apxinf-model --lib encoder_cache_option
cargo test --release -p apxinf-model --features cuda --lib qwen38::
APXINF_QWEN38_MODEL=/existing/Qwen3.8-27B-NVFP4 \
APXINF_ENCODER_TEST_RECIPES=/absolute/prepared/recipes \
  cargo test --release -p apxinf-model --features cuda --lib \
  encoder_cache_partial_hits_ownership_and_eviction -- --ignored --nocapture
cargo test --features server --bin apxinf serve_accepts_zero_encoder_feature_budget
```

The device regression compares cached versus uncached native features bit for
bit, checks CPU/CUDA pixel inputs remain unchanged, verifies only C is newly
encoded, and covers order/duplicates, scratch replacement, eviction with live
handles, and oversized/disabled budgets. Its visual-only loader reads existing
checkpoint shards; it does not load the full language model.

Report encoder images actually executed, cache hit/miss/eviction counts and
retained bytes separately from HTTP latency and whole-device peak memory.
Any HTTP claim needs the same binary, checkpoint, recipes, requests, preprocessing
mode and generation settings, including readback/hash/assembly overhead.
Final's Qwen35 cache timing results do not establish a Qwen27B speedup. Parent
#226's remaining native/reference numerical-alignment limitation also applies;
cache equivalence is a separate regression check.

### Current acceptance status (2026-12-10)

CUDA release compilation and 17 tests passed: 4 shared-LRU tests, 1 loading-option
admission test, 11 Qwen38 input/geometry/position/KV tests (including image-key
identity), and 1 serving CLI test. CUDA architecture and model-family boundary
checks passed. The real-weight device regression above is implemented and
compiled but **not yet run**: the only complete checkpoint is on Thor-1, whose
GPU is occupied by the ongoing #226 GPQA run. A RAM-only transfer to idle Thor-2
was stopped because of low network throughput; no second checkpoint was stored.
No cached/uncached full-model HTTP or performance result is claimed. Keep the
change draft until device correctness and ordinary/SSE/multi-turn HTTP A/B
validation are complete.

### Controlled partial-hit HTTP demo

`benchmarks/serving/encoder_cache_http.py` accepts three fixed JPEG/PNG files,
a running server URL, the server log and a frozen recipe directory. Enable
`APXINF_QWEN38_ENCODER_CACHE_REPORT=1` on the server to record actual encoded
image counts, hit/miss/eviction counts, retained bytes and encoder elapsed wall
time (including hashing/readback/copy overhead).

For repeated partial-hit measurements, use equal-sized 1024x768 images and
`--encoder-cache-budget-bytes 15728640`: exactly two 768x5120 BF16 features fit.
The partial arm seeds AB outside each timed ABC request; every target must report
two hits and one newly encoded image. C is evicted by the next AB seed. This
prevents later all-hit requests from being reported as partial hits. The uncached
arm repeats fully prepared ABC with budget0, a conservative baseline. Both arms
must use identical target payloads, binary, checkpoint and frozen recipes.

```bash
python3 benchmarks/serving/encoder_cache_http.py \
  --mode partial --images A.jpg B.jpg C.jpg \
  --server-log /path/to/server.log --recipes /path/to/frozen-recipes \
  --warmups 2 --repeats 10 --output partial.json
```

Use `--mode uncached` against the same binary with the cache disabled for the
other arm. The tool also checks ordinary/SSE output parity and exercises a
three-image multi-turn history. Compare response text, finish reasons and token
usage between arm reports before reporting latency. The 40% HTTP reduction is
a target; no result is implied by this command. As requested, the queued real
27B validation waits for the ongoing GPQA's board lease and never pauses it.
