# Qwen27B vision encoder embedding cache

This extends main's Qwen27B multi-image path with per-image native encoder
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

Each cache key combines the image grid, dtype and a SHA-256 tree digest of
the processed pixels. CPU and CUDA inputs produce the same keys. The GPU
computes CUDA digests and returns only 32 bytes per image for host cache lookup.
Changes in processed bytes or image geometry cause a miss.

| Request | Encoder work, assuming all entries fit |
| --- | --- |
| First `[A, B]` | Encode A and B; retain separate features |
| Repeat `[A, B]` | Reuse both features |
| Then `[A, B, C]` | Encode only C; assemble A, B, C in request order |
| Then `[C, A, C, B]` | Reuse and reorder features, including repeated C |

A partial hit deduplicates equal missing images and packs them in CUDA storage.
CPU inputs upload just the selected slices. A completely cold request
preserves #226's existing packed traversal, including any duplicates. Media
container decoding and model preprocessing still run; a feature hit skips the
vision tower. Language prefill still runs: this cache is independent of KV.

The encoder reserves its output before optional cache writes. It grows this
buffer on demand and lends the current rows to language prefill. Cold and
cache-disabled requests project directly into the appropriate output rows.
Hits and partial misses copy features into request order, including a single
hit. Callers needing a snapshot must copy the data before the next encode.
The output allocation survives changes to the shape-specific scratch.

## Capacity and controls

The default is **64 images / 128 MiB of retained BF16 features**. LRU evicts
until both limits fit. An oversized image is returned uncached. Any zero limit
disables caching, including identity hashing/readback. In-flight tensor handles
remain valid after eviction. Language sequence reset preserves the cache; model
unload drops it. These limits exclude weights, encoder scratch, preprocessing
buffers and reusable output storage; they are not a whole-device memory cap.
An out-of-memory result while allocating an optional retained feature copy skips
that admission and preserves the computed request result. Other CUDA errors
continue to fail the request.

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
cargo test -p apxinf-model-api --lib bounded_cache::
cargo test -p apxinf-model --lib encoder_cache_option
cargo test --release -p apxinf-models-cuda --features cuda --lib qwen38::
APXINF_QWEN38_MODEL=/existing/Qwen3.8-27B-NVFP4 \
APXINF_ENCODER_TEST_RECIPES=/absolute/prepared/recipes \
  cargo test --release -p apxinf-models-cuda --features cuda --lib \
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
mode and generation settings, including digest lookup and feature assembly overhead.
Final's Qwen35 cache timing results do not establish a Qwen27B speedup. Parent
#226's remaining native/reference numerical-alignment limitation also applies;
cache equivalence is a separate regression check.

### Source-bound measurements and review status (2026-12-15)

The real-weight cache regression and HTTP ordinary/SSE/multi-turn parity passed
on the previous PR head `59f4b0f9`, binary SHA256
`f7aef0ffef29b6ac6537ae008ce1c6057df4b2acbcb37a0c73650513251319ab`.
Thor-1, Qwen3.8-27B-NVFP4, three 1024x768 JPEGs, greedy 32-token output,
thinking disabled, two warmups and ten measurements per arm:

| Metric (median) | Cache disabled | Two hits / one encoded image | Reduction |
| --- | --- | --- | --- |
| Encoder phase, including identity/copies | 264.950 ms | 167.047 ms | 36.95% |
| Complete HTTP request | 3.268680 s | 3.171777 s | 2.96% |

The disabled arm used an explicit zero budget; every measured event has zero
hits, misses, evictions, entries and retained bytes. The partial arm retained
15MiB and encoded only C for every target. Both arms kept the same122 recipes
(SHA256 `ce13f1538a21b19a96689d0db21a24d9e1e1caea2d5f75e1b194e1c4bad633a2`).
The40% HTTP target was **not met**. These are scoped results, not gains over
current main or a guarantee for other workloads.

Review repairs now preserve main's logical-extent copy/canary, context-stream
uploads, successful-only profile publication and per-image patch-count reuse.
They admit valid CPU backing with spare capacity, and the HTTP tool rejects
an enabled-but-too-small cache as an uncached baseline. The source has changed;
prior GPU results apply to the earlier revision.

### Device-resident pixel data and HTTP regression (2026-12-17)

On Thor-1, source `81b5df11` passed the real-weight encoder cache regression
and ordinary, SSE and multi-turn HTTP comparisons with caching disabled and
with two hits and one encoded image. Each pair produced identical response
text, finish reason and token usage. The fixed 1024×768 images and greedy
32-token requests were reused. Both arms used the same 161 frozen recipes
(SHA256 `48ed6909342c6bf9ead27c4d47464085edf0cec04946f6bdaa521f45b181659f`).
No recipe fallback appeared in the measured runs. The preset had two warmups
and ten ordinary measurements per arm. The serve binary SHA256 is
`a8d4bf9d7203e3705311d40ef856fa924ff02b50807598af7c7067674e6004c0`.

| Metric (median) | Cache disabled | Two hits / one encoded image | Reduction |
| --- | ---: | ---: | ---: |
| Encoder phase | 231.649 ms | 81.016 ms | 65.03% |
| Complete HTTP request | 3.223192 s | 3.073723 s | 4.64% |

The HTTP figures compare cache modes on the same new binary. They include the
digest lookup and GPU assembly for the measured request. Seeding the partial
cache occurs before timing.

### Controlled partial-hit HTTP demo

`benchmarks/serving/encoder_cache_http.py` accepts three fixed JPEG/PNG files,
a running server URL, the server log and a frozen recipe directory. Start a
fresh server per arm with a new, dedicated log capturing stderr from startup.
Set `APXINF_GEMM_REPORT=1` and `APXINF_ATTENTION_REPORT=1` and disable online
tuning. The benchmark records selection counts in `recipe_sources`. Missing
reports, fallback, or any source other than `recipe` and `memory-recipe` cause
a nonzero exit without latency medians. Keep tuning logs separate. Enable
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
usage between arm reports before reporting latency. The40% HTTP reduction is a target that the recorded run above did not meet.
New validation waits for a free board lease and never pauses another task.
