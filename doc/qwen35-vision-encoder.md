# Qwen3.5/3.6-35B-A3B visual component

This component migrates the Final vision tower, with model-owned BF16 visual
weights, canonical pixels, CUDA Graph preparation/replay and a bounded per-image
feature cache. It is a standalone Rust visual component; it does **not** register
35B-A3B language generation, chat serving, KV reuse or MTP.

`qwen35moe::Qwen35VisionEncoder` accepts a validated checkpoint `VisionConfig`,
the `model.visual.*` CPU tensor map and a shared CUDA context. It validates the
27-block,1152-wide tower and2048-wide merger, then uploads visual weights once.
This differs from Qwen27B's5120-wide features. Networks and payload validity stay
family-local. Both families use `bounded_cache::BoundedLruCache` for policy.

Call `encode(pixels, grids)` with ordered canonical `[patches,1536]` BF16/F32
inputs and1..16 still-image grids. On `[A,B] -> [A,B,C]`, cached A/B features are
reused and only C reaches the encoder. Partial misses are deduplicated and the
result preserves request order. Keys hash actual processed pixel bytes, dtype
and grid; each instance owns its checkpoint/device namespace. GPU inputs
currently require a synchronized readback for identity. The network traversal
itself stays on GPU and runs through a fixed-profile CUDA Graph.

Pass `DEFAULT_ENCODER_CACHE_LIMITS` for64 entries/128MiB, or explicit
`CacheLimits`. `set_cache_limits`, `clear_cache` and `cache_info` expose current
retained bytes and lifetime hit/miss/eviction, encoded-image, prepared-profile
and graph-replay counters. Either zero limit disables caching; oversized entries
stay uncached. Entry and byte pressure independently evict LRU values. Public
outputs own separate storage: later calls, eviction, or user mutation cannot
alter another result or poison cached features. Limits measure retained feature
payload, not total process/device memory. Only one graph profile is retained.

The caller supplies checkpoint loading and preprocessing; this component does
not add another runtime tokenizer/processor/Transformers dependency. Integration
into the future35B language loader can share its context and visual tensor map.
Its explicit numerical policies require prepared recipes or caller-enabled
online tuning, and never fall back to different arithmetic. Preparation occurs
before capture. On later same-grid misses, new pixels are staged into stable
addresses before graph replay.

## Validation and limits

The maintained ignored test uses an existing real checkpoint, reading only
visual tensors. It covers cache on/off bitwise parity, only-C encoding,
CPU/CUDA input immutability, result mutation isolation, graph/eager parity,
changed-input graph replay, profile replacement, duplicate/order assembly,
entry/byte eviction, disabled/oversized budgets and live outputs after eviction.

```bash
cargo test --release -p apxinf-model --features cuda --lib qwen35moe::
APXINF_QWEN35_MODEL=/existing/Qwen3.6-35B-A3B-NVFP4 \
APXINF_VISION_TEST_RECIPES=/absolute/vision-recipes \
  cargo test --release -p apxinf-model --features cuda --lib \
  real_visual_encoder_cache_graph_and_output_ownership -- --ignored --nocapture
```

Thor-2 SM110/CUDA13.2 runs real BF16 visual weights. Source-control comparisons
against the existing Final binary (SHA256 `f556538d818cb205c681be0d62eb40be97eb397452973c8874675becf5bddebf`)
use identical canonical pixels. Native outputs match bit for bit for12 patches
(`[[1,2,2],[1,2,4]]`,6144 elements) and640 patches
(`[[1,16,16],[1,16,24]]`,327680 elements). The referenced Final visual source
SHA256 is `ae4951ac7d92ce46a1026f75dfaa4705b7a9b6811928ae219f916c48c46ff18c`,
unchanged between its recorded revisions and Final `baf87baf`.

A separate Transformers5.14.1/PyTorch2.13 CPU BF16 comparison, preserving FP32
RoPE buffers, **fails** the frozen relativeL2<=2% / cosine>=.999 gate on the
12-patch case: relativeL2=2.8481%, cosine=.999614. Exact Final parity shows this
same discrepancy exists in the source implementation. The tensor gate remains
failed; it is not waived or treated as a model-quality pass. Larger external
reference cases and application accuracy are not established. Diagnostic
interventions and stage captures remain private evidence. Keep this component
draft until the external alignment limitation is resolved or its scope is
explicitly decided separately. No35B HTTP or performance gain is claimed.

The27B partial-hit HTTP target is verified separately by PR280's queued test;
Final's43.5% timing cannot be reused as a27B or35B result.
