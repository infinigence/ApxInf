# Qwen35 ordered BF16 projection tiling

Baseline: PR280 `59f4b0f901699721e536017d9ac425b411356cd8`.
The change accelerates `PairwiseBf16Odd` GEMM-bias in the standalone
Qwen35 vision encoder: patch projection, QKV, attention output projection,
MLP and merger. It keeps the original BF16 product, ordered FP32 pair
reduction, bias addition and final BF16 rounding. Pixel preprocessing and
Attention arithmetic are unchanged.

Shared FP32 tiles use stride 65 instead of 64. Threads retain 1, 4 or 16
independent output accumulators; each accumulator follows the original K
order. The provider selects 1x1 for small shapes, 2x2 for medium projection
shapes and 4x4 when M>=128 and N,K>=1024. This kernel uses scalar BF16
loads/stores; it does not require 16-byte alignment. The original kernel is
retained for same-binary A/B: set `APXINF_PAIRWISE_BF16_BASELINE=1` before
process startup to select it; leave the variable unset for the tiled path.
Configuration 0, numerical policy and workspace requirements retain their
meaning; both changed native inputs are covered by the GEMM build fingerprint.

## Accepted 640-patch encoder result

2026-12-15, real BF16 visual weights, deterministic synthetic canonical CUDA BF16 patch tensors, one image with grid `[1,20,32]`, feature cache disabled,
prepared CUDA Graph. Public `encode` wall time includes input hashing/readback,
staging, output ownership copy and synchronization. It excludes checkpoint
loading and generation of the input. There is no language generation or HTTP
timing in this benchmark.

Each arm uses 2 warmups and 10 measured calls, in ABBA order, in independent
processes. The table pools 20 measurements per implementation. Each board
compares its own baseline/candidate binary; results are not compared across
boards. CUDA 13.2, SM110, MAXN, GPU GPC 1575MHz, EMC 4266MHz; clock policies are
saved/restored inside the board lease.

| Visual weights | Board | Original(ms) | Tiled(ms) | Latency reduction |
| --- | --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B-NVFP4 | Thor-3 | 5218.816 | 2575.445 | 50.6508% |
| Qwen3.5-35B-A3B-NVFP4 | Thor-2 | 5218.960 | 2575.509 | 50.6509% |

Forward/reverse reductions are 50.6509%/50.6507% for 3.6 and
50.6511%/50.6504% for 3.5. All outputs are bitwise equal, finite, inputs
unchanged, and each measured call has one graph replay and no preparation.
Timing disables online tuning, rejects any fallback, and checks recipe files
before/after. Both hosts' frozen recipe union contains 72 files with digest
`3bf505e13071cc2213be53ed32968047246f31e9067cd3c85ab4b0a38f47d412`.

The visual geometry is the same for the two checkpoints, but all 333 visual
tensors differ in content. The benchmark maps 3.5's legacy `qwen3_5_moe`
vision metadata alias to `qwen3_5_moe_vision` in its caller-local config;
constructor geometry, dtype and weight validation remain active. This does
not add support for the 3.5 language checkpoint format.

## Correctness and attribution

The device screen compares all three tile choices with the unchanged kernel
on 16 shapes, including real projections through 3520 patches, M/N/K tails,
unaligned BF16 bindings, NaN/subnormal patterns, output sentinels and input,
weight/bias read-only checks: 48 bitwise comparisons pass per host. Bounded
inputs produce finite outputs. Graph-based timing is only a short screen.

`vision_numerics` exercises independent cancellation references, including
M=1/17/129,N=1025,K=1026 to reach all dispatches and partial tiles. The
existing real-weight encoder regression checks eager/Graph parity, CPU/CUDA
inputs, changed input data, partial/reordered/duplicate hits, eviction, output
mutation and retained output ownership. These pass on both kernel paths on
each board. Formal encoder outputs also compare bitwise.

The paired 640-patch 3.6 trace has 305 kernels on one stream, 111 of them
projection GEMMs. Their non-overlapping kernel intervals total 4692.851ms
originally and 2049.432ms tiled (2.2898x). Original GEMM intervals account for
89.9004% of the synchronized encoder range. Amdahl's estimate,
`f*(1-1/s)`, gives 50.6397% encoder latency reduction with other work fixed,
consistent with the formal 50.6508%. These trace intervals are diagnostic,
not additional formal benchmark samples. Larger-image and cache-mode numbers
are separate workloads and are not inferred from this trace.

## Reproduction and artifacts

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export APXINF_CUDA_ARCH=sm_110 APXINF_CUDA_ARCH_CUTLASS=sm_110a
cargo build --release --locked -p apxinf-model \
  --features cuda,apxinf-cuda-new/nvtx --example qwen35_vision_bench
# Supply existing checkpoint and absolute recipe paths; do not copy weights.
target/release/examples/qwen35_vision_bench "$CHECKPOINT" \
  --recipes "$RECIPES" --patches 640 --mode uncached \
  --warmup 1 --repeat 1 --autotune
# Repeat as A,B,B,A; set the baseline variable only for A.
APXINF_PAIRWISE_BF16_BASELINE=1 target/release/examples/qwen35_vision_bench \
  "$CHECKPOINT" --recipes "$RECIPES" --patches 640 --mode uncached \
  --warmup 2 --repeat 10
env -u APXINF_PAIRWISE_BF16_BASELINE target/release/examples/qwen35_vision_bench \
  "$CHECKPOINT" --recipes "$RECIPES" --patches 640 --mode uncached \
  --warmup 2 --repeat 10
```

The same executable supports `--mode partial` (exactly 2 hits/1 encode with
seeding outside timing) and `--mode hit` (3 hits/0 encodes). Its JSON records
input/output hashes, cache counters, graph replays and prepared profiles.
The feature capsule is `devlocal/vision-hotspots/`; board artifacts are under
`/home/wwxq/users/ChenxiHe231/work/pr280-vision-hotspots-20261215` on each host.
Raw evidence is retained through 2027-01-14. The 640-patch accepted snapshots are
`results/thor-{2,3}-accepted640.json` in the local capsule.

Benchmark SHA256: Thor-3
`ac488102538e86ffe7f49ba17b41a37322974f26655f4caf768e57e5bd5e0485`
(Rust 1.98.0); Thor-2
`4c1beaa11fbf3130def1c940e06ebc22c888bbd6a95bc6b627baa24f112a9b7c`
(Rust 1.98.1). Each A/B uses its board's unchanged executable.

The [encoder's inherited external-reference failure](qwen35-vision-encoder.md)
(relativeL2=2.8481% on 12 patches versus the frozen 2% limit) remains unresolved.
Native bitwise parity and component performance do not establish application
quality or full 35B VLM end-to-end performance.
