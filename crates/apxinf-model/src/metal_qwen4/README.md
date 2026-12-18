# `metal_qwen4` — Native Qwen4-35B-A3B-FP8 on Apple Metal

Native Rust/MLX engine for Qwen4-35B-A3B-FP8 (`qwen4_exp`: 48 layers, 36 Gated-DeltaNet linear-attention + 12 sparse full-attention QSA layers, 256 routed experts with top-8 routing, per-layer hyper-connections, and 20.48 GB host per-layer embeddings).

## Memory Footprint & Apple Silicon Selection Guide

Measured on Apple M5 Ultra (macOS unified memory, zero swap across all supported tiers):

| Mode (`QWEN4_DENSE_QUANT`) | Peak RSS @ 1K | Peak RSS @ 4K | Peak RSS @ 16K | Peak RSS @ 64K | Decode (`e1k`, M5 Ultra) | Fidelity | Recommended Mac RAM |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| *(unset — Default-Lossless)* | **61.4 GB** | **63.5 GB** | **68.6 GB** | **69.8 GB** | **127.5 tok/s** | 384/384 bit-exact | **96 GB+** (M5 Ultra 96 GB, M4 Max 128 GB, M3 Ultra 96–512 GB) |
| `q4_moe_q8_dense` | **43.1 GB** | **45.1 GB** | **50.1 GB** | ~51.5 GB | **164.3 tok/s** | KL `0.075`, 6/6 pass | **64 GB+** (best quality/speed balance on 64 GB or 96 GB) |
| `q4_ultra` | **41.7 GB** | **43.6 GB** | **48.7 GB** | ~50.0 GB | **214.4 tok/s** | KL `0.371`, 6/6 pass | **48 GB** (≤ 4K ctx, close heavy apps) or **64 GB+** (up to 64K) |

> **Why does `metal_qwen4` need ~42 GB even in 4-bit?** The checkpoint includes a **20.48 GB** host-resident Per-Layer Embedding (PLE) table (`[248320, 48, 256]` BF16) plus active device weights (`~38.3 GB` lossless, `~19.9 GB` in `q4_moe_q8_dense`, `~18.5 GB` in `q4_ultra`). Peak memory is therefore ~42 GB minimum; 32–36 GB Macs will page.

## DFlash2 diagnostic (opt-in)

Normal generation uses no draft. `DFlash2Draft::generate_greedy` verifies one
position at a time. The `compare-b4` example instead measures experimental
four-row verification against greedy output from the same loaded target.
It compares the original BF16 draft with `DFlash2Draft::load_w4`, which packs
the draft MLP at four bits per weight (groups of 64), uses a fused top-16
selector and asynchronously submits small context updates. The target's
precision is independent of the draft.

```sh
mkdir -p devlocal/qwen4-verify
QWEN4_DENSE_QUANT=q4_ultra cargo run --release -p apxinf-model --features mlx \
  --example qwen4_dflash2_probe -- compare-b4 "$MODEL" "$DRAFT" "$PROMPTS" \
  e1k,e4k 128 6 devlocal/qwen4-verify/compare.json
```

Set `MODEL` and `DRAFT` to the target and DFlash2 checkpoint directories.
`PROMPTS` is a JSON object keyed by window, each containing `prompt_ids`.
Set `MLX_ROOT` and `DYLD_LIBRARY_PATH` as in the build instructions below.
The example writes token IDs and decode timings, alternates arm order after
warmup, and exits nonzero on any mismatch. Exclude iteration zero from timing.
For Q4, agreement with the same preset does not imply lossless parity.
The four-row path evaluates sparse attention one position at a time when the
index budget is exceeded. Larger diagnostic sweeps are not qualified for serving.

## Recommended Commands by Hardware Tier

Build once:
```sh
export MLX_ROOT=/path/to/mlx-0.32.3
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
cargo build --release --features mlx
```

### 48 GB Unified Memory (e.g., M5 / M4 Pro 48 GB — short-to-mid context ≤ 4K)
```sh
QWEN4_DENSE_QUANT=q4_ultra \
./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 \
  --device metal --greedy --max-tokens 256 \
  --prompt 'Explain memory-bandwidth rooflines in one paragraph.'
```

### 64 GB Unified Memory (e.g., M4 Max 64 GB — high-fidelity 164 tok/s through 16K+)
```sh
QWEN4_DENSE_QUANT=q4_moe_q8_dense \
./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 \
  --device metal --greedy --max-tokens 256 \
  --prompt 'Explain memory-bandwidth rooflines in one paragraph.'
```
*(Or swap `QWEN4_DENSE_QUANT=q4_ultra` on 64 GB for 214 tok/s peak speed up to 64K.)*

### 96 GB+ Unified Memory (e.g., M5 Ultra 96 GB, M4 Max 128 GB — bit-exact lossless through 64K)
```sh
./target/release/apxinf generate \
  --model /path/to/Qwen4-35B-A3B-FP8 --model-name metal_qwen4 \
  --device metal --greedy --max-tokens 256 \
  --prompt 'Explain memory-bandwidth rooflines in one paragraph.'
```
*(Want maximum speed on 96 GB+? Add `QWEN4_DENSE_QUANT=q4_moe_q8_dense` for 164 tok/s or `QWEN4_DENSE_QUANT=q4_ultra` for 214 tok/s.)*

## Runtime Switches
- `QWEN4_DENSE_QUANT`: unset/`off` (default lossless), `q4_moe_q8_dense` (4-bit routed MoE + 8-bit dense), `q4_ultra` (4-bit routed MoE + 4-bit dense + fused QKV), `q4_fast`, `q4_mixed`, `w8`, `w8_full`.
- `QWEN4_OPT_MOE_ROUTER_FUSE=0|1` (default `1`): fused router top-K + gather MoE decode.
- `QWEN4_OPT_QSA_SELECT_FUSE=0|1`, `QWEN4_OPT_QSA_SCORE_TILED=0|1`, `QWEN4_OPT_QSA_GATHER_FUSE=0|1` (default `1`): fused sparse-attention prefill kernels.
