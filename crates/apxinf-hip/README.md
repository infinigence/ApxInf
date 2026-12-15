# apxinf-hip

HIP support for AMD ROCm and Hygon DTK, built beside `apxinf-cuda` and `apxinf-cuda-new` and
independent of both. Two surfaces:

- `HipBackend`, an implementation of `apxinf_core::Backend`, for models that
  compose through `dyn Backend`.
- `apxinf_hip::native`, operators for models written directly against HIP the
  way pi05 is written against `apxinf-cuda-new`.

## Status

| | |
|---|---|
| `Backend`: implemented | Every method `Backend` requires, plus sampling: `rms_norm`, `silu`, `add`, `mul`, `scale`, `matmul`, `rope`, `embedding`, `sdpa_decode`, `sdpa_prefill`, KV cache, transfers, synchronization |
| `Backend`: not yet | The seven methods only Qwen3VL calls (`layer_norm`, `gelu_tanh`, `add_bias`, `rope_mrope`, `rope_vision_2d`, `vision_sdpa`, `concat_2d`); graph capture |
| `native` | PI0.5 operators including GEMM, LayerNorm/RMSNorm/adaptive RMSNorm and their fused residual forms, bias+activation, GeGLU, Euler step, embedding, position embedding, RGB→patches, QKV split with RoPE into a cache, dense attention and an arena allocator |
| Dtypes | `Backend`: F32 and BF16. `native`: BF16 with F32 accumulation. See [attention precision](../../doc/hip-pi05.md#attention-and-execution) for provider-specific rounding |
| Verified on | Radeon 8060S (`gfx1151`, wave32), ROCm 7.2.1 and Hygon BW (`gfx936`, wave64), DTK 26.04 |
| [PI0.5](../../doc/hip-pi05.md) | BF16, eager or graph replay. CK on `gfx115*` (split-KV on `gfx11*`), DTK MMA or OpenDAS Flash Attention on `gfx936`, portable HIP fallback. GEMM via hipBLAS or hipBLASLt |

`Backend` numerics follow `apxinf-cuda`. Two deliberate differences:

- Where `apxinf-cuda` has undefined behaviour, this backend returns an error:
  `add`/`mul` on operands of different sizes, out-of-range embedding ids, and
  attention over cache positions nothing was written to.
- Attention keeps scores and probabilities in F32 and rounds the output once.
  `apxinf-cuda`'s materialized path rounds both to BF16, so this is the more
  precise of the two.

`native` follows the PI0.5 operations in `apxinf-cuda-new` so their outputs
can be compared stage by stage. Attention providers can round intermediate
probabilities differently. Operators write into caller-provided tensors on
one stream without synchronizing, so inference can run as one HIP graph.

## Building

Without a HIP compiler the crate builds a stub. With ROCm:

```sh
export ROCM_PATH=/opt/rocm             # default
export APXINF_HIP_ARCH=gfx1151         # default: the first GPU rocm_agent_enumerator reports
cargo test -p apxinf-hip               # needs device hip:0
APXINF_HIP_GEMM_PROVIDER=lt cargo test -p apxinf-hip       # second run: the hipBLASLt arm
APXINF_HIP_GEMM_PROVIDER=hipblas cargo test -p apxinf-hip  # third run: the forced-hipBLAS arm
cargo build --features hip             # the workspace, with Device::Hip routed here
```

On Hygon BW use the same commands with `ROCM_PATH=/opt/dtk` and
`APXINF_HIP_ARCH=gfx936`. If unspecified, the build looks for `hipcc` under
`/opt/rocm` then `/opt/dtk`. DTK's `llvm/bin/amdgpu-arch` reports the visible
device. Set the target explicitly when cross-compiling. The DTK attention
kernel requires `include/du_mma.h`. Without that header the portable path
remains available. To build the optional BF16 OpenDAS kernels, follow the
[BW setup](../../doc/hip-pi05.md#opendas-flash-attention-on-bw) before
invoking Cargo. The resulting extension needs neither PyTorch nor a DAS wheel.

The provider is process-wide and read once, so the hipBLASLt numeric test and
the forced-hipBLAS dispatch test in `tests/native.rs` skip themselves in a
default run; the extra invocations above are what exercise them. An explicitly
requested `hipblas` is the A/B baseline and never consults the recipe, unlike
the unset provider, which a found recipe promotes to per-shape routing.

All arms need to run before a GEMM-path change is called tested.

Use `device="hip:0"` from Python, or `Device::Hip(0)` from Rust.

Kernels are compiled for exactly one architecture. A device of a different one
is refused at `HipBackend::new` instead of failing later with "invalid device
function".

### Host notes

- **libxml2.** ROCm 7.2's device linker loads `libxml2.so.2`. Distributions
  that ship a newer libxml2 (Ubuntu 26.04, on infplane) fail inside `hipcc` with
  `lld: error while loading shared libraries: libxml2.so.2`. Put a compatible
  copy on `LD_LIBRARY_PATH` before building. On infplane:
  `export LD_LIBRARY_PATH=/home/wwxq/workspace/rocm72-libxml2-compat-noble-2.12.7/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH`
- **CMake.** The optional OpenDAS generator and the workspace's tokenizer
  (`sentencepiece-sys`) both use CMake. The standard HIP crate builds
  with `hipcc` and `ar` alone.

## Layout

| Path | Contents |
|---|---|
| `kernels/common.h` | BF16 conversion, grid helpers and the block reduction every translation unit shares |
| `kernels/apxinf_hip.hip` | Runtime, hipBLAS and the `Backend` operators' device code |
| `kernels/norm.hip`, `kernels/elementwise.hip`, `kernels/native_attention.hip` | `native` operators' device code |
| `kernels/ck_attention.hip` | C ABI over Composable Kernel's FMHA forward and split-KV entry points |
| `kernels/dtk_attention.hip` | BF16 wave64 attention on Hygon BW, including split-KV for short action queries |
| `kernels/das_attention.hip` | C ABI for two OpenDAS pure HIP forward specializations on BW |
| `kernels/ck/` | Vendored Composable Kernel subset and its generated instances; see `kernels/ck/VENDOR.md` |
| `build.rs` | `hipcc` → static library, or the stub build when ROCm is absent |
| `src/ffi.rs` | The C ABI, declared once for both builds |
| `src/runtime.rs` | Context, stream, allocations, `Tensor` ↔ device pointer |
| `src/ops.rs` | `Backend` operators: validation, then one launch |
| `src/kv_cache.rs` | `Backend` KV cache and cached attention |
| `src/sampling.rs` | Token sampling and normal generation, delegated to the host implementations |
| `src/native/` | `native` operators, the arena and device byte buffers |
| `tests/ops.rs` | Every `Backend` operator against `CpuBackend`, with tolerances fixed up front |
| `tests/native.rs` | Every `native` operator against an F32 host reference at pi05's shapes; attention through every kernel that can run each shape |
