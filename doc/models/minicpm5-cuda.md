---
family: MiniCPM5
contract: LlmTrait
backend: CUDA
crate: apxinf-models-cuda
module: cuda_minicpm5
doc: ../../crates/apxinf-models-cuda/src/cuda_minicpm5/README.md
---

Independent `cuda_minicpm5/` with `config.rs`, `weights.rs`, `model.rs`, `prefill.rs` and `decode_graph.rs`; official 2B BF16, nested RoPE θ=5e6, Q width `n_heads*head_dim`, last-row generation `prefill`. Decode is a fixed-profile CUDA Graph (`flash_split` GQA attention, M=8 GEMM pad). Prefill is eager: fused RoPE+head-major KV append, FA2 on `sm_87` and CUTLASS FMHA d128 on `sm_110` (`Tq=Tk`), fused SwiGLU on tile-aligned M with packed `silu_mul` fallback. Total context 65792. Official 2B `model_type=llama` is detected as `minicpm5`; aliases `cuda_minicpm5` / `minicpm5-cuda` remain.
