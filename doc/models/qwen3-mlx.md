---
family: Qwen3
contract: LlmTrait
backend: MLX
crate: apxinf-models-mlx
module: metal_qwen3
---

Independent `metal_qwen3/{config,weights,model}.rs`; exact 0.6B geometry/total context 40960, request-sized KV/RoPE and 256-token decode attention buckets; `bf16-public`, `bf16-compiled` (local functions and decoder blocks), `mixed-w8` (scoped projections, packed tied table, local functions and Q/K Metal fusion).
