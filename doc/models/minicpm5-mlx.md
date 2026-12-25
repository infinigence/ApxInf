---
family: MiniCPM5
contract: LlmTrait
backend: MLX
crate: apxinf-models-mlx
module: metal_minicpm5
---

Independent `metal_minicpm5/` with `model.rs`, `math.rs`, `weights.rs` and `dspark.rs`; official 2B/ordinary total context 65792, admitting 65536 prompt tokens plus 256 output tokens; request-sized KV/RoPE and 512-token long prefill; DSpark total context 4096; `bf16-public`, `bf16-compiled` (whole decode step and packed residual/norm), explicit `dspark` (compiled draft chain plus target verification).
