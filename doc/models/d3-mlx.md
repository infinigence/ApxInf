---
family: d3
contract: CodeDecisionRuntime
backend: MLX
crate: apxinf-models-mlx
module: metal_d3
doc: ../../crates/apxinf-models-mlx/src/metal_d3/README.md
---

Independent `metal_d3/{config,weights,model,profiles,vision,preprocess}.rs`; d3-lite geometry only (18 GatedDeltaNet + 6 non-causal full attention, FP32 255-code readout), no decode or KV cache, plus the `visual.*` tower and multimodal wiring for one still image; `bf16` (also `auto`). Whole-request `Compiled` profiles per prompt length (and image-token count), bounded and evicted under `d3_text_profile_limit`/`d3_text_profile_token_budget`. Registered as `metal_d3`; `capabilities() == VISION`. Video and multi-image requests are not wired.
