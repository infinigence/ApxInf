---
family: Llama, Qwen3-VL
contract: LlmTrait
backend: CPU / dyn Backend
crate: apxinf-models-cpu
module: llama, qwen3vl
---

Existing `general.rs` and family-specific state/decode graph paths; shared autoregressive generation remains in `LlmTrait`, not the action runner.
