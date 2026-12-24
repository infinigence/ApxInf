---
family: Qwen3-TTS Base
contract: TtsTrait
backend: CUDA
crate: apxinf-models-cuda
module: cuda_qwen3_tts
doc: ../qwen3-tts.md
---

`cuda_qwen3_tts/`; `load.rs` owns the shared request adapter and prepared plan, `base.rs` composes the reference encoders, Talker, predictor and codec. BF16 greedy with eager synthesis and CUDA 13+ prepared profiles (single CUDA Graph for reference encoding and the autoregressive loop, followed by eager exact-tail `code2wav`).
