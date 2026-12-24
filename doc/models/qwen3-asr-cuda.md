---
family: Qwen3-ASR
contract: AsrTrait
backend: CUDA
crate: apxinf-models-cuda
module: cuda_qwen3_asr
doc: ../qwen3-asr.md
---

Self-contained `cuda_qwen3_asr/{config,weights,model,model_runner}`; Qwen3-ASR-1.7B BF16 with GPU log-mel frontend (`frontend.rs` reusing `apxinf-cuda-new` `whisper_frontend` helpers), 3× Conv2D + 24-layer windowed audio tower (`encoder.rs`), and 28-layer Qwen3 decoder (`decoder.rs`, `decode_step.rs`) with `KV_CAPACITY = 1024`. Eager `transcribe` caches only the most recent stage `ExecutionSession` per `(padded_samples, valid_frames)` and runs the captured `DecodeGraph` per step; explicit `AsrTrait::prepare` (`Qwen3AsrPrepared`) captures both the full `frontend -> encoder -> prefill` stage (`PreparedPhase`) and single-step decode (`DecodeGraph`) as CUDA Graphs. Decode hands off the next token ID on device (`ws.index -> ws.token` D2D inside the captured step; first token D2D from prefill's argmax); the host only reads the 4-byte argmax via stream-ordered `copy_to_host_on` for EOS stopping and writes the 4-byte position loop counter plus 8-byte mapped attention metadata per step (see accepted scoped host EOS boundary in [Qwen3-ASR](../qwen3-asr.md)). Chinese (`task="transcribe"`) v1.
