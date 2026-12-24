# Model Layer Organization

Status: current source map. Use [Model Layer Architecture](model-layer-architecture.md#current-module-names-and-responsibilities)
for authoritative responsibility/dependency rules,
[Adding a New Model](adding-a-new-model.md) for the model integration procedure,
and [Adding a New Backend](adding-a-new-backend.md) for partner backend crates.

## Shared contracts and construction

Under `crates/apxinf-model-api/src/` (zero GPU backend dependencies):

| Location | Responsibility |
| --- | --- |
| `lib.rs`, `registry.rs` | Contract exports, `DeviceKind`, loader/detector/backend/execution-policy registry |
| `auto.rs` | `AutoModel` factory, `LoadOptions`, `LoadedModel::{Text,Vla,Decision,Image,Video,Tts,Asr}` result |
| `llm_trait.rs`, `generation_config.rs` | Autoregressive LLM/VLM input, generation, sampling options and output contracts |
| `vla/mod.rs`, `vla/prepare_state.rs` | `ActionRuntime` (alias `VlaRuntime`), `PrepareStateMachine`, observation/request/action, prepared inference, execution policy/status |
| `tts_trait.rs` | `TtsTrait`, the single text-to-speech contract for every TTS family: shared request core, optional sampling knobs, typed per-family extension, `GeneratedAudio`, conditioning cache and fixed-profile preparation |
| `asr_trait.rs` | `AsrTrait`, `AsrContract`, `AsrSpec`, `PreparedAsr`, `AsrRequest`, `AsrTranscription`: automatic speech recognition contract with explicit fixed-profile preparation |
| `profiling.rs`, `debug.rs`, `vision_preprocess.rs` | Pure CPU timing, diagnostics, and shared vision preprocessing contracts |

`crates/apxinf-model/src/` is now a thin backward-compatible facade (`lib.rs`,
`auto.rs`, `builtin.rs`, `profiling/`, `vision_preprocess.rs`) that re-exports
`apxinf-model-api` and delegates registrations to each enabled
`apxinf-models-*` crate.

`AutoModel` selects a loader; `LoadedModel` holds the resulting family interface.
Neither is a worker or another model-forward implementation. Python `AutoPolicy`
selects a policy; the existing PyO3 `ActionRunner` (alias `ModelRunner`, split by
modality under `crates/apxinf-py/src/`) invokes Rust loading/inference.
There is no Python `AutoModel` binding or Python PI0.5 network class.

## Backend model crates and family implementations

Each hardware backend owns an isolated crate (`crates/apxinf-models-{cpu,cuda,hip,dcu,maca,mlx}/`):

| Crate / directory | Current organization |
| --- | --- |
| `apxinf-models-cuda/src/pi05/` | `load.rs` and `config.rs` construct `Pi05ModelRunner`; `model/` holds `Pi05Model<B>`, Blocks and `ModelVariant`; `model_runner/` owns preparation/cache/resources; `weights/` owns host mapping and device representations |
| `apxinf-models-cuda/src/walloss/` | `load.rs`/`config.rs` construct `WallossModelRunner`; `model/` holds `WallossModel`, `ModelVariant` (BF16, dynamic FP8) and `blocks/`; `model_runner/` owns preparation, the plan cache and capture; `weights/` owns host mapping and device representations; `geometry.rs`/`schedule.rs` are shared leaves |
| `apxinf-models-cuda/src/gr00t/` | Existing `vla_runtime.rs`, shared `executor.rs`, precision runtime/executor and weight files, plus a private `backbone/` |
| `apxinf-models-hip/src/hip_gr00t/` | GR00T N1.7 written directly against HIP: `model/` (`HipGr00tModel<B>`, `ModelVariant`, public stage methods, `blocks/`), `model_runner/` (validation, plan cache, embodiment selection, `prepare.rs` lifecycle), `weights/` (host tree, BF16 device tree, `EmbodimentSource`); registered as `Gr00tN1d7-hip`; [HIP port notes](hip-gr00t.md) |
| `apxinf-models-cpu/src/llama/` | `GeneralLlama` in `general.rs`, family weights and decode graph; legacy `LlamaModel` remains in `model.rs` |
| `apxinf-models-cuda/src/cuda_minicpm5/` | Native MiniCPM5-2B BF16 on cuda-new: `config.rs` / `weights.rs` / `model.rs`, eager `prefill.rs`, fixed-profile `decode_graph.rs`. Registered as `minicpm5`, `cuda_minicpm5`, `minicpm5-cuda`. [Family README](../crates/apxinf-models-cuda/src/cuda_minicpm5/README.md) |
| `apxinf-models-mlx/src/metal_minicpm5/` | MiniCPM5 on MLX; not imported by the CUDA port. [Family README](../crates/apxinf-models-mlx/src/metal_minicpm5/README.md) |
| `apxinf-models-cuda/src/qwen_drive/` | Planning VLA: `load.rs`, `model/mod.rs`, one `model/blocks/bf16.rs`, `model_runner/` execution state/local GDN graphs, and `weights/`; [scope and current limits](qwen-drive-benchmark.md) |
| `apxinf-models-cpu/src/qwen3vl/` | `GeneralQwen3VL` in `general.rs`, text/vision weights, vision computation and family-specific multimodal/decode state |
| `apxinf-models-cuda/src/cuda_qwen3_asr/` | Self-contained CUDA Qwen3-ASR-1.7B BF16 runtime (`AsrTrait`): `config.rs`, `weights.rs`, `model/{frontend,encoder,decoder,decode_step}`, `model_runner/{mod,decode}`; GPU-resident frontend through decoder prefill + `DecodeGraph` with device-side token handoff and host-controlled EOS boundary, plus `PreparedAsr` capture; [scope and validation](qwen3-asr.md) |

New VLA code names forward computation `Model` and execution ownership
`ModelRunner`. These are roles inside the family, not new shared base classes.
Use one implementation directly when no variant dispatch is needed. LLM/VLM
continue to implement `LlmTrait`; sharing the word "model" does not turn their
autoregressive generation into VLA action inference.

Each family is self-contained. Inspect/copy a close implementation when useful,
then rename concepts and validate independently. Shared infrastructure stays
above family directories; no family imports another family's private model,
weights, runner, graph or backbone. Existing `*_runtime.rs`/`*_executor.rs`
filenames in GR00T are current code, not a reason to recreate PI0.5's
removed files or claim all families have migrated.

## How to navigate a change

- Forward order, modality connections, flow schedule: model computation.
- Layer fusion and intermediate physical layout: Blocks and its weight representation.
- Checkpoint keys, packing or calibration scales: weights and loading.
- Input/RNG binding, workspace allocation, capture, plan cache or invalidation: runner/preparation.
- Prompt, state/action normalization, tokenizer and output context: Python policy/processors.
- Model-neutral device operation: safe backend API and its provider implementation.

For PI0.5's exact paths and callable interfaces, see the
[current component view](model-lifecycle/architecture.md#implemented-pi05-pilot-stage-2)
and [preparation contract](model-lifecycle/lifecycle.md#implemented-pi05-preparation-contract).
The [generated model coverage index](models/README.md)
records which capabilities are still family-specific.
