# ApxInf Documentation

Use the current guides below for implementation. Each topic has one authority;
model-specific examples and historical evidence link back to it.

## Add or change a model

| Read when | Guide / authority |
| --- | --- |
| Choosing names, module owners, dependency direction or checking family support | [Model Layer Architecture](model-layer-architecture.md#current-module-names-and-responsibilities) |
| Locating shared contracts and family implementations | [Model Organization](model-organization.md) |
| Implementing loading, a VLA runner/policy or LLM/VLM registration | [Adding a New Model](adding-a-new-model.md) |
| Assigning asset, prepared-profile and request lifetimes | [Model Lifecycle and Contracts](model-lifecycle.md) |
| Mapping model computation to device operations and required capture | [Model Execution Wiring](model-execution-wiring.md) |
| Gathering references and completing independent acceptance evidence | [Porting Workflow](porting-workflow.md) |
| A required safe device operation is missing | [Adding New Kernels](adding-new-kernels.md) |
| Designing the native MLX backend or migrating a qualified Mac model | [MLX Backend](mlx-backend.md) — ownership, supported selections and execution contracts |
| Running PI0.5 on AMD (HIP), comparing it with CUDA, or extending it | [PI0.5 on HIP](hip-pi05.md) — layout, entry points, validation and status |
| Running PI0.5 on Hygon BW | [PI0.5 on DCU](dcu-pi05.md) — DTK, optional OpenDAS Flash Attention, validation and LIBERO-10 |
| Running PI0.5 on a MetaX C550 | [PI0.5 on MXMACA](maca-pi05.md) — build, native attention, graph replay and tests |
| Running GR00T on AMD (HIP), or extending that port | [GR00T on HIP](hip-gr00t.md) — layout, acceptance gate, known limits, fixture provenance |
| Choosing, generating or shipping GEMM/attention tuning recipes | [Tuning Databases](../configs/tuning/README.md) — cache layout, recipe formats, the committed AMD exception and the git-ignored machine-local caches |
| Running the PI0.5 FP32 reference on CPU | [PI0.5 CPU reference](pi05-cpu-reference.md) — build, input and execution contracts, numerical validation |
| Proposing Apple Neural Engine execution through Core ML | [Core ML and ANE](coreml-ane.md) — proposal under upstream review |
| Converting, running or measuring GPT-SoVITS V5 speech synthesis | [GPT-SoVITS V5](gpt-sovits-v5.md) — checkpoint conversion, `TtsTrait` wiring, precision gate and audio-quality acceptance |
| Converting, preparing or running Qwen3-ASR CUDA speech recognition | [Qwen3-ASR](qwen3-asr.md) — checkpoint conversion, `AsrTrait`/`PreparedAsr` wiring, short-audio contract and parity gates |
| Running the Qwen3-TTS BF16 preview | [Qwen3-TTS](qwen3-tts.md) — checkpoint layout, reference inputs and Rust examples |
| Running Whisper large-v3-turbo CUDA speech recognition | [Whisper](whisper.md) — F16 checkpoint layout, `AsrTrait`/`PreparedAsr` wiring, tokenizer requirement, audio/language contract and parity gates |
| Profiling a Metal model with Instruments | [MLX Backend](mlx-backend.md#profiling-with-instruments) — the `mlx-signpost` feature, recording and cost |

PI0.5 currently separates `model/`, `model_runner/` and `weights/`. Its
[component view](model-lifecycle/architecture.md#implemented-pi05-pilot-stage-2)
and [callable preparation contract](model-lifecycle/lifecycle.md#implemented-pi05-preparation-contract)
describe implemented code. WallOSS uses the same split with per-request image
grids ([WallOSS](walloss.md)); GR00T and LLM/VLM retain their own organization;
read the coverage table before assuming identical readiness or config support.

Qwen-Drive follows the same `model/`, `model_runner/`, `weights/` separation as a
planning-only VLA runtime. Its [benchmark and validation guide](qwen-drive-benchmark.md)
records measured performance, accuracy, reproduction steps and runtime limits.

Qwen3.8-27B-NVFP4 is a text LLM behind `LlmTrait` with the same
`weights`/`model`/`model_runner` owners as single files.
[CLI inference, benchmarking and limits](qwen38-nvfp4.md) cover Jetson Thor.

MiniCPM5-2B BF16 on CUDA is a text LLM behind `LlmTrait` in
`cuda_minicpm5/` (eager prefill, decode CUDA Graph). Load with
`--model-name minicpm5 --device cuda`. [Family README](../crates/apxinf-model/src/cuda_minicpm5/README.md).

GPT-SoVITS V5 is a TTS model behind `TtsTrait`, the single contract shared by
every TTS family (Qwen3-TTS uses it too), with its phone/BERT/reference inputs
carried in a typed extension. Its
[conversion, wiring and quality acceptance](gpt-sovits-v5.md) cover the
checkpoint converter, the Python text frontend boundary and the quality gates
run against the official eager backend.

## Agent workflows

- [model-port-workflow](../skills/model-port-workflow/SKILL.md): a complete new-family port, including module ownership, registration, public integration and GPU evidence.
- [analyze-model-impl](../skills/analyze-model-impl/SKILL.md): trace the selected implementation from model/runner through actual backend calls; source inspection alone is not a benchmark.
- [l3-reference-testing](../skills/l3-reference-testing/SKILL.md): independent numerical tests for `apxinf-cuda-new` L3 semantics/candidates; these are separate from current PI0.5 backend and model-level acceptance.
- [finish-work-session](../skills/finish-work-session/SKILL.md): report recorded token usage (input cache hits, input cache misses, output, per-model breakdown) for the current Codex or Claude Code session and all descendant agents; missing usage stays visible instead of counting as zero.

To install finish-work-session, run from the repository root:

```bash
# Claude Code
mkdir -p .claude/skills && ln -s ../../skills/finish-work-session .claude/skills/

# Codex
mkdir -p ~/.agents/skills && ln -s "$(pwd)/skills/finish-work-session" ~/.agents/skills/
```

Then say "finish this session", or invoke `/finish-work-session` (Claude Code) or `$finish-work-session` (Codex). The helper also runs directly with
`python3 skills/finish-work-session/scripts/session_usage.py --agent claude-code` (or `--agent codex`). Reports are snapshots of locally recorded usage; running requests and the final reporting response are not included. Save reports under `devlocal/<feat-name>/reports/`.

Skills resolve these documents from the checkout/worktree being modified,
even when installed globally through a symlink to another branch. Repository
skills and their linked guides are maintained together; task evidence lives in
ignored `devlocal/<feat-name>/` according to [AGENTS.md](../AGENTS.md).

## Historical design and validation

- [Lifecycle migration tracker](model-lifecycle/migration.md): staged scope, source revisions and model/precision qualification.
- [Baseline protocol and GPU evidence](model-lifecycle/baseline.md): historical measurements with their original revisions.
- [Earlier Metal kernel plan](zippy-hugging-cook.md): historical proposal with source paths that no longer exist; not a current backend or model template.
- The architecture and detailed lifecycle pages keep earlier baseline/proposal
  sections at the end. Those sections explain design history; their old
  Session/Network names and proposed APIs are not a template for new code.

## Model operation

- [LLM/VLM HTTP serving](../crates/apxinf-serving/README.md) — optional OpenAI/Anthropic APIs, image input, streaming, tool calls and serial worker contracts
- [PI0.5 CUDA regression](pi05-cuda-regression.md)
- [PI0.5 one-step warm-start evaluation](run_warmstart_with_onestep.md)
- [GR00T N1.7](gr00t-n1.7.md)
- [MiniMax-H3-Image (INT8 ConvRot, CUDA)](minimax-h3-image.md)
- [MiniMax-H3 video and audio (INT8 ConvRot, CUDA)](minimax-h3.md)
- [Python API and policies](../python/apxinf/README.md)
- [Native binding](../crates/apxinf-py/README.md)
