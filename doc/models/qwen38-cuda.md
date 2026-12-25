---
family: Qwen38
contract: LlmTrait
backend: CUDA
crate: apxinf-models-cuda
module: qwen38
doc: ../qwen38-nvfp4.md
---

`qwen38/`; native NVFP4/FP8 language model and BF16 vision tower, ordered independent attention spans for up to 16 still images; shared checkpoint input policy in `vision_preprocess.rs`, CUDA canonicalization in `cuda_vision_preprocess.rs`. `auto` uses CUDA for eligible RGB normalization; `cpu_preprocess` retains the CPU comparison path.
