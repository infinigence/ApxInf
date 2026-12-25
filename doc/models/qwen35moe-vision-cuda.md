---
family: Qwen3.5/3.6-35B-A3B visual component
contract: VisionComponent
backend: CUDA
crate: apxinf-models-cuda
module: cuda_qwen35moe
doc: ../qwen35-vision-encoder.md
---

`cuda_qwen35moe/`; standalone BF16 vision weights/math, fixed-profile CUDA Graph and 2048-wide image features. Uses the shared bounded LRU policy; no 35B language/serving registration. Native Final parity passes; external CPU reference alignment remains failed.
