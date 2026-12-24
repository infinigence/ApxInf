---
family: PI0.5
contract: ActionRuntime
backend: CUDA
crate: apxinf-models-cuda
module: pi05
---

CUDA: `model/`, `model_runner/`, `weights/`; explicit preparation policy/status, stale-plan checks and retained-resource tests; `model_variant` selects `auto`, `bf16`, `fp8_static`, `int8_dynamic`.
