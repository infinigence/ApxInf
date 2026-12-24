---
family: Qwen-Drive
contract: ActionRuntime
backend: CUDA
crate: apxinf-models-cuda
module: qwen_drive
doc: ../qwen-drive-benchmark.md
---

Planning-only `model/`, `model_runner/`, `weights/`; one BF16 Blocks file; direct planning prepares the whole model and replays a captured graph, while variable-length reasoning stays eager with local GDN graphs.
