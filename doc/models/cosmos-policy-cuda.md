---
family: Cosmos Policy
contract: ActionRuntime
backend: CUDA
crate: apxinf-models-cuda
module: cuda_cosmos_policy
doc: ../cosmos-policy.md
---

`cuda_cosmos_policy/`; single `model/blocks/bf16.rs` behind `Bf16Blocks`, `weights/{host,bf16}`, and `model_runner/{runner,prepare}`; BF16 LIBERO direct profile, full joint action/future-state/image/value denoising, FP64 solver state and family-owned fixed-profile preparation.
