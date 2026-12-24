---
family: MolmoAct2
contract: ActionRuntime
backend: CUDA
crate: apxinf-models-cuda
module: cuda_molmoact2
doc: ../molmoact2.md
---

`cuda_molmoact2/`; `MolmoAct2Model::flow` in `model/mod.rs` owns the fixed forward Euler schedule (step count, size and order); `model/blocks/bf16.rs` owns the context adapter, expert velocity, masking and separately rounded BF16 scale/add with their buffers. Host-only `math.rs`, `weights/{host,bf16}`, `model_runner/{runner,prepare}`; BF16 LIBERO continuous-action profile (two 378×378 views, state in prompt tokens, `[10,32]` normalized actions), one whole-model CUDA Graph by default (`PreferGraph`; `RequireGraph` fails instead of falling back) or prepared eager (`ExecutionPolicy::Eager`: the same traversal enqueued from the host on reused executions, no capture), accepted only after the config confirms the action-expert profile; central `model_variant` admission accepts `bf16` and the family loader owns its meaning.
