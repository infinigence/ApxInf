# Graph optimization patterns in ApxInf

[Model layer ownership](../../../doc/model-layer-architecture.md) defines the owners of model composition, packing, runtime preparation, and device kernels. Follow the current family path and look up the backend's safe API. CUDA Graph nodes identify physical launches. Model source and buffer reads/writes establish tensor dataflow, including aliasing and in-place writes.

## Fusion

| Pattern | Check before drafting | ApxInf examples |
|---|---|---|
| Shared-input projections | Confirm common input, weight packing order, output partitions, bias and scales. Account for persistent packed weights, changed GEMM dispatch, and any output copies. | Qwen3-VL packs QKV and gate/up weights in [general.rs](../../../crates/apxinf-model/src/qwen3vl/general.rs) and binds output views in [decode_graph.rs](../../../crates/apxinf-model/src/qwen3vl/decode_graph.rs). |
| Producer–consumer | Check every consumer and whether the intermediate can die. Preserve observable cast and reduction boundaries. Inspect output aliasing and whether the fused epilogue changes GEMM performance or working memory. | Qwen3-VL preserves the residual and emits its next normalized input through `stable_residual_rms_norm`. PI0.5 uses packed gate/up and gated activations in [model/blocks](../../../crates/apxinf-model/src/pi05/model/blocks). |
| Stateful subgraph | Trace each cache read and write, dtype, mask, position, head grouping, output, and update order. Check consecutive decode calls, boundary indices, and any distinct multimodal or linear position inputs. | The safe [RoPE operators](../../../crates/apxinf-cuda-new/src/ops/rope/mod.rs) expose existing norm/mRoPE and split/cache compositions with specific contracts. Check GR00T and WallOSS wiring for usage. |

## Computation reuse

- Compare calls across requests or iterations and identify which inputs and state actually change. If an encoder or preprocessing stage depends only on an input subset, reuse its result across matching requests. If a loop repeatedly builds or copies a prefix from immutable inputs, build it once at the owning scope and refresh the changing portion each iteration.
- Derive cache keys and invalidation from all effective dependencies. Check masks, shapes, precision, model or plan versions, state mutations, and randomness where relevant. Verify lifetimes, buffer ownership, stream ordering and any concurrent use. Account for retained memory, key checks, and work on a miss.
- For cross-request reuse, test hits, misses, and input or state changes that should invalidate reuse. Use the frozen request sequence to estimate hit frequency and report which path was measured. For loop-invariant reuse, test multiple iterations and changes between invocations.

### Precompute before capture

- Find work in the replay trace whose inputs are available during preparation and whose result is fixed for the plan's lifetime. Verify the dependencies in source, including weights, shape, precision and schedule. A fixed schedule can produce different values at each step or layer. Precompute the required entries in their original order. Keep work that depends on request inputs, randomness or evolving state at the scope where those inputs are available.
- Materialize the results before capture in plan-owned device buffers with stable addresses through replay. Check that the writes finish before use and that a change to any dependency rebuilds the values and refreshes the captured bindings as needed. Preserve the original precision and rounding boundaries.
- File the proposal as `computation_reuse`. Compare outputs and observable state across repeated replays, then test a changed plan or dependency that requires rebuilding. Confirm the producer launches disappear from replay. Record preparation time, retained memory and steady-state savings alongside end-to-end A/B.

PI0.5 is one example. Its [runner precomputes per-step modulation during preparation](../../../crates/apxinf-model/src/pi05/model_runner/prepare.rs#L191), and the [denoising loop consumes the prepared entries in order](../../../crates/apxinf-model/src/pi05/model/mod.rs#L127).

## Dead computation elimination

- Start from the required public outputs and state observed by later calls. Follow dataflow through aliases, in-place writes, and control dependencies before removing work. A terminal block can stop after its last consumed projection if its remaining outputs and effects are unobserved.
- Check partial outputs as well as whole branches. A causal encoder can sometimes process only the required prefix when retained outputs are independent of the discarded suffix. A branch whose intermediate values feed a retained output, such as through joint attention, remains live even if its own final output is discarded.
- Compare all retained outputs and observable state on representative shapes and any supported branch affected by the change.

## Common checks

Use the [execution wiring guide](../../../doc/model-execution-wiring.md) for fixed profiles and prepared execution. Reuse caller-owned buffers for graph capture. When an existing safe operation allocates outputs, check whether a caller-owned form is required and keep its contract in the backend. Check changes to scratch space, graph capture/replay, device residency, and any supported fallback. Record evidence by workload phase, shape, precision, and backend.

Existing implementation is evidence of the pattern. Confirm which path ran in the baseline before crediting removed work. Estimate launch and buffer traffic savings together with any new copy, synchronization, packing, or kernel resource cost. Use end-to-end paired A/B for performance. The Thor [measured numerics example](../../kernel-wiki/catalog/sm110/streaming_deficit.yaml) records a faster epilogue rejected after it moved a BF16 rounding boundary. [TVM dependency analysis](https://tvm.apache.org/docs/arch/fusion.html) · [vLLM fusion guards](https://docs.vllm.ai/en/latest/design/fusions/)
