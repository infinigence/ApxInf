---
name: graph-optimize
description: Find, implement, and evaluate cross-operator fusions in an existing ApxInf model execution path. Use before kernel tuning on a confirmed model baseline.
---

1. Read the [execution wiring guide](../../doc/model-execution-wiring.md) and the model's active loader, preparation, and forward path. Inventory existing fused calls and their guards. Use the current trace to locate work and source or verified buffer use to establish tensor dependencies.
2. Use [fusion patterns](references/patterns.md) to select a subgraph. Identify its external consumers, layout, rounding, state updates, stable buffers, and expected savings. Record unresolved evidence before choosing an implementation.
3. Keep model sequencing and fixed weight packing in the family. Reuse safe backend calls when their full contract matches. Place a missing model-neutral device operation behind the backend API. Retain the workload's capture and numerical contract.
4. Implement one candidate, compare the fused and confirmed unfused subgraph on representative inputs, and submit the [fusion evidence](references/evaluation.md) with the run-level evaluation. On promotion, give the new revision and replaced call sites to the coordinator for trace recapture and attribution.
