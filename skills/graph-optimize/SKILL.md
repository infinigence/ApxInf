---
name: graph-optimize
description: Find and evaluate cross-operator fusion, reuse of repeated work, and removal of unused computation in a confirmed ApxInf model execution path before kernel tuning.
---

1. Read the [execution wiring guide](../../doc/model-execution-wiring.md) and the model's active loader, preparation, and forward path. Trace public outputs and persistent state back to their producers. Use the current trace to locate costly or repeated work and use source or verified buffer use to confirm its dependencies.
2. Use the [graph patterns](references/patterns.md) to screen for fusion, computation reuse, and work with no observable consumer. For captured workloads, also look for [work that can be precomputed before capture](references/patterns.md#precompute-before-capture). Account for existing optimizations and their guards. Rank viable candidates by expected end-to-end savings, workload frequency, and validation cost. Record the evidence and unresolved dependencies for the selected candidate.
3. Keep model sequencing, reuse lifetimes, and fixed weight packing in the family. Reuse safe backend calls when their full contract matches. Place a missing model-neutral device operation behind the backend API. Retain the workload's capture and numerical contract.
4. Implement one candidate, compare its retained outputs and state to the confirmed baseline, and submit the [graph evidence](references/evaluation.md) for end-to-end evaluation. On promotion, give the new revision and affected call sites to the coordinator for trace recapture and attribution.
