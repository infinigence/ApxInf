---
name: model-optimize
description: Start or resume ApxInf end-to-end model optimization. Freeze the workload and correctness gate, review graph changes, then explore hot operators with concurrent KDA loops.
---

1. For a new run, tell the user the defaults and ask which they want to change. All eligible operators may explore concurrently. The run has unlimited wall-clock time and formal candidate evaluations. The end-to-end p50 goal uses the full estimated gap of the screened operators, and each operator aims for its nominal GPU time. Show any supplied overrides, use the user's selections, and honor a prior instruction to use defaults or run unattended.
2. Resolve the workload, board, starting revision, fixture and numerical reference. Bind correctness and promotion criteria to benchmark outputs. Follow the [run contract](references/run-contract.md) to freeze the settings and measure the baseline on the board host.
3. Review and benchmark [graph changes](../graph-optimize/SKILL.md) on the confirmed graph. Follow the [staged workflow](references/staged-workflow.md) to hand that graph to the concurrent KDA searches. Report the resolved p50 target and per-operator targets when the screening plan is written.
4. Use the same run directory on resume. Inspect `status` for the confirmed revision, pending operators, budget and stop reason. Continue blocked searches after obtaining the missing evidence or resolving the failing step. Report the final measured gains and the reason the run stopped.
