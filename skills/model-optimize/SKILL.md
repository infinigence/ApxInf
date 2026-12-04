---
name: model-optimize
description: Start or resume an ApxInf end-to-end model optimization run with a frozen workload, numerical requirements, board, and total budget. Use for model-level latency optimization.
---

1. Resolve the model, workload, benchmark scope, target board, starting revision, fixture and numerical reference. Bind correctness and promotion criteria to benchmark output fields. Gather the wall-clock and candidate budgets before starting.
2. On the board execution host, follow [the run contract reference](references/run-contract.md) to initialize the run and measure its baseline. Resume from the same run directory. Read the current confirmed baseline and remaining budget before starting another candidate.
3. Use the [staged workflow](references/staged-workflow.md) to capture evidence for [graph-optimize](../graph-optimize/SKILL.md). Submit and assess graph changes before marking that stage complete. Then use `advance --graph-complete` to hand the confirmed graph to screening and KDA.
4. Resume with `advance` after recovering a blocker. Report the confirmed revision, end-to-end measurements, numerical verdicts, and stop reason from the run evidence.
