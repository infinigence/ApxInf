---
name: use-kda
description: Turn a P1 flow-analyze candidate into an ApxInf KDA task, then validate and promote an optimization using the workload's end-to-end evaluator.
---

1. Select a candidate from `guidance.json` and locate the change using its attribution evidence. Use `ncu-report` for Thor or Orin kernel diagnosis and `kernel-wiki` for measured techniques once the bottleneck state is known.
2. Freeze the workload, reference outputs, and promotion criteria before measuring. Use [the evaluation recipe](references/evaluation.md) to produce the KDA contract and wire in the workload's validator and benchmark.
3. Draft, plan, and implement one candidate. Run the validation and evaluation in `CONTRACT.md`, then record the evaluator's decision and evidence before starting another candidate.
4. After promotion, use the recorded candidate as the new performance baseline. Capture a fresh trace for that configuration and run `flow-analyze` with mapping evidence for the new replay before choosing the next candidate.
