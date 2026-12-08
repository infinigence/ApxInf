# Profiling methods to qualify on Thor or Orin

These methods come from the original B200 Nsight Compute skill. Check the board's installed Nsight Compute, supported sections, permissions and collected counters before interpreting a result. Use the target chip's hardware profile and retain `unknown` or `unassessable` when required evidence is missing.

| Evidence gap | Next capture or check | Evidence to retain |
|---|---|---|
| Geometry suggests a tail wave or workload imbalance | If PM sampling is available, collect a time series to see whether utilization drops late. Check per-SM activity when available and compare representative shapes. | Grid, block, per-CTA work, SM count, and sampled timeline or per-SM distribution. Mark geometry-derived tail estimates as estimates. |
| Stall mix points to a class of instructions, with the source unresolved | Use a matching build with `-lineinfo` and check `SourceCounters` availability. Compare hot SASS PCs with their source and the relevant instruction and stall metrics. | Build and launch identity, selected PCs or lines, available counters and evidence of the associated stall. |
| Aggregate utilization leaves the compute path unclear | Inspect the instruction mix, pipeline-specific utilization and actual data type. Compare achieved occupancy with launch resources and check local-memory traffic for spills. | Relevant instruction and resource counters, their names and units, and the dispatch path from source. |
| Full-workload replay times out, runs out of memory or yields no report | Confirm the selected invocation, then try a smaller metric set or application replay if supported. If needed, use a representative isolated harness. Match dtype, shape, layout, alignment, launch geometry and relevant cache or replay conditions. Use the standard collector and its timeout cleanup. | Report scope, matched launch and conditions, missing counters, and the failed capture log. A launch-only report supports identity checks. |

Keep profiling separate from performance confirmation. A harness can isolate a cause when it reproduces the relevant conditions. The workload's paired A/B determines the candidate's end-to-end effect.

This ApxInf reference adapts methods from the installed `ncu-report-skill` snapshot. The source chapters are `reference/02-harness-guide.md`, `03-collection.md`, `05-analysis-dimensions.md`, `06-diagnosis-playbook.md` and `09-common-issues.md`. [Original skill repository](https://github.com/DongyunZou/ncu-report-skill) · [Upstream MIT notice](LICENSE.ncu-report-skill.txt) · [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
