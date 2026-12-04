# Evaluate one fusion

Keep the proposal and its evidence in the run's development directory. Use the confirmed baseline's actual executable, environment, revision, and workload phase. Use [the run commands](../../model-optimize/references/run-contract.md) for board access and model-level evaluation.

The proposal is a JSON object.

| Fields | Contents |
|---|---|
| `schema_version` | `1` |
| `pattern` | `shared_input_projections`, `producer_consumer`, or `stateful_subgraph` |
| `baseline_revision`, `baseline_sha256`, `baseline_id`, `candidate_sha256`, `candidate_id` | Confirmed baseline Git commit, variant IDs, and executable hashes |
| `baseline_env`, `candidate_env` | Exact per-variant environment overrides, including flags that select fused or unfused execution |
| `phase`, `replaced_calls`, `boundary` | Workload stage, distinct original calls with source locations, and subgraph inputs, outputs and layout |
| `external_uses`, `numerics`, `state`, `capture` | Reviewed external users, rounding and precision, side effects and order, and prepared execution requirements |
| `expected_savings`, `added_costs` | Expected removed launches or traffic and introduced costs |
| `trace`, `probe` | Objects containing absolute `path` and `sha256` for the baseline trace evidence and machine-readable probe result |

Keep each narrative field on one line. Review the trace against the confirmed workload and retain the source evidence for the matched dataflow. Run the probe on the board using `board-exec` with the selected variants. The probe should compare retained outputs and state to the unfused computation under the run's numerical contract. Cover actual shapes, representative inputs, and capture replay when used. Record raw results and the cases run. The probe JSON includes `correct`, `case_count`, `baseline_id`, `baseline_sha256`, `candidate_sha256`, `candidate_id`, `baseline_env`, and `candidate_env`.

Pass `--fusion PROPOSAL.json` to `apxoptimize.py evaluate` with the candidate configuration and revision. The tool checks provenance and the recorded probe result, then freezes the proposal, trace, and probe in the candidate evaluation. The author reviews semantic and coverage evidence. The benchmark independently checks the whole model and controls promotion. On rejection keep the existing baseline and evidence. On promotion capture a matching new trace and rebuild attribution before reusing any candidate from the affected graph.
