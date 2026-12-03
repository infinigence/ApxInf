# ApxInf KDA evaluation

Use an existing task evaluator when it already freezes the workload, checks model
outputs, pairs candidate and baseline measurements, and records the decision.
For a workload with a JSON benchmark and no evaluator, use `scripts/apxeval.py`
with Python 3.11 or later. Run confirmation on the target board.

## Contract and confirm

```sh
run=devlocal/p2-kda/run-01
python3 scripts/apxeval.py plan --guidance path/to/guidance.json --out "$run/batch.json"
python3 scripts/apxeval.py contract --batch "$run/batch.json" --recipe "$run/recipe.json" \
  --approach 'Describe the implementation and its main risk' --expected-ms 0.5 \
  --out "$run/task"
python3 scripts/apxeval.py confirm --contract "$run/task/contract.json" \
  --out "$run/task/evaluation"
```

`plan` picks the largest positive screening gap unless given `--candidate ID`.
The gap orders investigation. Set the promotion threshold using the latency
metric and its baseline variability in the workload's actual benchmark.

The recipe contains:

| Field | Meaning |
|---|---|
| `schema_version` | `1` |
| `workload`, `numerical_requirement` | Latency scope and model-output tolerance written into the contract |
| `cwd`, `benchmark_args` | Absolute working directory on the board and shared command arguments |
| `baseline`, `candidate` | Each has an `id`, absolute `executable`, and optional `env` map. Use the same variant environment keys and explicit values in both. Build executable variants before confirmation. |
| `env` | Optional shared environment overrides. Run from the same environment throughout. |
| `fields` | Dotted JSON output paths for `p50` and `p95` in ms and a boolean `correctness` verdict |
| `identity` | Nonempty map of dotted output fields to expected values, such as precision, fixture and timing scope |
| `max_errors` | Optional map of dotted numeric output fields to inclusive limits, such as `integrity.reference.relative_l2` |
| `frozen_files` | SHA-256 keyed by absolute path. Include both executables, model and fixture identities, and the output reference. A benchmark wrapper can itself be an executable. |
| `policy` | `baseline_p50_ms` from a pilot, `min_improvement_ms`, `max_p95_regression_ms`, `timeout_s` per invocation, total `budget_s`, even `pairs` (at least 6), and optional even `extra_pairs` for a second look (at least 8 initial pairs) |

Every sample launches the existing benchmark in a fresh process. The runner
alternates AB and BA, applies the workload's correctness verdict plus any
`max_errors` limits, and tests how consistently paired p50 improves by more
than the predeclared minimum. The paired median p95 regression must also
satisfy its limit. The one-sided sign test uses total alpha 0.025, split
equally across the two looks when an extension is configured. Keep all pairs
for audit. Run competing board work separately from confirmation.

`decision.json` records the result and paired statistics. `report.md` summarizes
the result for a reader. `candidates.jsonl`
has one candidate record per evaluation directory. Each process has its own
command, stdout and stderr files. The CLI exits 0 for promotion, 1 for
rejection, and 2 for invalid runs. Use a fresh output directory for retries.
The promotion record includes the recipe variant to carry forward.

## Next baseline

Capture a fresh Nsight Systems trace with the promoted executable, environment,
and workload from the decision and contract. Use the same workload latency scope.
Export to SQLite, then use `apxeval.py refresh --contract CONTRACT_JSON
--decision DECISION_JSON --nsys TRACE_SQLITE --start-ns START --end-ns END
--out RUN_DIR` to import GPU timing with the promoted baseline's identity and
measured p50. Pass the time bounds of one replay and add its graph ID if needed.
Use the new timing and fresh mapping evidence for `flow-analyze check` and `screen`.

For BF16 pi05, use `pi05_bench --write-actions PATH` with the frozen reference
configuration to write model actions. Use `--reference PATH` during
confirmation and bind `integrity.reference.relative_l2` to the chosen
contract tolerance. `latency_ms` measures synchronized replay.
`image_input.input_update_plus_graph_latency_ms` includes input updates for
raw images. Name the chosen scope explicitly in the contract.
