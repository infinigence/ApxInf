# Run contract

Run `scripts/apxoptimize.py` with Python 3.11+ from the repository. Use the same execution host, run directory, and physical board identifier throughout. Commands read trusted workload configuration and executables. Keep candidate executables, fixtures and references in stable locations.

## Workload configuration

Use one JSON object. The benchmark fields follow the [apxeval recipe](../../use-kda/references/evaluation.md).

| Fields | Meaning |
|---|---|
| `schema_version` | `1` |
| `model`, `arch`, `board`, `repo`, `revision` | Model identity, architecture, stable lowercase physical board identifier, checkout path, and starting Git ref |
| `workload`, `cwd`, `benchmark_args`, `env` | Named timing scope, absolute benchmark working directory, common argv tail, and optional shared environment overrides |
| `baseline` | Object with `id`, `executable`, and optional variant `env` |
| `reference`, `inputs` | Path to the existing numerical reference and list of files to hash, including fixtures, checkpoint identity files and benchmark wrappers. Pass the reference to the benchmark in its shared arguments or configuration. |
| `fields`, `identity`, `numerical_requirement`, `max_errors` | Benchmark output paths, expected workload identity, numerical contract, and optional per-field error limits. The benchmark owns the correctness calculation against the initial reference. |
| `wall_budget_s`, `max_attempts` | Optional total elapsed time from initialization and maximum number of formal candidate evaluations started. Omit either field or use `null` to leave that dimension unlimited. |
| `max_concurrency` | Optional maximum concurrent KDA preparation tasks. Omit it or use `null` to schedule all eligible operators. |
| `target_p50_ms` | Optional absolute end-to-end p50 goal. With the staged workflow, omission or `null` derives the goal from the full screening gap at the KDA handoff. |
| `workflow` | Optional [staged workflow adapter](staged-workflow.md) for graph-stage capture and automated kernel dispatch. |
| `evaluation` | `min_improvement_ms`, `max_p95_regression_ms`, `timeout_s`, `budget_s`, `pairs`, optional `extra_pairs`. The tool supplies the current confirmed baseline p50. |

Prepare the initial reference using the workload's existing reference generator. Keep secrets outside the configuration. The tool resolves the starting revision to a commit and hashes the benchmark executable and input files. Each evaluation uses its own `budget_s` and `timeout_s`. A finite remaining run budget can shorten an evaluation.

## Commands

```sh
run=devlocal/model-optimize/run-01
python3 scripts/apxoptimize.py init --run "$run" --config workload.json
python3 scripts/apxoptimize.py baseline --run "$run"
python3 scripts/apxoptimize.py status --run "$run"
python3 scripts/apxoptimize.py board-exec --run "$run" -- nsys profile ...
python3 scripts/apxoptimize.py evaluate --run "$run" --candidate candidate.json \
  --revision CANDIDATE_COMMIT --approach 'Describe the change' --expected-ms 0.5
```

For graph changes, follow the [graph evidence format](../../graph-optimize/references/evaluation.md) and pass `--fusion PROPOSAL.json`.

The candidate JSON uses the same variant fields as `baseline`. Use a commit containing the candidate and a binary built from that revision. Keep the current baseline executable available. Use matching variant environment keys for both variants. `evaluate` owns the full A/B window and exits 0 for promotion, 1 for rejection, 2 for blocked or invalid work, or 3 for an exhausted budget or attempt limit.

`run.json` freezes the workload. `state.json` records the current confirmed baseline, operator targets and attempts. In `status`, null remaining time or attempts means unlimited. Use each attempt's task directory for the recipe and raw evaluation evidence. On restart, use `status` and continue from the confirmed revision. In concurrent KDA, an interrupted attempt counts against the limit if it started formal evaluation. Earlier run contracts retain their stored accounting and sequential dispatch.

Use `board-exec` for compatible local profiler and GPU self-test commands and for board-local builds that could interfere with measurement. Run it on the board host and let it own the whole command. Keep all participating runs on a single shared lock namespace on that host. The default is `/tmp`. Set `APXOPTIMIZE_LOCK_DIR` to an existing shared directory when the host uses another namespace. Launch only foreground commands through the lock and let them run to completion. Direct tool calls outside this protocol require separate board coordination.
