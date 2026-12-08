# Dispatch one candidate

Run `scripts/apxkda.py locate` with `--guidance`, `--source-map`, `--repo` and a new `--out` JSON path. Source map v1 has a `model` and a `calls` map keyed by flow operator ID. Each operator has one or more repository-relative `path`, enclosing `function`, and unique literal `anchor` entries. Review each call against the mapping evidence. The output identifies source lines, observed launch families and available node IDs. The pi05 BF16 and Qwen3-VL decode maps cover their recorded workloads.

Run `scripts/apxkda.py diagnose --arch sm110 --state streaming_deficit --report REPORT.csv --out DIR` for an existing NCU report. The output includes the verdict, cause, and catalog techniques with measured preconditions and failures. Omit `--state` to query by measured cause when flow evidence supplies no graph-level state.

Run one round with a trusted workload job and a Python environment with PyYAML.

```sh
python3 scripts/apxkda.py run --job JOB.json --guidance GUIDANCE.json \
  --source-map SOURCE_MAP.json --repo CHECKOUT --catalog CATALOG --out RUN_DIR
```

The job contains `revision` (Git commit), `arch`, `board`, `launch` (timing group ID), `kernel_token` (required substring of the profiled symbol), and `hooks`. Set `candidate` when choosing a specific operator. Set `state` when the workload supplies independent graph bottleneck evidence. Identify an exclusive launch family with `locate` before writing the job.

Each hook is an argv array. The dispatcher appends the absolute run directory and its detached worktree. Make workload inputs and executables available on the dispatch host.

| Hook | Completion artifact |
|---|---|
| `profile` | `baseline.csv` from a one-launch Nsight Compute report on the selected workload. |
| `draft` | Tracked source diff in the worktree and `draft.json` with `approach`, `expected_ms`, `technique` and `precondition`. Read `target.json`, `diagnosis.json` and `wiki.json` to justify the change. |
| `build` | Candidate binary and `recipe.json` in the [evaluation format](evaluation.md), with both binaries and reference data frozen. |
| `self_test` | Successful exit after isolated validation. Its stdout is saved. |
| `refresh` | After promotion, capture the new baseline and run the workload's flow import and mapping steps. Omit this hook when those steps run separately. |

When `wiki.json` reports `no_verified_page` or no applicable technique, use the
[unverified optimization patterns](../../kernel-wiki/references/unverified-techniques.md)
to form a hypothesis from the attributed launch and source. When diagnosis lacks
evidence, use the [profiling reference](../../ncu-report/references/unverified-profiling.md)
to specify what needs to be measured. Custom draft hooks can pass these references
to their agent with the measured evidence.

For Thor and Orin, run [`ncu_report collect`](../../ncu-report/SKILL.md) in the
profile hook. Leave time after its per-capture timeout for cleanup inside the
hook's overall budget. On failure, retain the log, check GPU occupancy, and
resume from the confirmed baseline once the board is free.

Use a new run directory for each attempt. A completed rejection returns 1 and still records the experiment. A failed hook or invalid evaluation returns 2. After archiving the diff, remove the experiment worktree with Git when it is no longer needed.

Use a persistent writable catalog across runs, for example `devlocal/kernel-tuning-skills/catalog`. The record ties a measured decision to its patch and contract. Later lookups scope results to the selected model and operator. Review the workload and shape recorded by each technique before reusing it.

The model optimization coordinator invokes `apxkda.py prepare` with the same
arguments to stop after diagnosis, drafting, build and isolated self-test.
It supplies `baseline` and `run_contract` in the job, which appear as JSON files
in the preparation directory. The coordinator owns the paired evaluation,
promotion and recapture in this mode.

For concurrent operator search, the coordinator also supplies `search.json`.
Read its measured and target GPU time, launch evidence, and attempt history.
Produce one distinct tracked patch and `draft.json`. When further exploration
needs missing evidence, write `no-candidate.json` with a one-line `reason` and
exit successfully. A later attempt receives previous attempt paths, including
superseded patches and failed evaluations. Keep drafts host-only and use the
provided profile and self-test hooks for board work. Build and report a unique
candidate executable in the attempt directory. For a shared build staging path,
keep the coordinator's default serialization.
