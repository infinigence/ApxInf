# Advance a staged optimization run

Configure a trusted workload adapter in the `workflow` object before `init`. Use Python with PyYAML on the execution host. Run hooks in the foreground and keep their output and candidate files in the supplied attempt directory.

| Field | Argument and output contract |
|---|---|
| `precision`, `hardware`, `catalog` | Precision label, path to the nominal flow hardware JSON, and path to a writable measured catalog. |
| `capture` | argv prefix. Appended arguments are the fresh capture directory and its `baseline.json`. Run the snapshot's executable with the recorded environment and workload. Produce `trace.sqlite` and `window.json` with one replay's `start_ns`, `end_ns`, and optional `graph_id`. |
| `map` | argv prefix with the same appended arguments. Read generated `timing.json` and emit the mapping described by [flow-analyze](../../flow-analyze/references/offline-screening.md) as `mapping.json`. Emit `source-map.json` using the [KDA source-map format](../../use-kda/references/dispatch.md) for the snapshot revision. Keep cited evidence files available. |
| `hooks` | `profile`, `build`, `self_test` and optional `draft` from the [KDA dispatcher](../../use-kda/references/dispatch.md). The default draft starts `codex exec` on the execution host using its Codex configuration. A custom draft runs the same protocol. |
| `isolated_build` | Set to `true` when the build uses only its attempt's source and output paths and does not touch the GPU. Default `false` serializes builds with GPU work for adapters that reuse a source staging directory or build cache. |
| `step_timeouts_s` | Optional overrides for `capture`, `map`, `profile`, `draft`, `build`, `self-test`. Per-command defaults are 600 s, with 3600 s for draft and build. |

1. After `baseline`, call `advance` to collect checked graph evidence. Submit graph candidates through `evaluate --fusion` using the current `trace.sqlite`. Promotion refreshes evidence for the new graph. Use `advance` to retry a failed refresh.
2. When graph work is complete, call `advance --graph-complete`. The coordinator freezes all positively screened operator IDs and their search targets at this handoff. Subsequent captures update attribution and progress for those IDs. Keep IDs stable across source and kernel changes.
3. Each operator explores successive candidates in detached worktrees with its own target and prior results. Draft hooks receive `search.json` and can ask for more evidence with `no-candidate.json`. Candidate source, output binaries, and mutable build inputs belong to the attempt. Profile, GPU self-test and full A/B hold the same physical board lock. Host-only drafts can run concurrently.
4. A/B uses the current confirmed baseline and the fixed numerical and statistical gate. On promotion, the coordinator advances the baseline and recaptures it before evaluating new proposals. Other proposals prepared against the previous revision remain available as evidence and can be adapted in a later draft. Rejection leaves the operator eligible for a different approach.

## Goals and stopping

The default operator target is its nominal GPU time, which asks the search to remove the full measured gap. The default end-to-end goal subtracts the full projected gap from the p50 measured at handoff. The projection multiplies the fraction of covered GPU time represented by the gap by the elapsed-time union of those activities, capped at the measured p50. It is a theoretical estimate based on mapped work. Host work, unresolved operators and dependencies can change what is attainable. With an explicit p50 goal, allocate the requested fraction of the projected gap proportionally to each operator's gap, up to its full gap. The per-operator target guides search. The A/B promotion gate allows verified incremental gains toward it.

The run finishes when confirmed end-to-end p50 meets the goal or a configured budget is exhausted. When viable approaches or verified mappings run out first, `status` reports `needs_evidence` with the unmet target and operator reasons. The coordinator waits without holding the board, then refreshes evidence and reopens search with a delay that grows from 30 seconds to 10 minutes. A baseline correctness failure blocks evaluation until the baseline is requalified. Ctrl-C or SIGTERM interrupts the coordinator and preserves the confirmed revision. Resume with `advance`, or use `advance --retry-search` to refresh evidence immediately. Earlier contracts without concurrent search retain their original dispatch and completion rules.
