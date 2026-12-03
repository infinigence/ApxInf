# Offline screening inputs

Run the commands via `python3 skills/flow-analyze/scripts/flow_analyze.py` from
the repository root. The examples use paths relative to the workspace unless
stated otherwise.

## Timing import

Write a workload identity JSON with string fields `id`, `model`, `revision`,
`workload`, `precision`, and `arch`. Optional `e2e_ms` and `e2e_basis` record
the wall-time denominator and its measurement window. Use an explicit unknown
value for unavailable provenance and preserve that uncertainty in the mapping.

Choose one input:

- `import-timing --nsys capture.sqlite --graph-id 2 --start-ns START --end-ns END --run run.json --out timing.json`.
  Select one complete replay from the timeline. The bounds use the SQLite
  timestamp origin and include the first start and last end. A replay can be
  identified in Nsight Systems or by examining `start`, `end`, `graphId`, and
  `graphNodeId` in `CUPTI_ACTIVITY_KIND_KERNEL`. Use a graph filter if the
  capture contains other execution in the same window. The import preserves the
  original SQLite row IDs, full and short names, launch geometry, timestamps,
  and streams. Groups combine identical names and launch geometry.
- `import-timing --families families.json --run run.json --out timing.json`.
  The family file is a JSON array. Each row provides `kernel` (display name),
  `calls` (physical kernel calls), and `ms` (summed GPU activity for those
  calls). Record the profiler window and any aggregation in the run provenance.
  Each family row is indivisible. Preserve the source files for revalidation.

Read `timing.json.groups` in descending GPU time. A mapping can select a whole
group by ID, individual `activity:...` IDs, or several groups for one target.

## Mapping

The top level contains `schema_version: 1`, the exact `run` object from
`timing.json`, `timing_sha256` (SHA-256 of that JSON file), and `entries`.
Start with an empty `entries` list to retain all timings as unresolved. An
optional `unresolved` object maps timing group IDs to reasons shown in the
report.

One entry can look like this:

```json
{
  "id": "language.down_gemm",
  "label": "Language FFN down",
  "provider": "cuBLASLt",
  "target": "language.down_gemm BF16 provider invocation",
  "timing_ids": ["group:7"],
  "kernel_calls": 17,
  "work": [{
    "kind": "gemm",
    "calls": 17,
    "params": {
      "m": 522, "n": 2048, "k": 16384,
      "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "precision": "bf16"
    }
  }],
  "evidence": {
    "method": "reviewed",
    "sources": [{
      "file": "provider-call-record.jsonl",
      "sha256": "<SHA-256 of the file>",
      "locator": "operator calls 101–117"
    }],
    "reason": "<Explain how this record establishes the call set and rules out other uses of the selected timing rows.>"
  }
}
```

Evidence paths are relative to `mapping.json` or absolute. The checker verifies
they exist with the recorded digest. It exposes `interpretation_recorded` for
`reviewed` evidence. Review the reason and source when deciding to run KDA.

Use `evidence.method: "scope"` with one `source` reference (same fields as
above), a `reason`, and `node_id_base`. Supply `scope_seqs` on every work
item. The JSONL source needs one `kind: "op"` row with `seq`, `node_start`,
`nodes_inclusive`, and `inputs` per call. The checker compares the exact
expanded node IDs with the selected trace rows, verifies GEMM input dimensions
and types, and reports `scope_checked`. Establish that the scope data and
timings refer to the same graph and workload, and cite how the node ID origin
was established. List supplemental contract references in `evidence.sources`.
Use zero for ranges expressed in native Nsight node IDs. A
capture-specific index layout requires recorded evidence. GEMM output dtype and
compute precision still come from the operator contract.

When scopes include graph nodes outside the kernel timings, use a
`node_inventory` reference in the scope evidence. Its JSONL rows contain
`index`, `kind`, and `original_graph_node_id` from the original captured graph.
The checker uses the SQLite graph clone events to link original kernel IDs to
the replay. An older capture can instead set `replay_kernel_intersection: true`
with a documented `node_id_base`. Every omitted ID must have a clone record and
each scope must contain a measured kernel. This verifies membership in the
captured kernel activity, while the inventory also establishes the node kind.

GEMM uses `2*M*N*K` FLOPs and one read or write of each operand.
`batch` defaults to one and assumes independent operands. For other operators
or different traffic models, use `kind: "traffic"` with `params` containing
`read_bytes`, `write_bytes`, `flops`, and `precision` per call, based on the
cited workload. Multiple work items can describe distinct shapes for one group.
Use `kind: "timing_only"`, `calls`, and `description` for confirmed assignments
whose nominal time has not been established. These appear in the complete
report and `mapped_without_nominal` rather than in the KDA candidate list.

## Optional report stages

Set `report_stages` in `mapping.json` when the trace or model evidence establishes
stage ownership. The optional `default` applies to the whole selected replay.
`operators` overrides it by mapping entry ID, and `unresolved` overrides it
by timing group ID. Each annotation provides `labels` and, for a nonempty
label list, `evidence` identifying the source of the assignment. For example,
`{"labels":["decode"],"evidence":"Graph 1 is the single-token decode replay."}`.

Use stage names that fit the model, such as vision encoder, language backbone,
or action head for VLA, and prefill or decode for autoregressive models. Use
multiple confirmed labels for a shared, indivisible group. An empty list
expresses unknown stage ownership. Stage annotations affect only `report.md`.

## Check and render

- `check --timing timing.json --mapping mapping.json --hardware hardware.json`
- `screen --timing timing.json --mapping mapping.json --hardware hardware.json --out results`

The hardware JSON matches the run's `arch`. Its `fields` map contains
`memory_bandwidth_bytes_s` and the throughput fields named by
`precision_for_roof`. Each field has `value` (SI units), `source_kind`
(`nominal`, `spec`, `claimed`, or nominally `derived`), and `source`.
[Thor nominal profile](thor-nominal.json) preserves the existing project
yardstick. The FP8 dense figure is a labeled estimate derived from published peak performance.

A failing check returns a nonzero status and names the offending mapping. A
successful screen writes both artifacts and reports mapped GPU time relative to
the timing input. Compare the input's coverage separately if its timing summary
contains only part of the trace. Only use the output of a successful run.

Positive gaps are ranked in `candidates`. Matched groups at or below the
nominal time stay in the report and in `at_or_below_nominal`.
The complete report includes GPU time per call, cumulative GPU time, share of
the stated end-to-end denominator, and nominal efficiency (nominal GPU time
divided by measured GPU time).
