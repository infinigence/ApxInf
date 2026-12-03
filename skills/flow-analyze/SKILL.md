---
name: flow-analyze
description: Screen inference operators for KDA by comparing existing Nsight Systems GPU timings with nominal hardware limits. Use to rank expensive operator groups, verify trace-to-workload mappings, or report which groups still need attribution.
---

# Screen operators for KDA

Use the existing workload capture and nominal hardware specs. The gap is a
screening metric over summed GPU activity. Keep end-to-end wall time separate.

1. Import an Nsight Systems SQLite export for one replay or an existing
   kernel-family timing summary with `import-timing`. Record the model, build,
   inputs, precision, and architecture. The resulting timing groups are ordered
   by GPU time.
2. Investigate high-cost groups first. Write `mapping.json` with the activities,
   logical calls, shapes, and evidence. Prefer direct node/scope evidence from
   the matching capture. For group-level evidence, explain what establishes the
   full call set and rules out other callers. A shared name, matching call count,
   or matching grid alone leaves the group unresolved.
3. Run `check`, then `screen` with the same inputs. Review the unresolved rows
   and the assurance on each candidate. Share `guidance.json` with the KDA agent
   and `report.md` with the reader. Supply optional stage annotations when the
   trace or model evidence establishes them.

Use a group-level gap when the measured activities cover a known set of calls
with a common optimization target. Add the nominal time of each shape and use
the group's total GPU time. Leave the gap blank when the call set is unknown.
A replay with more than one kernel per logical call requires all relevant
kernel activities for that call.

Read [offline inputs and commands](references/offline-screening.md) for the
JSON format, examples, and replay selection. Write intermediate files to
`devlocal/<feat-name>/`. Once a specific Thor or Orin kernel needs diagnosis,
use [ncu-report](../ncu-report/SKILL.md).
