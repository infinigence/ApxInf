---
name: kernel-wiki
description: Choose a CUDA kernel optimization with measured results on NVIDIA Thor (SM110, sm_110a, GB10B) or Jetson Orin (SM87, sm_87). Look up the architecture and bottleneck state, such as streaming_deficit, for prefetch and other techniques, their preconditions, and measured failures. Returns no_verified_page when the architecture and state have no measured page.
---

# kernel-wiki — what has actually been measured on this chip

A lookup table keyed by `(arch, state)`, where `state` is the bottleneck classification
from the graph-level flow analysis and each entry records **what was tried, what it bought,
and what failed**. Techniques are not advice; they are results with provenance.

## Query from the repository root

Use Python with PyYAML. The [ncu-report skill](../ncu-report/SKILL.md) gives
the setup for a shared local environment. Run the lookup before selecting a
technique and check that its preconditions match the current kernel.

```bash
python3 skills/kernel-wiki/scripts/kernel_wiki.py lookup --arch sm110 --state streaming_deficit
python3 skills/kernel-wiki/scripts/kernel_wiki.py lookup --arch orin --state streaming_deficit
python3 skills/kernel-wiki/scripts/kernel_wiki.py list --arch sm110
```

`--arch` accepts `sm110`, `sm_110a`, `thor`, `gb10b`, `orin`, `sm87`, `ga10b`.

Output is capped at 20 lines: technique, precondition, expected gain, and the three most
relevant measured failures.

## No page is an answer

A missing page prints:

```
no_verified_page(arch=sm87, state=streaming_deficit)
covered archs: sm110
```

It does **not** fall back to the nearest architecture, and it does not synthesise a
plausible technique. A borrowed technique that happens to read well is worse than an
honest gap: it gets applied, it fails, and the failure is then misattributed to the kernel.

## What an entry contains

| field | meaning |
|---|---|
| `precondition` | when this is allowed to apply — usually a measurable quantity, not prose |
| `expected_upper` | what it bought, end to end |
| `evidence` | the run, the numbers, and whether the output stayed bitwise identical |
| `variants_tried` | shapes that were swept, with their deltas |
| `observed_failures` | variants measured and rejected, each with its result |
| `lesson` | the generalisable part, stated as a constraint rather than a tip |
| `verified_on` | board, date, commit — without this the entry does not exist |

`observed_failures` carries most of the value. In the Thor prefetch work, six of nine
variants made things worse, and every one of those failures was predictable from the
target node's own bandwidth headroom. Recording them is what stops the next run from
repeating the sweep.

## Adding a page

Measurement only. A technique enters the catalog after a paired end-to-end A/B that was
confirmed by the evaluator, with the board and commit recorded. Do not add a technique
because a paper says it should work — that is exactly the class of entry that made the
upstream wiki unusable on this hardware.
