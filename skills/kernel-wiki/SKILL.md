---
name: kernel-wiki
description: Look up measured techniques for a CUDA kernel bottleneck on NVIDIA Thor (sm_110, GB10B) or Jetson Orin (sm_87) — keyed by the bottleneck's state and cause, with preconditions and the variants that are known NOT to work. Use when you already know which node is short and why and need to pick a concrete change; returns no_verified_page when the chip has no measured page rather than borrowing one from another architecture.
---

# kernel-wiki — what has actually been measured on this chip

A lookup table keyed by `(arch, state)`, where `state` is the bottleneck classification
from the graph-level flow analysis and each entry records **what was tried, what it bought,
and what failed**. Techniques are not advice; they are results with provenance.

## Why this exists instead of a knowledge base

The upstream KernelWiki is organised by topic and by architecture, and its description
named only Blackwell (SM100/B200) and Hopper (SM90/H100). It was installed and explicitly
named in a task contract, and across three sessions it was **called zero times** — the
agent did not ignore it, it found no page that matched SM110 and moved on.

Naming the chip is necessary but not sufficient: in a controlled re-run on the sibling
`ncu-report` skill, a Blackwell-only description and an SM110/SM87 description both
triggered 3/3 when the task handed over an ncu export. What actually blocks use is the
task framing and whether the CLI can find the skill at all.

So the retrieval key here is the question the agent actually has: *this node is short on
bandwidth and ncu says the cause is a scoreboard stall — what has worked on this chip?*

## Query

```bash
python3 scripts/kernel_wiki.py lookup --arch sm110 --state streaming_deficit
python3 scripts/kernel_wiki.py lookup --arch orin  --state streaming_deficit
python3 scripts/kernel_wiki.py list   --arch sm110
```

`--arch` accepts `sm110`, `sm_110`, `thor`, `gb10b`, `orin`, `sm87`, `ga10b`.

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
