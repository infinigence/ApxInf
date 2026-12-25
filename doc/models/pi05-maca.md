---
family: PI0.5
contract: ActionRuntime
backend: MXMACA
crate: apxinf-models-maca
module: maca_pi05
doc: ../maca-pi05.md
---

In [`maca_pi05/`](../../crates/apxinf-models-maca/src/maca_pi05/), `model.rs` sequences vision, prefix KV and flow steps. `model/blocks/bf16.rs` implements the layers. `runner/prepare.rs` sizes and allocates fixed buffers and `runner.rs` owns capture and replay. [`apxinf-maca`](../../crates/apxinf-maca/) owns streams, buffers, mcBLAS, mcFlashAttn and MACA kernels.
