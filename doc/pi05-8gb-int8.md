# PI0.5 INT8 on an 8 GB GPU

`int8_dynamic` (W8A8) holds the PI0.5 weights in 4024 MiB, so the model fits an
8 GB card. Each PI0.5 session measures its activation arena against a virtual
arena and allocates only the measured peak, so the default runs on the card.
`APXINF_PI05_ARENA_MIB` sets an explicit capacity bound on that arena.

Tested on one device: an RTX 4060 (8 GB, sm_89, CUDA 13.2) with
`lerobot/pi05_libero_base`, two views, an action horizon of 10 and 10 prompt
tokens. BF16 loads 6642 MiB of weights on the same card and does not run there.

The checkpoint's own `config.json` sets `chunk_size` to 50. The LIBERO serving
command in the [root README](../README.md#using-apxinf-from-python) uses
`--action-horizon 10`, which is the configuration measured here. A horizon of 50
has a larger conservative bound: 9144 MiB at 21 tokens, against 7752 MiB at
horizon 10.

## Workspace sizing

Each PI0.5 session obtains one static workspace for the intermediates of a
request. Its conservative bound counts all intermediates as live at once
(`Pi05Config::cuda_graph_workspace_bytes_int8_dynamic`, twice the BF16 bound);
for the configuration above it is 7660 MiB. Since #214 that bound is only the
capacity of a virtual measurement arena: `prepare_right_sized` runs the prepare
traversal without reserving device memory, computes the layout high-water mark
and allocates the exact peak. The measured arena is much smaller than the bound
and the default request succeeds on the card above.

## `APXINF_PI05_ARENA_MIB`

`APXINF_PI05_ARENA_MIB=<MiB>` replaces the capacity bound of the virtual
measurement arena used by the prepared (CUDA Graph) sessions and by the eager
session that `PI05` runners create for a request. The variable is read when a
session is created, so set it before the process prepares a model. `pi05_bench`
captures its graphs through the same path and honours the variable too.

- Unset keeps the conservative bound; the session still allocates only the
  measured peak.
- A value that is not a positive whole number of MiB, or that overflows in bytes,
  is an error that names the variable. It is never ignored.
- A value below the measured peak fails preparation with
  `WorkspaceExhausted { required: N, capacity: M }`, where `N` is the one
  allocation that did not fit and `M` is the capacity in bytes.

Measured on the device above with `pi05_auto_smoke <checkpoint> 21 int8_dynamic`
(21 prompt tokens, the checkpoint's horizon of 50):

| `APXINF_PI05_ARENA_MIB` | Outcome |
| --- | --- |
| unset | runs |
| 64 | `WorkspaceExhausted { required: 17465344, capacity: 67108864 }` |
| 92 | `WorkspaceExhausted { required: 8732672, capacity: 96468992 }` |
| 256 | runs |
| `abc` | `APXINF_PI05_ARENA_MIB="abc" is not a positive number of MiB that fits in the address space` |

The failing allocation changes with the capacity, so the smallest passing value
depends on how the allocator packs the request. Pick a capacity from a run of
your own input, start well above the boundary, and leave room for longer prompts.

## GEMM recipes

The variable moves only the capacity bound. A GEMM shape without a recipe resolves to
the cuBLAS fallback, and on this card the first request then fails with
`ApxInf native status 3: out of memory` even at 256 MiB. One run with autotune
enabled writes the missing recipes, and later runs reuse them. The recipes are kept
under `configs/tuning/<vendor>/<device>-sm<version>/`; see
[GEMM tuning databases](../configs/tuning/README.md#cuda-new-recipes). The
allocation behind the fallback failure was not traced.

Enable autotune with `LoadOptions.autotune`. The websocket server exposes it as
`--autotune`.

## Serving and evaluating on the 8 GB card

Build the `apxinf_py` binding with CUDA (`maturin build --release --features cuda
-m crates/apxinf-py/Cargo.toml`), install it with `python/apxinf[serving]`, and
start the server with autotune on, following the
[LIBERO evaluation](../README.md#libero-evaluation) setup for the checkpoint and
its `norm_stats.json`:

```bash
# optional capacity bound; unset sizes the arena to the measured peak
export APXINF_PI05_ARENA_MIB=256
python scripts/pi05_openpi_websocket_server.py --model-variant int8_dynamic \
    --model-dir <path-to-model> --norm-stats <path-to-model>/norm_stats.json \
    --autotune --action-dim 7 --action-horizon 10 --num-views 2 \
    --image-keys observation/image,observation/wrist_image \
    --state-key observation/state --host 127.0.0.1 --port 8000
python scripts/eval_libero.py --backend websocket --precision int8 \
    --suite libero_10 --tasks all --trials-per-task 10 \
    --results-jsonl <out>/results.jsonl --summary-json <out>/summary.json
```

Measured on the card above, built from this tree with no architecture override
and no local changes: the server starts with the GEMM recipes empty, the first
request succeeds (model p50 63.1 ms over 6 requests, whole-GPU peak 4618 MiB),
and `pi05_remote_client.py` and `eval_libero.py` run against it. LIBERO-10 with
10 episodes per task finished 91 of 100, with a call-weighted model time of
63.56 ms and a request round trip of 65.61 ms over 5533 calls; the serving
process held 4580 MiB. Ten episodes per task are too few to compare with the
published success rate.

## Build

The CUTLASS W8A8 kernel has to be built for sm_89. That build comes from the
ConvRot INT8 commit this change sits on, not from this one. The build targets the
visible GPU; set `APXINF_CUDA_ARCH=sm_89` only when building on another machine
(see [Build ApxInf](../README.md#build-apxinf)). Without the kernel, the unaligned
language GEMMs take the cuBLAS fallback described above.

## Limits

- One GPU was tested. Orin and other cards were not.
- The measured peak changes with the prompt length and horizon; the smoke cap
  above was measured at 21 prompt tokens and horizon 50.
- BF16 does not fit this card, so the variable does not help there.
- A cap above the measured peak does not enlarge the allocated arena: the session
  still allocates exactly the measured peak.
