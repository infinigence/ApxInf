# Ascend backend and operators

`apxinf-ascend` owns the Ascend backend. Its model-facing interface is
`apxinf_ascend::l3`. Internal dependencies are one-way:

```text
model → l3 → ops → runtime
          └──────→ runtime
```

| Module | Owns |
| --- | --- |
| `src/runtime/` | CANN linkage interfaces, ACL context and streams, storage, transfers, workspaces and RI capture |
| `src/ops/` | Model-neutral tensor operations, argument validation and provider calls |
| `src/l3/` | Public operator and execution interfaces |

Runtime code can only refer to its own modules within this crate. Operators
can use their own modules and runtime. Relative paths stay inside their
module tree. The portable `AscendBackend` adapter retains its existing
compatibility path.

## Operator ownership

Cargo features select the provider at build time. The selected native build
checks the live SoC. Model composition uses the common L3 semantics where
supported, with shape and numerical requirements expressed in the arguments.
Chip-specific packing, fusion, alignment and kernel selection stay in the
provider. A missing provider is reported explicitly.

- Each Rust provider lives under `src/ops/npu910/` or `src/ops/npu950/`.
  An operator category contains its Rust interface and, when it has local
  Ascend C/C++ code, a sibling `native/` directory for its sources and private
  headers. An ACLNN-only category can omit that directory.
- The crate's `build.rs` invokes the selected chip's `CMakeLists.txt` and links
  CANN. Chip-level CMake files list the sources from the operator directories.
  Rust `native.rs` files contain or resolve the FFI declarations.
- Native includes stay local to the category. Composed Rust operators use
  declared same-chip dependencies. `scripts/check_ascend_architecture.py` checks
  source placement, chip-local CMake inputs, module dependencies and model access.

## PI0.5 builds

| Cargo feature on `apxinf-model` | Operator implementation | PI0.5 workload |
| --- | --- | --- |
| `ascend-910b-bf16` | 910B4-1 packed BF16 kernels | BF16 |
| `ascend-910b-selective-int8` | 910B native fusions and ACLNN | BF16 and selective INT8 |
| `ascend-950-bf16` | 950 native fusions and ACLNN | BF16 |

Select one hardware-specific feature when building Ascend support. The same
feature names apply to the workspace binary and Python bindings.

The three native PI0.5 builds select independent implementations of
`Blocks` and `PrepareBlocks` in
[`model/blocks/`](../crates/apxinf-model/src/ascend_pi05/model/blocks/mod.rs).
`ascend-910b-bf16` selects `bf16_910b/`, `ascend-910b-selective-int8` selects
`selective_int8_910b/`, and `ascend-950-bf16` selects `bf16_950/`.

The backend features are `910b-bf16`, `910b-selective-int8`, and
`950-bf16`. They build `libapxinf_910b_bf16_kernels.a`,
`libapxinf_910b_selective_int8_kernels.so`, and
`libapxinf_950_bf16_kernels.so`, respectively. The Selective INT8
build also supports the existing BF16 workload for compatibility.
`model_variant=int8_dynamic` explicitly selects quantized weights and
projections on that build.

The runner owns buffers, capture, replay and transfers. It asks the model for
a prepared forward and retains it until the graph is destroyed. Blocks own
modulation preparation, cache layout and fusion. Each implementation uses the
family's weights and Ascend L3 interface. The runner accesses execution support
through `backend.rs`. CI runs `python3 scripts/check_ascend_architecture.py`
to check the feature selection and dependency direction.

The packed 910B BF16 and selective INT8 implementations come from independently
measured source revisions `87a930c` (round 65) and `0b1b7c3a` (round 238), respectively. Build them
separately. The BF16 implementation retains load-time packed weights and
precomputed modulation. The selective INT8 implementation preserves BF16
residuals and action inference, with INT8 weights and dynamic activation
quantization on the original projection set. Round 238 adds Cube projections
and fused attention in the vision stack, fixed scratch reuse in the action
expert, and staged graph replay that overlaps prefix KV publication with the
first denoising step for eligible preprocessed patch requests. Both fast paths
were selected on the Ascend 910B4-1 three-view workload.

On the target host, load the CANN environment and build
`cargo build --release -p apxinf-model --features <feature> --example pi05_ascend_bench`.
The [PI0.5 benchmark](pi05-ascend-910b.md) describes the host-request timing
boundary. Compare each variant against its own reference using the same
checkpoint, input files, Euler schedule, warmups and sample count.

## WALL-OSS-1.0-Nano BF16 bring-up

Build `apxinf-model` with `ascend-910b-bf16-cann` for the standard 910
`apxinf_model::ascend_walloss::NanoBf16Runner`. This profile links CANN
without building the packed BF16 or Selective INT8 native kernels.
The caller supplies the checkpoint's action shape and canonical packed-patch
requests. The policy adapter owns image resize, prompt tokenization and pose
conversion. The runner returns an owned FP32 normalized action chunk.

Nano follows the Ascend family layer boundaries. `load.rs` validates the
checkpoint and assembles the runner. `model/blocks/` owns the canonical BF16
composition, device KV and recurrence scratch. `model_runner/` owns input
binding and graph lifecycle and calls the prepared model interface.
`backend.rs` is the sole entry point into the Ascend L3 crate. The Ascend
architecture check enforces these dependencies.

`prepare` builds an eager plan. `prepare_graph` warms up and captures the same
vision → prefill → action forward as an Ascend Runtime Instance (RI) graph.
Both plans allocate one fixed BF16 TND K/V pair per full-attention layer
outside the execution session. Prefill writes the prompt area once per request.
Each denoise step overwrites only the action rows and attention reads the same
combined K/V allocation. The runner owns the input and cache bindings,
recurrence scratch, strict-capacity arena, captured output and graph lifetime.

`run_request` validates and replaces the contents of the existing device
bindings before submission, including masks and rotary tables. Patch shape,
token capacity, image placeholder spans and RTC prefix length must match the
prepared profile. Different values for those profile fields require a new
plan. The runner reports capture and capacity errors to the caller. This
canonical validation entry point is independent of `AutoModel`. Hardware
acceptance requires eager parity with XInfer and changed-input graph parity.

### WALL-OSS-1.0-Nano native 910B4-1 profiles

Build `apxinf-model` with one of the following features after loading
CANN 9.3. Use the same `NanoBf16Runner::load`, `prepare_graph` and
`run_request` entry points for both profiles.

| Cargo feature | Precision | Published experiment |
| --- | --- | --- |
| `ascend-910b-bf16-native` | BF16 | R15 |
| `ascend-910b-bf16-int8` | Selective W8A8 prefix, BF16 vision and action | R18 |

Both profiles use the BF16 checkpoint. The INT8 profile quantizes selected
prefix projection weights on load and their activations at inference. The
native build discovers CATLASS in the CANN package or through
`APXINF_CATLASS_INCLUDE`.

The accepted 910B4 measurements used a full-size synthetic checkpoint and
batch 1 with the 448/372 camera profile, 868 vision patches and five Euler
steps. The canonical model request measured 22.10 ms for BF16 and 20.595 ms
for selective INT8. The policy adapter's image and action processing are
outside this timing boundary.
