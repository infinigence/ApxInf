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
| `ascend-950-bf16` | 950 native BF16 fusions and ACLNN | `bf16` |
| `ascend-950-fp8` | 950 FP8 fusions and ACLNN | `fp8_static` |
| `ascend-950-mxfp4` | 950 CATLASS MX fusions and ACLNN | `mxfp4` |

Select one hardware-specific feature when building Ascend support. The same
feature names apply to the workspace binary and Python bindings.

The five native PI0.5 builds select independent implementations of
`Blocks` and `PrepareBlocks` in
[`model/blocks/`](../crates/apxinf-model/src/ascend_pi05/model/blocks/mod.rs).
`ascend-910b-bf16` selects `bf16_910b/`, `ascend-910b-selective-int8` selects
`selective_int8_910b/`, and the three 950 features select `bf16_950/`, `fp8_950/`, and `mxfp4_950/` respectively.

The 950 BF16 and MXFP4 features require pinned CATLASS headers. Run
`git submodule update --init` before building them in the CANN environment.
The BF16 and MXFP4 native libraries build from separate CMake projects under
`npu950/fusions/native/`. FP8 uses the common 950 library and has its own
weight and graph preparation path.

Select the offline FP8 checkpoint using `model_variant="fp8_static"` or
the MXFP4 checkpoint using `model_variant="mxfp4"`. The selective INT8 build
accepts `bf16` and `int8_dynamic`. Denoising solver, step count and starting
time use the existing PI0.5 load options for all five builds.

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
