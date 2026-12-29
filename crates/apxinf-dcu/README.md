# Hygon DCU

`apxinf-dcu` targets Hygon BW (`gfx936`, wave64) through DTK. The model
and Python crates opt in with the `dcu` Cargo feature. Use `Device::Dcu(0)`
in Rust or `dcu:0` in Python. The implementation started from the ApxInf
HIP backend and has its own build script, C symbols, device storage, streams
and graph state. It has no dependency on `apxinf-hip` or CK.

```sh
export DTK_PATH=/opt/dtk
source "$DTK_PATH/env.sh"
cargo test --release -p apxinf-dcu -- --test-threads=1
```

The build uses DTK's `hipcc`, `du_mma.h`, `libgalaxyhip`, hipBLAS and, when
available, hipBLASLt. A build without the compiler or the runtime library
produces a stub that returns an error when opening a DCU. Opening a device
also checks the architecture and wave size.

- `DcuBackend` implements the common backend traits. `DcuContext` owns the
  stream, device capabilities and BLAS handles.
- `native` accepts caller-owned outputs. `DcuArena` provides aligned views
  of one allocation. Finish using the previous views before resetting it.
- `DcuGraph` captures work on the context stream. Keep all captured
  allocations alive and refill the inputs before each replay.

See [PI0.5 on DCU](../../doc/dcu-pi05.md) for the optional OpenDAS build,
attention selection and end-to-end checks.
