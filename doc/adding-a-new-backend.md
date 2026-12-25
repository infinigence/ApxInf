# Adding a New Backend (Partner Onboarding Guide)

This guide defines the zero-conflict integration boundary for adding a new
hardware backend and its model ports (for example an external partner NPU/GPU)
without modifying CUDA, HIP, DCU, MXMACA, MLX, or other backends' code.

## Workspace layout

Create two independent crates under `crates/`:

1. **Backend crate**: `crates/apxinf-<partner>/`
   - Owns device context, streams, memory buffers, FFI / vendor SDK bindings,
     `unsafe` wrappers, and model-neutral safe operators.
   - Depends on `apxinf-core` only among workspace crates.
   - Must never import `apxinf-model-api`, `apxinf-model`, or any model type.
2. **Model crate**: `crates/apxinf-models-<partner>/`
   - Owns self-contained model ports (`<partner>_<family>/`), checkpoint
     interpretation, weight packing, execution preparation, and graph/runtime
     orchestration.
   - Depends **only** on `apxinf-core`, `apxinf-loader`, `apxinf-model-api`, and
     `apxinf-<partner>` among workspace crates.
   - Must **not** depend on `apxinf-model`, any other `apxinf-models-*` crate,
     or any unrelated GPU backend crate (`apxinf-cuda-new`, `apxinf-hip`,
     `apxinf-dcu`, `apxinf-maca`, `apxinf-mlx`, `apxinf-coreml`).
   - Enforces `#![cfg_attr(not(test), deny(unsafe_code))]` in `src/lib.rs`. Keep
     all `unsafe` FFI calls inside `crates/apxinf-<partner>/`.

## Minimal `crates/apxinf-models-<partner>/Cargo.toml`

```toml
[package]
name = "apxinf-models-<partner>"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"
description = "<Partner> backend model implementations."

[dependencies]
apxinf-core = { path = "../apxinf-core" }
apxinf-loader = { path = "../apxinf-loader" }
apxinf-model-api = { path = "../apxinf-model-api" }
apxinf-<partner> = { path = "../apxinf-<partner>" }
thiserror = "1"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

Add `crates/apxinf-<partner>` and `crates/apxinf-models-<partner>` to the root
workspace `Cargo.toml` `members` list.

## Minimal `crates/apxinf-models-<partner>/src/lib.rs`

Register loaders and capabilities through `apxinf_model_api::registry` so
`AutoModel` resolves your backend without central routing edits:

```rust
#![cfg_attr(not(test), deny(unsafe_code))]

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Result};
use apxinf_model_api::registry::{self, DeviceKind};
use apxinf_model_api::{LoadOptions, LoadedModel};

pub mod <partner>_pi05;

/// Register all `<partner>` loaders, detectors, and backend hooks.
pub fn register() {
    // Direct loaders bypass `dyn Backend` when the family uses native APIs directly.
    // (`DeviceKind` currently enumerates Cpu, Cuda, Hip, Dcu, Maca, and Metal; add
    // your new variant via a minimal CODEOWNERS-reviewed contract PR first.)
    registry::register_direct(DeviceKind::<Partner>, "pi05", load_pi05);

    // Optional: register a `dyn Backend` factory or execution-policy capability
    // if your backend uses the shared registry hooks:
    // registry::register_backend(DeviceKind::<Partner>, create_backend);
    // registry::register_execution_policy_support(DeviceKind::<Partner>, "pi05");

    // Optional: register a checkpoint/package detector for AutoModel discovery:
    // registry::register_package_detector("<partner>_pkg", |dir| Ok(None));
    // registry::register_config_detector("<partner>_cfg", |cfg| None);
}

fn load_pi05(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    <partner>_pi05::load::load(path, device, options)
}
```

Adding a new `Device` / `DeviceKind` variant (and matching `Device` arm in
`From<Device> for DeviceKind`) is the only contract edit needed in
`crates/apxinf-core/` and `crates/apxinf-model-api/` (both protected by
`.github/CODEOWNERS`).

## Optional wiring into the thin `apxinf-model` facade

If callers load your backend through the legacy `apxinf-model` facade crate,
wire `apxinf-models-<partner>` behind an optional feature in
`crates/apxinf-model/Cargo.toml` and invoke `apxinf_models_<partner>::register()`
inside `crates/apxinf-model/src/builtin.rs`:

```toml
apxinf-models-<partner> = { path = "../apxinf-models-<partner>", optional = true }

[features]
<partner> = ["dep:apxinf-<partner>", "dep:apxinf-models-<partner>"]
```

## Coverage documentation

Do not edit a central coverage table in `doc/model-layer-architecture.md`.
Create one file per `(family, backend)` pair at `doc/models/<slug>.md` with
frontmatter (`family`, `contract`, `backend`, `crate`, `module`, optional `doc`)
and a short organization/limits summary, then regenerate the index:

```bash
python3 scripts/generate_model_coverage.py
```

## Acceptance checklist

1. **Zero-GPU static & contract checks (Tier 0 / Tier 1)**:
   ```bash
   python3 verification/run.py --only static --only self-tests
   python3 scripts/generate_model_coverage.py --check
   ```
   `verification/checks/repo_contracts.py` automatically discovers
   `crates/apxinf-models-<partner>/` and checks:
   - zero cross-family imports within `src/<family>/`;
   - zero `unsafe` or `::ffi` bypasses in production model code;
   - zero dependencies on `apxinf-model`, other `apxinf-models-*` crates, or
     unrelated GPU backends.
2. **Cargo dependency graph isolation**:
   ```bash
   cargo tree -p apxinf-models-<partner>
   cargo check --locked -p apxinf-models-<partner> --lib --tests
   ```
   Confirm none of `apxinf-cuda-new`, `apxinf-hip`, `apxinf-dcu`,
   `apxinf-maca`, `apxinf-mlx`, or `apxinf-coreml` appear.
3. **Hardware & numerical acceptance (Tier 2)**:
   - Implement the modality runtime contract (`ActionRuntime`, `LlmTrait`,
     `ImageRuntime`, `VideoRuntime`, `TtsTrait`, `AsrTrait`, or decision
     runtime traits from `apxinf-model-api`).
   - Run the family's reference accuracy fixtures, verify eager vs. captured
     graph parity (when graph capture is supported), and record measured
     latency/memory separately from correctness.
4. **Governance**:
   - Touching red-line paths listed in `.github/CODEOWNERS`
     (`crates/apxinf-core/`, `crates/apxinf-model-api/`,
     `crates/apxinf-py/apxinf_py.pyi`, `verification/checks/`,
     `verification/golden/`, `.github/workflows/`, backend `src/ffi/` and
     `src/ffi.rs`, CUDA `buffer.rs`/`context.rs`/`stream.rs`, and backend
     `graph.rs`) routes PRs to the listed owners.
   - Note: `.github/CODEOWNERS` only routes review requests; mandatory owner
     approval requires a repository admin to enable branch protection or a
     ruleset on `main` with **Require review from Code Owners** turned on.
   - Changes confined to `crates/apxinf-<partner>/`,
     `crates/apxinf-models-<partner>/`, and `doc/models/<slug>.md` merge
     independently with zero conflict against other backends.
