# ApxInf Verification Harness

Unified entry point for repository-wide verification checks that do not require a GPU.

## Quick Start

Run all CPU verification checks (identical to CI):

```bash
python3 verification/run.py
```

Filter by category when iterating locally:

```bash
python3 verification/run.py --only static --only self-tests
python3 verification/run.py --only python
python3 verification/run.py --only rust
```

Run the standalone stdlib static gates (no third-party Python deps required):

```bash
python3 verification/checks/repo_contracts.py
python3 verification/checks/pyo3_pyi_sync.py
```

## What Is Checked

1. **Static & Architecture Contracts (`--only static`)**
   - [repo_contracts.py](checks/repo_contracts.py): cross-family isolation in `crates/apxinf-model/src/`, zero new `unsafe` or `::ffi` bypasses in the model layer, zero legacy Stream-0 `copy_from_host` definitions or calls across `crates/`, and exact PyO3-to-`.pyi` stub synchronization via [pyo3_pyi_sync.py](checks/pyo3_pyi_sync.py).
   - Existing boundary linters: [check_cuda_new_architecture.py](../scripts/check_cuda_new_architecture.py) and [check_model_family_boundaries.sh](../scripts/check_model_family_boundaries.sh).
2. **Gate Self-Tests (`--only self-tests`)**
   - [test_verification_contracts.py](tests/test_verification_contracts.py): negative and positive regression tests proving every static gate rejects injected violations.
3. **CPU Public Entry & Audited Suite Coverage (`--only python`)**
   - `python/apxinf/tests/`: all Python frontend package unit and public-entry contract tests.
   - Root `tests/test_*.py`: calibration, LIBERO observation/eval norm-stats, and OpenPI websocket wire-protocol round-trip tests.
   - `skills/finish-work-session/tests/`: token-accounting helper tests.
4. **Rust CPU Contracts & CPU-Side CUDA Type-Checking (`--only rust`)**
   - `apxinf-model` CPU tests: `public_entry_contracts`, `model_family_boundaries`, `cpu_pi05`.
   - CPU-side CUDA type-checking (`nvcc` skipped cleanly when toolkit is absent): `apxinf-cuda-new --tests`, `apxinf-model --features cuda --lib --tests --example pi05_bench --example pi05_stage_dump`, and `apxinf-py`.

## Test Placement Conventions

- Crate-internal & crate-integration Rust tests: `crates/<crate>/tests/`
- Python `apxinf` package unit tests: `python/apxinf/tests/`
- Repo-level CLI / script / calibration / serving integration tests: `tests/`
- Repo-wide verification runner, cross-crate linters, and gate self-tests: `verification/`
