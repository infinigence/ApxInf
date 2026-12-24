# ApxInf Verification Harness

Unified entrypoint for repository-wide verification checks, architecture gates, shared cross-language fixtures, golden references, and integration tests.

## Quick Start

Run all CPU verification checks:

```bash
python3 verification/run.py
```

Filter by category when iterating locally:

```bash
python3 verification/run.py --only static --only self-tests
python3 verification/run.py --only python
python3 verification/run.py --only rust
python3 verification/run.py --only audio
```

Run standalone stdlib static gates (no third-party Python deps required):

```bash
python3 verification/checks/repo_contracts.py
python3 verification/checks/pyo3_pyi_sync.py
python3 verification/checks/cuda_new_architecture.py
bash verification/checks/model_family_boundaries.sh
```

## What Is Checked

1. **Static & Architecture Contracts (`--only static`)**
   - [repo_contracts.py](checks/repo_contracts.py) (backed by the shared deterministic Rust scanner [rust_scan.py](checks/rust_scan.py)): cross-family isolation across every `crates/apxinf-model*/src/`, zero GPU/backend deps in `apxinf-model-api`, backend crate isolation across `crates/apxinf-models-*/Cargo.toml`, zero new `unsafe` or `::ffi` / grouped `ffi` imports in the model layer, zero legacy Stream-0 `copy_from_host` definitions or calls across `crates/`, and PyO3-to-`.pyi` synchronization via [pyo3_pyi_sync.py](checks/pyo3_pyi_sync.py) (exports, sync/async matching, order-independent per-`@overload` validation, parameter names/order/defaults/kinds including `/`, `*args`, `*`, `**kwargs`, and high-confidence parameter/return types including `PathBuf`/`Path` inputs as `str | os.PathLike[str]` and bounded `TypeVar` inputs; dynamic `PyObject`/`PyAny`/`PyList` and unmapped opaque types remain unchecked). In production Rust files, `crates/apxinf-model*/src/lib.rs` enforces `#![cfg_attr(not(test), deny(unsafe_code))]` directly in `rustc` (with `#![allow(unsafe_code)]` scoped strictly to the 6 existing allowlisted files); static Python checks strip test-only code only from `#[cfg(test)] mod <name> { ... }` blocks (plus `tests/` / `*_test.rs`), preserving `#[cfg(not(test))]`, `#[cfg(any(test, ...))]`, and inline `#[cfg(test)]` statements/functions/match arms so test-only `unsafe` or FFI must live in `#[cfg(test)] mod tests { ... }` or `tests/`.
   - [generate_model_coverage.py](../scripts/generate_model_coverage.py) `--check`: verifies `doc/models/README.md` matches the standalone `doc/models/*.md` metadata files.
   - [cuda_new_architecture.py](checks/cuda_new_architecture.py): `apxinf-cuda-new` physical-operator layering and adapter rules.
   - [model_family_boundaries.sh](checks/model_family_boundaries.sh) and [model_boundaries/](checks/model_boundaries/): per-family module dependency rules.
2. **Gate Self-Tests (`--only self-tests`)**
   - [test_verification_contracts.py](tests/test_verification_contracts.py): negative and positive regression tests proving static gates accept the real repo and reject injected violations.
3. **Python & Integration Suites (`--only python`)**
   - `python/apxinf/tests/`: all Python frontend package unit and public-entry contract tests.
   - `verification/integration/{benchmarks,calibration,eval,serving}/`: cross-script benchmark, calibration, LIBERO observation/eval, and OpenPI websocket tests discovered automatically by directory.
   - `skills/finish-work-session/tests/`: token-accounting helper tests.
   - `crates/apxinf-model/tests/pi05_reference/`: PI0.5 reference gate tests and monotonic cosine policy.
4. **Rust CPU Contracts & CPU-Side Type-Checking (`--only rust`)**
   - `apxinf-serving` formatting check (`rustfmt`) and HTTP/streaming serving contract tests.
   - `apxinf-core`, `apxinf-cpu`, `apxinf-loader`, `apxinf-tokenizer`, and root `apxinf` CLI contract tests.
   - `apxinf-model-api` zero-GPU contract tests, per-backend model crate checks/tests (`apxinf-models-{cpu,cuda,hip,dcu,maca,mlx}`), thin `apxinf-model` facade unit tests (`--lib`), and CPU integration tests (`decision_api_compat`, `unified_llm_input`, `public_entry_contracts`, `model_family_boundaries`, `cpu_pi05`, `pi05_reference_gate`, `qwen3_tts_decode`, `vision_preprocessing`).
   - Feature-isolation & CPU-side CUDA/PyO3 compile checks (`--features mlx` / `mlx-signpost` and `apxinf-models-mlx --features native` when applicable, `apxinf-cuda-new --test build_sources`, `apxinf-cuda-new --tests`, `apxinf-models-cuda --features cuda --lib --tests`, `apxinf-model --features cuda --lib --tests --example pi05_bench --example pi05_stage_dump --example gr00t_bench`, `apxinf-py --tests`).
5. **Audio Serving E2E (`--only audio`)**
   - `apxinf-audio-serving` Rust unit/conformance tests, binary build (`apxinf-audio-serve`), and Python HTTP/worker fault-injection suite under [integration/audio_serving/](integration/audio_serving/).

## Repository Test & Verification Layout

Two clear, non-overlapping layers replace ad-hoc test folders:

1. **Component-local tests (live next to the crate/package they test)**:
   - `crates/<crate>/src/` (`#[cfg(test)]`): white-box unit tests.
   - `crates/<crate>/tests/` (+ `fixtures/`, `pi05_reference/`): black-box public API / hardware operator integration tests.
   - `python/apxinf/tests/`: Python frontend package tests.
   - `skills/<skill>/tests/`: skill-specific helper tests.
2. **Repository-wide verification (`verification/`)**:
   - `verification/run.py`: single unified CPU runner (used both locally and by CI).
   - `verification/checks/`: static architecture & contract linters.
   - `verification/integration/`: multi-script / cross-process integration suites (`audio_serving/`, `benchmarks/`, `calibration/`, `eval/`, `serving/`).
   - `verification/fixtures/`: shared cross-language fixtures (`audio-serving/`, `checkpoint_identity/`, `decision/`).
   - `verification/golden/`: maintained golden reference dumps (`qwen3vl_reference/`).
   - `verification/tests/`: regression tests for the verification gates themselves.

## CI Workflows

Three runner-based workflows under `.github/workflows/` mirror this structure:

- `ci-cpu.yml`: Ubuntu PR/push verification (`static-and-python`, `rust-contracts` including `apxinf-py --lib`, `audio-serving`, and `pi05-reference-ratchet`).
- `ci-macos.yml`: macOS PR verification (`audio-serving`).
- `pi05-reference-gpu.yml`: manual `workflow_dispatch` on self-hosted Thor/Orin GPU runners.
