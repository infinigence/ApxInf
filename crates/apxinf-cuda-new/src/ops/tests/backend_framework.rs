//! Shared backend-framework contract, integration, and regression tests.
//!
//! Adding an L3 operator normally does not require editing this file. Extend it
//! only when the operator introduces or changes shared behavior such as keys,
//! candidate selection, alignment, caching, resources, or lifetimes.

use super::*;
use crate::{CudaBuffer, CudaContext};
use apxinf_core::{DType, Shape, Tensor};
use half::{bf16, f16};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Devices whose build includes the CUTLASS W8A8 output-major candidates
/// (`DEVICE_FEATURE_CUTLASS_SM87_W8A8` in `build_support/cuda_arch.rs`).
fn has_cutlass_w8a8(ctx: &CudaContext) -> bool {
    matches!(ctx.caps().sm, 87 | 89)
}

unsafe extern "C" {
    fn apxinf_gemm_test_hardware_fingerprint(
        uuid: *const u8,
        uuid_size: usize,
        multiprocessor_count: i32,
        total_global_memory: u64,
        memory_clock_rate: i32,
        performance: c_int,
        output: *mut c_char,
        capacity: usize,
    ) -> usize;
    fn apxinf_gemm_test_resource_prefilter(device: c_int) -> c_int;
    fn apxinf_framework_test_registry_contract(error: *mut c_char, capacity: usize) -> c_int;
    fn apxinf_framework_test_recipe_db_contract(
        directory: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn apxinf_framework_test_autotune_contract(
        graph_safe: c_int,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
}

fn run_framework_contract(name: &str, invoke: impl FnOnce(*mut c_char, usize) -> c_int) {
    let mut error = vec![0 as c_char; 4096];
    let passed = invoke(error.as_mut_ptr(), error.len());
    let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
    assert_eq!(passed, 1, "{name} failed: {detail}");
}

struct FrameworkTestDirectory(PathBuf);

impl FrameworkTestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock predates UNIX epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "apxinf-framework-recipe-contract-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir(&path)
            .unwrap_or_else(|error| panic!("create {}: {error}", path.display()));
        Self(path)
    }
}

impl Drop for FrameworkTestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn registry_requires_the_exact_identity_triple() {
    run_framework_contract("registry exact identity", |error, capacity| unsafe {
        apxinf_framework_test_registry_contract(error, capacity)
    });
}

#[test]
fn recipe_db_round_trips_updates_and_rejects_invalid_reads() {
    let directory = FrameworkTestDirectory::new();
    let path = CString::new(directory.0.to_string_lossy().as_bytes()).unwrap();
    run_framework_contract("recipe DB persistence", |error, capacity| unsafe {
        apxinf_framework_test_recipe_db_contract(path.as_ptr(), error, capacity)
    });
}

#[test]
fn autotune_filters_failures_and_times_every_valid_configuration() {
    run_framework_contract("CUDA autotune selection", |error, capacity| unsafe {
        apxinf_framework_test_autotune_contract(0, error, capacity)
    });
}

#[test]
fn graph_safe_autotune_captures_the_winner() {
    run_framework_contract("CUDA Graph-safe autotune", |error, capacity| unsafe {
        apxinf_framework_test_autotune_contract(1, error, capacity)
    });
}

#[test]
fn gemm_contract_rejects_previous_spec_version() {
    let ctx = CudaContext::new(0).unwrap();
    let activation = zeros_tensor(0, vec![1, 16], DType::BF16);
    let weight = zeros_tensor(0, vec![16, 16], DType::BF16);
    let mut output = zeros_tensor(0, vec![1, 16], DType::BF16);
    let args = GemmArgs::new(&activation, &weight, &mut output);
    let mut normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    assert_eq!(normalized.spec.version, 10);
    normalized.spec.version = 9;
    let error = match super::execution::prepare(&ctx, normalized) {
        Ok(_) => panic!("previous GEMM spec must be rejected"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("invalid GEMM Spec"), "{error}");
}

fn hardware_fingerprint(
    uuid: [u8; 16],
    sms: i32,
    memory: u64,
    memory_clock_rate: i32,
    performance: bool,
) -> String {
    let mut output = vec![0 as c_char; 512];
    let length = unsafe {
        apxinf_gemm_test_hardware_fingerprint(
            uuid.as_ptr(),
            uuid.len(),
            sms,
            memory,
            memory_clock_rate,
            if performance { 1 } else { 0 },
            output.as_mut_ptr(),
            output.len(),
        )
    };
    assert!(length < output.len());
    unsafe { CStr::from_ptr(output.as_ptr()) }
        .to_str()
        .unwrap()
        .to_owned()
}

#[test]
fn uuid_does_not_partition_persistent_tuning_cache() {
    let first = [0x11; 16];
    let second = [0xee; 16];
    assert_eq!(
        hardware_fingerprint(first, 14, 32 << 30, 1_500_000, true),
        hardware_fingerprint(second, 14, 32 << 30, 1_500_000, true),
        "equivalent GPUs with different UUIDs must share tuned recipes"
    );
    assert_eq!(
        hardware_fingerprint(first, 14, 32 << 30, 1_500_000, false),
        hardware_fingerprint(second, 14, 32 << 30, 1_500_000, false)
    );
}

#[test]
fn workspace_budget_rejects_before_provider_create() {
    assert_eq!(unsafe { apxinf_gemm_test_resource_prefilter(0) }, 1);
}

pub(super) fn tensor(device: usize, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let host: Vec<_> = values.iter().map(|value| bf16::from_f32(*value)).collect();
    let bytes = unsafe {
        std::slice::from_raw_parts(
            host.as_ptr().cast::<u8>(),
            host.len() * std::mem::size_of::<bf16>(),
        )
    };
    let buffer = CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, bytes, buffer.ptr() as usize).unwrap();
    buffer.as_tensor(Shape::new(shape), DType::BF16).unwrap()
}

pub(super) fn f16_tensor(device: usize, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let host: Vec<_> = values.iter().map(|value| f16::from_f32(*value)).collect();
    let bytes = unsafe {
        std::slice::from_raw_parts(
            host.as_ptr().cast::<u8>(),
            host.len() * std::mem::size_of::<f16>(),
        )
    };
    let buffer = CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, bytes, buffer.ptr() as usize).unwrap();
    buffer.as_tensor(Shape::new(shape), DType::F16).unwrap()
}

pub(super) fn bf16_bits_tensor(device: usize, shape: Vec<usize>, values: &[u16]) -> Tensor {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    bytes_tensor(device, shape, DType::BF16, &bytes)
}

pub(super) fn f32_tensor(device: usize, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    bytes_tensor(device, shape, DType::F32, &bytes)
}

pub(super) fn zeros_tensor(device: usize, shape: Vec<usize>, dtype: DType) -> Tensor {
    let bytes = vec![0; shape.iter().product::<usize>() * dtype.size_in_bytes()];
    let buffer = CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, &bytes, buffer.ptr() as usize).unwrap();
    buffer.as_tensor(Shape::new(shape), dtype).unwrap()
}

pub(super) fn bytes_tensor(device: usize, shape: Vec<usize>, dtype: DType, bytes: &[u8]) -> Tensor {
    assert_eq!(
        bytes.len(),
        shape.iter().product::<usize>() * dtype.size_in_bytes()
    );
    let buffer = CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, bytes, buffer.ptr() as usize).unwrap();
    buffer.as_tensor(Shape::new(shape), dtype).unwrap()
}

pub(super) fn scales(device: usize, values: &[f32]) -> Tensor {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let buffer = CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, &bytes, buffer.ptr() as usize).unwrap();
    buffer
        .as_tensor(Shape::new(vec![values.len()]), DType::F32)
        .unwrap()
}

fn prepare_test_gemm(
    ctx: &CudaContext,
    args: GemmArgs<'_>,
) -> apxinf_core::Result<std::rc::Rc<super::execution::Execution>> {
    super::execution::prepare(
        ctx,
        super::contracts::normalize(ctx, args, super::contracts::Semantic::Gemm, None)?,
    )
}

fn prepare_test_geglu(
    ctx: &CudaContext,
    args: GemmGegluArgs<'_>,
) -> apxinf_core::Result<std::rc::Rc<super::execution::Execution>> {
    super::execution::prepare(
        ctx,
        super::contracts::normalize(ctx, args.gemm, super::contracts::Semantic::GemmGeglu, None)?,
    )
}

#[test]
fn gemm_rejects_partially_overlapping_output_storage() {
    let ctx = CudaContext::new(0).unwrap();
    let backing = CudaBuffer::alloc(12, 0).unwrap();
    let a = backing
        .view(0, 8)
        .unwrap()
        .as_tensor(Shape::new(vec![2, 2]), DType::BF16)
        .unwrap();
    let b = tensor(0, vec![2, 2], &[1.0; 4]);
    let mut out = backing
        .view(4, 8)
        .unwrap()
        .as_tensor(Shape::new(vec![2, 2]), DType::BF16)
        .unwrap();

    let error = gemm(&ctx, GemmArgs::new(&a, &b, &mut out)).unwrap_err();
    assert!(error.to_string().contains("overlaps read-only A storage"));
}

#[test]
fn gemm_rejects_storage_misaligned_for_its_dtype() {
    let ctx = CudaContext::new(0).unwrap();
    let backing = CudaBuffer::alloc(9, 0).unwrap();
    let a = backing
        .view(1, 8)
        .unwrap()
        .as_tensor(Shape::new(vec![2, 2]), DType::BF16)
        .unwrap();
    let b = tensor(0, vec![2, 2], &[1.0; 4]);
    let mut out = tensor(0, vec![2, 2], &[0.0; 4]);

    let error = gemm(&ctx, GemmArgs::new(&a, &b, &mut out)).unwrap_err();
    assert!(error.to_string().contains("2-byte dtype"), "{error}");
}

#[test]
fn gpu_e2e_candidate_alignment_is_selected_and_keyed_from_actual_bindings() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (64, 64, 64);
    let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &vec![0x38; m * k]);
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &vec![0x38; k * n]);

    // Seed the in-memory Recipe cache with the naturally aligned binding class.
    let mut aligned_out = zeros_tensor(0, vec![m, n], DType::F16);
    let mut aligned_args = GemmArgs::new(&a, &b, &mut aligned_out);
    aligned_args.quantization = GemmQuantization::Fp8UnitScale;
    aligned_args.policy.allow_fallback = false;
    // Empty cache_dir disables recipe persistence; this test must observe a
    // fresh tune, not a recipe left in the default shared directory.
    aligned_args.policy.cache_dir = Some(String::new());
    let aligned =
        super::contracts::normalize(&ctx, aligned_args, super::contracts::Semantic::Gemm, None)
            .unwrap();
    assert!(aligned.spec.output_alignment >= 16);
    let aligned_instance = super::execution::prepare(&ctx, aligned).unwrap();
    eprintln!("GPU_ALIGNMENT_ALIGNED {}", aligned_instance.summary());

    // Offset by two bytes: valid for F16, but below CUTLASS's 16-byte output
    // requirement.  This must form a different Recipe key and skip CUTLASS.
    let output_bytes = m * n * DType::F16.size_in_bytes();
    let backing = CudaBuffer::alloc(output_bytes + 2, 0).unwrap();
    let mut misaligned_out = backing
        .view(2, output_bytes)
        .unwrap()
        .as_tensor(Shape::new(vec![m, n]), DType::F16)
        .unwrap();
    let mut misaligned_args = GemmArgs::new(&a, &b, &mut misaligned_out);
    misaligned_args.quantization = GemmQuantization::Fp8UnitScale;
    misaligned_args.policy.allow_fallback = false;
    misaligned_args.policy.cache_dir = Some(String::new());
    let misaligned = super::contracts::normalize(
        &ctx,
        misaligned_args,
        super::contracts::Semantic::Gemm,
        None,
    )
    .unwrap();
    assert_eq!(misaligned.spec.output_alignment, 2);
    let execution = super::execution::prepare(&ctx, misaligned).unwrap();
    let summary = execution.summary().to_owned();
    eprintln!("GPU_ALIGNMENT_MISALIGNED {summary}");
    assert!(
        summary.contains("cublasLt+custom-epilogue=skip(alignment)"),
        "{summary}"
    );
    assert!(
        summary.contains("cublasLt-native-fp8+custom-epilogue=skip(alignment)")
            || summary.contains("cublasLt-native-fp8+custom-epilogue=skip(device)"),
        "{summary}"
    );
    assert!(
        !summary.contains("source=memory"),
        "alignment key aliased: {summary}"
    );

    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert!(f16_values(&misaligned_out)
        .iter()
        .all(|&value| value == k as f32));
}

pub(super) fn values(tensor: &Tensor) -> Vec<f32> {
    // `transfers::to_cpu` synchronizes the device before the copy: the
    // operators launch on the context's non-blocking stream, and a
    // legacy-default-stream `copy_to_host` is not ordered against it, so a
    // plain readback can observe the buffer before the kernel wrote it
    // (review §7 P1; this made an l3 replay test fail ~7% of runs).
    let bytes = crate::transfers::to_cpu(tensor)
        .unwrap()
        .storage()
        .as_cpu()
        .unwrap()
        .to_vec();
    bytes
        .chunks_exact(2)
        .map(|value| bf16::from_bits(u16::from_ne_bytes([value[0], value[1]])).to_f32())
        .collect()
}

fn f16_values(tensor: &Tensor) -> Vec<f32> {
    assert_eq!(tensor.dtype(), DType::F16);
    // `transfers::to_cpu` synchronizes the device before the copy: the
    // operators launch on the context's non-blocking stream, and a
    // legacy-default-stream `copy_to_host` is not ordered against it, so a
    // plain readback can observe the buffer before the kernel wrote it
    // (review §7 P1; this made an l3 replay test fail ~7% of runs).
    let bytes = crate::transfers::to_cpu(tensor)
        .unwrap()
        .storage()
        .as_cpu()
        .unwrap()
        .to_vec();
    bytes
        .chunks_exact(2)
        .map(|value| half::f16::from_bits(u16::from_ne_bytes([value[0], value[1]])).to_f32())
        .collect()
}

fn f32_values(tensor: &Tensor) -> Vec<f32> {
    assert_eq!(tensor.dtype(), DType::F32);
    // `transfers::to_cpu` synchronizes the device before the copy: the
    // operators launch on the context's non-blocking stream, and a
    // legacy-default-stream `copy_to_host` is not ordered against it, so a
    // plain readback can observe the buffer before the kernel wrote it
    // (review §7 P1; this made an l3 replay test fail ~7% of runs).
    let bytes = crate::transfers::to_cpu(tensor)
        .unwrap()
        .storage()
        .as_cpu()
        .unwrap()
        .to_vec();
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_ne_bytes(value.try_into().unwrap()))
        .collect()
}

#[test]
fn fp8_unit_scale_f32_output_does_not_round_through_f16() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (1, 16, 16);
    // E4M3 448 is 0x7e. The dot product is finite in F32 but overflows F16.
    let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &vec![0x7e; m * k]);
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &vec![0x7e; k * n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::F32);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.policy.online_tune = false;

    gemm(&ctx, args).unwrap();

    let expected = 448.0 * 448.0 * k as f32;
    assert_eq!(expected, 3_211_264.0);
    assert!(f32_values(&out).iter().all(|&value| value == expected));
}

#[test]
fn fp8_unit_scale_bf16_output_does_not_round_through_f16() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (1, 16, 16);
    // BF16 can represent this dot product exactly, while F16 overflows it.
    let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &vec![0x7e; m * k]);
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &vec![0x7e; k * n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.policy.online_tune = true;
    args.policy.allow_fallback = false;

    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    let expected = 448.0 * 448.0 * k as f32;
    assert_eq!(expected, 3_211_264.0);
    super::execution::validate_candidates(&ctx, &normalized, &vec![expected; m * n]).unwrap();
    let execution = super::execution::prepare(&ctx, normalized).unwrap();

    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();

    assert!(values(&out).iter().all(|&value| value == expected));
}

/// Decode one OCP E4M3 code (bias 7) exactly, so the reference below is the
/// arithmetic the kernels are supposed to perform rather than an approximation
/// of it.
fn e4m3_value(code: u8) -> f32 {
    let exponent = ((code >> 3) & 0x0F) as i32;
    let mantissa = (code & 0x07) as f32;
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * (-6.0f32).exp2()
    } else {
        (1.0 + mantissa / 8.0) * ((exponent - 7) as f32).exp2()
    };
    if code & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Every FP8 candidate eligible for a BF16 projection must reproduce the
/// projection at a shape with more than one tile.
///
/// `fp8_unit_scale_bf16_output_does_not_round_through_f16` also runs
/// `validate_candidates`, but at M=1, K=16, N=16 -- one tile, one K iteration,
/// and a single output row. A mainloop or epilogue that indexes wrongly
/// across tiles passes that and fails here. The translated CUTLASS FP8 kernel
/// deliberately remains F16-only: its BF16 template is not production-safe,
/// so BF16 projections must stay on the validated vendor candidates.
#[test]
fn gpu_e2e_bf16_fp8_candidates_reproduce_a_multi_tile_projection() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (128usize, 512usize, 256usize);
    // A spread of finite E4M3 codes. Constant operands would hide an indexing
    // fault, because every element of the result would be identical.
    const CODES: [u8; 8] = [0x38, 0x3c, 0x34, 0x40, 0xb8, 0x30, 0x44, 0xbc];
    let a_codes: Vec<u8> = (0..m * k)
        .map(|i| CODES[(i * 7 + 1) % CODES.len()])
        .collect();
    let b_codes: Vec<u8> = (0..k * n)
        .map(|i| CODES[(i * 5 + 3) % CODES.len()])
        .collect();
    let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &a_codes);
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &b_codes);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);

    // The checkpoint-shaped alpha: `weight_scale * input_scale`, not unit.
    let alpha = 0.0123_f32;
    let mut expected = vec![0.0f32; m * n];
    for row in 0..m {
        for column in 0..n {
            let mut accumulator = 0.0f32;
            for index in 0..k {
                accumulator +=
                    e4m3_value(a_codes[row * k + index]) * e4m3_value(b_codes[index * n + column]);
            }
            expected[row * n + column] = accumulator * alpha;
        }
    }
    // Guard the magnitude as well as the direction: a candidate that is the
    // right shape and the wrong scale scores near-perfect cosine.
    let peak = expected.iter().fold(0.0f32, |best, v| best.max(v.abs()));
    assert!(
        peak > 0.1 && peak < 1.0e4,
        "degenerate reference peak {peak}"
    );

    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.alpha = alpha;
    args.policy.online_tune = true;
    args.policy.allow_fallback = false;
    args.policy.cache_dir = Some(String::new());
    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    super::execution::validate_candidates(&ctx, &normalized, &expected).unwrap();

    // And the candidate the tuner actually selects has to land there too.
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    let summary = execution.summary().to_owned();
    eprintln!("GPU_BF16_FP8_CANDIDATES {summary}");
    assert!(
        !summary.starts_with("cutlass-fp8 ")
            && (!summary.contains("cutlass-fp8=")
                || summary.contains("cutlass-fp8=skip(contract)")),
        "the F16-only CUTLASS candidate was admitted for BF16: {summary}"
    );
    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    let produced = values(&out);
    let mut error_energy = 0.0f64;
    let mut signal_energy = 0.0f64;
    for (got, want) in produced.iter().zip(&expected) {
        error_energy += (*got as f64 - *want as f64).powi(2);
        signal_energy += (*want as f64).powi(2);
    }
    let relative_l2 = (error_energy / signal_energy).sqrt();
    eprintln!("GPU_BF16_FP8_RELATIVE_L2 {relative_l2:.6}");
    // BF16 carries 8 mantissa bits, so a correct kernel lands near 1e-3. The
    // bound is deliberately far above that and far below any real fault.
    assert!(
        relative_l2 < 0.01,
        "winner drifted by relative L2 {relative_l2}"
    );
}

#[test]
fn gr00t_m41_fp8_down_projection_rejects_the_unvalidated_cutlass_bf16_candidate() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (41, 6144, 1536);
    let a = zeros_tensor(0, vec![m, k], DType::F8E4M3);
    let b = zeros_tensor(0, vec![k, n], DType::F8E4M3);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let cache_dir = scratch_cache_dir("gr00t-fp8-down-projection");
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.alpha = 0.0123;
    args.policy.online_tune = false;
    args.policy.allow_fallback = true;
    args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();

    assert!(
        super::execution::seed_recipe(&ctx, &normalized, 3, 1, 1, 0).is_err(),
        "the unvalidated CUTLASS BF16 recipe must not be restorable"
    );
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    assert!(
        !execution.summary().starts_with("cutlass-fp8 "),
        "unsafe candidate selected: {}",
        execution.summary()
    );
    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn cublas_survivor_runs_and_replays_after_peer_drop() {
    let ctx = CudaContext::new(0).unwrap();
    let upload = |shape: Vec<usize>, values: &[f32]| {
        let bytes: Vec<_> = values.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_ne_bytes()).collect();
        let buffer = CudaBuffer::alloc(bytes.len(), 0).unwrap();
        buffer.copy_from_host_on(&bytes, ctx.stream()).unwrap();
        buffer.as_tensor(Shape::new(shape), DType::BF16).unwrap()
    };
    let a = upload(vec![2, 3], &[1.0, 2.0, -1.0, 0.0, 3.0, 1.0]);
    let b = upload(vec![3, 2], &[1.0, 2.0, 0.0, -1.0, 2.0, 1.0]);
    let mut out = upload(vec![2, 2], &[0.0; 4]);
    let mut peer_out = upload(vec![2, 2], &[0.0; 4]);
    let prepare = |output: &mut Tensor| {
        let mut args = GemmArgs::new(&a, &b, output);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        let execution = prepare_test_gemm(&ctx, args).unwrap();
        assert!(execution.summary().starts_with("cublas+custom-epilogue "), "{}", execution.summary());
        execution
    };
    let survivor = prepare(&mut out);
    let peer = prepare(&mut peer_out);
    survivor.enqueue().unwrap();
    ctx.synchronize().unwrap();
    let graph = crate::capture(&ctx, || survivor.enqueue()).unwrap();
    peer.enqueue().unwrap();
    drop(peer);
    survivor.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), vec![-1.0, -1.0, 2.0, -2.0]);
    drop(survivor);
    let output = CudaBuffer::from_tensor(&out).unwrap();
    output.copy_from_host_on(&vec![0; output.len()], ctx.stream()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), vec![-1.0, -1.0, 2.0, -2.0]);
}

#[test]
fn gpu_e2e_autotune_times_candidates_and_checks_winner_capture() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (64, 64, 64);
    // E4M3 1.0 is 0x38.  This contract is supported by cuBLAS, cuBLASLt,
    // cuBLASLt native FP8, and the SM100-family CUTLASS implementation.
    let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &vec![0x38; m * k]);
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &vec![0x38; k * n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::F16);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.policy.online_tune = true;
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
    // Empty cache_dir disables recipe persistence; this test asserts on a
    // fresh tune summary and must not read the default shared directory.
    args.policy.cache_dir = Some(String::new());

    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    let summary = execution.summary().to_owned();
    eprintln!("GPU_E2E_CANDIDATES {summary}");
    assert!(
        summary.contains("winner-graph=capture-pass"),
        "the eager winner was not validated for CUDA Graph capture: {summary}"
    );
    assert!(
        summary.contains("=timed("),
        "no candidate was timed: {summary}"
    );

    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert!(f16_values(&out).iter().all(|&value| value == k as f32));
}

#[test]
fn gpu_e2e_graph_replay_overwrites_sentinel_and_matches_numeric_result() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (7, 19, 22);
    let a = tensor(0, vec![m, k], &vec![1.0; m * k]);
    let b = tensor(0, vec![k, n], &vec![1.0; k * n]);
    let mut out = tensor(0, vec![m, n], &vec![0.0; m * n]);
    let observed = CudaBuffer::from_tensor(&out).unwrap();
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.online_tune = false;

    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();

    let sentinel: Vec<u8> = (0..m * n)
        .flat_map(|_| bf16::from_f32(-123.0).to_bits().to_ne_bytes())
        .collect();
    observed.copy_from_host_on(&sentinel, ctx.stream()).unwrap();
    assert!(values(&out).iter().all(|&value| value == -123.0));

    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let actual = values(&out);
    assert!(
        actual.iter().all(|&value| value == k as f32),
        "captured graph replay did not overwrite the sentinel: {actual:?}"
    );
    eprintln!("GPU_E2E_GRAPH replay overwrote sentinel and matched {k}");
}

#[test]
fn bf16_gemm_numeric_recipe_and_graph() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (7, 19, 22);
    let a_values: Vec<_> = (0..m * k)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let b_values: Vec<_> = (0..k * n)
        .map(|i| ((i * 3 % 13) as f32 - 6.0) / 16.0)
        .collect();
    let a = tensor(0, vec![m, k], &a_values);
    let b = tensor(0, vec![k, n], &b_values);
    let mut out = tensor(0, vec![m, n], &vec![0.0; m * n]);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.cache_dir = Some("/tmp/apxinf-gemm-design-tests".into());
    let execution = super::execution::prepare(
        &ctx,
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap(),
    )
    .unwrap();
    eprintln!("GEMM {}", execution.summary());
    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    let actual = values(&out);
    for row in 0..m {
        for column in 0..n {
            let expected: f32 = (0..k)
                .map(|inner| a_values[row * k + inner] * b_values[inner * n + column])
                .sum();
            assert!((actual[row * n + column] - expected).abs() < 0.01);
        }
    }

    let mut cached_args = GemmArgs::new(&a, &b, &mut out);
    cached_args.policy.cache_dir = Some("/tmp/apxinf-gemm-design-tests".into());
    cached_args.policy.online_tune = false;
    cached_args.policy.allow_fallback = false;
    gemm(&ctx, cached_args).unwrap();

    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), actual);
    drop(a);
    drop(b);
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), actual);
}

fn scratch_cache_dir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "apxinf-{}-{}-{}",
        label,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A Recipe is shared by every caller whose Spec matches, and alpha is no longer
/// part of that Spec. Executing the same shape twice with different alphas
/// must therefore still scale each result independently: if alpha were cached
/// inside the Execution the second execution would silently reuse the first one.
#[test]
fn gpu_e2e_alpha_is_bound_per_execution_not_baked_into_the_recipe() {
    let cache_dir = scratch_cache_dir("gemm-alpha-binding");
    let cache = cache_dir.to_string_lossy().into_owned();
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (5, 11, 8);
    let a_values: Vec<f32> = (0..m * k)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 8.0)
        .collect();
    let b_values: Vec<f32> = (0..k * n)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) / 8.0)
        .collect();
    let a = tensor(0, vec![m, k], &a_values);
    let b = tensor(0, vec![k, n], &b_values);

    let run = |alpha: f32| {
        let mut out = tensor(0, vec![m, n], &vec![0.0; m * n]);
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.alpha = alpha;
        args.policy.cache_dir = Some(cache.clone());
        let execution = super::execution::prepare(
            &ctx,
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                .unwrap(),
        )
        .unwrap();
        let summary = execution.summary().to_owned();
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        (values(&out), summary)
    };
    let expected = |alpha: f32| -> Vec<f32> {
        let mut values = vec![0.0f32; m * n];
        for row in 0..m {
            for column in 0..n {
                values[row * n + column] = alpha
                    * (0..k)
                        .map(|inner| a_values[row * k + inner] * b_values[inner * n + column])
                        .sum::<f32>();
            }
        }
        values
    };

    let (doubled, first) = run(2.0);
    let (tripled, second) = run(3.0);
    eprintln!("GPU_E2E_ALPHA first=[{first}] second=[{second}]");
    for (index, want) in expected(2.0).into_iter().enumerate() {
        assert!(
            (doubled[index] - want).abs() < 0.02,
            "alpha=2 element {index} is {} but should be {want}",
            doubled[index]
        );
    }
    for (index, want) in expected(3.0).into_iter().enumerate() {
        assert!(
            (tripled[index] - want).abs() < 0.02,
            "alpha=3 element {index} is {} but should be {want} \
             (a shared Recipe reused the previous alpha)",
            tripled[index]
        );
    }
    assert_ne!(
        doubled, tripled,
        "alpha must change the numeric result even when the Recipe is shared"
    );
    std::fs::remove_dir_all(cache_dir).unwrap();
}

/// Only the unit/non-unit scale predicate belongs to the tuning key, so calls
/// that differ solely by alpha must land on one recipe instead of tuning once
/// per calibration scale.
#[test]
fn gpu_e2e_scale_values_do_not_fragment_the_tuning_cache() {
    let cache_dir = scratch_cache_dir("gemm-scale-fragmentation");
    let cache = cache_dir.to_string_lossy().into_owned();
    let (m, k, n) = (6, 9, 12);
    let run = |ctx: &CudaContext, alpha: f32, online_tune: bool| -> String {
        let a = tensor(0, vec![m, k], &vec![0.5; m * k]);
        let b = tensor(0, vec![k, n], &vec![0.25; k * n]);
        let mut out = tensor(0, vec![m, n], &vec![0.0; m * n]);
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.alpha = alpha;
        args.policy.cache_dir = Some(cache.clone());
        args.policy.online_tune = online_tune;
        args.policy.allow_fallback = false;
        let execution = super::execution::prepare(
            ctx,
            super::contracts::normalize(ctx, args, super::contracts::Semantic::Gemm, None).unwrap(),
        )
        .unwrap();
        execution.summary().to_owned()
    };

    let ctx = CudaContext::new(0).unwrap();
    let tuned = run(&ctx, 2.0, true);
    assert!(
        tuned.contains("source=tuned"),
        "the first call must actually tune: {tuned}"
    );
    let reused = run(&ctx, 3.0, true);
    assert!(
        reused.contains("source=memory"),
        "a different alpha must hit the same tuned Recipe: {reused}"
    );
    // A fresh runtime has no in-memory Recipe, so this proves the persisted
    // recipe is shared too and that tuning is not repeated.
    let restored = run(&CudaContext::new(0).unwrap(), 4.0, false);
    assert!(
        restored.contains("source=recipe"),
        "a different alpha must restore the persisted recipe: {restored}"
    );
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn gpu_e2e_persisted_recipe_restores_in_new_process() {
    const CHILD_CACHE: &str = "APXINF_RECIPE_RESTORE_CHILD";
    let run = |cache: String, online_tune: bool| {
        let ctx = CudaContext::new(0).unwrap();
        let a = tensor(0, vec![4, 8], &[0.5; 32]);
        let b = tensor(0, vec![8, 6], &[0.25; 48]);
        let mut out = tensor(0, vec![4, 6], &[0.0; 24]);
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.policy.cache_dir = Some(cache);
        args.policy.online_tune = online_tune;
        args.policy.allow_fallback = false;
        prepare_test_gemm(&ctx, args).unwrap().summary().to_owned()
    };

    if let Ok(cache) = std::env::var(CHILD_CACHE) {
        let restored = run(cache, false);
        assert!(
            restored.contains("source=recipe"),
            "child process did not restore the persisted Recipe: {restored}"
        );
        return;
    }

    let cache_dir = scratch_cache_dir("gemm-process-recipe");
    let cache = cache_dir.to_string_lossy().into_owned();
    let tuned = run(cache.clone(), true);
    assert!(tuned.contains("source=tuned"), "{tuned}");

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "ops::tests::framework::gpu_e2e_persisted_recipe_restores_in_new_process",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_CACHE, &cache)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "Recipe restore child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn gpu_e2e_default_cache_and_autotune_switches() {
    const CHILD_PHASE: &str = "APXINF_DEFAULT_RECIPE_CHILD";
    if let Ok(phase) = std::env::var(CHILD_PHASE) {
        let allow_tune = !matches!(
            phase.as_str(),
            "cold" | "restore" | "override-restore" | "context-restore"
        );
        let context_cache = matches!(phase.as_str(), "context-override" | "context-restore")
            .then(|| "context-recipes".to_owned());
        let has_context_cache = context_cache.is_some();
        let ctx = CudaContext::new_with_recipe_options(0, allow_tune, context_cache).unwrap();
        let default_dir = std::path::Path::new(ctx.default_cache_dir());
        if !has_context_cache {
            assert!(default_dir.starts_with("configs/tuning/nvidia"));
        } else {
            assert_eq!(default_dir, std::path::Path::new("context-recipes"));
        }
        if phase == "cold" {
            std::fs::create_dir_all(default_dir).unwrap();
            std::fs::write(default_dir.join("tactics.json"), "not a recipe database").unwrap();
        } else if phase == "restore" {
            std::fs::remove_file(default_dir.join("tactics.json")).unwrap();
        }
        let cache_dir = match phase.as_str() {
            "override" | "override-restore" => Some("explicit-recipes".to_owned()),
            "no-persistence" => Some(String::new()),
            _ => None,
        };
        let online_tune = phase != "policy-off";
        let expected = match phase.as_str() {
            "cold" | "policy-off" => "source=fallback",
            "restore" | "warm-enabled" | "override-restore" | "context-restore" => "source=recipe",
            _ => "source=tuned",
        };
        let input = tensor(0, vec![4, 8], &[0.5; 32]);
        let weight = tensor(0, vec![8, 6], &[0.25; 48]);
        let mut output = tensor(0, vec![4, 6], &[0.0; 24]);
        let mut args = GemmArgs::new(&input, &weight, &mut output);
        args.policy.cache_dir = cache_dir.clone();
        args.policy.online_tune = online_tune;
        let execution = prepare_test_gemm(&ctx, args).unwrap();
        eprintln!("{phase} GEMM: {}", execution.summary());
        assert!(
            execution.summary().contains(expected),
            "{}",
            execution.summary()
        );
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        assert!(values(&output)
            .iter()
            .all(|value| (*value - 1.0).abs() < 0.01));

        let query = tensor(0, vec![1, 4, 1, 32], &[0.5; 128]);
        let key = tensor(0, vec![1, 4, 1, 32], &[0.25; 128]);
        let value = tensor(0, vec![1, 4, 1, 32], &[0.75; 128]);
        let mut output = tensor(0, vec![1, 4, 1, 32], &[0.0; 128]);
        let mut args = AttentionArgs::new(&query, &key, &value, &mut output);
        args.policy.cache_dir = cache_dir;
        args.policy.online_tune = online_tune;
        let normalized = crate::ops::attention::contracts::normalize(&ctx, args).unwrap();
        let execution = crate::ops::attention::execution::prepare(&ctx, normalized).unwrap();
        eprintln!("{phase} Attention: {}", execution.summary());
        assert!(
            execution.summary().contains(expected),
            "{}",
            execution.summary()
        );
        execution.enqueue_for_test().unwrap();
        ctx.synchronize().unwrap();
        assert!(values(&output)
            .iter()
            .all(|value| (*value - 0.75).abs() < 0.01));
        return;
    }

    fn recipes(
        directory: &std::path::Path,
    ) -> std::collections::BTreeMap<PathBuf, (Vec<u8>, SystemTime)> {
        let mut snapshot = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                snapshot.extend(recipes(&path));
            } else if path.extension().and_then(|extension| extension.to_str()) == Some("recipe") {
                snapshot.insert(
                    path.clone(),
                    (
                        std::fs::read(&path).unwrap(),
                        std::fs::metadata(path).unwrap().modified().unwrap(),
                    ),
                );
            }
        }
        snapshot
    }

    let directory = FrameworkTestDirectory::new();
    let mut previous: std::collections::BTreeMap<PathBuf, (Vec<u8>, SystemTime)> =
        std::collections::BTreeMap::new();
    for (phase, expected_count) in [
        ("cold", 0),
        ("policy-off", 0),
        ("tune", 2),
        ("restore", 2),
        ("warm-enabled", 2),
        ("override", 4),
        ("override-restore", 4),
        ("context-override", 6),
        ("context-restore", 6),
        ("no-persistence", 6),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ops::tests::framework::gpu_e2e_default_cache_and_autotune_switches",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_PHASE, phase)
            .current_dir(&directory.0)
            .output()
            .unwrap();
        eprintln!("{}", String::from_utf8_lossy(&output.stderr));
        assert!(
            output.status.success(),
            "{phase}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let current = recipes(&directory.0);
        assert_eq!(current.len(), expected_count, "{phase}");
        for (path, content) in &previous {
            assert_eq!(
                current.get(path),
                Some(content),
                "{phase} rewrote {}",
                path.display()
            );
        }
        previous = current;
    }
}

#[test]
fn gpu_e2e_invalid_persisted_recipe_is_retuned() {
    let cache_dir = scratch_cache_dir("gemm-invalid-recipe");
    let cache = cache_dir.to_string_lossy().into_owned();
    let run = |ctx: &CudaContext| {
        let a = tensor(0, vec![4, 8], &[0.5; 32]);
        let b = tensor(0, vec![8, 6], &[0.25; 48]);
        let mut out = tensor(0, vec![4, 6], &[0.0; 24]);
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.policy.cache_dir = Some(cache.clone());
        args.policy.online_tune = true;
        args.policy.allow_fallback = false;
        prepare_test_gemm(ctx, args).unwrap().summary().to_owned()
    };

    let first = run(&CudaContext::new(0).unwrap());
    assert!(first.contains("source=tuned"), "{first}");
    for entry in std::fs::read_dir(&cache_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|value| value.to_str()) != Some("recipe") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let key = text.lines().next().unwrap();
        std::fs::write(path, format!("{key}\n999 999 999 999\n")).unwrap();
    }

    let restored = run(&CudaContext::new(0).unwrap());
    assert!(
        restored.contains("source=tuned"),
        "an invalid persisted Recipe was accepted instead of retuned: {restored}"
    );
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn captured_graph_retains_session_execution_and_tensor_storage() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    let observed = out.clone();
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || gemm(&ctx, GemmArgs::new(&a, &b, &mut out))).unwrap();

    let graph = crate::capture(&ctx, || {
        with_session(&session, || gemm(&ctx, GemmArgs::new(&a, &b, &mut out)))
    })
    .unwrap();

    drop(session);
    drop(a);
    drop(b);
    drop(out);
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&observed).iter().all(|&value| value == 3.0));
}

#[test]
fn quantization_contract_becomes_part_of_the_gemm_key() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (2, 16, 8);
    let row_scales = scales(0, &[1.0; 2]);
    let channel_scales = scales(0, &[1.0; 8]);

    let fp8_a = zeros_tensor(0, vec![m, k], DType::F8E4M3);
    let fp8_b = zeros_tensor(0, vec![k, n], DType::F8E4M3);
    let mut fp8_out = zeros_tensor(0, vec![m, n], DType::BF16);
    let fp8 = super::contracts::normalize(
        &ctx,
        GemmArgs::row_channel_quantized(&fp8_a, &row_scales, &fp8_b, &channel_scales, &mut fp8_out),
        super::contracts::Semantic::Gemm,
        None,
    )
    .unwrap();
    assert_eq!(fp8.spec.quantization, 2);
    assert_eq!(fp8.spec.accumulation_dtype, 0);

    let int8_a = zeros_tensor(0, vec![m, k], DType::I8);
    let int8_b = zeros_tensor(0, vec![k, n], DType::I8);
    let mut int8_out = zeros_tensor(0, vec![m, n], DType::BF16);
    let w8a8 = super::contracts::normalize(
        &ctx,
        GemmArgs::row_channel_quantized(
            &int8_a,
            &row_scales,
            &int8_b,
            &channel_scales,
            &mut int8_out,
        ),
        super::contracts::Semantic::Gemm,
        None,
    )
    .unwrap();
    assert_eq!(w8a8.spec.quantization, 3);
    assert_eq!(w8a8.spec.accumulation_dtype, 5);
}

#[test]
fn scaled_fp8_and_w8a8_use_the_canonical_kn_weight_contract() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (2, 16, 8);
    let row_scales = scales(0, &[0.5, 0.25]);
    let channel_scales = scales(0, &[2.0; 8]);

    // E4M3 1.0 is 0x38. Both rows therefore produce K * row * channel.
    let fp8_a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &vec![0x38; m * k]);
    let fp8_b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &vec![0x38; k * n]);
    let mut fp8_out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut fp8_args =
        GemmArgs::row_channel_quantized(&fp8_a, &row_scales, &fp8_b, &channel_scales, &mut fp8_out);
    fp8_args.policy.online_tune = false;
    gemm(&ctx, fp8_args).unwrap();
    let fp8_values = values(&fp8_out);
    assert!(fp8_values[..n].iter().all(|&value| value == 16.0));
    assert!(fp8_values[n..].iter().all(|&value| value == 8.0));

    let int8_a = bytes_tensor(0, vec![m, k], DType::I8, &vec![1; m * k]);
    let int8_b = bytes_tensor(0, vec![k, n], DType::I8, &vec![1; k * n]);
    let mut int8_out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut int8_args = GemmArgs::row_channel_quantized(
        &int8_a,
        &row_scales,
        &int8_b,
        &channel_scales,
        &mut int8_out,
    );
    int8_args.policy.online_tune = false;
    int8_args.policy.cache_dir = Some(String::new());
    let normalized =
        super::contracts::normalize(&ctx, int8_args, super::contracts::Semantic::Gemm, None)
            .unwrap();
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    assert!(execution
        .summary()
        .starts_with("cublasLt+custom-epilogue config=0 "));
    assert!(execution.summary().contains("source=fallback"));
    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    let int8_values = values(&int8_out);
    assert!(int8_values[..n].iter().all(|&value| value == 16.0));
    assert!(int8_values[n..].iter().all(|&value| value == 8.0));
}

#[test]
fn w8a8_output_major_orin_shape_uses_family_cutlass_candidate() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (41, 1536, 6144);
    let mut a_data = vec![0; m * k];
    for row in 0..m {
        a_data[row * k + (row * 37) % k] = 1;
    }
    let b_data = (0..n * k)
        .map(|index| ((3 * (index % k) + 5 * (index / k)) % 7 + 1) as u8)
        .collect::<Vec<_>>();
    let row_scale_values = (0..m)
        .map(|row| if row % 2 == 0 { 0.5 } else { 1.0 })
        .collect::<Vec<_>>();
    let channel_scale_values = (0..n)
        .map(|column| if column % 2 == 0 { 2.0 } else { 1.0 })
        .collect::<Vec<_>>();
    let a = bytes_tensor(0, vec![m, k], DType::I8, &a_data);
    let b = bytes_tensor(0, vec![n, k], DType::I8, &b_data);
    let row_scales = scales(0, &row_scale_values);
    let channel_scales = scales(0, &channel_scale_values);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out)
        .with_output_major_weight()
        .with_immutable_weight(WeightVersion::new(1));
    args.policy.online_tune = false;
    args.policy.allow_fallback = !has_cutlass_w8a8(&ctx);
    let cache_dir = scratch_cache_dir("w8a8-sm87-cutlass");
    args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());

    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    assert_eq!(normalized.spec.b_layout, 1);
    if has_cutlass_w8a8(&ctx) {
        super::execution::seed_recipe(&ctx, &normalized, 3, 8, 1, 0).unwrap();
    }
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    if has_cutlass_w8a8(&ctx) {
        assert!(execution
            .summary()
            .starts_with("cutlass-w8a8-m41-n6144-k1536-sm87 config=0 "));
        assert!(execution.summary().contains("source=recipe"));
    } else {
        assert!(execution
            .summary()
            .starts_with("cublas+custom-epilogue config=0 "));
        assert!(execution.summary().contains("source=fallback"));
    }

    execution.enqueue().unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let actual = values(&out);
    for row in 0..m {
        let input = (row * 37) % k;
        for column in 0..n {
            let expected = b_data[column * k + input] as f32
                * row_scale_values[row]
                * channel_scale_values[column];
            assert_eq!(actual[row * n + column], expected);
        }
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn w8a8_output_major_bias_shape_uses_family_cutlass_candidate() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (41, 1536, 4608);
    let mut a_data = vec![0; m * k];
    for row in 0..m {
        a_data[row * k + (row * 29) % k] = 1;
    }
    let b_data = (0..n * k)
        .map(|index| ((2 * (index % k) + 3 * (index / k)) % 5 + 1) as u8)
        .collect::<Vec<_>>();
    let a = bytes_tensor(0, vec![m, k], DType::I8, &a_data);
    let b = bytes_tensor(0, vec![n, k], DType::I8, &b_data);
    let row_scales = scales(0, &vec![1.0; m]);
    let channel_scales = scales(0, &vec![1.0; n]);
    let bias = tensor(0, vec![n], &vec![1.0; n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out)
        .with_output_major_weight()
        .with_immutable_weight(WeightVersion::new(1));
    args.policy.online_tune = false;
    args.policy.allow_fallback = !has_cutlass_w8a8(&ctx);
    let cache_dir = scratch_cache_dir("w8a8-bias-sm87-cutlass");
    args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());

    let normalized = super::contracts::normalize(
        &ctx,
        args,
        super::contracts::Semantic::GemmBias,
        Some(&bias),
    )
    .unwrap();
    if has_cutlass_w8a8(&ctx) {
        super::execution::seed_recipe(&ctx, &normalized, 3, 9, 1, 0).unwrap();
    }
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    if has_cutlass_w8a8(&ctx) {
        assert!(execution
            .summary()
            .starts_with("cutlass-w8a8-bias-m41-n4608-k1536-sm87 config=0 "));
        assert!(execution.summary().contains("source=recipe"));
    } else {
        assert!(execution
            .summary()
            .starts_with("cublas+custom-epilogue config=0 "));
        assert!(execution.summary().contains("source=fallback"));
    }

    execution.enqueue().unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let actual = values(&out);
    for row in 0..m {
        let input = (row * 29) % k;
        for column in 0..n {
            let expected = b_data[column * k + input] as f32 + 1.0;
            assert_eq!(actual[row * n + column], expected);
        }
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn w8a8_output_major_bias_gelu_shape_uses_family_cutlass_candidate() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (41, 1536, 6144);
    let mut a_data = vec![0; m * k];
    for row in 0..m {
        a_data[row * k + (row * 31) % k] = 1;
    }
    let b_data = (0..n * k)
        .map(|index| ((2 * (index % k) + 3 * (index / k)) % 5 + 1) as u8)
        .collect::<Vec<_>>();
    let a = bytes_tensor(0, vec![m, k], DType::I8, &a_data);
    let b = bytes_tensor(0, vec![n, k], DType::I8, &b_data);
    let row_scales = scales(0, &vec![1.0; m]);
    let channel_scales = scales(0, &vec![1.0; n]);
    let bias = tensor(0, vec![n], &vec![0.5; n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out)
        .with_output_major_weight()
        .with_immutable_weight(WeightVersion::new(1));
    args.policy.online_tune = false;
    args.policy.allow_fallback = !has_cutlass_w8a8(&ctx);
    let cache_dir = scratch_cache_dir("w8a8-bias-gelu-sm87-cutlass");
    args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());

    let normalized = super::contracts::normalize(
        &ctx,
        args,
        super::contracts::Semantic::GemmBiasGelu,
        Some(&bias),
    )
    .unwrap();
    if has_cutlass_w8a8(&ctx) {
        super::execution::seed_recipe(&ctx, &normalized, 3, 10, 1, 0).unwrap();
    }
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    if has_cutlass_w8a8(&ctx) {
        assert!(execution
            .summary()
            .starts_with("cutlass-w8a8-bias-gelu-m41-n6144-k1536-sm87 config=0 "));
        assert!(execution.summary().contains("source=recipe"));
    } else {
        assert!(execution
            .summary()
            .starts_with("cublas+custom-epilogue config=0 "));
        assert!(execution.summary().contains("source=fallback"));
    }

    execution.enqueue().unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let actual = values(&out);
    for row in 0..m {
        let input = (row * 31) % k;
        for column in 0..n {
            let projected = b_data[column * k + input] as f32 + 0.5;
            let expected = 0.5
                * projected
                * (1.0
                    + (0.797_884_6 * (projected + 0.044_715 * projected * projected * projected))
                        .tanh());
            let expected = bf16::from_f32(expected).to_f32();
            assert!((actual[row * n + column] - expected).abs() <= 0.03125);
        }
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn execution_session_reuses_one_native_execution_across_forward_traversals() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    super::execution::reset_execution_create_count();
    super::execution::reset_execution_sync_count();
    prepare_with_session(&session, || {
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.policy.online_tune = false;
        gemm(&ctx, args)
    })
    .unwrap();
    assert_eq!(super::execution::execution_create_count(), 1);
    assert_eq!(
        super::execution::execution_sync_count(),
        0,
        "prepare should queue work on the session stream and let the session boundary synchronize"
    );
    super::execution::reset_execution_sync_count();

    for _ in 0..2 {
        with_session(&session, || {
            let mut args = GemmArgs::new(&a, &b, &mut out);
            args.policy.online_tune = false;
            gemm(&ctx, args)
        })
        .unwrap();
    }

    // The first public L3 traversal creates provider resources and performs the
    // one explicit enqueue. Repeating it must hit the session Execution.
    assert_eq!(super::execution::execution_create_count(), 1);
    assert_eq!(super::execution::execution_sync_count(), 0);
    ctx.synchronize().unwrap();
    assert!(values(&out).iter().all(|&value| value == 3.0));
}

#[test]
fn gpu_e2e_cached_recipe_rebuilds_and_drops_provider_private_executions() {
    let ctx = CudaContext::new(0).unwrap();

    for iteration in 0..4 {
        // Every iteration uses new A/B/output allocations. The computation
        // key and Recipe stay the same, while the bound Execution must be
        // rebuilt for the new addresses.
        let a = tensor(0, vec![8, 16], &[1.0; 8 * 16]);
        let b = tensor(0, vec![16, 8], &[1.0; 16 * 8]);
        let mut out = tensor(0, vec![8, 8], &[0.0; 8 * 8]);
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.policy.online_tune = true;
        args.policy.allow_fallback = false;

        let prepared = prepare_test_gemm(&ctx, args).unwrap();
        if iteration != 0 {
            assert!(
                prepared.summary().contains("source=memory-recipe"),
                "provider Execution was not rebuilt from the cached Recipe: {}",
                prepared.summary()
            );
        }
        prepared.enqueue().unwrap();
        ctx.synchronize().unwrap();
        drop(prepared);

        assert!(values(&out).iter().all(|&value| value == 16.0));
    }
}

#[test]
fn tuning_isolated_from_user_buffers_and_replay_results() {
    let cache_dir = scratch_cache_dir("acceptance-f11-tuning-isolation");
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0, 2.0, -1.0, 0.0, 3.0, 1.0]);
    let b = tensor(0, vec![3, 2], &[1.0, 2.0, 0.0, -1.0, 2.0, 1.0]);

    let a_buffer = CudaBuffer::from_tensor(&a).unwrap();
    let b_buffer = CudaBuffer::from_tensor(&b).unwrap();
    let mut a_before = vec![0; a_buffer.len()];
    let mut b_before = vec![0; b_buffer.len()];
    a_buffer.copy_to_host(&mut a_before).unwrap();
    b_buffer.copy_to_host(&mut b_before).unwrap();

    let output_bytes = 2 * 2 * DType::BF16.size_in_bytes();
    let backing = CudaBuffer::alloc(output_bytes + 4, 0).unwrap();
    let guard_word = bf16::from_f32(-77.0).to_bits().to_ne_bytes();
    let sentinel_word = bf16::from_f32(-123.0).to_bits().to_ne_bytes();
    let mut initial = Vec::with_capacity(output_bytes + 4);
    initial.extend_from_slice(&guard_word);
    for _ in 0..4 {
        initial.extend_from_slice(&sentinel_word);
    }
    initial.extend_from_slice(&guard_word);
    backing.copy_from_host_on(&initial, ctx.stream()).unwrap();

    let mut out = backing
        .view(2, output_bytes)
        .unwrap()
        .as_tensor(Shape::new(vec![2, 2]), DType::BF16)
        .unwrap();
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
    args.policy.online_tune = true;
    args.policy.allow_fallback = false;

    // Native prepare may tune and allocate provider resources, but it must not
    // execute the serving binding or otherwise touch caller-owned buffers.
    let execution = prepare_test_gemm(&ctx, args).unwrap();

    let mut after_prepare = vec![0; initial.len()];
    backing.copy_to_host(&mut after_prepare).unwrap();
    assert_eq!(
        after_prepare, initial,
        "prepare/tuning modified user output"
    );

    let mut a_after = vec![0; a_buffer.len()];
    let mut b_after = vec![0; b_buffer.len()];
    a_buffer.copy_to_host(&mut a_after).unwrap();
    b_buffer.copy_to_host(&mut b_after).unwrap();
    assert_eq!(a_after, a_before, "tuning modified input A");
    assert_eq!(b_after, b_before, "tuning modified input B");

    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), vec![-1.0, -1.0, 2.0, -2.0]);

    let mut final_bytes = vec![0; initial.len()];
    backing.copy_to_host(&mut final_bytes).unwrap();
    assert_eq!(&final_bytes[..2], &guard_word);
    assert_eq!(&final_bytes[final_bytes.len() - 2..], &guard_word);
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn gpu_e2e_three_view_split_geglu_recipe_resources_and_replay() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    let directory = FrameworkTestDirectory::new();
    let activation = zeros_tensor(0, vec![778, 2048], DType::F8E4M3);
    let weight = zeros_tensor(0, vec![2048, 32768], DType::F8E4M3);
    let mut output = zeros_tensor(0, vec![778, 16384], DType::F8E4M3);
    let mut normalize = |workspace_limit, allow_fallback| {
        let mut args = GemmArgs::new(&activation, &weight, &mut output)
            .with_immutable_weight(WeightVersion::new(1));
        args.quantization = GemmQuantization::Fp8UnitScale;
        args.policy.online_tune = false;
        args.policy.allow_fallback = allow_fallback;
        args.policy.workspace_limit = workspace_limit;
        args.policy.cache_dir = Some(directory.0.to_string_lossy().into_owned());
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
            .unwrap()
    };
    let budget = 256 * 1024 * 1024;
    let fallback = super::execution::prepare(&ctx, normalize(budget, true)).unwrap();
    assert!(fallback.summary().contains("cublas+custom-epilogue"));
    fallback.enqueue().unwrap();
    ctx.synchronize().unwrap();
    drop(fallback);
    for configuration in 0..3 {
        let normalized = normalize(budget, false);
        super::execution::seed_recipe(&ctx, &normalized, 3, 5, 1, configuration).unwrap();
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        assert!(execution.summary().contains("cublasLt+cutlass-split-geglu"));
        execution.enqueue().unwrap();
        let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
        graph.replay().unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
    }
    let normalized = normalize(budget, false);
    assert!(super::execution::seed_recipe(&ctx, &normalized, 3, 5, 1, 24).is_err());
    let insufficient = normalize(778 * 32768 * 2 - 1, false);
    super::execution::seed_recipe(&ctx, &insufficient, 3, 5, 1, 0).unwrap();
    assert!(super::execution::prepare(&ctx, insufficient).is_err());
    let mut negative_alpha = normalize(budget, false);
    negative_alpha.bindings.alpha = -1.0;
    negative_alpha.spec.alpha_is_unit = 0;
    super::execution::seed_recipe(&ctx, &negative_alpha, 3, 5, 1, 0).unwrap();
    assert!(super::execution::prepare(&ctx, negative_alpha).is_err());
    drop(normalize);
    ctx.synchronize().unwrap();
    let host = crate::transfers::to_cpu(&output).unwrap();
    assert!(host.as_f8_e4m3().unwrap().iter().all(|value| *value == 0));
    // T21 three-view rows (M=789) are also a pinned production shape; the
    // split-GeGLU candidate accepts them. An unrelated M stays rejected.
    let activation = zeros_tensor(0, vec![789, 2048], DType::F8E4M3);
    let mut output = zeros_tensor(0, vec![789, 16384], DType::F8E4M3);
    let mut args = GemmArgs::new(&activation, &weight, &mut output);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.policy.cache_dir = Some(directory.0.to_string_lossy().into_owned());
    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
            .unwrap();
    super::execution::seed_recipe(&ctx, &normalized, 3, 5, 1, 0).unwrap();
    let activation = zeros_tensor(0, vec![800, 2048], DType::F8E4M3);
    let mut output = zeros_tensor(0, vec![800, 16384], DType::F8E4M3);
    let mut args = GemmArgs::new(&activation, &weight, &mut output);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.policy.cache_dir = Some(directory.0.to_string_lossy().into_owned());
    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
            .unwrap();
    assert!(super::execution::seed_recipe(&ctx, &normalized, 3, 5, 1, 0).is_err());
}

#[test]
fn gpu_e2e_cutlass_geglu_prepack_is_bound_to_allocation_and_version() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    let (m, k, n) = (522, 2048, 32768);
    let a = zeros_tensor(0, vec![m, k], DType::F8E4M3);
    let b = zeros_tensor(0, vec![k, n], DType::F8E4M3);
    let mut out = zeros_tensor(0, vec![m, n / 2], DType::F8E4M3);
    let cache_dir = std::env::temp_dir().join(format!(
        "apxinf-geglu-prepack-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&cache_dir).unwrap();
    let cache_dir_string = cache_dir.to_string_lossy().into_owned();

    let normalized = {
        let mut args = GemmArgs::new(&a, &b, &mut out).with_immutable_weight(WeightVersion::new(7));
        args.quantization = GemmQuantization::Fp8UnitScale;
        args.policy.online_tune = false;
        args.policy.allow_fallback = false;
        args.policy.cache_dir = Some(cache_dir_string.clone());
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
            .unwrap()
    };
    // Provider 3, implementation 2, version 2 is the FP8 CUTLASS GeGLU
    // candidate. Seeding avoids an enormous CPU-reference autotune while
    // keeping execution construction and public enqueue/capture paths real.
    super::execution::seed_recipe(&ctx, &normalized, 3, 2, 2, 0).unwrap();
    drop(normalized);

    let session = ExecutionSession::with_capacity(1, 0).unwrap();
    super::execution::reset_execution_create_count();
    let (first, same_version, changed_version) = prepare_with_session(&session, || {
        let first = {
            let mut args =
                GemmArgs::new(&a, &b, &mut out).with_immutable_weight(WeightVersion::new(7));
            args.quantization = GemmQuantization::Fp8UnitScale;
            args.policy.online_tune = false;
            args.policy.allow_fallback = false;
            args.policy.cache_dir = Some(cache_dir_string.clone());
            prepare_test_geglu(&ctx, GemmGegluArgs { gemm: args })?
        };

        let same = {
            let mut args =
                GemmArgs::new(&a, &b, &mut out).with_immutable_weight(WeightVersion::new(7));
            args.quantization = GemmQuantization::Fp8UnitScale;
            args.policy.online_tune = false;
            args.policy.allow_fallback = false;
            args.policy.cache_dir = Some(cache_dir_string.clone());
            prepare_test_geglu(&ctx, GemmGegluArgs { gemm: args })?
        };
        let changed = {
            let mut args =
                GemmArgs::new(&a, &b, &mut out).with_immutable_weight(WeightVersion::new(8));
            args.quantization = GemmQuantization::Fp8UnitScale;
            args.policy.online_tune = false;
            args.policy.allow_fallback = false;
            args.policy.cache_dir = Some(cache_dir_string.clone());
            prepare_test_geglu(&ctx, GemmGegluArgs { gemm: args })?
        };
        Ok((first, same, changed))
    })
    .unwrap();

    assert_eq!(super::execution::execution_create_count(), 2);
    assert_eq!(first.weight_prepack_count(), 1);
    assert_eq!(same_version.weight_prepack_count(), 1);
    assert_eq!(changed_version.weight_prepack_count(), 1);

    first.enqueue().unwrap();
    first.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(first.weight_prepack_count(), 1);

    let graph = crate::capture(&ctx, || first.enqueue()).unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(first.weight_prepack_count(), 1);

    drop((graph, first, same_version, changed_version));
    drop(session);

    // Without the explicit immutability/version contract, each launch must
    // conservatively repack because the caller may have changed B in place.
    // That different steady-state cost must use a separate Recipe key.
    let mutable_miss = {
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.quantization = GemmQuantization::Fp8UnitScale;
        args.policy.online_tune = false;
        args.policy.allow_fallback = false;
        args.policy.cache_dir = Some(cache_dir_string.clone());
        let normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
                .unwrap();
        match super::execution::prepare(&ctx, normalized) {
            Ok(_) => panic!("mutable weights reused an immutable-weight Recipe"),
            Err(error) => error,
        }
    };
    assert!(mutable_miss.to_string().contains("recipe miss"));

    let mutable_normalized = {
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.quantization = GemmQuantization::Fp8UnitScale;
        args.policy.online_tune = false;
        args.policy.allow_fallback = false;
        args.policy.cache_dir = Some(cache_dir_string.clone());
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
            .unwrap()
    };
    super::execution::seed_recipe(&ctx, &mutable_normalized, 3, 2, 2, 0).unwrap();
    drop(mutable_normalized);

    let mut mutable_args = GemmArgs::new(&a, &b, &mut out);
    mutable_args.quantization = GemmQuantization::Fp8UnitScale;
    mutable_args.policy.online_tune = false;
    mutable_args.policy.allow_fallback = false;
    mutable_args.policy.cache_dir = Some(cache_dir_string);
    let mutable = prepare_test_geglu(&ctx, GemmGegluArgs { gemm: mutable_args }).unwrap();
    assert_eq!(mutable.weight_prepack_count(), 0);
    mutable.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(mutable.weight_prepack_count(), 1);

    drop(mutable);
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn exact_gelu_recipes_resources_and_all_configuration_graphs() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    let cache_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../devlocal/cosmos-under-200ms/operator-tests")
        .join(format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&cache_dir).unwrap();
    let mut av = vec![0.; 1764 * 2048];
    let mut bv = vec![0.; 2048 * 8192];
    for i in 0..1764 {
        av[i * 2048] = (i % 5) as f32 - 2.;
    }
    for j in 0..8192 {
        bv[j] = (j % 5) as f32 / 4. - 0.5;
    }
    let a = tensor(0, vec![1764, 2048], &av);
    let b = tensor(0, vec![2048, 8192], &bv);
    let mut out = zeros_tensor(0, vec![1764, 8192], DType::BF16);
    let observed = out.clone();
    let mut normalize = |ctx: &CudaContext, tune, fallback, budget| {
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
        args.policy.online_tune = tune;
        args.policy.allow_fallback = fallback;
        args.policy.workspace_limit = budget;
        super::contracts::normalize(ctx, args, super::contracts::Semantic::GemmGeluExact, None)
            .unwrap()
    };
    let budget = 256 * 1024 * 1024;
    assert!(super::execution::prepare(&ctx, normalize(&ctx, false, false, budget)).is_err());
    let tuned = super::execution::prepare(&ctx, normalize(&ctx, true, false, budget)).unwrap();
    assert!(tuned.summary().contains("source=tuned"));
    drop(tuned);
    let ctx = CudaContext::new(0).unwrap();
    let hit = super::execution::prepare(&ctx, normalize(&ctx, false, false, budget)).unwrap();
    assert!(hit.summary().contains("source=recipe"));
    drop(hit);
    let mut expected = None;
    for (implementation, name, workspace) in [
        (11, "cutlass-bf16-staged-exact-gelu", 0),
        (12, "cutlass-bf16-staged-exact-gelu-lut", 131072),
    ] {
        for config in 0..6 {
            let ctx = CudaContext::new(0).unwrap();
            let normalized = normalize(&ctx, false, false, workspace);
            super::execution::seed_recipe(&ctx, &normalized, 3, implementation, 1, config).unwrap();
            let execution = super::execution::prepare(&ctx, normalized).unwrap();
            assert!(execution
                .summary()
                .contains(&format!("{name} config={config} ")));
            assert!(execution
                .summary()
                .contains(&format!("workspace={workspace}")));
            execution.enqueue().unwrap();
            let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
            drop(execution);
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            let actual: Vec<_> = values(&observed).into_iter().map(f32::to_bits).collect();
            if let Some(reference) = &expected {
                assert_eq!(&actual, reference);
            } else {
                expected = Some(actual);
            }
        }
        let invalid = normalize(&ctx, false, false, budget);
        assert!(super::execution::seed_recipe(&ctx, &invalid, 3, implementation, 1, 6).is_err());
    }
    let under_budget = normalize(&ctx, false, false, 131071);
    super::execution::seed_recipe(&ctx, &under_budget, 3, 12, 1, 0).unwrap();
    assert!(super::execution::prepare(&ctx, under_budget).is_err());
    let zero_workspace = normalize(&ctx, false, false, 0);
    super::execution::seed_recipe(&ctx, &zero_workspace, 3, 11, 1, 4).unwrap();
    let zero = super::execution::prepare(&ctx, zero_workspace).unwrap();
    assert!(zero.summary().contains("workspace=0"));
    zero.enqueue().unwrap();
    ctx.synchronize().unwrap();
    drop(zero);
    for entry in std::fs::read_dir(&cache_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|x| x.to_str()) == Some("recipe") {
            std::fs::write(path, "corrupt recipe\n").unwrap();
        }
    }
    let fresh = CudaContext::new(0).unwrap();
    assert!(super::execution::prepare(&fresh, normalize(&fresh, false, false, budget)).is_err());
    let retuned =
        super::execution::prepare(&fresh, normalize(&fresh, true, false, budget)).unwrap();
    assert!(retuned.summary().contains("source=tuned"));
    drop(normalize);
    retuned.enqueue().unwrap();
    fresh.synchronize().unwrap();
    assert_eq!(
        values(&out)
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        expected.unwrap()
    );
    drop(retuned);
    // Unlike GEGLU's prepared packed weights, exact GELU binds B directly.
    // Check all three TMA pointer requirements against actual tensor views.
    for operand in 0..3 {
        let shape = match operand {
            0 => vec![1764, 2048],
            1 => vec![2048, 8192],
            _ => vec![1764, 8192],
        };
        let bytes = shape.iter().product::<usize>() * 2;
        let bad = CudaBuffer::alloc(bytes + 2, 0)
            .unwrap()
            .view(2, bytes)
            .unwrap()
            .as_tensor(Shape::new(shape), DType::BF16)
            .unwrap();
        for implementation in [11, 12] {
            let ctx = CudaContext::new(0).unwrap();
            let aa = if operand == 0 { &bad } else { &a };
            let bb = if operand == 1 { &bad } else { &b };
            let mut dd = if operand == 2 {
                bad.clone()
            } else {
                out.clone()
            };
            let mut args = GemmArgs::new(aa, bb, &mut dd);
            args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
            args.policy.online_tune = false;
            args.policy.allow_fallback = false;
            let normalized = super::contracts::normalize(
                &ctx,
                args,
                super::contracts::Semantic::GemmGeluExact,
                None,
            )
            .unwrap();
            super::execution::seed_recipe(&ctx, &normalized, 3, implementation, 1, 0).unwrap();
            assert!(super::execution::prepare(&ctx, normalized).is_err());
        }
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn wide_attention_recipe_resources_and_configurations() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../devlocal/cosmos-under-200ms/operator-tests")
        .join(format!(
            "wide-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&directory).unwrap();
    let q = zeros_tensor(0, vec![4, 129, 1, 384], DType::BF16);
    let k = zeros_tensor(0, vec![4, 131, 1, 384], DType::BF16);
    let v = tensor(0, vec![4, 131, 1, 384], &vec![1.; 4 * 131 * 384]);
    let mut out = zeros_tensor(0, vec![4, 129, 1, 384], DType::BF16);
    let observed = out.clone();
    let budget = 256 * 1024 * 1024;
    let mut normalize = |ctx: &CudaContext, tune, fallback, workspace| {
        let mut args = AttentionArgs::new(&q, &k, &v, &mut out);
        args.policy.online_tune = tune;
        args.policy.allow_fallback = fallback;
        args.policy.workspace_limit = workspace;
        args.policy.cache_dir = Some(directory.to_string_lossy().into_owned());
        super::attention_contracts::normalize(ctx, args).unwrap()
    };
    assert!(
        super::attention_execution::prepare(&ctx, normalize(&ctx, false, false, budget)).is_err()
    );
    let tuned =
        super::attention_execution::prepare(&ctx, normalize(&ctx, true, true, budget)).unwrap();
    assert!(tuned.summary().contains("source=tuned"));
    drop(tuned);
    let path = std::fs::read_dir(&directory)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("recipe"))
        .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let key = text.lines().next().unwrap();
    assert!(key.contains("|cublas="));
    for configuration in 0..2 {
        std::fs::write(&path, format!("{key}\n5 2 1 {configuration}\n")).unwrap();
        let fresh = CudaContext::new(0).unwrap();
        let execution =
            super::attention_execution::prepare(&fresh, normalize(&fresh, false, false, budget))
                .unwrap();
        assert!(execution.summary().contains(&format!(
            "cublas-bf16-wide-f32-probabilities-sm110 config={configuration} "
        )));
        assert!(execution.summary().contains("source=recipe"));
        execution.enqueue_for_test().unwrap();
        let graph = crate::capture(&fresh, || execution.enqueue_for_test()).unwrap();
        graph.replay().unwrap();
        fresh.synchronize().unwrap();
        assert!(values(&observed).iter().all(|&x| x == 1.));
        // Every configuration rereads mutable V rather than a prepared constant.
        let replacement = tensor(0, vec![4, 131, 1, 384], &vec![2.; 4 * 131 * 384]);
        crate::transfers::copy_cuda_to_cuda(&fresh, &replacement, &v).unwrap();
        graph.replay().unwrap();
        fresh.synchronize().unwrap();
        assert!(values(&observed).iter().all(|&x| x == 2.));
        let restore = tensor(0, vec![4, 131, 1, 384], &vec![1.; 4 * 131 * 384]);
        crate::transfers::copy_cuda_to_cuda(&fresh, &restore, &v).unwrap();
        fresh.synchronize().unwrap();
    }
    let fresh = CudaContext::new(0).unwrap();
    let limited = super::attention_execution::prepare(
        &fresh,
        normalize(&fresh, true, true, 4 * 129 * 131 * 4),
    )
    .unwrap();
    assert!(limited.summary().contains("custom-attention-fallback"));
    drop(limited);
    std::fs::write(&path, "corrupt recipe\n").unwrap();
    let fresh = CudaContext::new(0).unwrap();
    assert!(
        super::attention_execution::prepare(&fresh, normalize(&fresh, false, false, budget))
            .is_err()
    );
    let retuned =
        super::attention_execution::prepare(&fresh, normalize(&fresh, true, true, budget)).unwrap();
    assert!(retuned.summary().contains("source=tuned"));
    retuned.enqueue_for_test().unwrap();
    fresh.synchronize().unwrap();
    drop(normalize);
    assert!(values(&out).iter().all(|&x| x == 1.));
}

#[test]
fn bf16_plain_gemm_custom_option_recipe_resource_and_lifetime() {
    bf16_plain_gemm_recipe_resource_and_lifetime(51);
}

#[test]
fn bf16_plain_gemm_explicit_tile_recipe_resource_and_lifetime() {
    bf16_plain_gemm_recipe_resource_and_lifetime(73);
}

fn bf16_plain_gemm_recipe_resource_and_lifetime(configuration: i32) {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    let cache_dir = scratch_cache_dir(&format!("bf16-lt-config-{configuration}"));
    let a = tensor(0, vec![1764, 8192], &vec![0.125; 1764 * 8192]);
    let b = tensor(0, vec![8192, 2048], &vec![0.0625; 8192 * 2048]);
    let mut out = zeros_tensor(0, vec![1764, 2048], DType::BF16);
    let normalize = |out: &mut Tensor, budget| {
        let mut args = GemmArgs::new(&a, &b, out);
        args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
        args.policy.online_tune = false;
        args.policy.allow_fallback = false;
        args.policy.graph_safe = true;
        args.policy.workspace_limit = budget;
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap()
    };
    // Thor supports both heuristic-rank5/custom3 (51) and explicit
    // 128x224/custom1 (73) with zero workspace; restore each exactly.
    let spec = normalize(&mut out, 0);
    assert!(super::execution::seed_recipe(&ctx, &spec, 2, 1, 1, 80).is_err());
    super::execution::seed_recipe(&ctx, &spec, 2, 1, 1, configuration).unwrap();
    let execution = super::execution::prepare(&ctx, spec).unwrap();
    assert!(execution
        .summary()
        .contains(&format!("config={configuration} ")));
    assert!(execution.summary().contains("source=recipe"));
    assert!(execution.summary().contains("workspace=0"));
    execution.enqueue().unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&out).iter().all(|&x| x == 64.0));
    let mut fp32_out = zeros_tensor(0, vec![1764, 2048], DType::F32);
    let unsupported = normalize(&mut fp32_out, 256 * 1024 * 1024);
    assert!(super::execution::seed_recipe(&ctx, &unsupported, 2, 1, 1, configuration).is_err());
    let unaligned_buffer = CudaBuffer::alloc(out.size_in_bytes() + 2, 0)
        .unwrap()
        .view(2, out.size_in_bytes())
        .unwrap();
    let mut unaligned = unaligned_buffer
        .as_tensor(Shape::new(vec![1764, 2048]), DType::BF16)
        .unwrap();
    let rejected = normalize(&mut unaligned, 0);
    super::execution::seed_recipe(&ctx, &rejected, 2, 1, 1, configuration).unwrap();
    assert!(super::execution::prepare(&ctx, rejected).is_err());
    drop(normalize);
    let changed: Vec<u8> = (0..1764 * 8192)
        .flat_map(|_| bf16::from_f32(0.0625).to_bits().to_ne_bytes())
        .collect();
    CudaBuffer::from_tensor(&a)
        .unwrap()
        .copy_from_host_on(&changed, ctx.stream())
        .unwrap();
    drop(execution);
    drop(a);
    drop(b);
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&out).iter().all(|&x| x == 32.0));
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn persistent_attention_zero_workspace_recipe_and_retained_graph() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    for nk in [512, 1764] {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../devlocal/cosmos-under-200ms/operator-tests")
            .join(format!(
                "persistent-{}-{nk}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&directory).unwrap();
        let q = zeros_tensor(0, vec![1, 1764, 16, 128], DType::BF16);
        let k = zeros_tensor(0, vec![1, nk, 16, 128], DType::BF16);
        let v = tensor(0, vec![1, nk, 16, 128], &vec![1.; nk * 2048]);
        let mut out = zeros_tensor(0, vec![1, 1764, 16, 128], DType::BF16);
        let observed = out.clone();
        let normalize = |ctx: &CudaContext, out: &mut Tensor, tune| {
            let mut args = AttentionArgs::new(&q, &k, &v, out);
            args.scale = 0.125;
            args.policy.online_tune = tune;
            args.policy.allow_fallback = false;
            args.policy.graph_safe = true;
            args.policy.workspace_limit = 0;
            args.policy.cache_dir = Some(directory.to_string_lossy().into_owned());
            super::attention_contracts::normalize(ctx, args).unwrap()
        };
        drop(super::attention_execution::prepare(&ctx, normalize(&ctx, &mut out, true)).unwrap());
        let path = std::fs::read_dir(&directory)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("recipe"))
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let key = text.lines().next().unwrap();
        // Invalid persisted configurations must not silently select this kernel.
        std::fs::write(&path, format!("{key}\n3 2 1 1\n")).unwrap();
        let invalid = CudaContext::new(0).unwrap();
        assert!(super::attention_execution::prepare(
            &invalid, normalize(&invalid, &mut out, false)).is_err());
        // Exercise this exact candidate even if another candidate won tuning.
        std::fs::write(&path, format!("{key}\n3 2 1 0\n")).unwrap();
        let fresh = CudaContext::new(0).unwrap();
        let session = ExecutionSession::with_capacity(4096, 0).unwrap();
        let execution = prepare_with_session(&session, || {
            super::attention_execution::prepare(&fresh, normalize(&fresh, &mut out, false))
        })
        .unwrap();
        assert!(
            execution
                .summary()
                .contains("cutlass-fmha-persistent-sm100 config=0 ")
        );
        assert!(execution.summary().contains("workspace=0"));
        assert!(execution.summary().contains("source=recipe"));
        let graph = crate::capture(&fresh, || {
            with_session(&session, || {
                super::attention_execution::execute(&fresh, normalize(&fresh, &mut out, false))
            })
        })
        .unwrap();
        graph.replay().unwrap();
        fresh.synchronize().unwrap();
        assert!(values(&observed).iter().all(|&x| x == 1.));
        let replacement = tensor(0, vec![1, nk, 16, 128], &vec![2.; nk * 2048]);
        crate::transfers::copy_cuda_to_cuda(&fresh, &replacement, &v).unwrap();
        fresh.synchronize().unwrap();
        drop(normalize);
        drop(execution);
        drop(session);
        drop(q);
        drop(k);
        drop(v);
        drop(out);
        drop(replacement);
        graph.replay().unwrap();
        fresh.synchronize().unwrap();
        assert!(values(&observed).iter().all(|&x| x == 2.));
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn gpu_repacked_weight_rejects_independent_state_and_canonical_alias() {
    let ctx = CudaContext::new(0).unwrap();
    let b = zeros_tensor(0, vec![16, 16], DType::BF16);
    let alias = b.clone();
    let state = crate::ops::RepackedWeight::new(&b).unwrap();
    assert!(crate::ops::RepackedWeight::new(&alias).is_err());
    let shared = state.clone();
    assert!(std::sync::Arc::ptr_eq(&state.state, &shared.state));
    let view = CudaBuffer::from_tensor(&b)
        .unwrap()
        .view(32, 256)
        .unwrap()
        .as_tensor(Shape::new(vec![8, 16]), DType::BF16)
        .unwrap();
    assert!(crate::ops::RepackedWeight::new(&view).is_err());
    let independent = zeros_tensor(0, vec![16, 16], DType::BF16);
    assert!(crate::ops::RepackedWeight::new(&independent).is_ok());
    // Even after the public state is dropped, aliases must not become canonical.
    drop(state);
    drop(shared);
    for (k, binding) in [(16, &alias), (8, &view)] {
        let a = zeros_tensor(0, vec![1, k], DType::BF16);
        let mut out = zeros_tensor(0, vec![1, 16], DType::BF16);
        let normalized = super::contracts::normalize(
            &ctx,
            GemmArgs::new(&a, binding, &mut out),
            super::contracts::Semantic::Gemm,
            None,
        )
        .unwrap();
        let error = super::execution::prepare(&ctx, normalized)
            .err()
            .expect("canonical alias must fail");
        assert!(error.to_string().contains("layout state"), "{error}");
    }
}

#[test]
fn gpu_repacked_registration_does_not_retain_allocation() {
    let _ctx = CudaContext::new(0).unwrap();
    let b = zeros_tensor(0, vec![16, 16], DType::BF16);
    let buffer = CudaBuffer::from_tensor(&b).unwrap();
    let owner = std::sync::Arc::downgrade(buffer.allocation_owner());
    let state = crate::ops::RepackedWeight::new(&b).unwrap();
    drop(buffer);
    drop(b);
    assert!(owner.upgrade().is_some());
    drop(state);
    assert!(
        owner.upgrade().is_none(),
        "registry must not retain GPU memory"
    );
    // A new allocation (including an address reused by CUDA) can be adopted.
    let next = zeros_tensor(0, vec![16, 16], DType::BF16);
    assert!(crate::ops::RepackedWeight::new(&next).is_ok());
}

#[test]
fn gpu_canonical_weight_does_not_opt_into_inplace_packing() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 87 {
        return;
    }
    let (m, k, n) = (8, 256, 128);
    let a = bytes_tensor(0, vec![m, k], DType::I8, &vec![1; m * k]);
    let source = (0..k * n).map(|i| (i % 7) as u8).collect::<Vec<_>>();
    let b = bytes_tensor(0, vec![k, n], DType::I8, &source);
    let rows = scales(0, &vec![1.0; m]);
    let channels = scales(0, &vec![1.0; n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let cache = scratch_cache_dir("canonical-weight");
    let mut args = GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut out)
        .with_immutable_weight(WeightVersion::new(7));
    args.policy.online_tune = false;
    args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
    let normalized =
        super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap();
    // An immutable Tensor is still canonical; only RepackedWeight permits mutation.
    assert!(super::execution::seed_recipe(&ctx, &normalized, 3, 6, 1, 0).is_err());
    let execution = super::execution::prepare(&ctx, normalized).unwrap();
    execution.enqueue().unwrap();
    ctx.synchronize().unwrap();
    let mut actual = vec![0; source.len()];
    CudaBuffer::from_tensor(&b)
        .unwrap()
        .copy_to_host(&mut actual)
        .unwrap();
    assert_eq!(actual, source);
    for (i, value) in values(&out).into_iter().enumerate() {
        let expected = (0..k)
            .map(|row| source[row * n + i % n] as f32)
            .sum::<f32>();
        assert_eq!(value, bf16::from_f32(expected).to_f32());
    }
    std::fs::remove_dir_all(cache).unwrap();
}

#[test]
fn gpu_fixed_weight_keeps_choice_after_canonical_commit() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (10, 1024, 2560);
    let b = zeros_tensor(0, vec![k, n], DType::BF16);
    let weight = RepackedWeight::new(&b).unwrap();
    let cache = scratch_cache_dir("fixed-weight-choice");
    // Distinct live IO allocations force two native executions for one weight.
    let inputs = [
        zeros_tensor(0, vec![m, k], DType::BF16),
        zeros_tensor(0, vec![m, k], DType::BF16),
    ];
    for (step, a) in inputs.iter().enumerate() {
        let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
        let mut args = GemmArgs::new(a, &b, &mut out).with_repacked_weight(&weight);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
        let mut normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                .unwrap();
        normalized.spec.b_layout = weight.state.lock().unwrap().layout;
        // Before canonical commit the request uses layout=0. Afterwards it
        // uses layout=4, but that must not discard the already selected tactic.
        let provider = if step == 0 { 2 } else { 1 };
        super::execution::seed_recipe(&ctx, &normalized, provider, 1, 1, 0).unwrap();
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        assert!(
            execution
                .summary()
                .starts_with("cublasLt+custom-epilogue config=0 "),
            "new IO must preserve the weight's first choice, got {}",
            execution.summary(),
        );
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(weight.state.lock().unwrap().layout, 4);
    }
    std::fs::remove_dir_all(cache).unwrap();
}

#[test]
fn gpu_w8a8_load_fixes_layout_before_prepare() {
    let ctx = CudaContext::new(0).unwrap();
    for (k, n) in [(64, 128), (63, 127)] {
        let source = (0..k * n)
            .map(|i| ((i / n + 3 * (i % n)) % 13) as i8 - 6)
            .collect::<Vec<_>>();
        let host = Tensor::from_i8(vec![k, n], &source).unwrap();
        let (b, layout) = RepackedWeight::upload_row_channel(&ctx, &host).unwrap();
        let physical_layout = layout.state.lock().unwrap().layout;
        assert_eq!(
            physical_layout,
            if has_cutlass_w8a8(&ctx) && k % 16 == 0 && n % 8 == 0 {
                1
            } else {
                4
            }
        );
        let mut initial = vec![0; source.len()];
        CudaBuffer::from_tensor(&b)
            .unwrap()
            .copy_to_host(&mut initial)
            .unwrap();
        for row in 0..k {
            for col in 0..n {
                let offset = if physical_layout == 1 {
                    col * k + row
                } else {
                    row * n + col
                };
                assert_eq!(initial[offset], source[row * n + col] as u8);
            }
        }
        let channels = scales(0, &vec![1.0; n]);
        let cache = scratch_cache_dir("w8a8-load-layout");
        for m in [1, 8, 17] {
            let mut input = vec![0; m * k];
            for row in 0..m {
                input[row * k + row % k] = 1;
            }
            let a = bytes_tensor(0, vec![m, k], DType::I8, &input);
            let rows = scales(0, &vec![1.0; m]);
            // Exercise both the native NK implementation and vendor fallback.
            for native in [false, true] {
                if native && physical_layout != 1 {
                    continue;
                }
                // A RepackedWeight keeps the first choice it made for a spec, so
                // each pass needs its own weight or the seeded recipe is ignored.
                let (b, layout) = RepackedWeight::upload_row_channel(&ctx, &host).unwrap();
                let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
                let mut args = GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut out)
                    .with_repacked_weight(&layout);
                args.policy.online_tune = false;
                args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
                let mut normalized =
                    super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                        .unwrap();
                normalized.spec.b_layout = physical_layout;
                if native {
                    super::execution::seed_recipe(&ctx, &normalized, 3, 6, 1, 0).unwrap();
                }
                let execution = super::execution::prepare(&ctx, normalized).unwrap();
                if native {
                    assert!(
                        execution
                            .summary()
                            .starts_with("cutlass-w8a8-sm87 config=0 "),
                        "m={m} k={k} n={n} layout={physical_layout}: got {}",
                        execution.summary()
                    );
                }
                execution.enqueue().unwrap();
                ctx.synchronize().unwrap();
                for (i, value) in values(&out).into_iter().enumerate() {
                    assert_eq!(value, source[(i / n) % k * n + i % n] as f32);
                }
                assert_eq!(layout.state.lock().unwrap().layout, physical_layout);
                let mut after = vec![0; initial.len()];
                CudaBuffer::from_tensor(&b)
                    .unwrap()
                    .copy_to_host(&mut after)
                    .unwrap();
                assert_eq!(
                    after, initial,
                    "prepare must not transform loaded W8A8 weights"
                );
            }
        }
        std::fs::remove_dir_all(cache).unwrap();
    }
}

#[test]
fn gpu_w8a8_output_major_large_m_matches_integer_reference() {
    // Large-M row/channel W8A8 through the model upload path. The Orin tests
    // above only reach the M<=64 tiles, so this pins the 128x128x64 branch and
    // the model-upload layout choice on every device that compiles the kernel.
    let ctx = CudaContext::new(0).unwrap();
    if !has_cutlass_w8a8(&ctx) {
        eprintln!("CUTLASS W8A8 is not compiled for this device");
        return;
    }
    // (m, k, n): a wide-N/mid-K, a narrow-N/large-K and an unaligned-M case.
    for (m, k, n) in [(320, 1344, 2688), (257, 3584, 1344), (1280, 5376, 1024)] {
        let mut state = 0x2545_f491u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8 as i8
        };
        let weight: Vec<i8> = (0..k * n).map(|_| next()).collect();
        let activation: Vec<i8> = (0..m * k).map(|_| next()).collect();
        let row_scale: Vec<f32> = (0..m).map(|r| 0.001 * (1 + r % 7) as f32).collect();
        let channel_scale: Vec<f32> = (0..n).map(|c| 0.002 * (1 + c % 5) as f32).collect();

        let host = Tensor::from_i8(vec![k, n], &weight).unwrap();
        let (b, layout) = RepackedWeight::upload_row_channel(&ctx, &host).unwrap();
        assert_eq!(
            layout.state.lock().unwrap().layout,
            1,
            "model upload must commit the output-major layout"
        );
        let a = bytes_tensor(
            0,
            vec![m, k],
            DType::I8,
            &activation.iter().map(|v| *v as u8).collect::<Vec<_>>(),
        );
        let rows = scales(0, &row_scale);
        let channels = scales(0, &channel_scale);
        let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
        let cache = scratch_cache_dir("w8a8-large-m");
        let mut args = GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut out)
            .with_repacked_weight(&layout);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
        let mut normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                .unwrap();
        normalized.spec.b_layout = 1;
        // Candidate 6 is the generic output-major CUTLASS kernel (its M-dependent
        // tile choice lives inside it); seed it so the test never depends on
        // which candidate the untuned fallback prefers.
        super::execution::seed_recipe(&ctx, &normalized, 3, 6, 1, 0).unwrap();
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        assert!(
            execution
                .summary()
                .starts_with("cutlass-w8a8-sm87 config=0 "),
            "got {}",
            execution.summary()
        );
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        let actual = values(&out);
        // Integer accumulation is exact, so the only rounding is the final
        // scale product and the BF16 store.
        let mut checked = 0usize;
        for row in (0..m).filter(|r| *r < 8 || r % 61 == 0 || *r + 3 >= m) {
            for col in (0..n).filter(|c| *c < 8 || c % 97 == 0 || *c + 3 >= n) {
                let mut acc = 0i64;
                for kk in 0..k {
                    acc += activation[row * k + kk] as i64 * weight[kk * n + col] as i64;
                }
                let expected = bf16::from_f32(acc as f32 * row_scale[row] * channel_scale[col]);
                assert_eq!(
                    actual[row * n + col],
                    expected.to_f32(),
                    "m={m} k={k} n={n} row={row} col={col}"
                );
                checked += 1;
            }
        }
        assert!(checked > 100);
        let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(values(&out), actual, "graph replay must match eager");
        std::fs::remove_dir_all(cache).unwrap();
    }
}

#[test]
fn gpu_w8a8_output_major_upload_matches_integer_reference_without_host_transpose() {
    // A checkpoint-native [N, K] matrix must give the same product as the canonical
    // [K, N] upload, on devices with an output-major candidate (layout 1, bytes uploaded
    // as they are) and on devices without one (host transpose to canonical layout 4).
    let ctx = CudaContext::new(0).unwrap();
    for (m, k, n) in [(24, 512, 384), (5, 256, 128), (9, 272, 136)] {
        let mut state = 0x9e37_79b9u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8 as i8
        };
        let weight_nk: Vec<i8> = (0..n * k).map(|_| next()).collect();
        let activation: Vec<i8> = (0..m * k).map(|_| next()).collect();
        // Powers of two keep acc * row * channel exact in FP32 in any multiplication order,
        // so the only rounding left is the single BF16 store and the comparison can be exact.
        let row_scale: Vec<f32> = (0..m).map(|r| [0.0625, 0.03125, 0.015625][r % 3]).collect();
        let channel_scale: Vec<f32> = (0..n).map(|c| [0.125, 0.0625, 0.25, 0.5][c % 4]).collect();
        let bytes: Vec<u8> = weight_nk.iter().map(|v| *v as u8).collect();

        let (b, layout) =
            RepackedWeight::upload_row_channel_output_major(&ctx, &bytes, n, k).unwrap();
        assert_eq!(
            b.shape().dims(),
            [k, n],
            "logical shape is [K, N] for every consumer"
        );
        let physical = layout.state.lock().unwrap().layout;
        let expected_layout = if has_cutlass_w8a8(&ctx) && k % 16 == 0 && n % 8 == 0 {
            1
        } else {
            4
        };
        assert_eq!(physical, expected_layout, "m={m} k={k} n={n}");
        let mut stored = vec![0u8; bytes.len()];
        CudaBuffer::from_tensor(&b)
            .unwrap()
            .copy_to_host(&mut stored)
            .unwrap();
        if physical == 1 {
            assert_eq!(
                stored, bytes,
                "output-major bytes must be uploaded unchanged"
            );
        }

        let a = bytes_tensor(0, vec![m, k], DType::I8, &activation.iter().map(|v| *v as u8).collect::<Vec<_>>());
        let rows = scales(0, &row_scale);
        let channels = scales(0, &channel_scale);
        let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
        let cache = scratch_cache_dir("w8a8-nk-upload");
        let mut args = GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut out)
            .with_repacked_weight(&layout);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
        let normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                .unwrap();
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        let actual = values(&out);
        for row in 0..m {
            for col in 0..n {
                let acc: i64 = (0..k)
                    .map(|kk| activation[row * k + kk] as i64 * weight_nk[col * k + kk] as i64)
                    .sum();
                let expected = bf16::from_f32(acc as f32 * row_scale[row] * channel_scale[col]);
                assert_eq!(
                    actual[row * n + col],
                    expected.to_f32(),
                    "m={m} row={row} col={col}"
                );
            }
        }
        std::fs::remove_dir_all(cache).unwrap();
    }
}

#[test]
fn gpu_w8a8_slot_streams_successive_weights_through_one_address_from_a_pinned_region() {
    // One slot, two different [N, K] weights filled in turn from a page-locked region on a copy stream, each ordered
    // before its GEMM by an event. The product must match the integer reference for BOTH weights: a prepared
    // execution binds the slot's address, so the second fill has to be read fresh, not served from a stale packed copy.
    use crate::{CudaEvent, CudaStream, PinnedRegion};
    use std::sync::Arc;
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (24usize, 512usize, 384usize);
    let mut state = 0x5eed_1234u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8 as i8
    };
    let weights: Vec<Vec<i8>> = (0..2)
        .map(|_| (0..n * k).map(|_| next()).collect())
        .collect();
    let activation: Vec<i8> = (0..m * k).map(|_| next()).collect();
    // both weights live back to back in one region, like consecutive layers of a checkpoint file
    let mut file: Vec<u8> = vec![0xAB; 5]; // a misaligned start, as in a real file
    for w in &weights {
        file.extend(w.iter().map(|v| *v as u8));
    }
    let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(file);
    let region = match PinnedRegion::register(Arc::clone(&owner), 0) {
        Ok(region) => region,
        Err(_) => PinnedRegion::unregistered(owner, 0),
    };
    let copy = CudaStream::new_on(0).unwrap();
    let filled = CudaEvent::new(0).unwrap();
    let read = CudaEvent::new(0).unwrap();
    let slot = OutputMajorSlot::new(&ctx, n, k).unwrap();
    assert_eq!(slot.weight.shape().dims(), [k, n]);

    let row_scale: Vec<f32> = (0..m).map(|r| [0.0625, 0.03125, 0.015625][r % 3]).collect();
    let channel_scale: Vec<f32> = (0..n).map(|c| [0.125, 0.0625, 0.25, 0.5][c % 4]).collect();
    let a = bytes_tensor(0, vec![m, k], DType::I8, &activation.iter().map(|v| *v as u8).collect::<Vec<_>>());
    let rows = scales(0, &row_scale);
    let channels = scales(0, &channel_scale);
    let cache = scratch_cache_dir("w8a8-slot");
    let mut outputs = Vec::new();
    for (index, weight) in weights.iter().enumerate() {
        copy.wait_for(&read).unwrap(); // never overwrite what the previous GEMM may still be reading
        slot.fill(&region, 5 + index * n * k, &copy).unwrap();
        copy.record(&filled).unwrap();
        ctx.stream().wait_for(&filled).unwrap();
        let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
        let mut args =
            GemmArgs::row_channel_quantized(&a, &rows, &slot.weight, &channels, &mut out)
                .with_repacked_weight(&slot.layout);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
        gemm(&ctx, args).unwrap();
        ctx.stream().record(&read).unwrap();
        ctx.synchronize().unwrap();
        let actual = values(&out);
        for row in 0..m {
            for col in 0..n {
                let acc: i64 = (0..k)
                    .map(|kk| activation[row * k + kk] as i64 * weight[col * k + kk] as i64)
                    .sum();
                let expected = bf16::from_f32(acc as f32 * row_scale[row] * channel_scale[col]);
                assert_eq!(
                    actual[row * n + col],
                    expected.to_f32(),
                    "fill {index} row={row} col={col}"
                );
            }
        }
        outputs.push(actual);
    }
    assert_ne!(
        outputs[0], outputs[1],
        "the two fills must produce different products"
    );
    std::fs::remove_dir_all(cache).unwrap();
}

#[test]
fn gpu_w8a8_slot_refill_is_read_by_the_already_prepared_execution_in_a_session_and_graph() {
    // The GEMM execution cache keys on the weight's address. A slot is refilled in place, so a prepared execution
    // (session cache, captured graph) must read the NEW bytes, not a packed copy made at preparation time.
    use crate::{CudaEvent, CudaStream, ExecutionSession, PinnedRegion};
    use std::sync::Arc;
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (24usize, 512usize, 384usize);
    let mut state = 0xfeed_0042u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8 as i8
    };
    let weights: Vec<Vec<i8>> = (0..3)
        .map(|_| (0..n * k).map(|_| next()).collect())
        .collect();
    let activation: Vec<i8> = (0..m * k).map(|_| next()).collect();
    let file: Vec<u8> = weights
        .iter()
        .flat_map(|w| w.iter().map(|v| *v as u8))
        .collect();
    let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(file);
    let region = PinnedRegion::register(Arc::clone(&owner), 0)
        .unwrap_or_else(|_| PinnedRegion::unregistered(owner, 0));
    let copy = CudaStream::new_on(0).unwrap();
    let (filled, read) = (CudaEvent::new(0).unwrap(), CudaEvent::new(0).unwrap());
    let slot = OutputMajorSlot::new(&ctx, n, k).unwrap();
    if !slot.is_direct() {
        return; // canonical devices re-transpose into the same address; the layout state is the same object
    }
    let row_scale: Vec<f32> = (0..m).map(|r| [0.0625, 0.03125, 0.015625][r % 3]).collect();
    let channel_scale: Vec<f32> = (0..n).map(|c| [0.125, 0.0625, 0.25, 0.5][c % 4]).collect();
    let a = bytes_tensor(0, vec![m, k], DType::I8, &activation.iter().map(|v| *v as u8).collect::<Vec<_>>());
    let rows = scales(0, &row_scale);
    let channels = scales(0, &channel_scale);
    let reference = |w: &[i8]| -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let acc: i64 = (0..k)
                    .map(|kk| activation[row * k + kk] as i64 * w[col * k + kk] as i64)
                    .sum();
                out[row * n + col] =
                    bf16::from_f32(acc as f32 * row_scale[row] * channel_scale[col]).to_f32();
            }
        }
        out
    };
    let fill = |index: usize| {
        copy.wait_for(&read).unwrap();
        slot.fill(&region, index * n * k, &copy).unwrap();
        copy.record(&filled).unwrap();
        ctx.stream().wait_for(&filled).unwrap();
    };
    let cache = scratch_cache_dir("w8a8-slot-session");
    let out = zeros_tensor(0, vec![m, n], DType::BF16);
    let policy_cache = cache.to_string_lossy().into_owned();
    // a clone shares the device allocation, so `out` can be read while the closure writes through its own handle
    let mut written = out.clone();
    let mut run = |ctx: &CudaContext| {
        let mut args =
            GemmArgs::row_channel_quantized(&a, &rows, &slot.weight, &channels, &mut written)
                .with_repacked_weight(&slot.layout);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(policy_cache.clone());
        gemm(ctx, args)
    };

    let session = ExecutionSession::with_capacity(64 << 20, 0).unwrap();
    fill(0);
    session.prepare(|| run(&ctx)).unwrap();
    ctx.stream().record(&read).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        values(&out),
        reference(&weights[0]),
        "prepare traversal, weight 0"
    );

    // refill the same address and run the PREPARED execution: no new execution may be created, and it must see weight 1
    super::execution::reset_execution_create_count();
    fill(1);
    session.run(|| run(&ctx)).unwrap();
    ctx.stream().record(&read).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        super::execution::execution_create_count(),
        0,
        "the session must reuse its prepared execution"
    );
    assert_eq!(
        values(&out),
        reference(&weights[1]),
        "prepared execution after refill, weight 1"
    );

    // and a captured graph replayed after a refill
    let graph = {
        fill(0);
        let graph =
            crate::ops::with_session(&session, || crate::capture(&ctx, || run(&ctx))).unwrap();
        graph.replay().unwrap();
        ctx.stream().record(&read).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(
            values(&out),
            reference(&weights[0]),
            "captured graph, weight 0"
        );
        graph
    };
    fill(2);
    graph.replay().unwrap();
    ctx.stream().record(&read).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        values(&out),
        reference(&weights[2]),
        "graph replay after refill, weight 2"
    );
    std::fs::remove_dir_all(cache).unwrap();
}

#[test]
fn gpu_region_copy_rejects_out_of_range_requests() {
    use crate::{CudaStream, PinnedRegion};
    use std::sync::Arc;
    let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![1u8; 64]);
    let region = PinnedRegion::unregistered(owner, 0);
    let stream = CudaStream::new_on(0).unwrap();
    let buffer = CudaBuffer::alloc(32, 0).unwrap();
    assert!(
        buffer
            .copy_from_region_async(0, &region, 40, 32, &stream)
            .is_err(),
        "source overrun"
    );
    assert!(
        buffer
            .copy_from_region_async(8, &region, 0, 32, &stream)
            .is_err(),
        "destination overrun"
    );
    assert!(
        buffer
            .copy_from_region_async(usize::MAX, &region, 0, 2, &stream)
            .is_err(),
        "offset overflow"
    );
    buffer
        .copy_from_region_async(0, &region, 16, 32, &stream)
        .unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![0u8; 32];
    buffer.copy_to_host(&mut got).unwrap();
    assert_eq!(got, vec![1u8; 32]);
}

#[test]
fn gpu_w8a8_output_major_upload_rejects_wrong_sizes() {
    let ctx = CudaContext::new(0).unwrap();
    assert!(RepackedWeight::upload_row_channel_output_major(&ctx, &[0u8; 10], 3, 4).is_err());
    assert!(RepackedWeight::upload_row_channel_output_major(&ctx, &[], 0, 4).is_err());
}

#[test]
fn gpu_repacked_weight_survives_new_io_shape_and_graph() {
    let ctx = CudaContext::new(0).unwrap();
    if !has_cutlass_w8a8(&ctx) {
        eprintln!("W8A8 inplace lifecycle regression requires SM87");
        return;
    }
    let (k, n) = (64, 128);
    let source = (0..k * n)
        .map(|i| ((i / n + 3 * (i % n)) % 7) as u8)
        .collect::<Vec<_>>();
    let b = bytes_tensor(0, vec![k, n], DType::I8, &source);
    let layout = crate::ops::RepackedWeight::new(&b).unwrap();
    let channels = scales(0, &vec![1.0; n]);
    let cache_dir = scratch_cache_dir("inplace-weight-lifecycle");
    let mut retained_graph = None;
    let mut retained_output = None;
    for (run, m) in [8, 17, 8].into_iter().enumerate() {
        let mut input = vec![0; m * k];
        for row in 0..m {
            input[row * k + row % k] = 1;
        }
        let a = bytes_tensor(0, vec![m, k], DType::I8, &input);
        let rows = scales(0, &vec![1.0; m]);
        let mut output = zeros_tensor(0, vec![m, n], DType::BF16);
        let mut args = GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut output)
            .with_repacked_weight(&layout);
        args.policy.online_tune = false;
        args.policy.allow_fallback = false;
        args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
        let mut normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                .unwrap();
        normalized.spec.b_layout = layout.state.lock().unwrap().layout;
        if run == 0 {
            let expected = (0..m * n)
                .map(|i| source[(i / n) % k * n + i % n] as f32)
                .collect::<Vec<_>>();
            super::execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
            let mut unchanged = vec![0; source.len()];
            CudaBuffer::from_tensor(&b)
                .unwrap()
                .copy_to_host(&mut unchanged)
                .unwrap();
            assert_eq!(
                unchanged, source,
                "candidate trials must not rewrite model weights"
            );
        }
        super::execution::seed_recipe(&ctx, &normalized, 3, 6, 1, 0).unwrap();
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        assert!(execution.summary().contains("workspace=0 "));
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        for (index, actual) in values(&output).into_iter().enumerate() {
            assert_eq!(actual, source[(index / n) % k * n + index % n] as f32);
        }
        if run == 0 {
            let mut packed = vec![0; k * n];
            CudaBuffer::from_tensor(&b)
                .unwrap()
                .copy_to_host(&mut packed)
                .unwrap();
            for row in 0..k {
                for col in 0..n {
                    assert_eq!(packed[col * k + row], source[row * n + col]);
                }
            }
            let mut canonical_output = zeros_tensor(0, vec![m, n], DType::BF16);
            let args =
                GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut canonical_output);
            let normalized =
                super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                    .unwrap();
            let error = super::execution::prepare(&ctx, normalized)
                .err()
                .expect("packed bytes cannot be consumed as canonical");
            assert!(error.to_string().contains("layout state"), "{error}");
            retained_graph = Some(crate::capture(&ctx, || execution.enqueue()).unwrap());
            retained_output = Some(output);
        }
        // No session or execution cache remains for the next set of IO.
    }
    retained_graph.as_ref().unwrap().replay().unwrap();
    ctx.synchronize().unwrap();
    for (index, actual) in values(retained_output.as_ref().unwrap())
        .into_iter()
        .enumerate()
    {
        assert_eq!(actual, source[(index / n) % k * n + index % n] as f32);
    }
    // A shape/semantic change may use the layout-aware portable baseline.
    let a = bytes_tensor(0, vec![1, k], DType::I8, &vec![1; k]);
    let rows = scales(0, &[1.0]);
    let mut output = zeros_tensor(0, vec![1, n], DType::BF16);
    let mut args = GemmArgs::row_channel_quantized(&a, &rows, &b, &channels, &mut output)
        .with_repacked_weight(&layout);
    args.policy.online_tune = false;
    args.policy.cache_dir = Some(String::new());
    crate::ops::gemm(&ctx, args).unwrap();
    for (col, actual) in values(&output).into_iter().enumerate() {
        let sum = (0..k).map(|row| source[row * n + col] as f32).sum::<f32>();
        assert_eq!(actual, bf16::from_f32(sum).to_f32());
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn gpu_repacked_geglu_preserves_old_graph_and_generic_shape() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n, implementation, version) = match ctx.caps().sm {
        89 => (10, 1024, 8192, 4, 1),
        100 | 101 | 110 => (522, 2048, 32768, 3, 2),
        _ => {
            eprintln!("GeGLU packing regression requires SM89 or SM100-family");
            return;
        }
    };
    let b_data = (0..k * n)
        .map(|i| ((i / n + 3 * (i % n)) % 17) as f32 / 16.0 - 0.5)
        .collect::<Vec<_>>();
    let bytes = b_data
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_ne_bytes())
        .collect::<Vec<_>>();
    let b = bytes_tensor(0, vec![k, n], DType::BF16, &bytes);
    let layout = crate::ops::RepackedWeight::new(&b).unwrap();
    let cache_dir = scratch_cache_dir("inplace-geglu-lifecycle");
    let mut graph = None;
    let mut graph_output = None;
    for (run, rows) in [m, 1, m].into_iter().enumerate() {
        let mut input = vec![bf16::ZERO; rows * k];
        for row in 0..rows {
            input[row * k + row % k] = bf16::ONE;
        }
        let input_bytes = input
            .iter()
            .flat_map(|v| v.to_bits().to_ne_bytes())
            .collect::<Vec<_>>();
        let a = bytes_tensor(0, vec![rows, k], DType::BF16, &input_bytes);
        let mut out = zeros_tensor(0, vec![rows, n / 2], DType::BF16);
        let mut args = GemmArgs::new(&a, &b, &mut out).with_repacked_weight(&layout);
        args.policy.online_tune = false;
        args.policy.allow_fallback = rows == 1;
        args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
        let mut normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::GemmGeglu, None)
                .unwrap();
        normalized.spec.b_layout = layout.state.lock().unwrap().layout;
        if rows != 1 {
            super::execution::seed_recipe(&ctx, &normalized, 3, implementation, version, 0)
                .unwrap();
        }
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        if rows != 1 {
            assert!(execution.summary().contains("workspace=0 "));
        }
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        let check = |out: &Tensor| {
            for (i, actual) in values(out).into_iter().enumerate() {
                let row = i / (n / 2);
                let col = i % (n / 2);
                let gate = b_data[(row % k) * n + col];
                let up = b_data[(row % k) * n + col + n / 2];
                let expected = 0.5
                    * gate
                    * (1.0 + (0.7978845608 * (gate + 0.044715 * gate.powi(3))).tanh())
                    * up;
                assert!(
                    (actual - expected).abs() < 0.003,
                    "{i}: {actual} vs {expected}"
                );
            }
        };
        check(&out);
        if run == 0 {
            graph = Some(crate::capture(&ctx, || execution.enqueue()).unwrap());
            graph_output = Some(out);
        } else {
            graph.as_ref().unwrap().replay().unwrap();
            ctx.synchronize().unwrap();
            check(graph_output.as_ref().unwrap());
        }
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn gpu_repacked_fp8_crosses_geglu_and_plain_gemm() {
    let ctx = CudaContext::new(0).unwrap();
    if !matches!(ctx.caps().sm, 100 | 101 | 110) {
        eprintln!("FP8 packing regression requires SM100-family");
        return;
    }
    let (k, n) = (2048, 32768);
    let codes = [0x20, 0x28, 0x30, 0x38];
    let bytes = (0..k * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            codes[(r + c / 128 + c + usize::from(c >= n / 2)) % codes.len()]
        })
        .collect::<Vec<_>>();
    let canonical = bytes_tensor(0, vec![k, n], DType::F8E4M3, &bytes);
    let committed = bytes_tensor(0, vec![k, n], DType::F8E4M3, &bytes);
    let layout = crate::ops::RepackedWeight::new(&committed).unwrap();
    let cache_dir = scratch_cache_dir("inplace-fp8-cross-semantic");
    for m in [522, 1, 522] {
        let fused = m != 1;
        let mut a_bytes = vec![0; m * k];
        for row in 0..m {
            a_bytes[row * k + row % k] = 0x38;
        }
        let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &a_bytes);
        let dtype = if fused { DType::F8E4M3 } else { DType::F16 };
        let width = if fused { n / 2 } else { n };
        let mut expected = zeros_tensor(0, vec![m, width], dtype);
        let mut actual = zeros_tensor(0, vec![m, width], dtype);
        for (b, out, state) in [
            (&canonical, &mut expected, None),
            (&committed, &mut actual, Some(&layout)),
        ] {
            let mut args = GemmArgs::new(&a, b, out).with_immutable_weight(WeightVersion::new(0));
            if let Some(state) = state {
                args = args.with_repacked_weight(state);
            }
            args.quantization = GemmQuantization::Fp8UnitScale;
            args.policy.online_tune = false;
            args.policy.allow_fallback = !fused || state.is_none();
            args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
            let semantic = if fused {
                super::contracts::Semantic::GemmGeglu
            } else {
                super::contracts::Semantic::Gemm
            };
            let mut normalized = super::contracts::normalize(&ctx, args, semantic, None).unwrap();
            if let Some(state) = state {
                normalized.spec.b_layout = state.state.lock().unwrap().layout;
            }
            if fused && state.is_some() {
                super::execution::seed_recipe(&ctx, &normalized, 3, 2, 2, 0).unwrap();
            }
            let execution = super::execution::prepare(&ctx, normalized).unwrap();
            execution.enqueue().unwrap();
        }
        ctx.synchronize().unwrap();
        let read = |tensor: &Tensor| {
            let buffer = CudaBuffer::from_tensor(tensor).unwrap();
            let mut bytes = vec![0; buffer.len()];
            buffer.copy_to_host(&mut bytes).unwrap();
            bytes
        };
        assert_eq!(read(&actual), read(&expected), "M={m}");
        assert_eq!(
            read(&canonical),
            bytes,
            "reference weights remain canonical"
        );
    }
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn gpu_shared_weight_layouts_are_deduplicated_and_graph_safe() {
    let ctx = CudaContext::new(0).unwrap();
    if !matches!(ctx.caps().sm, 100 | 101 | 110) {
        return;
    }
    let (k, n) = (2048, 32768);
    let codes = [0x20, 0x28, 0x30, 0x38];
    let source = (0..k * n)
        .map(|i| codes[(i / n + i % n + i / 128) % 4])
        .collect::<Vec<_>>();
    for order in [[522, 523, 533, 524], [523, 522, 524, 533]] {
        let canonical = bytes_tensor(0, vec![k, n], DType::F8E4M3, &source);
        let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &source);
        let weight = crate::ops::RepackedWeight::with_layout_cache(&b, k * n).unwrap();
        let cache = scratch_cache_dir("shared-layouts");
        let mut executions = Vec::new();
        let mut outputs = Vec::new();
        let mut expected_bytes = Vec::new();
        let mut original_graph = None;
        let mut committed = None;
        for m in order {
            let fused = matches!(m, 522 | 533);
            let mut data = vec![0; m * k];
            for row in 0..m {
                data[row * k + row % k] = 0x38;
            }
            let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &data);
            let shape = vec![m, if fused { n / 2 } else { n }];
            let dtype = if fused { DType::F8E4M3 } else { DType::F16 };
            let semantic = if fused {
                super::contracts::Semantic::GemmGeglu
            } else {
                super::contracts::Semantic::Gemm
            };
            let (id, version) = if fused { (2, 2) } else { (1, 1) };
            let mut expected = zeros_tensor(0, shape.clone(), dtype);
            let mut args = GemmArgs::new(&a, &canonical, &mut expected)
                .with_immutable_weight(WeightVersion::new(0));
            args.quantization = GemmQuantization::Fp8UnitScale;
            args.policy.online_tune = false;
            args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
            let normalized = super::contracts::normalize(&ctx, args, semantic, None).unwrap();
            // Byte-compare against the same provider so the assertion measures
            // layout conversion, not cross-provider numerics.
            super::execution::seed_recipe(&ctx, &normalized, 3, id, version, 0).unwrap();
            super::execution::prepare(&ctx, normalized)
                .unwrap()
                .enqueue()
                .unwrap();
            ctx.synchronize().unwrap();
            let mut out = zeros_tensor(0, shape, dtype);
            let mut args = GemmArgs::new(&a, &b, &mut out).with_repacked_weight(&weight);
            args.quantization = GemmQuantization::Fp8UnitScale;
            args.policy.online_tune = false;
            args.policy.allow_fallback = false;
            args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
            let normalized = super::contracts::normalize(&ctx, args, semantic, None).unwrap();
            super::execution::seed_recipe(&ctx, &normalized, 3, id, version, 0).unwrap();
            let execution = super::execution::prepare(&ctx, normalized).unwrap();
            execution.enqueue().unwrap();
            ctx.synchronize().unwrap();
            let read = |t: &Tensor| {
                let buffer = CudaBuffer::from_tensor(t).unwrap();
                let mut bytes = vec![0; buffer.len()];
                buffer.copy_to_host(&mut bytes).unwrap();
                bytes
            };
            let expected = read(&expected);
            assert_eq!(read(&out), expected, "M={m}");
            let bytes = read(&b);
            if let Some(ref old) = committed {
                assert_eq!(&bytes, old, "base changed after first prepare");
            } else {
                committed = Some(bytes);
            }
            if original_graph.is_none() {
                original_graph = Some(crate::capture(&ctx, || execution.enqueue()).unwrap());
            }
            executions.push(execution);
            outputs.push(out);
            expected_bytes.push(expected);
        }
        {
            let state = weight.state.lock().unwrap();
            let cache = state.cache.as_ref().unwrap();
            assert_eq!(
                cache.buffers.len(),
                1,
                "four profiles need only two physical layouts"
            );
            assert_eq!(cache.extra_bytes(), k * n);
            assert_eq!(state.choices.len(), 4);
        }
        // Both layouts coexist inside one graph, and an older graph remains valid.
        let graph = crate::capture(&ctx, || {
            for e in &executions {
                e.enqueue()?;
            }
            Ok(())
        })
        .unwrap();
        drop(executions);
        drop(weight);
        drop(b);
        graph.replay().unwrap();
        original_graph.unwrap().replay().unwrap();
        ctx.synchronize().unwrap();
        for (out, expected) in outputs.iter().zip(expected_bytes) {
            let buffer = CudaBuffer::from_tensor(out).unwrap();
            let mut actual = vec![0; buffer.len()];
            buffer.copy_to_host(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
        std::fs::remove_dir_all(cache).unwrap();
    }
}

#[test]
fn gpu_weight_relayout_is_bit_preserving() {
    let ctx = CudaContext::new(0).unwrap();
    let (k, n) = (16, 512);
    for (dtype, size) in [
        (DType::F8E4M3, 1),
        (DType::BF16, 2),
        (DType::I8, 1),
        (DType::F32, 4),
    ] {
        let bytes = (0..k * n * size)
            .map(|i| (i * 37 % 256) as u8)
            .collect::<Vec<_>>();
        let source = bytes_tensor(0, vec![k, n], dtype, &bytes);
        let a = CudaBuffer::from_tensor(&source).unwrap();
        let b = CudaBuffer::alloc(bytes.len(), 0).unwrap();
        let c = CudaBuffer::alloc(bytes.len(), 0).unwrap();
        for layout in 1..=4 {
            unsafe {
                crate::ffi::abi::status::check(crate::ffi::abi::gemm::apxinf_gemm_relayout_weight(
                    a.ptr(),
                    b.ptr(),
                    k as i64,
                    n as i64,
                    super::contracts::dtype(dtype).unwrap(),
                    4,
                    layout,
                    ctx.stream().handle(),
                ))
                .unwrap();
                crate::ffi::abi::status::check(crate::ffi::abi::gemm::apxinf_gemm_relayout_weight(
                    b.ptr(),
                    c.ptr(),
                    k as i64,
                    n as i64,
                    super::contracts::dtype(dtype).unwrap(),
                    layout,
                    4,
                    ctx.stream().handle(),
                ))
                .unwrap();
            }
            let mut actual = vec![0; bytes.len()];
            c.copy_to_host(&mut actual).unwrap();
            assert_eq!(actual, bytes);
        }
    }
}

#[test]
fn gpu_shared_weight_zero_budget_stays_canonical() {
    let ctx = CudaContext::new(0).unwrap();
    let b = tensor(0, vec![16, 16], &vec![1.0; 256]);
    let state = crate::ops::RepackedWeight::with_layout_cache(&b, 0).unwrap();
    for m in [1, 2] {
        let a = tensor(0, vec![m, 16], &vec![1.0; m * 16]);
        let mut out = tensor(0, vec![m, 16], &vec![0.0; m * 16]);
        let mut args = GemmArgs::new(&a, &b, &mut out).with_repacked_weight(&state);
        args.policy.online_tune = false;
        let normalized =
            super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)
                .unwrap();
        let e = super::execution::prepare(&ctx, normalized).unwrap();
        e.enqueue().unwrap();
        ctx.synchronize().unwrap();
        assert!(values(&out).iter().all(|x| *x == 16.0));
    }
    let guard = state.state.lock().unwrap();
    assert_eq!(guard.layout, 4);
    assert!(guard.cache.as_ref().unwrap().buffers.is_empty());
}

#[test]
fn gpu_shared_weight_storage_retires_with_graphs_and_base_can_change_layout() {
    let ctx = CudaContext::new(0).unwrap();
    if !matches!(ctx.caps().sm, 100 | 101 | 110) {
        return;
    }
    let (k, n) = (2048, 32768);
    let codes = [0x20, 0x28, 0x30, 0x38];
    let source = (0..k * n)
        .map(|i| codes[(i / n + i % n + i / 128) % 4])
        .collect::<Vec<_>>();
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &source);
    let weight = crate::ops::RepackedWeight::with_layout_cache(&b, k * n).unwrap();
    let cache_dir = scratch_cache_dir("graph-owned-layouts");
    let read = |tensor: &Tensor| {
        let buffer = CudaBuffer::from_tensor(tensor).unwrap();
        let mut bytes = vec![0; buffer.len()];
        buffer.copy_to_host(&mut bytes).unwrap();
        bytes
    };
    let prepare = |m: usize, fused: bool| {
        let mut data = vec![0; m * k];
        for row in 0..m {
            data[row * k + row % k] = 0x38;
        }
        let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &data);
        let mut out = zeros_tensor(
            0,
            vec![m, if fused { n / 2 } else { n }],
            if fused { DType::F8E4M3 } else { DType::F16 },
        );
        let mut args = GemmArgs::new(&a, &b, &mut out).with_repacked_weight(&weight);
        args.quantization = GemmQuantization::Fp8UnitScale;
        args.policy.online_tune = false;
        args.policy.allow_fallback = false;
        args.policy.cache_dir = Some(cache_dir.to_string_lossy().into_owned());
        let semantic = if fused {
            super::contracts::Semantic::GemmGeglu
        } else {
            super::contracts::Semantic::Gemm
        };
        let normalized = super::contracts::normalize(&ctx, args, semantic, None).unwrap();
        let (id, version) = if fused { (2, 2) } else { (1, 1) };
        super::execution::seed_recipe(&ctx, &normalized, 3, id, version, 0).unwrap();
        let execution = super::execution::prepare(&ctx, normalized).unwrap();
        execution.enqueue().unwrap();
        ctx.synchronize().unwrap();
        (execution, out)
    };
    let (first, first_out) = prepare(522, true);
    let first_values = read(&first_out);
    let original_pointer = CudaBuffer::from_tensor(&b).unwrap().ptr();
    let packed = read(&b);
    assert_ne!(packed, source);
    let first_graph = crate::capture(&ctx, || first.enqueue()).unwrap();
    let (second, second_out) = prepare(523, false);
    let second_values = read(&second_out);
    let second_graph = crate::capture(&ctx, || second.enqueue()).unwrap();
    let (extra, allocation) = {
        let state = weight.state.lock().unwrap();
        assert_eq!(state.layout, 2, "old graph still leases the base");
        let extra = state.cache.as_ref().unwrap().buffers[&4].clone();
        let allocation =
            std::sync::Arc::downgrade(extra.upgrade().unwrap().buffer.allocation_owner());
        (extra, allocation)
    };
    drop(second);
    assert!(
        extra.upgrade().is_some(),
        "graph retains the execution's storage"
    );
    first_graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(read(&first_out), first_values);
    assert_eq!(read(&b), packed, "live graph forbids base mutation");
    drop(first_graph);
    drop(first);
    // The base is now unused, but the second graph still needs canonical.
    // Another canonical-only profile shares that existing extra allocation.
    let (coexisting, _) = prepare(524, false);
    assert_eq!(weight.state.lock().unwrap().layout, 2);
    assert_eq!(
        weight
            .state
            .lock()
            .unwrap()
            .cache
            .as_ref()
            .unwrap()
            .extra_bytes(),
        k * n
    );
    drop(second_graph);
    assert!(
        extra.upgrade().is_some(),
        "another execution still leases the layout"
    );
    drop(coexisting);
    assert!(
        extra.upgrade().is_none(),
        "retired graph releases extra layout"
    );
    assert_eq!(
        allocation.strong_count(),
        0,
        "weak model metadata owns no allocation"
    );
    assert_eq!(weight.state.lock().unwrap().base_lease.strong_count(), 0);

    // Known canonical choice survives as CPU metadata. No extra allocation
    // survives: reuse the original address after the last old reader retires.
    let (third, third_out) = prepare(523, false);
    {
        let state = weight.state.lock().unwrap();
        assert_eq!(state.layout, 4);
        assert_eq!(state.buffer.ptr(), original_pointer);
        assert_eq!(state.cache.as_ref().unwrap().extra_bytes(), 0);
    }
    assert_eq!(read(&b), source);
    assert_eq!(read(&third_out), second_values);
    assert!(third.summary().contains("source=profile-choice"));
    drop(third);
    let (fourth, fourth_out) = prepare(522, true);
    assert_eq!(weight.state.lock().unwrap().layout, 2);
    assert_eq!(
        weight
            .state
            .lock()
            .unwrap()
            .cache
            .as_ref()
            .unwrap()
            .extra_bytes(),
        0
    );
    assert_eq!(read(&fourth_out), first_values);
    drop(fourth);
    std::fs::remove_dir_all(cache_dir).unwrap();
}

#[test]
fn execution_session_distinguishes_selection_policies() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    prepare_with_session(&session, || {
        let mut create = |online_tune| {
            let mut args = GemmArgs::new(&a, &b, &mut out);
            args.policy.online_tune = online_tune;
            args.policy.cache_dir = Some(String::new());
            let normalized =
                super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None)?;
            super::execution::prepare(&ctx, normalized)
        };
        let first = create(false)?;
        let second = create(true)?;
        let repeated = create(true)?;
        assert!(!std::rc::Rc::ptr_eq(&first, &second));
        assert!(std::rc::Rc::ptr_eq(&second, &repeated));
        Ok(())
    })
    .unwrap();
}

#[test]
fn repeated_prepare_retires_eager_bindings_and_preserves_captured_graph() {
    let ctx = CudaContext::new(0).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0)
        .unwrap()
        .retire_stale_bindings();
    let a = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = tensor(0, vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let mut old_output = tensor(0, vec![2, 2], &[0.0; 4]);
    let enqueue = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a, &b, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        gemm(&ctx, args)
    };
    session.prepare(|| enqueue(&mut old_output)).unwrap();
    let graph = crate::capture(&ctx, || session.run(|| enqueue(&mut old_output))).unwrap();
    let mut generations = Vec::new();
    for generation in 0..64 {
        let mut output = tensor(0, vec![2, 2], &[0.0; 4]);
        session
            .prepare(|| {
                if generation < 2 {
                    // Grow beyond the old graph's cuBLAS scratch binding.
                    crate::workspace::provider_scratch(&ctx, (8 << 20) << generation)?;
                }
                let mut args = GemmArgs::new(&a, &b, &mut output);
                args.policy.online_tune = false;
                args.policy.cache_dir = Some(String::new());
                let execution = prepare_test_gemm(&ctx, args)?;
                generations.push(std::rc::Rc::downgrade(&execution));
                execution.enqueue()
            })
            .unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(values(&output), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            generations.iter().filter(|e| e.strong_count() != 0).count()
                <= crate::workspace::STALE_GENERATIONS as usize,
            "obsolete Executions accumulate beyond the staleness window"
        );
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(values(&old_output), vec![1.0, 2.0, 3.0, 4.0]);
    }
    drop(session);
    assert!(generations.iter().all(|e| e.strong_count() == 0));
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&old_output), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn repeated_eager_prepare_reuses_stable_arena_bindings() {
    let ctx = CudaContext::new(0).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    let a = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = tensor(0, vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
    super::execution::reset_execution_create_count();
    for _ in 0..64 {
        let output = session
            .prepare(|| {
                let buffer = crate::workspace::output_buffer(&ctx, 8)?;
                let mut output = buffer
                    .as_tensor(Shape::new(vec![2, 2]), DType::BF16)
                    .map_err(apxinf_core::Error::Cuda)?;
                let mut args = GemmArgs::new(&a, &b, &mut output);
                args.policy.online_tune = false;
                args.policy.cache_dir = Some(String::new());
                gemm(&ctx, args)?;
                Ok(output)
            })
            .unwrap();
        // Prepared GEMMs are ordered on the session stream without a per-call
        // host synchronization; observe the result at the session boundary.
        ctx.synchronize().unwrap();
        assert_eq!(values(&output), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            super::execution::execution_create_count(),
            1,
            "warm eager request recreated a prepared Execution"
        );
    }
}

#[test]
fn attention_session_shares_scratch_binds_and_replays() {
    let ctx = CudaContext::new(0).unwrap();
    let session = ExecutionSession::with_capacity(1 << 20, 0).unwrap();
    // Uniform keys make the softmax uniform, so the output equals the value.
    let query = tensor(0, vec![1, 4, 1, 32], &[0.5; 128]);
    let key = tensor(0, vec![1, 4, 1, 32], &[0.25; 128]);
    let value = tensor(0, vec![1, 4, 1, 32], &[0.75; 128]);
    let mut output = tensor(0, vec![1, 4, 1, 32], &[0.0; 128]);
    let run = |out: &mut Tensor| {
        let mut args = AttentionArgs::new(&query, &key, &value, out);
        args.policy.online_tune = false;
        attention(&ctx, args)
    };
    session.prepare(|| run(&mut output)).unwrap();
    let graph = crate::capture(&ctx, || session.run(|| run(&mut output))).unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&output).iter().all(|v| (*v - 0.75).abs() < 0.01));
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&output).iter().all(|v| (*v - 0.75).abs() < 0.01));
}

#[test]
fn failed_prepare_traversal_keeps_untouched_executions() {
    let ctx = CudaContext::new(0).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0)
        .unwrap()
        .retire_stale_bindings();
    let a2 = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b2 = tensor(0, vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let a3 = tensor(0, vec![3, 3], &[1.0; 9]);
    let b3 = tensor(
        0,
        vec![3, 3],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let mut out2 = tensor(0, vec![2, 2], &[0.0; 4]);
    let mut out3 = tensor(0, vec![3, 3], &[0.0; 9]);
    let run2 = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a2, &b2, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        gemm(&ctx, args)
    };
    let mut b3_weak = None;

    // Generation 1: prepare two distinct GEMM shapes.
    session
        .prepare(|| {
            run2(&mut out2)?;

            let mut args = GemmArgs::new(&a3, &b3, &mut out3);
            args.policy.online_tune = false;
            args.policy.cache_dir = Some(String::new());
            let execution = prepare_test_gemm(&ctx, args)?;
            b3_weak = Some(std::rc::Rc::downgrade(&execution));
            execution.enqueue()
        })
        .unwrap();
    assert_ne!(b3_weak.as_ref().unwrap().strong_count(), 0);

    // Generation 2: run only the 2x2 GEMM, aging the untouched 3x3 execution
    // by one generation.
    session.prepare(|| run2(&mut out2)).unwrap();

    // Generation 3: a traversal that runs the 2x2 GEMM and then fails must not
    // retire the 3x3 execution, which has now aged into the staleness window. A
    // failed traversal has not established a complete set of used bindings.
    let _ = session
        .prepare(|| -> apxinf_core::Result<()> {
            run2(&mut out2)?;
            Err(apxinf_core::Error::Other("injected failure".into()))
        })
        .unwrap_err();

    assert_ne!(
        b3_weak.as_ref().unwrap().strong_count(),
        0,
        "failed traversal retired an untouched execution"
    );
}

#[test]
fn temporarily_unused_execution_survives_one_generation() {
    let ctx = CudaContext::new(0).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0)
        .unwrap()
        .retire_stale_bindings();
    let a2 = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b2 = tensor(0, vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let a3 = tensor(0, vec![3, 3], &[1.0; 9]);
    let b3 = tensor(
        0,
        vec![3, 3],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let mut out2 = tensor(0, vec![2, 2], &[0.0; 4]);
    let mut out3 = tensor(0, vec![3, 3], &[0.0; 9]);
    let run2 = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a2, &b2, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        gemm(&ctx, args)
    };
    let run3 = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a3, &b3, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        gemm(&ctx, args)
    };

    // Generation 1: prepare both shapes.
    session
        .prepare(|| -> apxinf_core::Result<()> {
            run2(&mut out2)?;
            run3(&mut out3)
        })
        .unwrap();

    // Generation 2: a shorter traversal (an early decode stop) runs only the
    // 2x2 GEMM. The 3x3 execution is unused this generation but must survive.
    session.prepare(|| run2(&mut out2)).unwrap();

    // Generation 3: a long traversal needs the 3x3 GEMM again and must hit the
    // cache rather than recreate the execution.
    super::execution::reset_execution_create_count();
    session.prepare(|| run3(&mut out3)).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        super::execution::execution_create_count(),
        0,
        "execution was recreated after a single unused generation"
    );
}

#[test]
fn shared_scratch_oom_keeps_private_scratch_and_enqueues() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = tensor(0, vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let bias = tensor(0, vec![2], &[0.0; 2]);
    let mut output = tensor(0, vec![2, 2], &[0.0; 4]);
    let enqueue = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a, &b, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        // Use a projection scratch slice: the cuBLAS library workspace now
        // belongs to the handle and does not participate in the session pool.
        crate::ops::gemm_bias(&ctx, crate::ops::GemmBiasArgs { gemm: args, bias: &bias })
    };

    // Without injection the GEMM borrows a shared block, so it does request
    // provider scratch and the injected failure below is on the real path.
    let sharing = ExecutionSession::with_capacity(4096, 0).unwrap();
    sharing.prepare(|| enqueue(&mut output)).unwrap();
    assert_eq!(sharing.provider_scratch_blocks(), 1);
    drop(sharing);

    // An impossible block size makes the shared cudaMalloc fail with a real
    // out-of-memory error after native prepare already allocated the GEMM's
    // private scratch. Prepare must keep that private scratch, not fail.
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    crate::workspace::override_provider_scratch_alloc(Some(1 << 50));
    let prepared = session.prepare(|| enqueue(&mut output));
    crate::workspace::override_provider_scratch_alloc(None);
    prepared.unwrap();
    assert_eq!(session.provider_scratch_blocks(), 0);
    assert_eq!(
        unsafe { crate::ffi::cudaPeekAtLastError() },
        crate::ffi::CUDA_SUCCESS,
        "the failed shared allocation leaked into the CUDA last-error state"
    );
    ctx.synchronize().unwrap();
    assert_eq!(values(&output), vec![1.0, 2.0, 3.0, 4.0]);

    // The execution was cached with its private scratch: a captured run reuses
    // it and the graph replays correctly.
    super::execution::reset_execution_create_count();
    let graph = crate::capture(&ctx, || session.run(|| enqueue(&mut output))).unwrap();
    assert_eq!(super::execution::execution_create_count(), 0);
    let zeros = vec![0; CudaBuffer::from_tensor(&output).unwrap().len()];
    CudaBuffer::from_tensor(&output)
        .unwrap()
        .copy_from_host_on(&zeros, ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&output), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn default_session_reuses_execution_after_many_short_traversals() {
    let ctx = CudaContext::new(0).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    let a2 = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b2 = tensor(0, vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let a3 = tensor(0, vec![3, 3], &[1.0; 9]);
    let b3 = tensor(
        0,
        vec![3, 3],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let mut out2 = tensor(0, vec![2, 2], &[0.0; 4]);
    let mut out3 = tensor(0, vec![3, 3], &[0.0; 9]);
    let run2 = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a2, &b2, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        gemm(&ctx, args)
    };
    let run3 = |out: &mut Tensor| {
        let mut args = GemmArgs::new(&a3, &b3, out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        gemm(&ctx, args)
    };

    // Generation 1: prepare both shapes.
    session
        .prepare(|| -> apxinf_core::Result<()> {
            run2(&mut out2)?;
            run3(&mut out3)
        })
        .unwrap();

    // Repeated early stops exceed the opt-in retirement window. The default
    // policy must retain the unvisited execution until it is needed again.
    for _ in 0..8 {
        session.prepare(|| run2(&mut out2)).unwrap();
    }

    // A long traversal needs the 3x3 GEMM again and must hit the
    // cache rather than recreate the execution.
    super::execution::reset_execution_create_count();
    session.prepare(|| run3(&mut out3)).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        super::execution::execution_create_count(),
        0,
        "default session recreated an execution after shorter traversals"
    );
    assert_eq!(values(&out3), vec![1.0; 9]);
}
