//! Ignored measurement: rasterization sweep for the fused SwiGLU dual GEMM.
//!
//! The fused MiniCPM5 MLP projection collapses from ~144 to ~50 TFLOPS at
//! `M >= 8192` (`devlocal/minicpm5-thor-prefill/reports/p4_mlp_ab.md`), which
//! matches the CUTLASS persistent scheduler switching from `AlongM` to
//! `AlongN` as soon as `tiles_m > tiles_n`, then streaming the whole 50 MB
//! weight once per M tile. The launcher parses `APXINF_DUAL_GEGLU_SCHED`, so
//! this bench drives candidate rasters over the real shapes and prints ms and
//! TFLOPS per (M, config).
//!
//! Environment:
//!   APXINF_SWIGLU_SCHED_M        CSV of M (default 2048,4096,8192,16384,32768,65536)
//!   APXINF_SWIGLU_SCHED_CONFIGS  CSV of `auto|m|n|m:N|n:N` (default `auto`)
//!   APXINF_SWIGLU_SCHED_ITERS    timed iterations (default 10)
//!   APXINF_SWIGLU_SCHED_VERIFY   `1` compares every config bit-for-bit with the first
//!
//! Run:
//!   cargo test -p apxinf-cuda-new --release -- --ignored --nocapture \
//!     --test-threads=1 gemm_swiglu_sched_sm110

use super::framework::{bytes_tensor, values, zeros_tensor};
use super::*;
use crate::CudaContext;
use apxinf_core::{DType, Tensor};
use half::bf16;
use std::time::Instant;

const INTER: usize = 6144;
const FULL_N: usize = 2 * INTER;
const K: usize = 2048;
const PAIR_WIDTH: usize = 256;
const SESSION_ARENA: usize = 64 * 1024 * 1024;

fn csv_env(name: &str, default: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect()
}

/// Deterministic BF16 payload; the values only need to be finite and varied.
fn bf16_bytes(shape: &[usize], mut pattern: impl FnMut(usize) -> f32) -> Vec<u8> {
    let count = shape.iter().product::<usize>();
    let mut bytes = Vec::with_capacity(count * 2);
    for index in 0..count {
        bytes.extend_from_slice(&bf16::from_f32(pattern(index)).to_bits().to_ne_bytes());
    }
    bytes
}

fn run_swiglu(
    ctx: &CudaContext,
    activation: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
) -> apxinf_core::Result<()> {
    let mut gemm = GemmArgs::new(activation, weight, out);
    gemm.weight_layout = GemmWeightLayout::GateUpPairs {
        pair_width: PAIR_WIDTH,
    };
    gemm.weight_version = Some(WeightVersion::new(1));
    // A stored recipe from an earlier build keeps the candidate a previous
    // tuning run picked, so a raster sweep would silently measure that
    // candidate instead of the fused kernel. `Some("")` disables recipe I/O;
    // run one config per process so the in-memory map is empty too.
    if std::env::var("APXINF_SWIGLU_SCHED_NO_RECIPE").as_deref() == Ok("1") {
        gemm.policy.cache_dir = Some(String::new());
    }
    gemm_swiglu(ctx, GemmSwiGluArgs::new(gemm))
}

#[test]
#[ignore]
fn gemm_swiglu_sched_sm110() {
    let ctx = CudaContext::new(0).unwrap();
    let lens: Vec<usize> = csv_env("APXINF_SWIGLU_SCHED_M", "2048,4096,8192,16384,32768,65536")
        .iter()
        .map(|value| value.parse().unwrap())
        .collect();
    let configs = csv_env("APXINF_SWIGLU_SCHED_CONFIGS", "auto");
    let iters: usize = std::env::var("APXINF_SWIGLU_SCHED_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10);
    let verify = std::env::var("APXINF_SWIGLU_SCHED_VERIFY").as_deref() == Ok("1");

    // Packed weight: one copy, reused by every shape and config.
    let source: Vec<f32> = (0..FULL_N * K)
        .map(|index| ((index * 37 % 251) as f32 - 125.0) / 64.0)
        .collect();
    let packed = pack_swiglu_weight_host(
        &source,
        FULL_N,
        K,
        GemmWeightLayout::GateUpPairs {
            pair_width: PAIR_WIDTH,
        },
    )
    .unwrap();
    drop(source);
    let packed_bytes =
        unsafe { std::slice::from_raw_parts(packed.as_ptr().cast::<u8>(), packed.len() * 2) };
    let weight = bytes_tensor(0, vec![K, FULL_N], DType::BF16, packed_bytes);
    drop(packed);

    let session = ExecutionSession::with_capacity(SESSION_ARENA, 0).unwrap();
    println!("M,config,ms,tflops");

    for m in lens {
        let a_bytes = bf16_bytes(&[m, K], |index| {
            ((index * 29 % 127) as f32 - 63.0) / 64.0
        });
        let activation = bytes_tensor(0, vec![m, K], DType::BF16, &a_bytes);
        drop(a_bytes);
        let mut out = zeros_tensor(0, vec![m, INTER], DType::BF16);

        let mut reference: Option<Vec<f32>> = None;
        for config in &configs {
            std::env::set_var("APXINF_DUAL_GEGLU_SCHED", config);

            // Prepare once (tuning included), time the prepared path only.
            prepare_with_session(&session, || run_swiglu(&ctx, &activation, &weight, &mut out))
                .unwrap();
            for _ in 0..3 {
                with_session(&session, || run_swiglu(&ctx, &activation, &weight, &mut out))
                    .unwrap();
            }
            ctx.synchronize().unwrap();

            let mut best = f64::INFINITY;
            for _ in 0..iters {
                let started = Instant::now();
                with_session(&session, || run_swiglu(&ctx, &activation, &weight, &mut out))
                    .unwrap();
                ctx.synchronize().unwrap();
                best = best.min(started.elapsed().as_secs_f64() * 1e3);
            }
            let tflops = 2.0 * m as f64 * FULL_N as f64 * K as f64 / best * 1e-9;
            println!("{m},{config},{best:.3},{tflops:.1}");

            // Rasterization only reorders tiles, so the output must not move.
            // Reading back a 64K output is 805 MB; keep the check small.
            if verify && m <= 4096 {
                with_session(&session, || run_swiglu(&ctx, &activation, &weight, &mut out))
                    .unwrap();
                ctx.synchronize().unwrap();
                let actual = values(&out);
                match &reference {
                    Some(expected) => assert_eq!(
                        actual, *expected,
                        "M={m} config={config} moved the output against the first config"
                    ),
                    None => reference = Some(actual),
                }
            }
        }
        std::env::remove_var("APXINF_DUAL_GEGLU_SCHED");
        drop(out);
        drop(activation);
    }
}
