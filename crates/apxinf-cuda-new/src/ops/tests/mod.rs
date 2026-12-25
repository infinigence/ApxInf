//! Test organization and maintenance policy for L3 operators.
//!
//! - `precision`: every new L3 operator must add a Torch-golden candidate test.
//! - `l3_behavior`: every new L3 operator must add a public semantic-contract
//!   test; add Graph replay coverage when it has an independent execution path.
//! - `framework`: shared selection, cache, safety, and lifetime regressions;
//!   adding an operator normally does not require changing it.

use super::*;

#[path = "backend_framework.rs"]
mod framework;
#[path = "gemm_swiglu_sched_sm110.rs"]
mod gemm_swiglu_sched_sm110;
#[path = "hd32_decode.rs"]
mod hd32_decode;
#[path = "hd128_decode.rs"]
mod hd128_decode;
mod l3_behavior;
#[path = "precision/nvfp4_precision.rs"]
mod nvfp4_precision;
mod operator_doc;
#[path = "precision/precision.rs"]
mod precision;
mod rope_precomputed;
mod volume_lowering;

mod weight_only_gemm;
