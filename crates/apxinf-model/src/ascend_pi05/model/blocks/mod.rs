//! PI0.5 Ascend semantic backbones and layers (BF16 residuals and selective INT8).

#[cfg(feature = "ascend-910b-selective-int8")]
#[path = "selective_int8_910b/mod.rs"]
pub(super) mod bf16;
#[cfg(feature = "ascend-910b-bf16")]
#[path = "bf16_910b/mod.rs"]
pub(super) mod bf16;
#[cfg(feature = "ascend-950-bf16")]
#[path = "bf16_950/mod.rs"]
pub(super) mod bf16;
#[cfg(feature = "ascend-950-fp8")]
#[path = "fp8_950/mod.rs"]
pub(super) mod bf16;
/// MXFP4 W4A4 backbone: its own copy of the 950 residual tree with MX-quantized
/// language projections. Deliberately NOT shared with `bf16_950/` or
/// `fp8_950/` so each precision owns its whole network.
#[cfg(feature = "ascend-950-mxfp4")]
#[path = "mxfp4_950/mod.rs"]
pub(super) mod bf16;
// Projection helpers owned by the FP8 tree. They live under `fp8_950/` and are
// declared here because that tree calls them as `super::fp8_static` from its
// module-level functions, where `super` is this module.
#[cfg(feature = "ascend-950-fp8")]
#[path = "fp8_950/fp8_static.rs"]
pub(super) mod fp8_static;
#[cfg(feature = "ascend-950-fp8")]
#[path = "fp8_950/int8_dynamic.rs"]
pub(super) mod int8_dynamic;
/// MXFP4 MX-quantized projections (W4A4 language tower + MX vision prologues).
/// A self-contained module, not shared with the BF16 or FP8 backbones.
#[cfg(feature = "ascend-950-mxfp4")]
#[path = "mxfp4_950/mxfp4.rs"]
pub(super) mod mxfp4;
pub(super) use bf16::backbone::Bf16Blocks;
pub use bf16::backbone::Bf16PrefixKvCache;

use crate::ascend_pi05::{backend, backend::DeviceBuffer, AscendPi05ImageLayout, Pi05Config};
use apxinf_core::{DType, Result, Tensor};
use std::sync::Arc;

// `PrepareBlocks` and `WorkspaceRequirements` are owned by `model`, which every
// block tree is driven through. Re-export them here so the trees that name them
// through `super::` (they sit under `model::blocks`) resolve to the same trait
// the dataflow layer bounds on.
pub use super::{PrepareBlocks, WorkspaceRequirements};

#[derive(Clone)]
pub(in crate::ascend_pi05) struct L3Policies {
    pub gemm: backend::ops::GemmPolicy,
    pub attention: backend::ops::AttentionPolicy,
    #[cfg(feature = "ascend-910b-bf16")]
    pub mqa_910b: Option<backend::ops::attention::Bf16Mqa910b>,
}

impl Default for L3Policies {
    fn default() -> Self {
        // 2026-12-09 (user decision): stop using `aclnnFusedMatmul` — every GEMM
        // now goes through the standard MatMulV3 interface, i.e.
        // `GemmPolicy::default()` = `GemmImpl::AclnnMatmul` (plain GEMM ->
        // `aclnnMm`; GEMM+bias falls back to `aclnnMatmul` + `aclnnAdd`, 2
        // launches). The non-fusions build previously hardcoded
        // `GemmImpl::AclnnFusedMatmul` here, which sent all expert/vision BF16
        // GEMMs to the fused kernel (1030 ops/round in the 12-08 fp8 profile,
        // MAC med 0.179). FP8 language GEMMs are unaffected: QuantMatmulV4
        // still owns the W8A8 path.
        Self {
            gemm: backend::ops::GemmPolicy::default(),
            attention: backend::ops::AttentionPolicy::default(),
            #[cfg(feature = "ascend-910b-bf16")]
            mqa_910b: None,
        }
    }
}

impl L3Policies {
    pub(in crate::ascend_pi05) fn for_recipe(
        _cache_dir: Option<String>,
        _online_tune: bool,
    ) -> Self {
        // Ascend has no autotuning — always use defaults
        Self::default()
    }
}

/// Velocity history belongs to one denoising traversal, including a graph
/// recording. The first update starts with Euler.
#[derive(Default)]
pub struct DenoiseHistory(Option<Tensor>);

impl DenoiseHistory {
    fn update(
        &mut self,
        ctx: &backend::Context,
        solver: crate::ascend_pi05::DenoiseSolver,
        velocity: Tensor,
        dt: f32,
    ) -> Result<(Tensor, f32)> {
        if solver == crate::ascend_pi05::DenoiseSolver::Euler {
            return Ok((velocity, dt));
        }
        // AB2 combination, composed exactly like the 910B BF16 backbone:
        //
        //   partial  = v - 0.5*v_prev          (aclnnSub with alpha=0.5)
        //   combined = partial + 0.5*v         (one Euler axpy)
        //
        // which evaluates to `1.5*v - 0.5*v_prev` in three pointwise launches
        // (one sub + one axpy) instead of scaling both operands first. The
        // action state is only (batch, horizon*action_dim), so the fused form
        // keeps the captured graph at the same node count as the reference.
        let combined = if let Some(previous) = &self.0 {
            #[cfg(feature = "ascend-950-mxfp4")]
            {
                let mut partial = ctx.allocate_output(velocity.shape().clone(), DType::BF16)?;
                backend::ops::sub(ctx, &velocity, previous, 0.5, &mut partial)?;
                backend::ops::euler_update(ctx, &partial, &velocity, 0.5)?
            }
            #[cfg(not(feature = "ascend-950-mxfp4"))]
            {
                let current = scale_velocity(ctx, &velocity, 1.5)?;
                let previous = scale_velocity(ctx, previous, 0.5)?;
                let mut combined = ctx.allocate_output(velocity.shape().clone(), DType::BF16)?;
                backend::ops::sub(ctx, &current, &previous, 1.0, &mut combined)?;
                combined
            }
        } else {
            velocity.clone()
        };
        self.0 = Some(velocity);
        // Match the BF16 step size and separate BF16 velocity products used
        // for the original 910B AB2 evaluation.
        Ok((combined, half::bf16::from_f32(dt).to_f32()))
    }
}

fn scale_velocity(ctx: &backend::Context, input: &Tensor, scale: f32) -> Result<Tensor> {
    fn ptr(tensor: &Tensor) -> Result<usize> {
        match tensor.storage() {
            apxinf_core::Storage::Gpu { handle, .. } => Ok(handle.ptr()),
            _ => Err(apxinf_core::Error::Other("expected device velocity".into())),
        }
    }

    let output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    backend::ops::aclnn_muls(
        ptr(input)?,
        ptr(&output)?,
        input.shape(),
        scale,
        DType::BF16,
        ctx.raw_stream(),
    )?;
    Ok(output)
}

/// Internal, statically dispatched seam.
pub trait Blocks {
    type Prefix;
    type StepModulation;
    type ActionScratch: Default;
    fn supports_overlap(&self, _tokens: usize) -> bool { false }
    fn infer_overlapped<'a>(
        &self, _embedded: &Tensor, _noise: &Tensor, _cuts: &[usize],
        _regions: &mut backend::CaptureRegions<'a>, _secondary: &backend::CaptureStream,
        _session: &'a backend::ExecutionSession,
    ) -> Result<Tensor> {
        Err(apxinf_core::Error::Other("prefix overlap is unavailable".into()))
    }
    fn config(&self) -> &Pi05Config;
    fn vision(&self, patches: &Tensor, native: bool) -> Result<Tensor>;
    fn embed_prefix(&self, vision: &Tensor, ids: &DeviceBuffer, count: usize) -> Result<Tensor>;
    fn prefix(&self, input: &Tensor) -> Result<Self::Prefix>;
    /// Build the prefix KV cache with an optional RoPE position offset override.
    ///
    /// When `position_offset` is `Some(n)`, the action expert's RoPE positions
    /// start at `n` instead of the prefix's total row count. This aligns with
    /// LeRobot's `sum(prefix_pad_masks)` semantics.
    fn prefix_with_offset(
        &self,
        input: &Tensor,
        position_offset: Option<usize>,
    ) -> Result<Self::Prefix>;
    fn prepare_modulation(&self, embeddings: &[Tensor]) -> Result<Vec<Self::StepModulation>>;
    /// Model-owned device state prepared once when the model is loaded.
    fn load_modulation(&self, _embeddings: &[Tensor]) -> Result<Option<Vec<Self::StepModulation>>> {
        Ok(None)
    }
    /// Additional standalone device state needed by the captured forward.
    fn capture_modulation(&self, _embeddings: &[Tensor]) -> Result<Option<Vec<Self::StepModulation>>> {
        Ok(None)
    }
    fn eager_modulation(&self, embeddings: &[Tensor]) -> Result<Option<Vec<Self::StepModulation>>>;
    fn step(
        &self,
        state: &Tensor,
        embedding: &Tensor,
        prefix: &Self::Prefix,
        dt: f32,
    ) -> Result<Tensor>;
    fn step_with_modulation(
        &self,
        state: &Tensor,
        modulation: &Self::StepModulation,
        prefix: &Self::Prefix,
        dt: f32,
        scratch: &mut Self::ActionScratch,
    ) -> Result<Tensor>;
}
