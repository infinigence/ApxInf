//! Operators for models written directly against HIP, starting with pi05.
//!
//! This is a different layer from the crate's `Backend` impl. Models that
//! compose through `dyn Backend` get allocating, shape-generic operators;
//! a native model gets these instead:
//!
//! - **Outputs are passed in.** Every operator writes into tensors the caller
//!   allocated, typically from a [`HipArena`], so activation addresses are
//!   fixed per inference and a captured HIP graph can replay them.
//! - **No hidden synchronization.** No operator waits on the device or copies
//!   from the host; inputs reach the device through [`HipDeviceBytes`] or
//!   [`upload`] before the work is issued.
//! - **BF16 storage, F32 math.** Each kernel follows the rounding points of the
//!   cuda-new kernel pi05 runs on CUDA, so the two backends are comparable
//!   stage by stage.
//!
//! The operator set is pi05's. It grows with the models that use it, not ahead
//! of them.

mod arena;
mod attention;
mod elementwise;
mod gemm;
pub mod gemm_probe;
mod norm;
mod rope;

use std::ffi::c_void;
use std::sync::Arc;

use apxinf_core::{DType, Error, NormalGenerator, Result, Tensor};

pub use arena::{column_view, row_view, HipArena};
pub use attention::{
    act_cross_attention, act_cross_attention_single, act_cross_attention_single_splitk4,
    act_cross_reset_counters, act_cross_scratch_elements, act_cross_w32_splitk4,
    act_self_attention, act_self_attention_mrope, attention, attention_apxinf_for_test,
    attention_at, attention_folded_at_masked, attention_folded_wide, attention_prefix_wmma, attention_prefix_wmma_masked,
    attention_counts, attention_image_bias, attention_kernel, attention_masked,
    attention_masked_ck_composite, attention_masked_lse, attention_masked_tiled,
    attention_masked_wmma, attention_masked_wmma_precomputed,
    attention_masked_wmma_precomputed_strided, attention_provider_for_test,
    attention_qkv_packed, attention_scratch_elements, causal_lse, ctx_kv_norm_pack_w32,
    ctx_kv_pack_w32_layer_elements, folded_attention_count, merge_attention,
    pooling_attention_biased, prep_text_attn_meta, reset_attention_counts,
    AttentionGeometry, AttentionKernel,
};
pub use elementwise::{
    add_position, bias_activation, bias_gated_residual, column_mask, copy_columns, copy_row_range, copy_rows,
    copy_rows_strided, embedding,
    euler_update, euler_update_masked, gather_rows, gather_rows_repeating, rtc_approx_euler,
    gather_rows_repeating_concat, gather_rows_repeating_concat_and_pool, gated_residual, gated_residual_at, geglu, geglu_transposed,
    rgb_to_patches,
    packed_silu_mul, pooled_query, scatter_rows, silu_mul,
    split_qkv_axial_rope, split_qkv_bias, split_qkv_rope, split_qkv_rope_at_pos, split_qkv_widths,
    Activation, EmbeddingScale,
    HipDeviceBytes, ImageLayout, PreparedRowIndices, QkvRope,
};
pub use gemm::{
    dispatch_counts, gemm, gemm_batched, gemm_batched_strided_a, gemm_bias_activation, gemm_nt, gemm_strided_c, recorded_shapes,
    reset_dispatch_counts, reset_recorded_shapes, routed_shapes, Provider,
};
pub use norm::{
    ada_gate_residual_rms_norm, ada_gate_residual_rms_norm_at,
    ada_gate_residual_rms_norm_rows, ada_layer_norm, ada_rms_norm, ada_rms_norm_at,
    ada_rms_norm_rows, bias_residual, bias_residual_ada_layer_norm, bias_residual_layer_norm,
    add_position_layer_norm_qkv, bias_residual_layer_norm_qkv, bias_residual_rms_norm, layer_norm, layer_norm_qkv, rms_norm,
    ada_gate_residual_rms_norm_768_splitk_at, m10_w32_gate_up_silu, m10_w32_gemm_bias,
    gemm_bias_gelu_2lds, gemm_gate_up_silu_2lds, m10_w32_gemm_splitk, pack_128x32, pack_gate_up_128x32, pack_w32_gate_up,
    pack_w32_n2, rms_norm_per_head, QKV_ONES_PAD,
};
pub use rope::{
    apply_mrope, apply_vision_2d, mrope_sincos_table, rms_norm_apply_mrope_qk,
    rms_norm_apply_mrope_qk_table, rms_norm_apply_mrope_qk_table_strided_k_out,
};

use crate::runtime::HipContext;

/// Copy a host tensor into an existing device tensor of the same dtype and
/// element count, keeping the destination's address. This is how a prepared
/// plan refills its fixed input buffers. Waits for the copy, so the host memory
/// may be reused immediately.
pub fn upload(ctx: &HipContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    if src.dtype() != dst.dtype() {
        return Err(Error::DTypeMismatch {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    require_numel(src, dst.numel(), || dst.shape().to_string())?;
    let bytes = src.storage().as_cpu().ok_or(Error::Contract(
        "apxinf-hip upload: source must be a host tensor",
    ))?;
    let len = dst.size_in_bytes();
    if bytes.len() < len {
        return Err(Error::DataLengthMismatch {
            expected: len,
            got: bytes.len(),
        });
    }
    let ptr = ctx.ptr(dst)?;
    ctx.bind()?;
    ctx.upload(ptr, &bytes[..len])
}

/// A standard-normal generator that refills `output` (on this device) in
/// place, with the host generator's exact RNG stream.
pub fn normal_generator(ctx: &Arc<HipContext>, output: Tensor) -> Result<Box<dyn NormalGenerator>> {
    Ok(Box::new(crate::sampling::HipNormalGenerator::new(
        Arc::clone(ctx),
        output,
    )?))
}

fn require_bf16(tensor: &Tensor) -> Result<()> {
    if tensor.dtype() == DType::BF16 {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            got: tensor.dtype(),
            allowed: "bf16",
        })
    }
}

/// `[..., cols]` as (rows, cols), the leading dimensions folded into rows.
fn rows_cols(tensor: &Tensor) -> Result<(usize, usize)> {
    let cols = *tensor.shape().dims().last().ok_or(Error::Contract(
        "apxinf-hip native: operand has no dimensions",
    ))?;
    if cols == 0 {
        return Err(Error::Contract(
            "apxinf-hip native: operand has zero columns",
        ));
    }
    Ok((tensor.numel() / cols, cols))
}

fn same_shape(expected: &Tensor, got: &Tensor) -> Result<()> {
    if expected.shape() == got.shape() {
        Ok(())
    } else {
        Err(Error::ShapeMismatch {
            expected: expected.shape().to_string(),
            got: got.shape().to_string(),
        })
    }
}

fn require_numel(tensor: &Tensor, numel: usize, expected: impl FnOnce() -> String) -> Result<()> {
    if tensor.numel() == numel {
        Ok(())
    } else {
        Err(Error::ShapeMismatch {
            expected: expected(),
            got: tensor.shape().to_string(),
        })
    }
}

/// Device address of a BF16 tensor on this context's device.
/// Device address of an F32 tensor on this context's device.
fn f32_ptr(ctx: &HipContext, tensor: &Tensor) -> Result<*mut c_void> {
    if tensor.dtype() != apxinf_core::DType::F32 {
        return Err(apxinf_core::Error::Contract(
            "apxinf-hip native: tensor must be f32",
        ));
    }
    ctx.ptr(tensor)
}

fn bf16_ptr(ctx: &HipContext, tensor: &Tensor) -> Result<*mut c_void> {
    require_bf16(tensor)?;
    ctx.ptr(tensor)
}

/// Address of an optional BF16 operand of exactly `numel` elements, or null.
fn optional_ptr(ctx: &HipContext, tensor: Option<&Tensor>, numel: usize) -> Result<*const c_void> {
    match tensor {
        None => Ok(std::ptr::null()),
        Some(tensor) => {
            require_numel(tensor, numel, || format!("[{numel}]"))?;
            Ok(bf16_ptr(ctx, tensor)?.cast_const())
        }
    }
}

/// Kernel extents are `int`; refuse anything larger instead of truncating.
fn int(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Contract("apxinf-hip native: extent exceeds i32"))
}

fn long(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Contract("apxinf-hip native: extent exceeds i64"))
}
