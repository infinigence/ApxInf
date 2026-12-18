//! Operators for models written directly against DTK, starting with pi05.
//!
//! This is a different layer from the crate's `Backend` impl. Models that
//! compose through `dyn Backend` get allocating, shape-generic operators;
//! a native model gets these instead:
//!
//! - **Outputs are passed in.** Every operator writes into tensors the caller
//!   allocated, typically from a [`DcuArena`], so activation addresses are
//!   fixed per inference and a captured HIP graph can replay them.
//! - **No hidden synchronization.** No operator waits on the device or copies
//!   from the host; inputs reach the device through [`DcuDeviceBytes`] or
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
mod norm;
mod rope;

use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;

use apxinf_core::{DType, Error, NormalGenerator, Result, Tensor};

pub use arena::DcuArena;
pub use attention::{
    attention, attention_counts, attention_kernel, attention_qkv_packed,
    attention_scratch_elements, reset_attention_counts, AttentionGeometry, AttentionKernel,
};
pub use elementwise::{
    add_position, bias_activation, copy_columns, copy_row_range, copy_rows, embedding,
    euler_update, gather_rows, geglu, rgb_to_patches, scatter_rows, silu_mul, split_qkv_axial_rope,
    split_qkv_bias, split_qkv_rope, Activation, DcuDeviceBytes, EmbeddingScale, ImageLayout,
    PreparedRowIndices, QkvRope,
};
pub use gemm::{
    dispatch_counts, gemm, gemm_bias_activation, recorded_shapes, reset_dispatch_counts,
    reset_recorded_shapes, routed_shapes, Provider,
};
pub use norm::{
    ada_gate_residual_rms_norm, ada_layer_norm, ada_rms_norm, bias_residual,
    bias_residual_ada_layer_norm, bias_residual_layer_norm, bias_residual_rms_norm, layer_norm,
    rms_norm,
};
pub use rope::{apply_mrope, apply_vision_2d, rms_norm_apply_mrope_qk};

use crate::runtime::DcuContext;

/// Copy a host tensor into an existing device tensor of the same dtype and
/// element count, keeping the destination's address. This is how a prepared
/// plan refills its fixed input buffers. Waits for the copy, so the host memory
/// may be reused immediately.
pub fn upload(ctx: &DcuContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    if src.dtype() != dst.dtype() {
        return Err(Error::DTypeMismatch {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    require_numel(src, dst.numel(), || dst.shape().to_string())?;
    let bytes = src.storage().as_cpu().ok_or(Error::Contract(
        "apxinf-dcu upload: source must be a host tensor",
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
pub fn normal_generator(ctx: &Arc<DcuContext>, output: Tensor) -> Result<Box<dyn NormalGenerator>> {
    Ok(Box::new(crate::sampling::DcuNormalGenerator::new(
        Arc::clone(ctx),
        output,
    )?))
}

// The caller has validated the BF16 allocation and the touched row range.
// Distinct views of the same arena are legal when these byte ranges differ.
fn span(ptr: *const c_void, offset: usize, elements: usize) -> Range<usize> {
    if ptr.is_null() {
        return 0..0; // Optional bias.
    }
    let start = ptr as usize + offset * 2;
    start..start + elements * 2
}

fn disjoint_outputs(outputs: &[Range<usize>], inputs: &[Range<usize>]) -> Result<()> {
    for (i, out) in outputs.iter().enumerate() {
        if inputs
            .iter()
            .chain(&outputs[..i])
            .any(|other| out.start.max(other.start) < out.end.min(other.end))
        {
            return Err(Error::Contract("apxinf-dcu: overlapping operator buffers"));
        }
    }
    Ok(())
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
        "apxinf-dcu native: operand has no dimensions",
    ))?;
    if cols == 0 {
        return Err(Error::Contract(
            "apxinf-dcu native: operand has zero columns",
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
fn bf16_ptr(ctx: &DcuContext, tensor: &Tensor) -> Result<*mut c_void> {
    require_bf16(tensor)?;
    ctx.ptr(tensor)
}

/// Address of an optional BF16 operand of exactly `numel` elements, or null.
fn optional_ptr(ctx: &DcuContext, tensor: Option<&Tensor>, numel: usize) -> Result<*const c_void> {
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
    i32::try_from(value).map_err(|_| Error::Contract("apxinf-dcu native: extent exceeds i32"))
}

fn long(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Contract("apxinf-dcu native: extent exceeds i64"))
}
