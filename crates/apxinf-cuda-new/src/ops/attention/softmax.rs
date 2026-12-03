//! Unmasked row softmax over a 2-D attention-score matrix.
//!
//! The fixed-decode softmax already in the crate computes a full row when the
//! causal window covers the whole row, which is what `kv_offset >= cols` with one
//! head asks for. Reusing it keeps a single softmax arithmetic in the build
//! instead of adding a second, subtly different one.

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::ffi::abi::{attention as abi, status};
use crate::ops::validation::{matrix_shape, require_buffers};
use crate::{CudaBuffer, CudaContext};

/// Row softmax of `input [rows, cols]`, BF16 or F32 in and out.
///
/// Every row is normalized over all `cols` entries: the causal limit resolves to
/// `cols` for each row because the offset is set to `cols` with a single head.
/// The kernel recomputes each row's maximum and sum per thread, so this is shaped
/// for the narrow score matrices that channel attention produces rather than as a
/// general-purpose softmax.
pub fn softmax(ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
    let (rows, cols) = matrix_shape(input, "softmax")?;
    let dtype = input.dtype();
    if !matches!(dtype, DType::BF16 | DType::F32) {
        return Err(Error::Other(format!(
            "CUDA softmax supports BF16 and F32, got {dtype}"
        )));
    }
    let source = CudaBuffer::from_tensor(input).map_err(Error::Cuda)?;
    let bytes = rows
        .checked_mul(cols)
        .and_then(|count| count.checked_mul(dtype.size_in_bytes()))
        .ok_or_else(|| Error::Other("CUDA softmax byte size overflow".into()))?;
    require_buffers(ctx, "softmax", &[("input", &source, bytes)])?;
    let output = crate::workspace::output_buffer(ctx, bytes)?;
    let to_u32 = |value: usize, what: &str| {
        u32::try_from(value).map_err(|_| Error::Other(format!("CUDA softmax {what} exceeds u32")))
    };
    let cols_u32 = to_u32(cols, "column count")?;
    let rows_u32 = to_u32(rows, "row count")?;
    // One head and a full-width offset: `min(row + kv_offset + 1, cols) == cols`
    // for every row, so no causal window is applied.
    let full_row_offset = cols_u32;
    let one_head = 1u32;
    unsafe {
        match dtype {
            DType::BF16 => status::check(abi::apxinf_attention_fixed_decode_softmax_bf16(
                source.ptr(),
                output.ptr(),
                cols_u32,
                rows_u32,
                full_row_offset,
                one_head,
                ctx.stream().handle(),
            ))?,
            _ => crate::ops::validation::check_cuda(
                abi::apxinf_attention_fixed_decode_softmax_f32(
                    source.ptr(),
                    output.ptr(),
                    cols_u32,
                    rows_u32,
                    full_row_offset,
                    one_head,
                    ctx.stream().handle(),
                ),
            )?,
        }
    }
    Ok(output.into_tensor(Shape::new(vec![rows, cols]), dtype))
}
