//! MXFP4 W4A4 quantized GEMM — `aclnnDynamicMxQuant` + `aclnnQuantMatmulV5`.
//!
//! Recipe verified bit-exactly against a host RTN reference on Ascend950PR /
//! CANN 9.1.0 (probe: `/root/c00853450/mxprobe.cpp`, 2026-12-22):
//!
//! - `aclnnDynamicMxQuant(x, axis=-1, roundMode="round", dstType=FLOAT4_E2M1,
//!   blocksize=32, scaleAlg=0)` turns BF16 `[M, K]` into packed E2M1 codes
//!   (low nibble first) plus E8M0 block scales. The ACL descriptors use the
//!   *logical* shapes: `y = [M, K]` over `M*K/2` bytes and
//!   `mxscale = [M, ceil(K/64), 2]` over `M*ceil(K/64)*2` bytes.
//! - `aclnnQuantMatmulV5` computes `y = x1 @ x2^T` with `transposeX2=true`,
//!   `groupSize=0` (the op infers the MX group `(1, 1, 32)`), null
//!   yScale/offsets. `x2` is `[N, K]` logical over `N*K/2` bytes.
//! - **9.1.0 tiling quirk**: for the MX x1 path the op computes
//!   `floor(shape0 / 2)` rows and reads/writes the full declared extent. The
//!   workaround is to declare `x1`/`x1Scale`/`out` with **twice** the real
//!   token count (`[2M, ...]`) and keep the payload in the first `M` rows;
//!   the returned output is a zero-copy prefix view of the first `M` rows.
//!   Buffers must therefore be allocated at 2x (single-size buffers read
//!   out-of-bounds and corrupt the result).
//! - `K % 64 == 0` is required (block-32 scales with the `[K/64, 2]` layout).

use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

use super::{device_ptr, validate_bindings};

/// Round `roundMode` for `aclnnDynamicMxQuant`: midpoints away from zero.
/// The torch_npu W4A4 recipe uses the same value.
const MX_ROUND_MODE: &[u8] = b"round\0";

/// ACL dtype code for FLOAT4_E2M1 (packed two-per-byte).
const ACL_DST_FLOAT4_E2M1: i64 = 40;
/// MX block size in elements (OCP MX spec).
const MX_BLOCK_SIZE: i64 = 32;

fn mismatch(what: impl Into<String>) -> Error {
    Error::Other(format!("MXFP4 GEMM: {}", what.into()))
}

/// Quantize BF16 activations `x [rows, k]` into MXFP4 codes + E8M0 scales.
///
/// `codes` must be an E2M1Pair buffer holding at least `rows*k/2` bytes and
/// `scales` an E8M0 buffer holding at least `rows*ceil(k/64)*2` bytes; the
/// caller typically passes 2x-sized buffers so the same memory can feed
/// [`quant_matmul_mx_w4a4`]'s doubled ACL declarations. Only the first `rows`
/// rows of each buffer are written.
pub fn dynamic_mx_quant(
    ctx: &AscendNewContext,
    x: &Tensor,
    rows: usize,
    k: usize,
    codes: &Tensor,
    scales: &Tensor,
) -> Result<()> {
    let x_dims = x.shape().dims();
    if x.dtype() != DType::BF16
        || x_dims.len() != 2
        || x_dims[0] != rows
        || x_dims[1] != k
        || k == 0
        || k % 64 != 0
        || codes.dtype() != DType::E2M1Pair
        || codes.size_in_bytes() < rows * k / 2
        || scales.dtype() != DType::E8M0
        || scales.size_in_bytes() < rows * k / 32
    {
        return Err(mismatch(
            "dynamic_mx_quant requires BF16 [rows,k] with k%64==0, E2M1Pair codes and E8M0 scales buffers",
        ));
    }
    validate_bindings(ctx, &[x], &[codes, scales])?;
    #[cfg(feature = "950-mxfp4")]
    if crate::ops::npu950::fusions::try_dynamic_mx_quant(
        ctx, x, codes, scales, rows, k,
    )? {
        return Ok(());
    }
    let x_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(x)?,
        &[rows as i64, k as i64],
        DType::BF16,
    );
    // Logical-shape descriptors: DMQ writes packed codes/scales for [rows, k].
    let y_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(codes)?,
        &[rows as i64, k as i64],
        DType::E2M1Pair,
    );
    let s_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(scales)?,
        &[rows as i64, (k / 64) as i64, 2],
        DType::E8M0,
    );
    let mut round_mode = MX_ROUND_MODE.to_vec();
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnDynamicMxQuantGetWorkspaceSize(
                x_desc.raw(),
                -1, // axis: last dim
                round_mode.as_mut_ptr() as *mut std::os::raw::c_char,
                ACL_DST_FLOAT4_E2M1,
                MX_BLOCK_SIZE,
                0, // scaleAlg: ignored for W4A4
                y_desc.raw(),
                s_desc.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe {
            crate::runtime::ffi::aclnn::aclnnDynamicMxQuant(ws, size, exec, stream)
        },
        ctx.raw_stream(),
        "aclnnDynamicMxQuant (MXFP4)",
    )
    .map_err(|e| Error::Other(format!("MXFP4 dynamic_mx_quant: {e}")))
}

/// MXFP4 W4A4 GEMM `out[rows, n] = a[rows, k] @ b[n, k]^T` over packed codes.
///
/// - `a_codes`/`a_scales`: activation buffers produced by [`dynamic_mx_quant`],
///   sized `[2*rows, k/2]` (E2M1Pair) and `[2*rows, k/32]` (E8M0) — the 2x
///   declarations the 9.1.0 tiling quirk requires; payload lives in the first
///   `rows` rows.
/// - `b_codes`/`b_scales`: weight codes `[n, k/2]` and scales `[n, k/32]`.
///
/// Returns the BF16 `[rows, n]` result as a zero-copy prefix view of an
/// internal `[2*rows, n]` allocation (the op only writes the first `rows`
/// rows; the tail is deliberately left untouched).
pub fn quant_matmul_mx_w4a4(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<Tensor> {
    let a_codes_dims = a_codes.shape().dims();
    let a_scales_dims = a_scales.shape().dims();
    let b_codes_dims = b_codes.shape().dims();
    let b_scales_dims = b_scales.shape().dims();
    if k == 0 || k % 64 != 0 || rows == 0 || n == 0 {
        return Err(mismatch("quant_matmul_mx_w4a4 needs rows,n > 0 and k%64==0"));
    }
    if let Some(bias) = bias {
        if bias.dtype() != DType::F32
            || bias.numel() != n
            || !matches!(bias.shape().dims(), d if d == [n] || d == [1, n])
        {
            return Err(mismatch(format!(
                "MXFP4 bias must be F32 [n] (n={n}), got {:?} {:?}",
                bias.dtype(),
                bias.shape().dims()
            )));
        }
    }
    if a_codes.dtype() != DType::E2M1Pair
        || a_codes_dims != [2 * rows, k / 2]
        || a_scales.dtype() != DType::E8M0
        || a_scales_dims != [2 * rows, k / 32]
        || b_codes.dtype() != DType::E2M1Pair
        || b_codes_dims != [n, k / 2]
        || b_scales.dtype() != DType::E8M0
        || b_scales_dims != [n, k / 32]
    {
        return Err(mismatch(format!(
            "MXFP4 operand shapes mismatch: a_codes {a_codes_dims:?} ({:?}), a_scales {a_scales_dims:?} ({:?}), b_codes {b_codes_dims:?} ({:?}), b_scales {b_scales_dims:?} ({:?}); expected [2*{rows}, {}]/[2*{rows}, {}]/[{n}, {}]/[{n}, {}]",
            a_codes.dtype(),
            a_scales.dtype(),
            b_codes.dtype(),
            b_scales.dtype(),
            k / 2,
            k / 32,
            k / 2,
            k / 32
        )));
    }
    // Fast path: CatLASS MX W4A4 GEMM writes the BF16 [rows, n] output
    // directly (and optionally adds an F32 bias). Falls back to the vendor
    // aclnnQuantMatmulV5 when the shape or library is unavailable.
    #[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
    {
        let out_plain = ctx.allocate_output(Shape::new(vec![rows, n]), DType::BF16)?;
        if crate::ops::npu950::fusions::try_mx_gemm_plain(
            ctx,
            a_codes,
            a_scales,
            b_codes,
            b_scales,
            bias,
            &out_plain,
            rows,
            k,
            n,
        )? {
            return Ok(out_plain);
        }
    }
    // Output: declare [2*rows, n] (the quirk reads/writes the full declared
    // extent) and hand back a zero-copy [rows, n] prefix view.
    let out_full = ctx.allocate_output(Shape::new(vec![2 * rows, n]), DType::BF16)?;
    let out_full = ctx.retain_output(&out_full)?;
    let mut bound: Vec<&Tensor> = vec![a_codes, a_scales, b_codes, b_scales];
    if let Some(bias) = bias {
        bound.push(bias);
    }
    validate_bindings(ctx, &bound, &[&out_full])?;
    let bias_desc = bias.map(|bias| {
        crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
            device_ptr(bias).unwrap_or(0),
            &[n as i64],
            DType::F32,
        )
    });
    let a_codes_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(a_codes)?,
        &[2 * rows as i64, k as i64],
        DType::E2M1Pair,
    );
    let a_scales_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(a_scales)?,
        &[2 * rows as i64, (k / 64) as i64, 2],
        DType::E8M0,
    );
    let b_codes_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(b_codes)?,
        &[n as i64, k as i64],
        DType::E2M1Pair,
    );
    let b_scales_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(b_scales)?,
        &[n as i64, (k / 64) as i64, 2],
        DType::E8M0,
    );
    let out_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(&out_full)?,
        &[2 * rows as i64, n as i64],
        DType::BF16,
    );
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnQuantMatmulV5GetWorkspaceSize(
                a_codes_desc.raw(),
                b_codes_desc.raw(),
                a_scales_desc.raw(),
                b_scales_desc.raw(),
                std::ptr::null(), // yScale
                std::ptr::null(), // x1Offset (unsupported)
                std::ptr::null(), // x2Offset
                std::ptr::null(), // yOffset (unsupported)
                bias_desc.as_ref().map_or(std::ptr::null(), |b| b.raw()),
                false,            // transposeX1
                true,             // transposeX2: weights are [N, K]
                0,                // groupSize: infer MX group (1, 1, 32)
                out_desc.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe {
            crate::runtime::ffi::aclnn::aclnnQuantMatmulV5(ws, size, exec, stream)
        },
        ctx.raw_stream(),
        "aclnnQuantMatmulV5 (MXFP4 W4A4)",
    )
    .map_err(|e| Error::Other(format!("MXFP4 quant_matmul_v5: {e}")))?;
    prefix_rows_view(&out_full, rows, n)
}

/// Zero-copy `[rows, n]` BF16 prefix view over a `[2*rows, n]` tensor.
///
/// Shares the retained allocation owner, so the full buffer outlives the view.
fn prefix_rows_view(full: &Tensor, rows: usize, n: usize) -> Result<Tensor> {
    let Storage::Gpu { handle, .. } = full.storage() else {
        return Err(mismatch("MXFP4 output lacks device storage"));
    };
    let owner = handle.owner().cloned().ok_or_else(|| mismatch("MXFP4 output has no owner"))?;
    let view_len = rows
        .checked_mul(n)
        .and_then(|v| v.checked_mul(DType::BF16.size_in_bytes()))
        .ok_or_else(|| mismatch("MXFP4 output view length overflow"))?;
    let view_handle = unsafe {
        apxinf_core::storage::GpuStorageHandle::from_raw_parts(handle.ptr(), view_len, Some(owner))
    };
    Ok(unsafe {
        Tensor::from_raw_parts_unchecked(
            Shape::new(vec![rows, n]),
            DType::BF16,
            full.device(),
            Storage::Gpu {
                device: full.device(),
                handle: view_handle,
            },
        )
    })
}
/// Fused `x = x1 + x2; y = rms_norm(x, gamma); codes/scales = MXQuant(y)`.
///
/// Writes the BF16 residual sum to `x_out` and the MXFP4 activation payload
/// (first `rows` rows of the doubled-width `codes`/`scales` buffers) for a
/// following [`quant_matmul_mx_w4a4`].
pub fn add_rms_norm_dynamic_mx_quant(
    ctx: &AscendNewContext,
    x1: &Tensor,
    x2: &Tensor,
    gamma: &Tensor,
    eps: f32,
    rows: usize,
    k: usize,
    codes: &Tensor,
    scales: &Tensor,
    x_out: &mut Tensor,
) -> Result<()> {
    let d1 = x1.shape().dims();
    let d2 = x2.shape().dims();
    let gd = gamma.shape().dims();
    if x1.dtype() != DType::BF16
        || x2.dtype() != DType::BF16
        || x_out.dtype() != DType::BF16
        || gamma.dtype() != DType::BF16
        || d1 != [rows, k]
        || d2 != [rows, k]
        || x_out.shape().dims() != [rows, k]
        || gd != [k]
        || k == 0
        || k % 64 != 0
        || codes.dtype() != DType::E2M1Pair
        || codes.size_in_bytes() < rows * k / 2
        || scales.dtype() != DType::E8M0
        || scales.size_in_bytes() < rows * k / 32
    {
        return Err(mismatch(
            "add_rms_norm_dynamic_mx_quant geometry/dtype mismatch",
        ));
    }
    validate_bindings(ctx, &[x1, x2, gamma], &[x_out, codes, scales])?;
    let rstd = ctx.allocate_output(Shape::new(vec![rows, 1]), DType::F32)?;
    let x1_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(x1)?,
        &[rows as i64, k as i64],
        DType::BF16,
    );
    let x2_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(x2)?,
        &[rows as i64, k as i64],
        DType::BF16,
    );
    let gamma_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(gamma)?,
        &[k as i64],
        DType::BF16,
    );
    let y_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(codes)?,
        &[rows as i64, k as i64],
        DType::E2M1Pair,
    );
    let x_out_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(x_out)?,
        &[rows as i64, k as i64],
        DType::BF16,
    );
    let s_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(scales)?,
        &[rows as i64, (k / 64) as i64, 2],
        DType::E8M0,
    );
    let rstd_desc = crate::runtime::acl_tensor::AclTensor::from_device_with_dims(
        device_ptr(&rstd)?,
        &[rows as i64, 1],
        DType::F32,
    );
    let mut round_mode = MX_ROUND_MODE.to_vec();
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize(
                x1_desc.raw(),
                x2_desc.raw(),
                gamma_desc.raw(),
                std::ptr::null(), // beta
                eps as f64,
                0, // scaleAlg: OCP
                round_mode.as_mut_ptr() as *mut std::os::raw::c_char,
                ACL_DST_FLOAT4_E2M1,
                false, // outputRstd
                y_desc.raw(),
                x_out_desc.raw(),
                s_desc.raw(),
                rstd_desc.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe {
            crate::runtime::ffi::aclnn::aclnnAddRmsNormDynamicMxQuant(
                ws, size, exec, stream,
            )
        },
        ctx.raw_stream(),
        "aclnnAddRmsNormDynamicMxQuant (MXFP4)",
    )
    .map_err(|e| Error::Other(format!("MXFP4 add_rms_norm_dynamic_mx_quant: {e}")))
}
