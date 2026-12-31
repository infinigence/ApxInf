//! FP8 W8A8 GEMM — `aclnnQuantMatmulV4` (QuantBatchMatmulV3).
//!
//! `GemmQuantization::Fp8` (defined in this provider's GEMM module) dispatches
//! here; the model layer (`ascend_pi05/model/blocks/fp8_static.rs`) and the
//! device probe (`tests/fp8_probe.rs`) build that variant and call through
//! `gemm()`. Kept as a per-chip copy: providers may not import from another
//! chip's tree (`scripts/check_ascend_architecture.py`), and the ACLNN call is
//! identical for 910B and 950.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::context::AscendNewContext;

use super::{device_ptr, validate_bindings, GemmArgs};

/// FP8 W8A8 GEMM via `aclnnQuantMatmulV4` (QuantBatchMatmulV3).
///
/// x1 = FP8_E4M3FN [M,K] activation codes, x2 = FP8_E4M3FN [K,N] (or [N,K] with
/// `transpose_b`) weight codes, scale = per-output-channel weight scale [N]
/// (F32, or the INT64 `npu_trans_quant_param` encoding for cast-only recipes),
/// optional pertokenScale = F32 [M], out = BF16 [M,N]. `rows` (pertoken) is
/// `None` for cast-only activations (scale = 1), `Some` for dynamic per-token
/// scaling.
pub(super) fn gemm_fp8_w8a8(
    ctx: &AscendNewContext,
    args: &GemmArgs<'_>,
    rows: Option<&Tensor>,
    channels: &Tensor,
    transpose_b: bool,
) -> Result<()> {
    let a = args.a.shape().dims();
    let b = args.b.shape().dims();
    if a.len() != 2 || b.len() != 2 {
        return Err(Error::Other("FP8 GEMM requires rank-2 operands".into()));
    }
    // transposeB: weight is [N,K]; otherwise [K,N]. Out is [M,N] in both cases.
    let (n, k) = if transpose_b {
        (b[0], b[1])
    } else {
        (b[1], b[0])
    };
    if a.contains(&0)
        || b.contains(&0)
        || a[1] != k
        || args.a.dtype() != DType::F8E4M3
        || args.b.dtype() != DType::F8E4M3
        || !matches!(args.out.dtype(), DType::BF16 | DType::F16)
        || args.out.shape().dims() != [a[0], n]
        || !matches!(channels.dtype(), DType::F32 | DType::I64)
        || channels.shape().dims() != [n]
        || args.alpha != 1.0
        || args.output_scale != 1.0
    {
        return Err(Error::Other(
            "FP8 GEMM requires F8E4M3 [M,K]@[K,N]/[N,K], F32/I64 channel scales [N], float [M,N], unit alpha/output_scale".into(),
        ));
    }
    let desc = |t: &Tensor| -> Result<crate::runtime::acl_tensor::AclTensor> {
        Ok(crate::runtime::acl_tensor::AclTensor::from_device(
            device_ptr(t)?,
            t.shape(),
            t.dtype(),
        ))
    };
    let row_raw = match rows {
        Some(r) => {
            if r.dtype() != DType::F32 || r.shape().dims() != [a[0]] {
                return Err(Error::Other(
                    "FP8 GEMM pertoken rows must be F32 [M]".into(),
                ));
            }
            Some(desc(r)?)
        }
        None => None,
    };
    validate_bindings(ctx, &[args.a, args.b, channels], &[args.out])?;
    let (a, b, channel, out) = (
        desc(args.a)?,
        desc(args.b)?,
        desc(channels)?,
        desc(args.out)?,
    );
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnQuantMatmulV4GetWorkspaceSize(
                a.raw(),
                b.raw(),
                channel.raw(),
                std::ptr::null(), // offset: none for FP8
                row_raw.as_ref().map_or(std::ptr::null(), |t| t.raw()),
                std::ptr::null(), // bias: none
                false,            // transposeA
                transpose_b,
                out.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe {
            crate::runtime::ffi::aclnn::aclnnQuantMatmulV4(ws, size, exec, stream)
        },
        ctx.raw_stream(),
        "aclnnQuantMatmulV4 (FP8)",
    )
    .map_err(|e| Error::Other(format!("gemm FP8 W8A8: {e}")))
}
