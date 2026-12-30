//! Pointwise operations — GeGLU, BiasActivation, EulerUpdate.
//!
//! Uses `aclnnGelu`, `aclnnMul`, `aclnnAdd`, `aclnnMuls`.

use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};
#[allow(unused_imports)]
use std::ffi::c_void;

use crate::runtime::execution::context::AscendNewContext;

// ── Args structs ──────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointwiseSemantic {
    /// input [rows, 2*cols] → output [rows, cols] = A * Gelu(B)
    Geglu,
    /// output = activation(input + bias)
    BiasActivation,
    /// output = state + dt * velocity (Euler integration step)
    EulerUpdate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointwiseActivation {
    None,
    Gelu,
    Silu,
}

pub struct PointwiseArgs<'a> {
    pub semantic: PointwiseSemantic,
    pub input: &'a Tensor,
    pub secondary: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
    pub activation: PointwiseActivation,
    pub dt: f32,
    pub output_scale: f32,
}

impl<'a> PointwiseArgs<'a> {
    pub fn new(semantic: PointwiseSemantic, input: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            semantic,
            input,
            secondary: None,
            bias: None,
            out,
            activation: PointwiseActivation::None,
            dt: 0.0,
            output_scale: 1.0,
        }
    }
}

// ── Implementation ────────────────────────────────────────────────────

/// Bias + GELU. The opt-in 910B kernel keeps the baseline's two BF16 round
/// points; otherwise this falls back to the ACLNN Add + Gelu path.
pub fn bias_gelu(
    ctx: &AscendNewContext,
    input: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    #[cfg(any(feature = "950-bf16", feature = "950-mxfp4"))]
    if super::fusions::experiment_flag("v_bias_gelu")
        && super::fusions::supports_bias_gelu(ctx, input, bias, out)
    {
        return super::fusions::enqueue_bias_gelu(ctx, input, bias, out);
    }
    let mut args = PointwiseArgs::new(PointwiseSemantic::BiasActivation, input, out);
    args.bias = Some(bias);
    args.activation = PointwiseActivation::Gelu;
    pointwise(ctx, args)
}

pub fn pointwise(ctx: &AscendNewContext, args: PointwiseArgs<'_>) -> Result<()> {
    match args.semantic {
        PointwiseSemantic::Geglu => pointwise_geglu(ctx, args),
        PointwiseSemantic::BiasActivation => pointwise_bias_activation(ctx, args),
        PointwiseSemantic::EulerUpdate => pointwise_euler_update(ctx, args),
    }
}

/// GeGLU: input [rows, 2*cols] → out [rows, cols] = A * Gelu(B)
fn pointwise_geglu(ctx: &AscendNewContext, args: PointwiseArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();

    let input_dims = args.input.shape().dims();
    let rows = if input_dims.len() == 2 { input_dims[0] } else { 1 };
    let cols = input_dims[input_dims.len() - 1] / 2;

    let input_shape = Shape::new(vec![rows, cols * 2]);
    let out_shape = Shape::new(vec![rows, cols]);

    let input_ptr = device_ptr(args.input)?;
    let out_ptr = device_ptr(args.out)?;

    // Allocate throwaway out_gelu
    let out_gelu = ctx.allocate_output(out_shape.clone(), dtype)?;
    let out_gelu_ptr = device_ptr(&out_gelu)?;

    let acl_input = crate::runtime::acl_tensor::AclTensor::from_device(input_ptr, &input_shape, dtype);
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, &out_shape, dtype);
    let acl_out_gelu = crate::runtime::acl_tensor::AclTensor::from_device(out_gelu_ptr, &out_shape, dtype);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeGluGetWorkspaceSize(
                acl_input.raw(),
                1, // dim=1
                0, // approximate=0 (tanh)
                acl_out.raw(),
                acl_out_gelu.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeGlu(ws, ws_size, exec, s)
        },
        stream,
        "aclnnGeGlu (pointwise)",
    )
    .map_err(|e| Error::Other(format!("pointwise geglu: {e}")))
}

/// BiasActivation: out = activation(input + bias)
fn pointwise_bias_activation(ctx: &AscendNewContext, args: PointwiseArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    let input_ptr = device_ptr(args.input)?;
    let out_ptr = device_ptr(args.out)?;

    // Step 1: out = input + bias (or just use input directly)
    // For activation=None: use aclnnInplaceAdd on out (out += bias)
    // For activation=Gelu/Silu: need tmp buffer, then activation into out
    match args.activation {
        PointwiseActivation::None => {
            if let Some(bias) = args.bias {
                // out = input + bias → first copy input to out, then inplace add bias
                super::aclnn_d2d_copy(out_ptr, input_ptr, shape.numel(), dtype, stream)?;
                super::aclnn_inplace_add(
                    out_ptr,
                    device_ptr(bias)?,
                    &shape,
                    bias.shape(),
                    dtype,
                    stream,
                )?;
            } else {
                // No bias, no activation: just copy input to out
                super::aclnn_d2d_copy(out_ptr, input_ptr, shape.numel(), dtype, stream)?;
            }
            Ok(())
        }
        PointwiseActivation::Gelu | PointwiseActivation::Silu => {
            // Need a temp buffer for the pre-activation tensor
            let tmp = if let Some(bias) = args.bias {
                let tmp = ctx.allocate_output(shape.clone(), dtype)?;
                let acl_input = crate::runtime::acl_tensor::AclTensor::from_device(input_ptr, &shape, dtype);
                let acl_bias = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(bias)?, bias.shape(), dtype);
                let acl_tmp = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(&tmp)?, &shape, dtype);
                let acl_alpha = crate::runtime::acl_tensor::AclScalar::f32(1.0);

                crate::runtime::acl_tensor::run_op(
                    |ws, exec| unsafe {
                        crate::runtime::ffi::aclnn::aclnnAddGetWorkspaceSize(
                            acl_input.raw(),
                            acl_bias.raw(),
                            acl_alpha.raw(),
                            acl_tmp.raw(),
                            ws,
                            exec,
                        )
                    },
                    |ws, ws_size, exec, s| unsafe {
                        crate::runtime::ffi::aclnn::aclnnAdd(ws, ws_size, exec, s)
                    },
                    stream,
                    "aclnnAdd (bias_activation)",
                )
                .map_err(|e| Error::Other(format!("pointwise bias_activation add: {e}")))?;
                tmp
            } else {
                // No bias: copy input to tmp for activation
                let tmp = ctx.allocate_output(shape.clone(), dtype)?;
                super::aclnn_d2d_copy(device_ptr(&tmp)?, input_ptr, shape.numel(), dtype, stream)?;
                tmp
            };

            let tmp_ptr = device_ptr(&tmp)?;
            let acl_tmp = crate::runtime::acl_tensor::AclTensor::from_device(tmp_ptr, &shape, dtype);
            let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, &shape, dtype);

            match args.activation {
                PointwiseActivation::Gelu => {
                    crate::runtime::acl_tensor::run_op(
                        |ws, exec| unsafe {
                            crate::runtime::ffi::aclnn::aclnnGeluGetWorkspaceSize(
                                acl_tmp.raw(),
                                acl_out.raw(),
                                ws,
                                exec,
                            )
                        },
                        |ws, ws_size, exec, s| unsafe {
                            crate::runtime::ffi::aclnn::aclnnGelu(ws, ws_size, exec, s)
                        },
                        stream,
                        "aclnnGelu (bias_activation)",
                    )
                    .map_err(|e| Error::Other(format!("pointwise gelu: {e}")))
                }
                PointwiseActivation::Silu => {
                    crate::runtime::acl_tensor::run_op(
                        |ws, exec| unsafe {
                            crate::runtime::ffi::aclnn::aclnnSiluGetWorkspaceSize(
                                acl_tmp.raw(),
                                acl_out.raw(),
                                ws,
                                exec,
                            )
                        },
                        |ws, ws_size, exec, s| unsafe {
                            crate::runtime::ffi::aclnn::aclnnSilu(ws, ws_size, exec, s)
                        },
                        stream,
                        "aclnnSilu (bias_activation)",
                    )
                    .map_err(|e| Error::Other(format!("pointwise silu: {e}")))
                }
                _ => unreachable!(),
            }
        }
    }
}


// ── Helpers ───────────────────────────────────────────────────────────

fn device_ptr(tensor: &Tensor) -> Result<usize> {
    match tensor.storage() {
        Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Other(format!(
            "expected NPU tensor, got {:?}",
            tensor.device()
        ))),
    }
}

#[cfg(any(feature = "950-bf16", feature = "950-mxfp4"))]
pub(super) mod native;

/// Fused vision FC1 bias + GELU + cast-only F8 epilogue (RegBase).
pub fn vision_bias_gelu_f8(
    ctx: &AscendNewContext,
    input: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    blocks: u32,
) -> Result<()> {
    if input.dtype() != DType::BF16 || bias.dtype() != DType::BF16 || out.dtype() != DType::F8E4M3
        || input.shape().dims().len() != 2
        || input.shape().dims()[1] != 4304
        || bias.numel() != 4304
        || out.shape() != input.shape()
    {
        return Err(Error::Other("vision_bias_gelu_f8 shape/dtype mismatch".into()));
    }
    let rows = input.shape().dims()[0] as u32;
    let code = unsafe {
        native::launch_vision_bias_gelu_f8_reg(
            ctx.raw_stream(),
            device_ptr(input)? as *mut std::ffi::c_void,
            device_ptr(bias)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
            rows,
            4304,
            blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("vision_bias_gelu_f8 launch failed: {code}")));
    }
    Ok(())
}

/// Fused vision FP8 FC1 projection + bias+GELU+F8 epilogue.
///
/// Fixed vision geometry: A [768,1152] F8 codes, weight [4304,1152] F8
/// (transposeB row-major), I64 per-channel scales [4304], BF16 ring workspace
/// (28 blocks x 2 slots x 256 x 256), BF16 bias [4304], output [768,4304] F8.
pub fn vision_fc1_gelu_f8(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    bias: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || a.shape().dims() != [768, 1152]
        || w.shape().dims() != [4304, 1152]
        || scales.shape().dims() != [4304]
        || bias.shape().dims() != [4304]
        || ws.numel() < 28 * 2 * 256 * 256
        || out.shape().dims() != [768, 4304]
    {
        return Err(Error::Other("vision_fc1_gelu_f8 shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_vision_fc1_gelu(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(bias)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("vision_fc1_gelu_f8 launch failed: {code}")));
    }
    Ok(())
}

/// Fused vision FP8 FC1 projection + bias+GELU+F8 epilogue with the
/// preceding Add+LayerNorm+cast-only codes executed as an AIV prologue.
#[allow(clippy::too_many_arguments)]
pub fn vision_fc1_gelu_norm_f8(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    proj: &Tensor,
    residual: &Tensor,
    out_bias: &Tensor,
    norm_gamma: &Tensor,
    norm_beta: &Tensor,
    hidden_out: &Tensor,
    norm_eps: f32,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || proj.dtype() != DType::BF16
        || residual.dtype() != DType::BF16
        || out_bias.dtype() != DType::BF16
        || norm_gamma.dtype() != DType::BF16
        || norm_beta.dtype() != DType::BF16
        || hidden_out.dtype() != DType::BF16
        || a.shape().dims() != [768, 1152]
        || w.shape().dims() != [4304, 1152]
        || scales.shape().dims() != [4304]
        || bias.shape().dims() != [4304]
        || ws.numel() < 28 * 2 * 256 * 256
        || out.shape().dims() != [768, 4304]
        || proj.shape().dims() != [768, 1152]
        || residual.shape().dims() != [768, 1152]
        || out_bias.shape().dims() != [1152]
        || norm_gamma.shape().dims() != [1152]
        || norm_beta.shape().dims() != [1152]
        || hidden_out.shape().dims() != [768, 1152]
        || !norm_eps.is_finite()
    {
        return Err(Error::Other("vision_fc1_gelu_norm_f8 shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_vision_fc1_gelu_norm(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(bias)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
            device_ptr(proj)? as *mut std::ffi::c_void,
            device_ptr(residual)? as *mut std::ffi::c_void,
            device_ptr(out_bias)? as *mut std::ffi::c_void,
            device_ptr(norm_gamma)? as *mut std::ffi::c_void,
            device_ptr(norm_beta)? as *mut std::ffi::c_void,
            device_ptr(hidden_out)? as *mut std::ffi::c_void,
            norm_eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("vision_fc1_gelu_norm_f8 launch failed: {code}")));
    }
    Ok(())
}

/// Fused vision FP8 QKV projection + bias + direct q/k/v scatter.
///
/// Fixed vision geometry: A [768,1152] F8 codes, weight [3456,1152] F8
/// (transposeB row-major), I64 per-channel scales [3456], BF16 bias [3456],
/// and BF16 outputs q/k/v each [768,1152] contiguous.
pub fn vision_qkv_fused(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    bias: &Tensor,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || bias.dtype() != DType::F32
        || q.dtype() != DType::BF16
        || k.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || a.shape().dims() != [768, 1152]
        || w.shape().dims() != [3456, 1152]
        || scales.shape().dims() != [3456]
        || bias.shape().dims() != [3456]
        || !(q.shape().dims() == [768, 1152] || q.shape().dims() == [768, 16, 72])
        || !(k.shape().dims() == [768, 1152] || k.shape().dims() == [768, 16, 72])
        || !(v.shape().dims() == [768, 1152] || v.shape().dims() == [768, 16, 72])
    {
        return Err(Error::Other("vision_qkv_fused shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_vision_qkv_fused(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(bias)? as *mut std::ffi::c_void,
            device_ptr(q)? as *mut std::ffi::c_void,
            device_ptr(k)? as *mut std::ffi::c_void,
            device_ptr(v)? as *mut std::ffi::c_void,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("vision_qkv_fused launch failed: {code}")));
    }
    Ok(())
}

/// Fused vision FP8 QKV projection with the preceding post-FFN
/// Add+LayerNorm+cast-only-F8 epilogue as an AIV prologue.
///
/// Fixed vision geometry: proj/residual/hidden_out [768,1152] BF16,
/// proj_bias/gamma/beta [1152] BF16, F8 codes output [768,1152] into `a`,
/// weight [3456,1152] F8, I64 scales [3456], F32 pre-scaled bias [3456],
/// BF16 outputs q/k/v.
#[allow(clippy::too_many_arguments)]
pub fn vision_qkv_fused_norm(
    ctx: &AscendNewContext,
    proj: &Tensor,
    residual: &Tensor,
    proj_bias: &Tensor,
    norm_gamma: &Tensor,
    norm_beta: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    bias: &Tensor,
    hidden_out: &Tensor,
    a: &Tensor,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
    norm_eps: f32,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || bias.dtype() != DType::F32
        || proj.dtype() != DType::BF16
        || residual.dtype() != DType::BF16
        || proj_bias.dtype() != DType::BF16
        || norm_gamma.dtype() != DType::BF16
        || norm_beta.dtype() != DType::BF16
        || hidden_out.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || k.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || a.shape().dims() != [768, 1152]
        || proj.shape().dims() != [768, 1152]
        || residual.shape().dims() != [768, 1152]
        || proj_bias.shape().dims() != [1152]
        || norm_gamma.shape().dims() != [1152]
        || norm_beta.shape().dims() != [1152]
        || hidden_out.shape().dims() != [768, 1152]
        || w.shape().dims() != [3456, 1152]
        || scales.shape().dims() != [3456]
        || bias.shape().dims() != [3456]
        || !(q.shape().dims() == [768, 1152] || q.shape().dims() == [768, 16, 72])
        || !(k.shape().dims() == [768, 1152] || k.shape().dims() == [768, 16, 72])
        || !(v.shape().dims() == [768, 1152] || v.shape().dims() == [768, 16, 72])
        || !norm_eps.is_finite()
    {
        return Err(Error::Other("vision_qkv_fused_norm shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_vision_qkv_fused_norm(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(bias)? as *mut std::ffi::c_void,
            device_ptr(q)? as *mut std::ffi::c_void,
            device_ptr(k)? as *mut std::ffi::c_void,
            device_ptr(v)? as *mut std::ffi::c_void,
            device_ptr(proj)? as *mut std::ffi::c_void,
            device_ptr(residual)? as *mut std::ffi::c_void,
            device_ptr(proj_bias)? as *mut std::ffi::c_void,
            device_ptr(norm_gamma)? as *mut std::ffi::c_void,
            device_ptr(norm_beta)? as *mut std::ffi::c_void,
            device_ptr(hidden_out)? as *mut std::ffi::c_void,
            norm_eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("vision_qkv_fused_norm launch failed: {code}")));
    }
    Ok(())
}

/// Fused FP8 language gate/up projection + GeGLU -> F8 epilogue.
///
/// Fixed workload geometry: A [951,2048] F8 codes, pair-packed weight
/// [32768,2048] F8 (per 128 output columns: 128 up rows then 128 gate rows),
/// pair-packed I64 per-channel scales [32768], BF16 ring workspace
/// (28 blocks x 2 slots x 256 x 256) and output [951,16384] F8.
pub fn language_gate_up_geglu(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    out: &mut Tensor,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || a.shape().dims() != [951, 2048]
        || w.shape().dims() != [32768, 2048]
        || scales.shape().dims() != [32768]
        || ws.numel() != 28 * 2 * 256 * 256
        || out.shape().dims() != [951, 16384]
    {
        return Err(Error::Other("language_gate_up_geglu shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_lang_gateup_geglu(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("language_gate_up_geglu launch failed: {code}")));
    }
    Ok(())
}

/// Fused FP8 language gate/up + GeGLU with the preceding post-attention
/// Add+RMSNorm+cast-only codes executed as an AIV prologue.
#[allow(clippy::too_many_arguments)]
pub fn language_gate_up_geglu_norm(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    out: &mut Tensor,
    proj: &Tensor,
    residual: &Tensor,
    norm_gamma: &Tensor,
    hidden_out: &Tensor,
    norm_eps: f32,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || proj.dtype() != DType::BF16
        || residual.dtype() != DType::BF16
        || norm_gamma.dtype() != DType::BF16
        || hidden_out.dtype() != DType::BF16
        || a.shape().dims() != [951, 2048]
        || w.shape().dims() != [32768, 2048]
        || scales.shape().dims() != [32768]
        || ws.numel() != 28 * 2 * 256 * 256
        || out.shape().dims() != [951, 16384]
        || proj.shape().dims() != [951, 2048]
        || residual.shape().dims() != [951, 2048]
        || norm_gamma.shape().dims() != [2048]
        || hidden_out.shape().dims() != [951, 2048]
        || !norm_eps.is_finite()
    {
        return Err(Error::Other("language_gate_up_geglu_norm shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_lang_gateup_geglu_norm(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
            device_ptr(proj)? as *mut std::ffi::c_void,
            device_ptr(residual)? as *mut std::ffi::c_void,
            device_ptr(norm_gamma)? as *mut std::ffi::c_void,
            device_ptr(hidden_out)? as *mut std::ffi::c_void,
            norm_eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("language_gate_up_geglu_norm launch failed: {code}")));
    }
    Ok(())
}

/// Fused expert FP8 gate/up projection + GeGLU -> F8 epilogue.
///
/// Fixed action-expert geometry: A [50,1024] F8 codes, pair-packed weight
/// [8192,1024] F8 (per 128 output columns: 128 up rows then 128 gate rows),
/// pair-packed I64 per-channel scales [8192], BF16 ring workspace
/// (blocks x 2 x 64 x 256) and output [50,4096] F8.
pub fn expert_gate_up_geglu(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    out: &mut Tensor,
    blocks: u32,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || a.shape().dims() != [50, 1024]
        || w.shape().dims() != [8192, 1024]
        || scales.shape().dims() != [8192]
        || ws.numel() < (blocks as usize) * 2 * 64 * 256
        || out.shape().dims() != [50, 4096]
    {
        return Err(Error::Other("expert_gate_up_geglu shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_expert_gateup_geglu(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
            blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("expert_gate_up_geglu launch failed: {code}")));
    }
    Ok(())
}

/// Fused expert FP8 gate/up + GeGLU with the row-wise AdaRMS gate/residual/
/// RMSNorm+codes prologue executed inside the same MIX kernel (all AIV lanes
/// cooperate on the 50 rows, then a SyncAll releases the cube phase).
pub struct ExpertGateUpAdarms<'a> {
    pub projection: &'a Tensor,
    pub residual: &'a Tensor,
    pub gate_style: &'a Tensor,
    pub norm_style: &'a Tensor,
    pub hidden_out: &'a Tensor,
    pub eps: f32,
}

pub fn expert_gate_up_geglu_adarms(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    out: &mut Tensor,
    blocks: u32,
    adarms: ExpertGateUpAdarms<'_>,
) -> Result<()> {
    let bf16_shape = |t: &Tensor| t.dtype() == DType::BF16 && t.shape().dims() == [50, 1024];
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || a.shape().dims() != [50, 1024]
        || w.shape().dims() != [8192, 1024]
        || scales.shape().dims() != [8192]
        || ws.numel() < (blocks as usize) * 2 * 64 * 256
        || out.shape().dims() != [50, 4096]
        || !bf16_shape(adarms.projection)
        || !bf16_shape(adarms.residual)
        || !bf16_shape(adarms.hidden_out)
        || adarms.gate_style.dtype() != DType::BF16
        || adarms.gate_style.numel() < 3 * 1024
        || adarms.norm_style.dtype() != DType::BF16
        || adarms.norm_style.numel() < 2 * 1024
        || !adarms.eps.is_finite()
    {
        return Err(Error::Other("expert_gate_up_geglu_adarms shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_expert_gateup_geglu_adarms(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
            blocks,
            device_ptr(adarms.projection)? as *mut std::ffi::c_void,
            device_ptr(adarms.residual)? as *mut std::ffi::c_void,
            device_ptr(adarms.gate_style)? as *mut std::ffi::c_void,
            device_ptr(adarms.norm_style)? as *mut std::ffi::c_void,
            device_ptr(adarms.hidden_out)? as *mut std::ffi::c_void,
            adarms.eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("expert_gate_up_geglu_adarms launch failed: {code}")));
    }
    Ok(())
}

/// Fused expert FP8 gate/up + GeGLU + down projection with the AdaRMS
/// prologue in one MIX kernel (gate/up codes `out` is used as the internal
/// down activation scratch).
pub fn expert_gate_up_down_geglu_adarms(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    out: &mut Tensor,
    blocks: u32,
    adarms: ExpertGateUpAdarms<'_>,
    down_w: &Tensor,
    down_scales: &Tensor,
    down_out: &mut Tensor,
) -> Result<()> {
    let bf16_shape = |t: &Tensor| t.dtype() == DType::BF16 && t.shape().dims() == [50, 1024];
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || out.dtype() != DType::F8E4M3
        || a.shape().dims() != [50, 1024]
        || w.shape().dims() != [8192, 1024]
        || scales.shape().dims() != [8192]
        || ws.numel() < (blocks as usize) * 2 * 64 * 256
        || out.shape().dims() != [50, 4096]
        || !bf16_shape(adarms.projection)
        || !bf16_shape(adarms.residual)
        || !bf16_shape(adarms.hidden_out)
        || adarms.gate_style.dtype() != DType::BF16
        || adarms.gate_style.numel() < 3 * 1024
        || adarms.norm_style.dtype() != DType::BF16
        || adarms.norm_style.numel() < 2 * 1024
        || !adarms.eps.is_finite()
        || down_w.dtype() != DType::F8E4M3
        || down_scales.dtype() != DType::I64
        || down_out.dtype() != DType::BF16
        || down_w.shape().dims() != [1024, 4096]
        || down_scales.shape().dims() != [1024]
        || down_out.shape().dims() != [50, 1024]
    {
        return Err(Error::Other("expert_gate_up_down_geglu_adarms shape/dtype mismatch".into()));
    }
    let code = unsafe {
        native::launch_expert_gateup_down_adarms(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(out)? as *mut std::ffi::c_void,
            blocks,
            device_ptr(adarms.projection)? as *mut std::ffi::c_void,
            device_ptr(adarms.residual)? as *mut std::ffi::c_void,
            device_ptr(adarms.gate_style)? as *mut std::ffi::c_void,
            device_ptr(adarms.norm_style)? as *mut std::ffi::c_void,
            device_ptr(adarms.hidden_out)? as *mut std::ffi::c_void,
            adarms.eps,
            device_ptr(down_w)? as *mut std::ffi::c_void,
            device_ptr(down_scales)? as *mut std::ffi::c_void,
            device_ptr(down_out)? as *mut std::ffi::c_void,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("expert_gate_up_down_geglu_adarms launch failed: {code}")));
    }
    Ok(())
}

/// Fused expert FP8 QKV projection + split + RoPE + cache scatter.
///
/// Fixed action-expert geometry: A [50,1024] F8 codes, packed weight
/// [2560,1024] F8 (per 256-column tile: 8 q heads then k then v), I64 scales
/// [2560], ring workspace (10 x 2 x 64 x 256 BF16), Q output [50,8,256] BF16,
/// and K/V written to the persistent cache at `kv_output_offset`.
pub fn expert_qkv_rope(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    position_offset: usize,
    kv_output_offset: usize,
    rope_theta: f32,
    blocks: u32,
) -> Result<()> {
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || k.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || a.shape().dims() != [50, 1024]
        || w.shape().dims() != [2560, 1024]
        || scales.shape().dims() != [2560]
        || ws.numel() < (blocks as usize) * 2 * 64 * 256
        || q.shape().dims() != [50, 8, 256]
        || k.numel() < (kv_output_offset + 50) * 256
        || v.numel() < (kv_output_offset + 50) * 256
    {
        return Err(Error::Other("expert_qkv_rope shape/dtype mismatch".into()));
    }
    let (cos, sin) = super::rope::cos_sin_pointers(
        ctx, 50, 256, rope_theta, position_offset, 8,
    )?;
    let kv_bytes = kv_output_offset * 256 * 2;
    let k_ptr = device_ptr(k)? + kv_bytes;
    let v_ptr = device_ptr(v)? + kv_bytes;
    let code = unsafe {
        native::launch_expert_qkv_rope(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(q)? as *mut std::ffi::c_void,
            k_ptr as *mut std::ffi::c_void,
            v_ptr as *mut std::ffi::c_void,
            cos as *mut std::ffi::c_void,
            sin as *mut std::ffi::c_void,
            blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("expert_qkv_rope launch failed: {code}")));
    }
    Ok(())
}

/// Fused expert QKV + RoPE with the previous layer's post-down AdaRMS
/// gate/residual/RMSNorm+codes prologue executed in the same MIX kernel.
/// The prologue writes the normalized F8 codes into `a` and the layer's new
/// hidden state into `adarms.hidden_out`, then a SyncAll releases the cube.
pub fn expert_qkv_rope_adarms(
    ctx: &AscendNewContext,
    a: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    ws: &mut Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    position_offset: usize,
    kv_output_offset: usize,
    rope_theta: f32,
    blocks: u32,
    adarms: ExpertGateUpAdarms<'_>,
) -> Result<()> {
    let bf16_shape = |t: &Tensor| t.dtype() == DType::BF16 && t.shape().dims() == [50, 1024];
    if a.dtype() != DType::F8E4M3
        || w.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || ws.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || k.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || a.shape().dims() != [50, 1024]
        || w.shape().dims() != [2560, 1024]
        || scales.shape().dims() != [2560]
        || ws.numel() < (blocks as usize) * 2 * 64 * 256
        || q.shape().dims() != [50, 8, 256]
        || k.numel() < (kv_output_offset + 50) * 256
        || v.numel() < (kv_output_offset + 50) * 256
        || !bf16_shape(adarms.projection)
        || !bf16_shape(adarms.residual)
        || !bf16_shape(adarms.hidden_out)
        || adarms.gate_style.dtype() != DType::BF16
        || adarms.gate_style.numel() < 3 * 1024
        || adarms.norm_style.dtype() != DType::BF16
        || adarms.norm_style.numel() < 2 * 1024
        || !adarms.eps.is_finite()
    {
        return Err(Error::Other("expert_qkv_rope_adarms shape/dtype mismatch".into()));
    }
    let (cos, sin) = super::rope::cos_sin_pointers(
        ctx, 50, 256, rope_theta, position_offset, 8,
    )?;
    let kv_bytes = kv_output_offset * 256 * 2;
    let k_ptr = device_ptr(k)? + kv_bytes;
    let v_ptr = device_ptr(v)? + kv_bytes;
    let code = unsafe {
        native::launch_expert_qkv_rope_adarms(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(w)? as *mut std::ffi::c_void,
            device_ptr(scales)? as *mut std::ffi::c_void,
            device_ptr(ws)? as *mut std::ffi::c_void,
            device_ptr(q)? as *mut std::ffi::c_void,
            k_ptr as *mut std::ffi::c_void,
            v_ptr as *mut std::ffi::c_void,
            cos as *mut std::ffi::c_void,
            sin as *mut std::ffi::c_void,
            blocks,
            device_ptr(adarms.projection)? as *mut std::ffi::c_void,
            device_ptr(adarms.residual)? as *mut std::ffi::c_void,
            device_ptr(adarms.gate_style)? as *mut std::ffi::c_void,
            device_ptr(adarms.norm_style)? as *mut std::ffi::c_void,
            device_ptr(adarms.hidden_out)? as *mut std::ffi::c_void,
            adarms.eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("expert_qkv_rope_adarms launch failed: {code}")));
    }
    Ok(())
}

// ── MXFP4 (950-mxfp4 build) ───────────────────────────────────────────────
// MX-quantized pointwise/norm prologues, epilogues and the fused action /
// vision / language layer blocks consumed by the MXFP4 backbone. Every entry
// is gated by `950-mxfp4`, so the BF16 and FP8 builds compile none of them.

/// EulerUpdate: out = state + dt * velocity
fn pointwise_euler_update(ctx: &AscendNewContext, args: PointwiseArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    // Single-launch fused BF16 Euler update on the fixed [50, 32] action state.
    // `ascend-950-fp8` pulls in `950-bf16`, so the FP8 composition relies on this
    // path too; only the MXFP4 backbone drops it, matching its reference stack.
    #[cfg(all(feature = "950-bf16", not(feature = "950-mxfp4")))]
    if dtype == DType::BF16 && shape.dims() == [50, 32] {
        if let Some(velocity) = args.secondary {
            if super::fusions::try_action_euler(ctx, args.input, velocity, args.out, args.dt)? {
                return Ok(());
            }
        }
    }

    let state_ptr = device_ptr(args.input)?;
    let out_ptr = device_ptr(args.out)?;

    // scaled_velocity = velocity * dt
    let velocity = args.secondary.ok_or_else(|| Error::Other("EulerUpdate requires secondary (velocity)".into()))?;
    let scaled = ctx.allocate_output(shape.clone(), dtype)?;
    let scaled_ptr = device_ptr(&scaled)?;

    let acl_vel = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(velocity)?, velocity.shape(), dtype);
    let acl_scaled = crate::runtime::acl_tensor::AclTensor::from_device(scaled_ptr, &shape, dtype);
    let acl_dt = crate::runtime::acl_tensor::AclScalar::f32(args.dt);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnMulsGetWorkspaceSize(
                acl_vel.raw(),
                acl_dt.raw(),
                acl_scaled.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnMuls(ws, ws_size, exec, s)
        },
        stream,
        "aclnnMuls (euler_update)",
    )
    .map_err(|e| Error::Other(format!("pointwise euler muls: {e}")))?;

    // out = state + scaled_velocity
    let acl_state = crate::runtime::acl_tensor::AclTensor::from_device(state_ptr, &shape, dtype);
    let acl_scaled = crate::runtime::acl_tensor::AclTensor::from_device(scaled_ptr, &shape, dtype);
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, &shape, dtype);
    let acl_alpha = crate::runtime::acl_tensor::AclScalar::f32(1.0);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnAddGetWorkspaceSize(
                acl_state.raw(),
                acl_scaled.raw(),
                acl_alpha.raw(),
                acl_out.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnAdd(ws, ws_size, exec, s)
        },
        stream,
        "aclnnAdd (euler_update)",
    )
    .map_err(|e| Error::Other(format!("pointwise euler add: {e}")))
}


/// Euler integration step `out = state + dt * velocity`, allocating `out`.
///
/// Uses the single-launch Catlass kernel when available and falls back to the
/// two-op ACLNN path (`aclnnMuls` + `aclnnAdd`).
pub fn euler_update(
    ctx: &AscendNewContext,
    state: &Tensor,
    velocity: &Tensor,
    dt: f32,
) -> Result<Tensor> {
    let mut out = ctx.allocate_output(state.shape().clone(), state.dtype())?;
    #[cfg(apxinf_catlass_gemm)]
    if super::fusions::try_euler_update(ctx, state, velocity, &out, dt)? {
        return Ok(out);
    }
    {
        let mut args = PointwiseArgs::new(PointwiseSemantic::EulerUpdate, state, &mut out);
        args.secondary = Some(velocity);
        args.dt = dt;
        pointwise_euler_update(ctx, args)?;
    }
    Ok(out)
}





/// Fused Vision MXFP4 QKV projection + bias + SplitV. Returns Ok(false) on fallback.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn vision_qkv_split_mx(
    ctx: &AscendNewContext,
    input_codes: &Tensor,
    input_scales: &Tensor,
    weights_codes: &Tensor,
    weights_scales: &Tensor,
    bias: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: usize,
    kdim: usize,
    n: usize,
) -> Result<bool> {
    super::fusions::try_vision_qkv_split_mx(
        ctx, input_codes, input_scales, weights_codes, weights_scales, bias,
        q, k, v, rows, kdim, n,
    )
}


/// Fused action first-layer RMSNorm + MXFP4 activation quant.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
pub fn dit_rmsnorm_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    gamma: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    super::fusions::try_dit_rmsnorm_mx_quant(
        ctx, input, gamma, codes, scales, rows, cols, eps,
    )
}


/// Fused Vision residual-add + LayerNorm + MXFP4 activation quant (width 1152).
/// Returns Ok(false) when unsupported so callers fall back.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn layernorm_mx_quant(
    ctx: &AscendNewContext,
    x1: &Tensor,
    x2: Option<&Tensor>,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    hidden_out: Option<&Tensor>,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    super::fusions::try_layernorm_mx_quant(
        ctx, x1, x2, pbias, gamma, beta, hidden_out, codes, scales, rows, cols, eps,
    )
}


/// Fused Vision MXFP4 GEMM + residual-add + LayerNorm + MX quant.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn vision_gemm_layernorm_mx_quant(
    ctx: &AscendNewContext,
    variant: i32,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    proj_hidden: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
) -> Result<bool> {
    super::fusions::try_vision_gemm_layernorm_mx_quant(
        ctx, variant, a_codes, a_scales, b_codes, b_scales, bias, residual, pbias,
        gamma, beta, proj_hidden, codes, scales, rows, k,
    )
}


#[cfg(feature = "950-mxfp4")]
pub fn geglu_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
) -> Result<()> {
    super::fusions::try_geglu_mx_quant(ctx, input, codes, scales, rows, cols)
}


/// Fused vision fc1 MXFP4 GEMM + bias + GELU + pad + activation MX quant.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn vit_fc1_gemm_gelu_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    super::fusions::try_vit_fc1_gemm_gelu_mx(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, codes, scales, rows, k, n,
    )
}


#[cfg(feature = "950-mxfp4")]
pub fn vit_gelu_pad_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
) -> Result<()> {
    super::fusions::try_vit_gelu_pad_mx_quant(ctx, input, codes, scales, rows)
}


#[cfg(feature = "950-mxfp4")]
#[allow(clippy::too_many_arguments)]
pub fn dit_gate_add_rmsnorm_mx_quant(
    ctx: &AscendNewContext,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    eps: f32,
) -> Result<()> {
    super::fusions::try_dit_gate_add_rmsnorm_mx_quant(
        ctx, proj, gate, residual, gamma, hidden_out, codes, scales, rows, eps,
    )
}



/// Fused MXFP4 W4A4 gate/up GEMM + GeGLU + activation MX quant.
/// `n` is the full gate_up output width (2 * GeGLU cols). Returns Ok(false)
/// when the CatLASS kernel library is unavailable / shape unsupported.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn mx_geglu_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    super::fusions::try_mx_geglu_quant(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, out_codes, out_scales,
        rows, k, n,
    )
}



/// Fused MXFP4 language GEMM + residual-add-RMSNorm + activation MX quant.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn mx_gemm_add_rmsnorm_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    super::fusions::try_mx_gemm_add_rmsnorm_quant(
        ctx, a_codes, a_scales, b_codes, b_scales, residual, gamma,
        hidden_out, codes, scales, rows, k, n, eps,
    )
}


/// Fused MXFP4 action gate_up GEMM + GeGLU + activation MX quant.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn action_gateup_geglu_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    scratch: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    super::fusions::try_action_gateup_geglu_mx(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, scratch,
        out_codes, out_scales, rows, k, n,
    )
}


/// Fused MXFP4 action GEMM + gate-add-RMSNorm + activation MX quant.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn mx_gemm_gate_norm_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    super::fusions::try_mx_gemm_gate_norm_quant(
        ctx, a_codes, a_scales, b_codes, b_scales, proj, gate, residual, gamma,
        hidden_out, codes, scales, rows, k, n, eps,
    )
}


/// Fused MXFP4 action GEMM + gate-add-RMSNorm + activation MX quant that also
/// writes the BF16 normalized output (final action layer).
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn mx_gemm_gate_norm_quant_norm(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    norm_out: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    super::fusions::try_mx_gemm_gate_norm_quant_norm(
        ctx, a_codes, a_scales, b_codes, b_scales, proj, gate, residual, gamma,
        hidden_out, codes, scales, norm_out, rows, k, n, eps,
    )
}


/// Fuse vision post-attention quant + outproj/norm2 + fc1/GELU/quant +
/// fc2/norm1/quant into one mixed AIC/AIV kernel launch for a 768x1152 layer.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn vision_layer_post_fused(
    ctx: &AscendNewContext,
    attention: &Tensor,
    residual: &Tensor,
    out_b_codes: &Tensor,
    out_b_scales: &Tensor,
    out_pbias: Option<&Tensor>,
    norm2_gamma: &Tensor,
    norm2_beta: &Tensor,
    fc1_b_codes: &Tensor,
    fc1_b_scales: &Tensor,
    fc1_bias: &Tensor,
    fc2_b_codes: &Tensor,
    fc2_b_scales: &Tensor,
    fc2_bias: &Tensor,
    next_gamma: &Tensor,
    next_beta: &Tensor,
    eps: f32,
) -> Result<Option<VisionLayerPostFusedOutput>> {
    use super::fusions::{try_vision_layer_post_fused, VisionLayerPostFusedArgs};
    let pt = |t: &Tensor| -> Result<*mut c_void> { Ok(device_ptr(t)? as *mut c_void) };
    let dev = apxinf_core::Device::Npu(ctx.device_id());
    let on = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if !eps.is_finite()
        || !on(attention, DType::BF16)
        || !on(residual, DType::BF16)
        || !on(out_b_codes, DType::E2M1Pair)
        || !on(out_b_scales, DType::E8M0)
        || !on(norm2_gamma, DType::BF16)
        || !on(norm2_beta, DType::BF16)
        || !on(fc1_b_codes, DType::E2M1Pair)
        || !on(fc1_b_scales, DType::E8M0)
        || !on(fc1_bias, DType::F32)
        || !on(fc2_b_codes, DType::E2M1Pair)
        || !on(fc2_b_scales, DType::E8M0)
        || !on(fc2_bias, DType::F32)
        || !on(next_gamma, DType::BF16)
        || !on(next_beta, DType::BF16)
    {
        return Ok(None);
    }
    if let Some(b) = out_pbias {
        if !on(b, DType::BF16) { return Ok(None); }
    }
    if attention.shape().dims() != [768, 1152]
        || residual.shape().dims() != [768, 1152]
        || out_b_codes.shape().dims() != [1152, 576]
        || out_b_scales.shape().dims() != [1152, 36]
        || fc1_b_codes.shape().dims() != [4304, 576]
        || fc1_b_scales.shape().dims() != [4304, 36]
        || fc2_b_codes.shape().dims() != [1152, 2176]
        || fc2_b_scales.shape().dims() != [1152, 136]
        || fc1_bias.numel() != 4304
        || fc2_bias.numel() != 1152
        || norm2_gamma.numel() != 1152
        || norm2_beta.numel() != 1152
        || next_gamma.numel() != 1152
        || next_beta.numel() != 1152
    {
        return Ok(None);
    }
    let alloc = |r: usize, c: usize, dt: DType| ctx.allocate_output(Shape::new(vec![r, c]), dt);
    let attn_codes = alloc(768, 576, DType::E2M1Pair)?;
    let attn_scales = alloc(768, 36, DType::E8M0)?;
    let hidden1 = alloc(768, 1152, DType::BF16)?;
    let fc1_in_codes = alloc(768, 576, DType::E2M1Pair)?;
    let fc1_in_scales = alloc(768, 36, DType::E8M0)?;
    let fc1_out_codes = alloc(768, 2176, DType::E2M1Pair)?;
    let fc1_out_scales = alloc(768, 136, DType::E8M0)?;
    let hidden2 = alloc(768, 1152, DType::BF16)?;
    let next_out_codes = alloc(1536, 576, DType::E2M1Pair)?;
    let next_out_scales = alloc(1536, 36, DType::E8M0)?;
    let pbias_ptr = match out_pbias {
        Some(b) => pt(b)?,
        None => std::ptr::null_mut(),
    };
    let args = VisionLayerPostFusedArgs {
        attention: pt(attention)?,
        residual: pt(residual)?,
        attn_codes: pt(&attn_codes)?,
        attn_scales: pt(&attn_scales)?,
        out_b: pt(out_b_codes)?,
        out_bs: pt(out_b_scales)?,
        out_pbias: pbias_ptr,
        norm2_gamma: pt(norm2_gamma)?,
        norm2_beta: pt(norm2_beta)?,
        hidden1: pt(&hidden1)?,
        fc1_in_codes: pt(&fc1_in_codes)?,
        fc1_in_scales: pt(&fc1_in_scales)?,
        fc1_b: pt(fc1_b_codes)?,
        fc1_bs: pt(fc1_b_scales)?,
        fc1_bias: pt(fc1_bias)?,
        fc1_out_codes: pt(&fc1_out_codes)?,
        fc1_out_scales: pt(&fc1_out_scales)?,
        fc2_b: pt(fc2_b_codes)?,
        fc2_bs: pt(fc2_b_scales)?,
        fc2_bias: pt(fc2_bias)?,
        next_gamma: pt(next_gamma)?,
        next_beta: pt(next_beta)?,
        hidden2: pt(&hidden2)?,
        next_out_codes: pt(&next_out_codes)?,
        next_out_scales: pt(&next_out_scales)?,
        eps,
    };
    if !try_vision_layer_post_fused(ctx, &args)? {
        return Ok(None);
    }
    Ok(Some(VisionLayerPostFusedOutput {
        hidden: hidden2,
        codes: next_out_codes,
        scales: next_out_scales,
    }))
}


/// Fuse language post-attention quant + o_proj/norm + gate_up/GeGLU/quant +
/// down/norm into one mixed AIC/AIV kernel launch for the 951x2048 shape.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn language_layer_post_fused(
    ctx: &AscendNewContext,
    attention: &Tensor,
    residual: &Tensor,
    post_gamma: &Tensor,
    out_b_codes: &Tensor,
    out_b_scales: &Tensor,
    gate_b_codes: &Tensor,
    gate_b_scales: &Tensor,
    down_b_codes: &Tensor,
    down_b_scales: &Tensor,
    next_gamma: &Tensor,
    eps: f32,
) -> Result<Option<LanguageLayerPostFusedOutput>> {
    use super::fusions::{try_language_layer_post_fused, LanguageLayerPostFusedArgs};
    let pt = |t: &Tensor| -> Result<*mut c_void> { Ok(device_ptr(t)? as *mut c_void) };
    let dev = apxinf_core::Device::Npu(ctx.device_id());
    let on = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if !eps.is_finite()
        || !on(attention, DType::BF16)
        || !on(residual, DType::BF16)
        || !on(post_gamma, DType::BF16)
        || !on(out_b_codes, DType::E2M1Pair)
        || !on(out_b_scales, DType::E8M0)
        || !on(gate_b_codes, DType::E2M1Pair)
        || !on(gate_b_scales, DType::E8M0)
        || !on(down_b_codes, DType::E2M1Pair)
        || !on(down_b_scales, DType::E8M0)
        || !on(next_gamma, DType::BF16)
    {
        return Ok(None);
    }
    if attention.shape().dims() != [951, 2048]
        || residual.shape().dims() != [951, 2048]
        || out_b_codes.shape().dims() != [2048, 1024]
        || out_b_scales.shape().dims() != [2048, 64]
        || gate_b_codes.shape().dims() != [32768, 1024]
        || gate_b_scales.shape().dims() != [32768, 64]
        || down_b_codes.shape().dims() != [2048, 8192]
        || down_b_scales.shape().dims() != [2048, 512]
        || post_gamma.numel() != 2048
        || next_gamma.numel() != 2048
    {
        return Ok(None);
    }
    let alloc = |r: usize, c: usize, dt: DType| ctx.allocate_output(Shape::new(vec![r, c]), dt);
    let attn_codes = alloc(951, 1024, DType::E2M1Pair)?;
    let attn_scales = alloc(951, 64, DType::E8M0)?;
    let hidden1 = alloc(951, 2048, DType::BF16)?;
    let gate_in_codes = alloc(951, 1024, DType::E2M1Pair)?;
    let gate_in_scales = alloc(951, 64, DType::E8M0)?;
    let gate_out_codes = alloc(951, 8192, DType::E2M1Pair)?;
    let gate_out_scales = alloc(951, 512, DType::E8M0)?;
    let hidden2 = alloc(951, 2048, DType::BF16)?;
    let next_out_codes = alloc(1902, 1024, DType::E2M1Pair)?;
    let next_out_scales = alloc(1902, 64, DType::E8M0)?;
    let args = LanguageLayerPostFusedArgs {
        attention: pt(attention)?,
        residual: pt(residual)?,
        post_gamma: pt(post_gamma)?,
        attn_codes: pt(&attn_codes)?,
        attn_scales: pt(&attn_scales)?,
        out_b: pt(out_b_codes)?,
        out_bs: pt(out_b_scales)?,
        hidden1: pt(&hidden1)?,
        gate_in_codes: pt(&gate_in_codes)?,
        gate_in_scales: pt(&gate_in_scales)?,
        gate_b: pt(gate_b_codes)?,
        gate_bs: pt(gate_b_scales)?,
        gate_out_codes: pt(&gate_out_codes)?,
        gate_out_scales: pt(&gate_out_scales)?,
        down_b: pt(down_b_codes)?,
        down_bs: pt(down_b_scales)?,
        next_gamma: pt(next_gamma)?,
        hidden2: pt(&hidden2)?,
        next_out_codes: pt(&next_out_codes)?,
        next_out_scales: pt(&next_out_scales)?,
        eps,
    };
    if !try_language_layer_post_fused(ctx, &args)? {
        return Ok(None);
    }
    Ok(Some(LanguageLayerPostFusedOutput {
        hidden: hidden2,
        codes: next_out_codes,
        scales: next_out_scales,
    }))
}



/// Result of the fully fused action-expert layer.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
pub struct ActionLayerFusedOutput {
    pub hidden: Tensor,
    pub codes: Tensor,
    pub scales: Tensor,
    pub norm_out: Option<Tensor>,
}


/// Result of the fused vision post-attention chain.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
pub struct VisionLayerPostFusedOutput {
    pub hidden: Tensor,
    pub codes: Tensor,
    pub scales: Tensor,
}


/// Result of the fused language post-attention chain.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
pub struct LanguageLayerPostFusedOutput {
    pub hidden: Tensor,
    pub codes: Tensor,
    pub scales: Tensor,
}


/// Fully fused action-expert transformer layer (QKV+RoPE, MQA, output norm,
/// gate_up GeGLU, down norm) in one mixed AIC/AIV kernel.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn action_layer_fused(
    ctx: &AscendNewContext,
    in_codes: &Tensor,
    in_scales: &Tensor,
    qkv_b_codes: &Tensor,
    qkv_b_scales: &Tensor,
    qkv_bias: &Tensor,
    position_offset: usize,
    theta: f32,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    attention_gate: &Tensor,
    output_b_codes: &Tensor,
    output_b_scales: &Tensor,
    residual: &Tensor,
    post_gamma: &Tensor,
    gateup_b_codes: &Tensor,
    gateup_b_scales: &Tensor,
    gateup_bias: &Tensor,
    mlp_gate: &Tensor,
    down_b_codes: &Tensor,
    down_b_scales: &Tensor,
    next_gamma: &Tensor,
    emit_norm: bool,
    eps: f32,
) -> Result<Option<ActionLayerFusedOutput>> {
    use super::fusions::{try_action_layer_fused, ActionLayerFusedArgs};
    let pt = |t: &Tensor| -> Result<*mut c_void> { Ok(device_ptr(t)? as *mut c_void) };
    let dev = apxinf_core::Device::Npu(ctx.device_id());
    let on = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    let rows = 50usize;
    if !eps.is_finite()
        || !on(in_codes, DType::E2M1Pair)
        || !on(in_scales, DType::E8M0)
        || !on(qkv_b_codes, DType::E2M1Pair)
        || !on(qkv_b_scales, DType::E8M0)
        || !on(qkv_bias, DType::F32)
        || !on(key_cache, DType::BF16)
        || !on(value_cache, DType::BF16)
        || !on(attention_gate, DType::BF16)
        || !on(output_b_codes, DType::E2M1Pair)
        || !on(output_b_scales, DType::E8M0)
        || !on(residual, DType::BF16)
        || !on(post_gamma, DType::BF16)
        || !on(gateup_b_codes, DType::E2M1Pair)
        || !on(gateup_b_scales, DType::E8M0)
        || !on(gateup_bias, DType::F32)
        || !on(mlp_gate, DType::BF16)
        || !on(down_b_codes, DType::E2M1Pair)
        || !on(down_b_scales, DType::E8M0)
        || !on(next_gamma, DType::BF16)
    {
        return Ok(None);
    }
    if in_codes.shape().dims() != [2 * rows, 512]
        || in_scales.shape().dims() != [2 * rows, 32]
        || qkv_b_codes.shape().dims() != [2560, 512]
        || qkv_b_scales.shape().dims() != [2560, 32]
        || qkv_bias.numel() != 2560
        || output_b_codes.shape().dims() != [1024, 1024]
        || output_b_scales.shape().dims() != [1024, 64]
        || gateup_b_codes.shape().dims() != [8192, 512]
        || gateup_b_scales.shape().dims() != [8192, 32]
        || gateup_bias.numel() != 8192
        || down_b_codes.shape().dims() != [1024, 2048]
        || down_b_scales.shape().dims() != [1024, 128]
        || attention_gate.numel() != rows * 1024
        || residual.numel() != rows * 1024
        || mlp_gate.numel() != rows * 1024
        || post_gamma.numel() != 1024
        || next_gamma.numel() != 1024
    {
        return Ok(None);
    }
    let kv_rows = cache_offset.checked_add(rows).unwrap_or(usize::MAX);
    if kv_rows > 1001 || key_cache.numel() < 1001 * 256 || value_cache.numel() < 1001 * 256 {
        return Ok(None);
    }
    let alloc_act = |k: usize| -> Result<(Tensor, Tensor)> {
        let codes = ctx.allocate_output(
            Shape::new(vec![2 * rows, k / 2]), DType::E2M1Pair)?;
        let scales = ctx.allocate_output(
            Shape::new(vec![2 * rows, k / 32]), DType::E8M0)?;
        Ok((codes, scales))
    };
    let (attn_codes, attn_scales) = alloc_act(2048)?;
    let (out_codes, out_scales) = alloc_act(1024)?;
    let (gateup_out_codes, gateup_out_scales) = alloc_act(4096)?;
    let (down_out_codes, down_out_scales) = alloc_act(1024)?;
    let q_out = ctx.allocate_output(Shape::new(vec![rows, 8, 256]), DType::BF16)?;
    let hidden1 = ctx.allocate_output(Shape::new(vec![rows, 1024]), DType::BF16)?;
    let hidden2 = ctx.allocate_output(Shape::new(vec![rows, 1024]), DType::BF16)?;
    let gateup_scratch = ctx.allocate_output(Shape::new(vec![rows, 8192]), DType::BF16)?;
    let norm_out = if emit_norm {
        Some(ctx.allocate_output(Shape::new(vec![rows, 1024]), DType::BF16)?)
    } else {
        None
    };
    let need_alloc = ctx.action_attn_scratch.borrow().is_none();
    if need_alloc {
        let logits = ctx.allocate_output(Shape::new(vec![400, 1001]), DType::BF16)?;
        let probs = ctx.allocate_output(Shape::new(vec![400, 1001]), DType::BF16)?;
        let partial = ctx.allocate_output(Shape::new(vec![4, 400, 256]), DType::F32)?;
        *ctx.action_attn_scratch.borrow_mut() = Some((logits, probs, partial));
    }
    let (probs, partial) = {
        let cache = ctx.action_attn_scratch.borrow();
        let (_, p, pt) = cache.as_ref().unwrap();
        (p.clone(), pt.clone())
    };
    let (cos_ptr, sin_ptr, _) =
        super::rope::get_or_compute_cos_sin_heads(ctx, rows, 256, theta, position_offset, 1)?;
    let k_base = device_ptr(key_cache)?;
    let v_base = device_ptr(value_cache)?;
    let kv_offset_bytes = cache_offset * 256 * 2;
    let norm_ptr = match &norm_out {
        Some(t) => pt(t)?,
        None => std::ptr::null_mut(),
    };
    let args = ActionLayerFusedArgs {
        in_codes: pt(in_codes)?,
        in_scales: pt(in_scales)?,
        qkv_b: pt(qkv_b_codes)?,
        qkv_bs: pt(qkv_b_scales)?,
        qkv_bias: pt(qkv_bias)?,
        cos: cos_ptr as *mut c_void,
        sin: sin_ptr as *mut c_void,
        q_out: pt(&q_out)?,
        k_write: (k_base + kv_offset_bytes) as *mut c_void,
        v_write: (v_base + kv_offset_bytes) as *mut c_void,
        k_base: k_base as *mut c_void,
        v_base: v_base as *mut c_void,
        probs: pt(&probs)?,
        partial: pt(&partial)?,
        attn_codes: pt(&attn_codes)?,
        attn_scales: pt(&attn_scales)?,
        output_b: pt(output_b_codes)?,
        output_bs: pt(output_b_scales)?,
        attention_gate: pt(attention_gate)?,
        residual: pt(residual)?,
        post_gamma: pt(post_gamma)?,
        hidden1: pt(&hidden1)?,
        out_codes: pt(&out_codes)?,
        out_scales: pt(&out_scales)?,
        gateup_b: pt(gateup_b_codes)?,
        gateup_bs: pt(gateup_b_scales)?,
        gateup_bias: pt(gateup_bias)?,
        gateup_scratch: pt(&gateup_scratch)?,
        gateup_out_codes: pt(&gateup_out_codes)?,
        gateup_out_scales: pt(&gateup_out_scales)?,
        down_b: pt(down_b_codes)?,
        down_bs: pt(down_b_scales)?,
        mlp_gate: pt(mlp_gate)?,
        next_gamma: pt(next_gamma)?,
        hidden2: pt(&hidden2)?,
        down_out_codes: pt(&down_out_codes)?,
        down_out_scales: pt(&down_out_scales)?,
        norm_out: norm_ptr,
        eps,
    };
    if !try_action_layer_fused(ctx, &args)? {
        return Ok(None);
    }
    Ok(Some(ActionLayerFusedOutput {
        hidden: hidden2,
        codes: down_out_codes,
        scales: down_out_scales,
        norm_out,
    }))
}
