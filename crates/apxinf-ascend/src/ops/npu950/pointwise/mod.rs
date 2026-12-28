//! Pointwise operations — GeGLU, BiasActivation, EulerUpdate.
//!
//! Uses `aclnnGelu`, `aclnnMul`, `aclnnAdd`, `aclnnMuls`.

use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};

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
    #[cfg(feature = "950-bf16")]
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

/// EulerUpdate: out = state + dt * velocity
fn pointwise_euler_update(ctx: &AscendNewContext, args: PointwiseArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    // Single-launch fused BF16 Euler update on the fixed [50,32] action state.
    #[cfg(feature = "950-bf16")]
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

#[cfg(feature = "950-bf16")]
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
