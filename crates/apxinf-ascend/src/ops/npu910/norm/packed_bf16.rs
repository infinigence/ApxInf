//! Normalization operations — RMSNorm, LayerNorm, and fused residual+norm variants.
//!
//! Uses `aclnnRmsNorm`, `aclnnLayerNorm`, `aclnnAddRmsNorm`, and compositions
//! of `aclnnAdd` / `aclnnAddcmul` for the adaptive variants.

use std::cell::RefCell;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

// ── Args structs ──────────────────────────────────────────────────────

pub struct RmsNormArgs<'a> {
    pub input: &'a Tensor,
    pub weight: &'a Tensor,
    pub normalized: &'a mut Tensor,
    pub eps: f32,
    pub output_scale: f32,
}

impl<'a> RmsNormArgs<'a> {
    pub fn new(input: &'a Tensor, weight: &'a Tensor, normalized: &'a mut Tensor, eps: f32) -> Self {
        Self { input, weight, normalized, eps, output_scale: 1.0 }
    }
}

pub struct LayerNormArgs<'a> {
    pub input: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub normalized: &'a mut Tensor,
    pub eps: f32,
    pub output_scale: f32,
}

impl<'a> LayerNormArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        weight: &'a Tensor,
        bias: &'a Tensor,
        normalized: &'a mut Tensor,
        eps: f32,
    ) -> Self {
        Self { input, weight, bias, normalized, eps, output_scale: 1.0 }
    }
}

pub struct AdaptiveRmsNormArgs<'a> {
    pub input: &'a Tensor,
    pub norm_style: &'a Tensor,
    pub normalized: &'a mut Tensor,
    pub eps: f32,
    pub output_scale: f32,
}

impl<'a> AdaptiveRmsNormArgs<'a> {
    pub fn new(input: &'a Tensor, norm_style: &'a Tensor, normalized: &'a mut Tensor, eps: f32) -> Self {
        Self { input, norm_style, normalized, eps, output_scale: 1.0 }
    }
}

pub struct BiasResidualArgs<'a> {
    pub input: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub residual: &'a Tensor,
    pub hidden: &'a mut Tensor,
}

impl<'a> BiasResidualArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        bias: Option<&'a Tensor>,
        residual: &'a Tensor,
        hidden: &'a mut Tensor,
    ) -> Self {
        Self { input, bias, residual, hidden }
    }
}

pub struct BiasResidualRmsNormArgs<'a> {
    pub input: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub residual: &'a Tensor,
    pub weight: &'a Tensor,
    pub hidden: &'a mut Tensor,
    pub normalized: &'a mut Tensor,
    pub eps: f32,
    pub output_scale: f32,
}

impl<'a> BiasResidualRmsNormArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        bias: Option<&'a Tensor>,
        residual: &'a Tensor,
        weight: &'a Tensor,
        hidden: &'a mut Tensor,
        normalized: &'a mut Tensor,
        eps: f32,
    ) -> Self {
        Self { input, bias, residual, weight, hidden, normalized, eps, output_scale: 1.0 }
    }
}

// ── All-ones weight cache (RI-capture compatible) ────────────────────

struct OnesWeightCache {
    key: (usize, u8),
    tensor: Tensor,
}

thread_local! {
    static ONES_WEIGHT_CACHE: RefCell<Option<OnesWeightCache>> = const { RefCell::new(None) };
}

fn get_or_create_ones_weight(ctx: &AscendNewContext, cols: usize, dtype: DType) -> Result<Tensor> {
    let key = (cols, dtype as u8);
    let cached = ONES_WEIGHT_CACHE.with(|c| {
        c.borrow().as_ref().map_or(false, |e| e.key == key)
    });
    if cached {
        return ONES_WEIGHT_CACHE.with(|c| Ok(c.borrow().as_ref().unwrap().tensor.clone()));
    }

    let weight_shape = Shape::new(vec![cols]);
    let bytes: Vec<u8> = match dtype {
        DType::F32 => {
            let v: Vec<f32> = vec![1.0; cols];
            bytemuck::cast_slice(&v).to_vec()
        }
        DType::BF16 => {
            let v: Vec<u16> = vec![0x3F80; cols];
            bytemuck::cast_slice(&v).to_vec()
        }
        DType::F16 => {
            let v: Vec<u16> = vec![0x3C00; cols];
            bytemuck::cast_slice(&v).to_vec()
        }
        _ => return Err(Error::Other("ones_weight: unsupported dtype".into())),
    };
    let cpu_weight = Tensor::from_raw(weight_shape, dtype, Device::Cpu, bytes)?;
    let tensor = crate::runtime::execution::transfers::to_npu(&cpu_weight, ctx.device_id())?;
    ONES_WEIGHT_CACHE.with(|c| {
        *c.borrow_mut() = Some(OnesWeightCache { key, tensor: tensor.clone() });
    });
    Ok(tensor)
}

pub struct BiasResidualLayerNormArgs<'a> {
    pub input: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub residual: &'a Tensor,
    pub weight: &'a Tensor,
    pub norm_bias: &'a Tensor,
    pub hidden: &'a mut Tensor,
    pub normalized: &'a mut Tensor,
    pub eps: f32,
    pub output_scale: f32,
}

impl<'a> BiasResidualLayerNormArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        bias: Option<&'a Tensor>,
        residual: &'a Tensor,
        weight: &'a Tensor,
        norm_bias: &'a Tensor,
        hidden: &'a mut Tensor,
        normalized: &'a mut Tensor,
        eps: f32,
    ) -> Self {
        Self { input, bias, residual, weight, norm_bias, hidden, normalized, eps, output_scale: 1.0 }
    }
}

pub struct AdaGateResidualArgs<'a> {
    pub input: &'a Tensor,
    pub residual: &'a Tensor,
    pub gate_style: &'a Tensor,
    pub hidden: &'a mut Tensor,
}

impl<'a> AdaGateResidualArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        residual: &'a Tensor,
        gate_style: &'a Tensor,
        hidden: &'a mut Tensor,
    ) -> Self {
        Self { input, residual, gate_style, hidden }
    }
}

pub struct AdaGateResidualRmsNormArgs<'a> {
    pub input: &'a Tensor,
    pub residual: &'a Tensor,
    pub norm_style: &'a Tensor,
    pub gate_style: &'a Tensor,
    pub hidden: &'a mut Tensor,
    pub normalized: &'a mut Tensor,
    pub eps: f32,
    pub output_scale: f32,
}

impl<'a> AdaGateResidualRmsNormArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        residual: &'a Tensor,
        norm_style: &'a Tensor,
        gate_style: &'a Tensor,
        hidden: &'a mut Tensor,
        normalized: &'a mut Tensor,
        eps: f32,
    ) -> Self {
        Self { input, residual, norm_style, gate_style, hidden, normalized, eps, output_scale: 1.0 }
    }
}

pub struct BiasThenResidualArgs<'a> {
    pub input: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub residual: &'a Tensor,
    pub hidden: &'a mut Tensor,
}

impl<'a> BiasThenResidualArgs<'a> {
    pub fn new(
        input: &'a Tensor,
        bias: Option<&'a Tensor>,
        residual: &'a Tensor,
        hidden: &'a mut Tensor,
    ) -> Self {
        Self { input, bias, residual, hidden }
    }
}

// ── Implementations ───────────────────────────────────────────────────

/// RMS normalization via `aclnnRmsNorm`.
pub fn rms_norm(ctx: &AscendNewContext, args: RmsNormArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    // rstd output: non-reduced dimensions match input, reduced last dim is 1 (FP32)
    let mut rstd_dims = shape.dims().to_vec();
    if let Some(last) = rstd_dims.last_mut() {
        *last = 1;
    }
    let rstd = ctx.allocate_output(Shape::new(rstd_dims), DType::F32)?;

    let acl_input = acl_tensor(args.input, dtype);
    let acl_weight = acl_tensor(args.weight, dtype);
    let acl_out = acl_tensor(args.normalized, dtype);
    let acl_rstd = acl_tensor(&rstd, DType::F32);

    run_op(
        |ws, exec| unsafe {
            ffi::aclnnRmsNormGetWorkspaceSize(
                acl_input.raw(),
                acl_weight.raw(),
                args.eps as f64,
                acl_out.raw(),
                acl_rstd.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { ffi::aclnnRmsNorm(ws, ws_size, exec, s) },
        stream,
        "aclnnRmsNorm",
    )
    .map_err(|e| Error::Other(format!("rms_norm: {e}")))
}

/// Layer normalization via `aclnnLayerNorm`.
pub fn layer_norm(ctx: &AscendNewContext, args: LayerNormArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    // mean and rstd outputs (not used, but required by the API)
    let norm_dims = shape.dims();
    let norm_shape_dim = norm_dims[norm_dims.len() - 1];
    let rows = shape.numel() / norm_shape_dim;
    let mean = ctx.allocate_output(Shape::new(vec![rows, 1]), DType::F32)?;
    let rstd = ctx.allocate_output(Shape::new(vec![rows, 1]), DType::F32)?;

    let acl_input = acl_tensor(args.input, dtype);
    let acl_weight = acl_tensor(args.weight, dtype);
    let acl_bias = acl_tensor(args.bias, dtype);
    let acl_out = acl_tensor(args.normalized, dtype);
    let acl_mean = acl_tensor(&mean, DType::F32);
    let acl_rstd = acl_tensor(&rstd, DType::F32);

    let norm_shape_arr: Vec<i64> = vec![norm_shape_dim as i64];
    let norm_shape = crate::runtime::acl_tensor::AclIntArray::new(&norm_shape_arr);

    run_op(
        |ws, exec| unsafe {
            ffi::aclnnLayerNormGetWorkspaceSize(
                acl_input.raw(),
                norm_shape.raw(),
                acl_weight.raw(),
                acl_bias.raw(),
                args.eps as f64,
                acl_out.raw(),
                acl_mean.raw(),
                acl_rstd.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { ffi::aclnnLayerNorm(ws, ws_size, exec, s) },
        stream,
        "aclnnLayerNorm",
    )
    .map_err(|e| Error::Other(format!("layer_norm: {e}")))
}

/// Adaptive RMS norm: split norm_style into scale + shift, then
/// `normalized = rms_norm(input) * scale + shift`.
pub fn adaptive_rms_norm(ctx: &AscendNewContext, args: AdaptiveRmsNormArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    // norm_style is [1, 2*cols] → split into scale [cols] and shift [cols]
    let cols = shape.dims()[shape.dims().len() - 1];
    let norm_style_dims = args.norm_style.shape().dims();
    let style_cols = norm_style_dims[norm_style_dims.len() - 1];
    assert_eq!(style_cols, 2 * cols, "norm_style last dim must be 2*cols");

    // Step 1: RMS norm
    // Use a dummy weight of ones for the rms_norm call.
    // Cached on device — warmup pass computes + H2D, capture pass reuses
    // cached device pointer (no H2D during RI capture).
    let weight = get_or_create_ones_weight(ctx, cols, dtype)?;

    let mut rstd_dims = shape.dims().to_vec();
    if let Some(last) = rstd_dims.last_mut() {
        *last = 1;
    }
    let rstd = ctx.allocate_output(Shape::new(rstd_dims), DType::F32)?;
    let acl_input = acl_tensor(args.input, dtype);
    let acl_weight = acl_tensor(&weight, dtype);
    let acl_out = acl_tensor(args.normalized, dtype);
    let acl_rstd = acl_tensor(&rstd, DType::F32);

    run_op(
        |ws, exec| unsafe {
            ffi::aclnnRmsNormGetWorkspaceSize(
                acl_input.raw(),
                acl_weight.raw(),
                args.eps as f64,
                acl_out.raw(),
                acl_rstd.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { ffi::aclnnRmsNorm(ws, ws_size, exec, s) },
        stream,
        "aclnnRmsNorm (adaptive)",
    )
    .map_err(|e| Error::Other(format!("adaptive_rms_norm rms: {e}")))?;

    // The contiguous norm style stores scale followed by shift.
    let style = crate::runtime::execution::buffer::AscendBuffer::from_tensor(args.norm_style)?;
    let vector_bytes = cols * dtype.size_in_bytes();
    let vector_shape = Shape::new(vec![cols]);
    let scale = style.view(0, vector_bytes)?.as_tensor(vector_shape.clone(), dtype)?;
    let shift = style.view(vector_bytes, vector_bytes)?.as_tensor(vector_shape, dtype)?;

    // Compose normalized * (1 + scale) as normalized + normalized * scale.
    let scaled = ctx.allocate_output(shape, dtype)?;
    add_product(ctx, args.normalized, args.normalized, &scale, &scaled)?;

    // Apply the shift after storing the scaled result.
    let acl_scaled = acl_tensor(&scaled, dtype);
    let acl_shift = acl_tensor(&shift, dtype);
    let acl_out = acl_tensor(args.normalized, dtype);
    let acl_alpha = crate::runtime::acl_tensor::AclScalar::f32(1.0);

    run_op(
        |ws, exec| unsafe {
            ffi::aclnnAddGetWorkspaceSize(
                acl_scaled.raw(),
                acl_shift.raw(),
                acl_alpha.raw(),
                acl_out.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { ffi::aclnnAdd(ws, ws_size, exec, s) },
        stream,
        "aclnnAdd (adaptive shift)",
    )
    .map_err(|e| Error::Other(format!("adaptive_rms_norm add: {e}")))
}

/// Bias + residual: `hidden = (input + bias) + residual`.
/// Uses `aclnnAdd` twice (or once if bias is None).
/// NOTE: aclnnAdd does not support in-place (self == out → 161002).
/// When bias is present, the second add (hidden + residual → hidden) needs
/// a temp buffer because `hidden` is both input and output.
pub fn bias_residual(ctx: &AscendNewContext, args: BiasResidualArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    let acl_input = acl_tensor(args.input, dtype);
    let acl_out = acl_tensor(args.hidden, dtype);
    let acl_alpha = crate::runtime::acl_tensor::AclScalar::f32(1.0);

    if let Some(bias) = args.bias {
        // hidden = input + bias
        let acl_bias = acl_tensor(bias, dtype);
        run_op(
            |ws, exec| unsafe {
                ffi::aclnnAddGetWorkspaceSize(
                    acl_input.raw(),
                    acl_bias.raw(),
                    acl_alpha.raw(),
                    acl_out.raw(),
                    ws,
                    exec,
                )
            },
            |ws, ws_size, exec, s| unsafe { ffi::aclnnAdd(ws, ws_size, exec, s) },
            stream,
            "aclnnAdd (bias_residual bias)",
        )
        .map_err(|e| Error::Other(format!("bias_residual add bias: {e}")))?;

        // hidden += residual via aclnnInplaceAdd (avoids temp buffer + copy-back)
        super::super::aclnn_inplace_add(
            device_ptr(args.hidden)?,
            device_ptr(args.residual)?,
            &shape,
            args.residual.shape(),
            dtype,
            stream,
        )
        .map_err(|e| Error::Other(format!("bias_residual inplace add: {e}")))
    } else {
        // hidden = input + residual (input ≠ hidden, safe)
        let acl_res = acl_tensor(args.residual, dtype);
        run_op(
            |ws, exec| unsafe {
                ffi::aclnnAddGetWorkspaceSize(
                    acl_input.raw(),
                    acl_res.raw(),
                    acl_alpha.raw(),
                    acl_out.raw(),
                    ws,
                    exec,
                )
            },
            |ws, ws_size, exec, s| unsafe { ffi::aclnnAdd(ws, ws_size, exec, s) },
            stream,
            "aclnnAdd (bias_residual)",
        )
        .map_err(|e| Error::Other(format!("bias_residual: {e}")))
    }
}

/// Fused bias + residual + RMS norm via `aclnnAddRmsNorm`.
///
/// `x = (input + bias) + residual`; `hidden = x`; `normalized = x / RMS(x) * weight`.
/// When bias is present, we add bias first, then use AddRmsNorm for the residual+norm.
pub fn bias_residual_rms_norm(ctx: &AscendNewContext, args: BiasResidualRmsNormArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.input.dtype();
    let shape = args.input.shape().clone();

    // rstd output: must be 2D [rows, 1] for aclnnAddRmsNorm
    let cols = shape.dims()[shape.dims().len() - 1];
    let rows = shape.numel() / cols;
    let rstd = ctx.allocate_output(Shape::new(vec![rows, 1]), DType::F32)?;

    if let Some(bias) = args.bias {
        // Step 1: input += bias in-place (avoids tmp buffer allocation + D2D write/read).
        // Safe because `args.input` is a fresh GEMM output (projection), not reused
        // after this call — verified at the bf16.rs:587-595 call site.
        super::super::aclnn_inplace_add(
            device_ptr(args.input)?,
            device_ptr(bias)?,
            &shape,
            bias.shape(),
            dtype,
            stream,
        )
        .map_err(|e| Error::Other(format!("bias_residual_rms_norm inplace bias: {e}")))?;

        // Step 2: AddRmsNorm(input, residual, weight) → hidden, normalized, rstd
        let acl_input = acl_tensor(args.input, dtype);
        let acl_res = acl_tensor(args.residual, dtype);
        let acl_weight = acl_tensor(args.weight, dtype);
        let acl_hidden = acl_tensor(args.hidden, dtype);
        let acl_norm = acl_tensor(args.normalized, dtype);
        let acl_rstd = acl_tensor(&rstd, DType::F32);

        run_op(
            |ws, exec| unsafe {
                ffi::aclnnAddRmsNormGetWorkspaceSize(
                    acl_input.raw(),
                    acl_res.raw(),
                    acl_weight.raw(),
                    args.eps as f64,
                    acl_norm.raw(),
                    acl_rstd.raw(),
                    acl_hidden.raw(),
                    ws,
                    exec,
                )
            },
            |ws, ws_size, exec, s| unsafe { ffi::aclnnAddRmsNorm(ws, ws_size, exec, s) },
            stream,
            "aclnnAddRmsNorm",
        )
        .map_err(|e| Error::Other(format!("bias_residual_rms_norm: {e}")))
    } else {
        // No bias: AddRmsNorm(input, residual, weight) → hidden, normalized, rstd
        let acl_input = acl_tensor(args.input, dtype);
        let acl_res = acl_tensor(args.residual, dtype);
        let acl_weight = acl_tensor(args.weight, dtype);
        let acl_hidden = acl_tensor(args.hidden, dtype);
        let acl_norm = acl_tensor(args.normalized, dtype);
        let acl_rstd = acl_tensor(&rstd, DType::F32);

        run_op(
            |ws, exec| unsafe {
                ffi::aclnnAddRmsNormGetWorkspaceSize(
                    acl_input.raw(),
                    acl_res.raw(),
                    acl_weight.raw(),
                    args.eps as f64,
                    acl_norm.raw(),
                    acl_rstd.raw(),
                    acl_hidden.raw(),
                    ws,
                    exec,
                )
            },
            |ws, ws_size, exec, s| unsafe { ffi::aclnnAddRmsNorm(ws, ws_size, exec, s) },
            stream,
            "aclnnAddRmsNorm",
        )
        .map_err(|e| Error::Other(format!("bias_residual_rms_norm: {e}")))
    }
}

/// Bias + residual + Layer norm.
pub fn bias_residual_layer_norm(ctx: &AscendNewContext, args: BiasResidualLayerNormArgs<'_>) -> Result<()> {
    #[cfg(feature = "910b-bf16")]
    if let Some(bias) = args.bias {
        if [args.input, args.residual, &*args.hidden, &*args.normalized]
            .iter()
            .all(|tensor| tensor.shape().dims() == [768, 1152]
                && tensor.dtype() == DType::BF16
                && tensor.device() == Device::Npu(ctx.device_id()))
            && [bias, args.weight, args.norm_bias].iter().all(|tensor| {
                tensor.shape().dims() == [1152]
                    && tensor.dtype() == DType::BF16
                    && tensor.device() == Device::Npu(ctx.device_id())
            })
            && super::super::supports_910b4_1_kernels()
        {
            return add_layer_norm_910b(ctx, &args, bias);
        }
    }

    // Step 1: hidden = (input + bias) + residual (reuse bias_residual)
    bias_residual(ctx, BiasResidualArgs::new(args.input, args.bias, args.residual, args.hidden))?;

    // Step 2: layer_norm(hidden, weight, norm_bias) → normalized
    layer_norm(ctx, LayerNormArgs::new(args.hidden, args.weight, args.norm_bias, args.normalized, args.eps))
}

#[cfg(feature = "910b-bf16")]
fn add_layer_norm_910b(
    ctx: &AscendNewContext,
    args: &BiasResidualLayerNormArgs<'_>,
    bias: &Tensor,
) -> Result<()> {
    let stream = ctx.raw_stream();
    let stats = Shape::new(vec![args.input.shape().dims()[0], 1]);
    let mean = ctx.allocate_output(stats.clone(), DType::F32)?;
    let rstd = ctx.allocate_output(stats, DType::F32)?;
    let input = acl_tensor(args.input, DType::BF16);
    let residual = acl_tensor(args.residual, DType::BF16);
    let bias = acl_tensor(bias, DType::BF16);
    let weight = acl_tensor(args.weight, DType::BF16);
    let norm_bias = acl_tensor(args.norm_bias, DType::BF16);
    let normalized = acl_tensor(args.normalized, DType::BF16);
    let hidden = acl_tensor(args.hidden, DType::BF16);
    let mean = acl_tensor(&mean, DType::F32);
    let rstd = acl_tensor(&rstd, DType::F32);
    run_op(
        |ws, exec| unsafe {
            ffi::aclnnAddLayerNormGetWorkspaceSize(
                input.raw(),
                residual.raw(),
                weight.raw(),
                norm_bias.raw(),
                bias.raw(),
                args.eps as f64,
                true,
                normalized.raw(),
                mean.raw(),
                rstd.raw(),
                hidden.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe { ffi::aclnnAddLayerNorm(ws, size, exec, stream) },
        stream,
        "aclnnAddLayerNorm",
    )
    .map_err(|e| Error::Other(format!("bias_residual_layer_norm: {e}")))
}

/// AdaGate residual: `hidden = input * gate_style[2*cols:3*cols] + residual`.
pub fn ada_gate_residual(ctx: &AscendNewContext, args: AdaGateResidualArgs<'_>) -> Result<()> {
    let dtype = args.input.dtype();
    let dims = args.input.shape().dims();
    let cols = dims[dims.len() - 1];

    // The gate is the third segment of the contiguous scale, shift, gate vector.
    let style = crate::runtime::execution::buffer::AscendBuffer::from_tensor(args.gate_style)?;
    let gate_bytes = cols * dtype.size_in_bytes();
    let gate = style
        .view(2 * gate_bytes, gate_bytes)?
        .as_tensor(Shape::new(vec![cols]), dtype)?;

    add_product(ctx, args.residual, args.input, &gate, args.hidden)
}

/// AdaGate residual + RMS norm.
pub fn ada_gate_residual_rms_norm(
    ctx: &AscendNewContext,
    args: AdaGateResidualRmsNormArgs<'_>,
) -> Result<()> {
    #[cfg(feature = "910b-bf16")]
    if try_ada_gate_residual_rms_norm_910b(ctx, &args)? {
        return Ok(());
    }

    // Step 1: ada_gate_residual → hidden
    ada_gate_residual(ctx, AdaGateResidualArgs::new(args.input, args.residual, args.gate_style, args.hidden))?;

    // Step 2: adaptive_rms_norm(hidden, norm_style) → normalized
    adaptive_rms_norm(ctx, AdaptiveRmsNormArgs::new(args.hidden, args.norm_style, args.normalized, args.eps))
}

#[cfg(feature = "910b-bf16")]
fn try_ada_gate_residual_rms_norm_910b(
    ctx: &AscendNewContext,
    args: &AdaGateResidualRmsNormArgs<'_>,
) -> Result<bool> {
    const COLS: usize = 1024;
    const VECTOR_BYTES: usize = COLS * 2;
    let matrices = [args.input, args.residual, &*args.hidden, &*args.normalized];
    let tensors = [
        args.input,
        args.residual,
        args.gate_style,
        args.norm_style,
        &*args.hidden,
        &*args.normalized,
    ];
    if matrices.iter().any(|t| t.shape().dims() != [50, COLS])
        || args.gate_style.shape().numel() != 3 * COLS
        || args.norm_style.shape().dims().last() != Some(&(2 * COLS))
        || args.norm_style.shape().numel() != 2 * COLS
        || !args.eps.is_normal()
        || args.eps <= 0.0
        || tensors
            .iter()
            .any(|t| t.dtype() != DType::BF16 || t.device() != Device::Npu(ctx.device_id()))
        || !super::super::supports_910b4_1_kernels()
    {
        return Ok(false);
    }

    let [input, residual, gate_style, norm_style, hidden, normalized] =
        tensors.map(device_ptr);
    let ptrs = [
        input?,
        residual?,
        gate_style? + 2 * VECTOR_BYTES,
        norm_style?,
        hidden?,
        normalized?,
    ];
    if ptrs.iter().any(|ptr| *ptr == 0 || ptr % 32 != 0) {
        return Ok(false);
    }

    // Blocks run independently. Each output must be disjoint from all other views.
    let matrix_bytes = args.input.size_in_bytes();
    let sizes = [
        matrix_bytes,
        matrix_bytes,
        VECTOR_BYTES,
        2 * VECTOR_BYTES,
        matrix_bytes,
        matrix_bytes,
    ];
    for out in 4..6 {
        if (0..out).any(|i| ptrs[i] < ptrs[out] + sizes[out] && ptrs[out] < ptrs[i] + sizes[i]) {
            return Ok(false);
        }
    }

    let [input, residual, gate, style, hidden, normalized] =
        ptrs.map(|ptr| ptr as *mut std::ffi::c_void);
    let stream = ctx.raw_stream();
    let status = unsafe {
        aclrtlaunch_apxinf_ada_gate_residual_rms_norm_910b(
            25, stream, input, residual, gate, style, hidden, normalized, args.eps,
        )
    };
    crate::runtime::ffi::acl::check(status as i32, "AdaGate residual RMSNorm").map_err(Error::Other)?;
    if !crate::runtime::acl_tensor::is_in_session() {
        let status = unsafe { crate::runtime::ffi::acl::aclrtSynchronizeStream(stream) };
        crate::runtime::ffi::acl::check(status, "synchronize AdaGate residual RMSNorm").map_err(Error::Other)?;
    }
    Ok(true)
}

#[cfg(feature = "910b-bf16")]
extern "C" {
    fn aclrtlaunch_apxinf_ada_gate_residual_rms_norm_910b(
        blocks: u32,
        stream: crate::runtime::ffi::acl::aclrtStream,
        input: *mut std::ffi::c_void,
        residual: *mut std::ffi::c_void,
        gate: *mut std::ffi::c_void,
        style: *mut std::ffi::c_void,
        hidden: *mut std::ffi::c_void,
        normalized: *mut std::ffi::c_void,
        eps: f32,
    ) -> u32;
}

/// Bias then residual: `hidden = input + bias; hidden = hidden + residual`.
pub fn bias_then_residual(ctx: &AscendNewContext, args: BiasThenResidualArgs<'_>) -> Result<()> {
    bias_residual(ctx, BiasResidualArgs::new(args.input, args.bias, args.residual, args.hidden))
}

// ── Helpers ───────────────────────────────────────────────────────────

use crate::runtime::ffi::aclnn as ffi;
use crate::runtime::acl_tensor::{run_op, AclTensor, AclScalar, AclIntArray};

/// Compute `out = base + input * scale`, broadcasting the scale across rows.
fn add_product(
    ctx: &AscendNewContext,
    base: &Tensor,
    input: &Tensor,
    scale: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let dtype = input.dtype();
    let acl_base = acl_tensor(base, dtype);
    let acl_input = acl_tensor(input, dtype);
    let acl_scale = acl_tensor(scale, dtype);
    let acl_out = acl_tensor(out, dtype);
    let one = AclScalar::f32(1.0);

    run_op(
        |ws, exec| unsafe {
            ffi::aclnnAddcmulGetWorkspaceSize(
                acl_base.raw(),
                acl_input.raw(),
                acl_scale.raw(),
                one.raw(),
                acl_out.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, stream| unsafe { ffi::aclnnAddcmul(ws, ws_size, exec, stream) },
        ctx.raw_stream(),
        "aclnnAddcmul (adaptive)",
    )
    .map_err(|e| Error::Other(format!("adaptive multiply-add: {e}")))
}

fn device_ptr(tensor: &Tensor) -> Result<usize> {
    match tensor.storage() {
        Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Other(format!(
            "expected NPU tensor, got {:?}",
            tensor.device()
        ))),
    }
}

fn acl_tensor(tensor: &Tensor, dtype: DType) -> AclTensor {
    AclTensor::from_device(device_ptr(tensor).unwrap_or(0), tensor.shape(), dtype)
}
