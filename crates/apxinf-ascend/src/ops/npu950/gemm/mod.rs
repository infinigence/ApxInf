//! GEMM operations — `aclnnMatmul` and `aclnnGeGlu`.

#[cfg(feature = "950-mxfp4")]
mod gemm_mxfp4;

#[cfg(feature = "950-mxfp4")]
pub use gemm_mxfp4::{add_rms_norm_dynamic_mx_quant, dynamic_mx_quant, quant_matmul_mx_w4a4};

mod gemm_fp8;

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::runtime::execution::context::AscendNewContext;

// ── Policy / quantization types ───────────────────────────────────────

/// Underlying aclnn implementation tactic for a GEMM semantic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmImpl {
    /// `aclnnMatmul` — standard interface, graph-capture safe (default).
    AclnnMatmul,
    /// `aclnnFusedMatmul` — fused matmul + bias + activation, matches the
    /// torch_npu FULL_FUSION path. Carries bias/activation via `GemmBiasArgs`.
    AclnnFusedMatmul,
}

impl Default for GemmImpl {
    fn default() -> Self {
        Self::AclnnMatmul
    }
}

/// GEMM tactic policy (simplified — no autotuning on Ascend).
#[derive(Clone, Debug)]
pub struct GemmPolicy {
    pub accumulation_dtype: apxinf_core::DType,
    pub workspace_limit: usize,
    pub online_tune: bool,
    pub allow_fallback: bool,
    pub graph_safe: bool,
    pub deterministic: bool,
    pub cache_dir: Option<String>,
    pub impl_preference: GemmImpl,
}

impl Default for GemmPolicy {
    fn default() -> Self {
        Self {
            accumulation_dtype: apxinf_core::DType::F32,
            workspace_limit: 256 * 1024 * 1024,
            online_tune: false,
            allow_fallback: true,
            graph_safe: true,
            deterministic: false,
            cache_dir: None,
            impl_preference: GemmImpl::AclnnMatmul,
        }
    }
}

/// Weight version tag for immutable-weight caching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightVersion(u64);

impl WeightVersion {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
    pub fn get(&self) -> u64 {
        self.0
    }
}

/// Quantization mode for GEMM. Ascend implements None, W8A8 and FP8 W8A8.
#[derive(Clone, Debug)]
pub enum GemmQuantization<'a> {
    None,
    W8A8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
    },
    /// FP8 W8A8 via `aclnnQuantMatmulV4` (QuantBatchMatmulV3): both operands are
    /// F8E4M3 codes, `channel_scales` is the per-output-channel weight scale [N]
    /// and `pertoken_scale` is the optional per-token activation scale [M]
    /// (Some for dynamic-quantized activations, None for cast-only recipes where
    /// the activation scale is 1). Output is BF16/F16.
    Fp8 {
        channel_scales: &'a Tensor,
        pertoken_scale: Option<&'a Tensor>,
        /// Weight stored [N,K] (reference `nd` layout) and consumed via
        /// `transposeB`; false keeps the [K,N] row-major layout.
        transpose_b: bool,
    },
    Fp8UnitScale,
    Nvfp4 {
        a_block_scales: &'a Tensor,
        b_block_scales: &'a Tensor,
        block_size: u32,
    },
}

impl Default for GemmQuantization<'_> {
    fn default() -> Self {
        Self::None
    }
}

// ── Args structs ──────────────────────────────────────────────────────

/// Arguments for a plain GEMM: `out = a @ b`.
pub struct GemmArgs<'a> {
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub out: &'a mut Tensor,
    pub quantization: GemmQuantization<'a>,
    pub alpha: f32,
    pub output_scale: f32,
    pub policy: GemmPolicy,
    pub weight_version: Option<WeightVersion>,
}

impl<'a> GemmArgs<'a> {
    pub fn new(a: &'a Tensor, b: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            a,
            b,
            out,
            quantization: GemmQuantization::None,
            alpha: 1.0,
            output_scale: 1.0,
            policy: GemmPolicy::default(),
            weight_version: None,
        }
    }

    pub fn with_immutable_weight(self, version: WeightVersion) -> Self {
        Self {
            weight_version: Some(version),
            ..self
        }
    }
}

/// Arguments for fused GEMM + GeGLU.
pub struct GemmGegluArgs<'a> {
    pub gemm: GemmArgs<'a>,
    /// Optional `[2N]` bias added to the pre-activation GEMM output.
    pub bias: Option<&'a Tensor>,
}

/// Arguments for fused GEMM + bias: `out = a @ b + bias`.
///
/// Under `AclnnFusedMatmul`, bias is fused into the matmul kernel (no separate
/// `aclnnAdd` launch). Under `AclnnMatmul`, this falls back to `aclnnMatmul`
/// followed by `aclnnAdd` (2 launches).
pub struct GemmBiasArgs<'a> {
    pub gemm: GemmArgs<'a>,
    pub bias: &'a Tensor,
}
#[cfg(feature = "950-bf16")]
pub struct GemmBiasGeluArgs<'a> {
    pub gemm: GemmArgs<'a>,
    pub bias: &'a Tensor,
}


/// Fused-op-type string tags for `aclnnFusedMatmul`.
///
/// Empty string = no activation (just matmul + bias). These must match the
/// CANN `aclnnFusedMatmul` documented tags.
const FUSED_OP_NONE: &str = "";
const FUSED_OP_GELU: &str = "Gelu";
const FUSED_OP_GELU_TANH: &str = "GeluTanh";
#[allow(dead_code)]
const FUSED_OP_MUL: &str = "mul";
#[allow(dead_code)]
const FUSED_OP_ADD: &str = "add";

// ── Implementations ───────────────────────────────────────────────────

/// Plain GEMM via `aclnnMatmul`.
pub fn gemm(ctx: &AscendNewContext, args: GemmArgs<'_>) -> Result<()> {
    match &args.quantization {
        GemmQuantization::W8A8 {
            row_scales,
            channel_scales,
        } => {
            return gemm_w8a8(ctx, &args, row_scales, channel_scales);
        }
        GemmQuantization::Fp8 {
            channel_scales,
            pertoken_scale,
            transpose_b,
        } => {
            return gemm_fp8::gemm_fp8_w8a8(
                ctx,
                &args,
                *pertoken_scale,
                channel_scales,
                *transpose_b,
            );
        }
        GemmQuantization::None => {}
        _ => {
            return Err(Error::Other(
                "Ascend GEMM quantization is unsupported".into(),
            ))
        }
    }
    if args.policy.impl_preference == GemmImpl::AclnnFusedMatmul {
        return gemm_fused(ctx, args.a, args.b, None, None, FUSED_OP_NONE, args.out);
    }
    let stream = ctx.raw_stream();
    let dtype = args.a.dtype();

    let a_ptr = device_ptr(args.a)?;
    let out_ptr = device_ptr(args.out)?;

    let acl_a = crate::runtime::acl_tensor::AclTensor::from_device(a_ptr, args.a.shape(), dtype);
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    let use_nz = args.b.dtype() == DType::BF16
        && args.b.shape().dims().len() == 2
        && args.b.shape().dims()[0] % 16 == 0
        && args.b.shape().dims()[1] % 16 == 0
        // iter_3: the [2048,1024] entry was dropped from this list -- on this 950PR the same
        // M=50 GEMM ran faster on an ND (transposed) weight than on an NZ one.
        // DiT shapes are judged empirically one at a time (see the iter_3 table in the run
        // README): NZ is a win where the measured time approaches the weight-traffic floor and
        // a loss where it doubles it.
        && ((args.a.shape().dims()[0] >= 128 && args.b.shape().dims()[0] == 1152)
            || (args.a.shape().dims()[0] == 50
                && (args.b.shape().dims() == [1024, 8192]
                    || args.b.shape().dims() == [4096, 1024])));
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    let acl_b = if use_nz && args.weight_version.is_some() {
        let d = args.b.shape().dims();
        let w = nz_bf16_weight(ctx, args.b, args.weight_version.unwrap())?;
        crate::runtime::acl_tensor::AclTensor::from_device_nz_bf16(device_ptr(&w)?, d[0], d[1])
    } else {
        weight_descriptor(ctx, args.b, args.weight_version)?
    };
    #[cfg(not(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4")))]
    let acl_b = weight_descriptor(ctx, args.b, args.weight_version)?;
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, args.out.shape(), dtype);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnMmGetWorkspaceSize(
                acl_a.raw(),
                acl_b.raw(),
                acl_out.raw(),
                0, // cube_math_type: 0 = default
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { crate::runtime::ffi::aclnn::aclnnMm(ws, ws_size, exec, s) },
        stream,
        "aclnnMm",
    )
    .map_err(|e| Error::Other(format!("gemm: {e}")))?;

    Ok(())
}

/// GEMM followed by GeGLU; bounded 910B shapes use a single-output kernel.
///
/// The GEMM produces a [M, 2N] output, then GeGLU splits it into
/// [M, N] = A * Gelu(B).
pub fn gemm_geglu(ctx: &AscendNewContext, args: GemmGegluArgs<'_>) -> Result<()> {
    let a = args.gemm.a.shape().dims();
    let b = args.gemm.b.shape().dims();
    if a.len() != 2 || b.len() != 2 {
        return Err(Error::Other("GEMM GeGLU requires rank-2 operands".into()));
    }
    // [2N,K] transposeB layout: K is b[1], 2N is b[0]. Otherwise [K,2N].
    let transpose_b = matches!(
        &args.gemm.quantization,
        GemmQuantization::Fp8 { transpose_b: true, .. }
    );
    let (k, two_n) = if transpose_b { (b[1], b[0]) } else { (b[0], b[1]) };
    if a.contains(&0)
        || b.contains(&0)
        || a[1] != k
        || two_n % 2 != 0
        || args.gemm.out.shape().dims() != [a[0], two_n / 2]
        || !matches!(
            args.gemm.out.dtype(),
            DType::BF16 | DType::F16 | DType::F8E4M3
        )
    {
        return Err(Error::Other(
            "GEMM GeGLU requires [M,K]@[K,2N]/[2N,K] -> float/F8 [M,N]".into(),
        ));
    }
    validate_bindings(ctx, &[args.gemm.a, args.gemm.b], &[args.gemm.out])?;
    // Language gate/up: the native 950 kernel owns the fixed `[M,2048] @
    // [2048,32768] -> [M,16384]` shape; every other row count falls back to the
    // GEMM + aclnnGeluMul pair, which reads the interleaved columns directly.
    // BF16-only native fast path: its kernels live in the separate
    // BF16 native fusion library.
    #[cfg(feature = "950-bf16")]
    let interleaved_language = args.gemm.a.dtype() == DType::BF16
        && args.gemm.b.dtype() == DType::BF16
        && args.gemm.out.dtype() == DType::BF16
        && args.gemm.b.shape().dims() == [2048, 32768]
        && args.gemm.a.shape().dims()[1] == 2048
        && args.gemm.out.shape().dims() == [args.gemm.a.shape().dims()[0], 16384]
        && args.bias.is_none();
    #[cfg(feature = "950-bf16")]
    if interleaved_language && a[0] == 951 {
        return super::fusions::enqueue_lm_gate_up_geglu(
            ctx, args.gemm.a, args.gemm.b, args.gemm.out,
        );
    }
    let stream = ctx.raw_stream();
    let dtype = args.gemm.out.dtype();
    // The projection itself stays BF16; only the fused GeGLU epilogue emits F8.
    let gemm_dtype = if dtype == DType::F8E4M3 { DType::BF16 } else { dtype };

    // GEMM output shape: [M, 2N] (gate + up concatenated)
    let a_dims = args.gemm.a.shape().dims();
    let m = a_dims[a_dims.len() - 2];
    let n = two_n;
    let gemm_out_shape = apxinf_core::Shape::new(vec![m, n]);
    let geglu_out_shape = apxinf_core::Shape::new(vec![m, n / 2]);

    // Allocate intermediate GEMM output [M, 2N]
    let gemm_out = ctx.allocate_output(gemm_out_shape.clone(), gemm_dtype)?;

    let mut gemm_out = gemm_out;
    gemm(
        ctx,
        GemmArgs {
            a: args.gemm.a,
            b: args.gemm.b,
            out: &mut gemm_out,
            quantization: args.gemm.quantization,
            alpha: args.gemm.alpha,
            output_scale: args.gemm.output_scale,
            policy: args.gemm.policy,
            weight_version: args.gemm.weight_version,
        },
    )?;
    #[cfg(feature = "950-bf16")]
    if interleaved_language {
        return super::fusions::enqueue_lm_gate_up_geglu_gelu_mul(
            ctx, &gemm_out, args.gemm.out, a[0],
        );
    }
    // The reference routes biased gate/up through `aclnnAddmmWeightNz` when the
    // projection is the wide expert one (`[50,1024] @ [1024,8192]`): the NZ weight
    // plus the bias epilogue measured faster there, while the much larger LM
    // projection stays on the fused/bias path.
    if let Some(bias) = args.bias {
        #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
        if n == 8192
            && m <= 64
            && args.gemm.weight_version.is_some()
            && bias.dtype() == DType::BF16
        {
            run_addmm_weight_nz_950(
                ctx,
                args.gemm.a,
                args.gemm.b,
                bias,
                args.gemm.out,
                args.gemm.weight_version.unwrap(),
            )?;
            return Ok(());
        }
        let out_shape = gemm_out.shape().clone();
        let bias_shape = bias.shape().clone();
        super::aclnn_inplace_add(
            device_ptr(&gemm_out)?,
            device_ptr(bias)?,
            &out_shape,
            &bias_shape,
            gemm_dtype,
            ctx.raw_stream(),
        )
        .map_err(|e| Error::Other(format!("GEMM GeGLU bias add: {e}")))?;
    }
    let gemm_out_ptr = device_ptr(&gemm_out)?;

    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if dtype == DType::F8E4M3 {
        if super::fusions::try_geglu_f8(ctx, &gemm_out, args.gemm.out)? {
            return Ok(());
        }
        return Err(Error::Other(
            "GEMM GeGLU F8 epilogue unavailable for this shape".into(),
        ));
    }
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if super::fusions::try_geglu(ctx, &gemm_out, args.gemm.out)? {
        return Ok(());
    }

    // Run GeGLU: input [M, 2N] → out [M, N], out_gelu [M, N]
    let out_ptr = device_ptr(args.gemm.out)?;
    // Allocate a throwaway out_gelu tensor (we only need the main output)
    let out_gelu = ctx.allocate_output(geglu_out_shape.clone(), dtype)?;
    let out_gelu_ptr = device_ptr(&out_gelu)?;

    let acl_input = crate::runtime::acl_tensor::AclTensor::from_device(gemm_out_ptr, &gemm_out_shape, dtype);
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, &geglu_out_shape, dtype);
    let acl_out_gelu =
        crate::runtime::acl_tensor::AclTensor::from_device(out_gelu_ptr, &geglu_out_shape, dtype);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeGluGetWorkspaceSize(
                acl_input.raw(),
                1, // dim=1 (split along last dim)
                0, // approximate=0 (tanh)
                acl_out.raw(),
                acl_out_gelu.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { crate::runtime::ffi::aclnn::aclnnGeGlu(ws, ws_size, exec, s) },
        stream,
        "aclnnGeGlu",
    )
    .map_err(|e| Error::Other(format!("gemm_geglu geglu: {e}")))?;

    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────

pub(super) fn device_ptr(tensor: &Tensor) -> Result<usize> {
    match tensor.storage() {
        apxinf_core::Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Other(format!(
            "expected NPU tensor, got {:?}",
            tensor.device()
        ))),
    }
}

/// Prepare a physical [N,K] copy once for explicitly immutable weights.
/// Source storage is retained so a cached pointer cannot be recycled; packing
/// is standalone storage and must finish during warmup, before capture.
#[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
fn transposed_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
) -> Result<Tensor> {
    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    let key = (device_ptr(weight)?, version.get(), k, n);
    if let Some((_, packed)) = ctx.packed_weights.borrow().get(&key) {
        return Ok(packed.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other(
            "immutable weight must be packed before graph capture".into(),
        ));
    }
    let buffer =
        crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(weight.size_in_bytes(), ctx.device_id())?;
    let mut packed =
        ctx.retain_output(&buffer.as_tensor(apxinf_core::Shape::new(vec![n, k]), weight.dtype())?)?;
    super::shape_ops::transpose(ctx, weight, &[1, 0], &mut packed)?;
    ctx.packed_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
fn nz_weight(ctx: &AscendNewContext, weight: &Tensor, version: WeightVersion) -> Result<Tensor> {
    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    let key = (device_ptr(weight)?, version.get(), k, n, usize::from(weight.dtype() == DType::I8), 0, 0);
    if let Some((_, packed)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(packed.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other(
            "NZ weights must be prepared before capture".into(),
        ));
    }
    let buffer =
        crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(weight.size_in_bytes(), ctx.device_id())?;
    let mut packed = ctx.retain_output(&buffer.as_tensor(
        apxinf_core::Shape::new(vec![n / 32, k / 16, 16, 32]),
        DType::I8,
    )?)?;
    let input = weight.reshape(vec![k / 16, 16, n / 32, 32])?;
    super::shape_ops::transpose(ctx, &input, &[2, 0, 1, 3], &mut packed)?;
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
pub(crate) fn nz_bf16_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
) -> Result<Tensor> {
    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    let key = (device_ptr(weight)?, version.get(), k, n, usize::from(weight.dtype() == DType::I8), 0, 0);
    if let Some((_, w)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(w.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other("BF16 NZ must prepare before capture".into()));
    }
    let buffer =
        crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(weight.size_in_bytes(), ctx.device_id())?;
    let mut packed = ctx.retain_output(&buffer.as_tensor(
        apxinf_core::Shape::new(vec![n / 16, k / 16, 16, 16]),
        DType::BF16,
    )?)?;
    let input = weight.reshape(vec![k / 16, 16, n / 16, 16])?;
    super::shape_ops::transpose(ctx, &input, &[2, 0, 1, 3], &mut packed)?;
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}
/// BF16 immutable weights use physical [N,K], logical [K,N] descriptors.
/// Callers must change the version whenever immutable contents change.
fn weight_descriptor(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: Option<WeightVersion>,
) -> Result<crate::runtime::acl_tensor::AclTensor> {
    // Large down projections favor ND on 910B: physical transpose selects
    // a slower tiling. Keep logical weights and quantization unchanged.
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if weight.dtype() == DType::BF16 && weight.shape().dims() == [16384, 2048] {
        return Ok(crate::runtime::acl_tensor::AclTensor::from_device(
            device_ptr(weight)?, weight.shape(), weight.dtype(),
        ));
    }
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if let Some(version) =
        version.filter(|_| weight.dtype() == DType::BF16 && weight.shape().dims().len() == 2)
    {
        let dims = weight.shape().dims();
        let packed = transposed_weight(ctx, weight, version)?;
        return Ok(crate::runtime::acl_tensor::AclTensor::from_device_transposed_2d(
            device_ptr(&packed)?,
            dims[0],
            dims[1],
            weight.dtype(),
        ));
    }
    let _ = (ctx, version);
    Ok(crate::runtime::acl_tensor::AclTensor::from_device(
        device_ptr(weight)?,
        weight.shape(),
        weight.dtype(),
    ))
}

/// Dynamic symmetric quantization on the last dimension, with CANN's
/// per-token rounding/zero-row semantics. Output codes are I8 and scales F32.
/// Both outputs use caller-owned storage and can be prepared/captured.
pub fn dynamic_quantize(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<()> {
    let dims = input.shape().dims();
    if dims.len() != 2
        || dims.contains(&0)
        || !matches!(input.dtype(), DType::BF16 | DType::F16)
        || !matches!(codes.dtype(), DType::I8 | DType::F8E4M3)
        || codes.shape() != input.shape()
        || scales.dtype() != DType::F32
        || scales.shape().dims() != [dims[0]]
    {
        return Err(Error::Other(
            "dynamic_quantize expects float [M,K], I8/FP8 [M,K], F32 [M]".into(),
        ));
    }
    validate_bindings(ctx, &[input], &[codes, scales])?;
    let x =
        crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(input)?, input.shape(), input.dtype());
    let y =
        crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(codes)?, codes.shape(), codes.dtype());
    let scale = crate::runtime::acl_tensor::AclTensor::from_device(
        device_ptr(scales)?,
        scales.shape(),
        scales.dtype(),
    );
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnDynamicQuantGetWorkspaceSize(
                x.raw(),
                std::ptr::null(),
                y.raw(),
                scale.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe {
            crate::runtime::ffi::aclnn::aclnnDynamicQuant(ws, size, exec, stream)
        },
        ctx.raw_stream(),
        "aclnnDynamicQuant",
    )
    .map_err(|e| Error::Other(format!("dynamic_quantize: {e}")))
}

fn gemm_w8a8(
    ctx: &AscendNewContext,
    args: &GemmArgs<'_>,
    rows: &Tensor,
    channels: &Tensor,
) -> Result<()> {
    let a = args.a.shape().dims();
    let b = args.b.shape().dims();
    if a.len() != 2
        || b.len() != 2
        || a.contains(&0)
        || b.contains(&0)
        || a[1] != b[0]
        || args.a.dtype() != DType::I8
        || args.b.dtype() != DType::I8
        || !matches!(args.out.dtype(), DType::BF16 | DType::F16)
        || args.out.shape().dims() != [a[0], b[1]]
        || rows.dtype() != DType::F32
        || rows.shape().dims() != [a[0]]
        || channels.dtype() != DType::F32
        || channels.shape().dims() != [b[1]]
        || args.alpha != 1.0
        || args.output_scale != 1.0
    {
        return Err(Error::Other("W8A8 GEMM requires I8 [M,K]@[K,N], F32 row/channel scales, float [M,N], unit alpha/output_scale".into()));
    }
    validate_bindings(ctx, &[args.a, args.b, rows, channels], &[args.out])?;
    let desc = |t: &Tensor| -> Result<crate::runtime::acl_tensor::AclTensor> {
        Ok(crate::runtime::acl_tensor::AclTensor::from_device(
            device_ptr(t)?,
            t.shape(),
            t.dtype(),
        ))
    };
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    let packed = if let Some(version) = args
        .weight_version
        .filter(|_| a[0] >= 128 && b[0] % 16 == 0 && b[1] % 32 == 0)
    {
        Some(nz_weight(ctx, args.b, version)?)
    } else {
        None
    };
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    let b_descriptor = if let Some(weight) = &packed {
        crate::runtime::acl_tensor::AclTensor::from_device_nz_i8(device_ptr(weight)?, b[0], b[1])
    } else {
        desc(args.b)?
    };
    #[cfg(not(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4")))]
    let b_descriptor = desc(args.b)?;
    let (a, b, row, channel, out) = (
        desc(args.a)?,
        b_descriptor,
        desc(rows)?,
        desc(channels)?,
        desc(args.out)?,
    );
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnQuantMatmulV4GetWorkspaceSize(
                a.raw(),
                b.raw(),
                channel.raw(),
                std::ptr::null(),
                row.raw(),
                std::ptr::null(),
                false,
                false,
                out.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe {
            crate::runtime::ffi::aclnn::aclnnQuantMatmulV4(ws, size, exec, stream)
        },
        ctx.raw_stream(),
        "aclnnQuantMatmulV4",
    )
    .map_err(|e| Error::Other(format!("gemm W8A8: {e}")))
}

fn validate_bindings(
    ctx: &AscendNewContext,
    inputs: &[&Tensor],
    outputs: &[&Tensor],
) -> Result<()> {
    for t in inputs.iter().chain(outputs) {
        if t.device() != Device::Npu(ctx.device_id()) {
            return Err(Error::Other(
                "quantization bindings must be on the context's NPU".into(),
            ));
        }
    }
    for (i, out) in outputs.iter().enumerate() {
        let start = device_ptr(out)?;
        let end = start
            .checked_add(out.size_in_bytes())
            .ok_or_else(|| Error::Other("tensor address overflow".into()))?;
        for other in inputs.iter().chain(outputs[..i].iter()) {
            let other_start = device_ptr(other)?;
            let other_end = other_start
                .checked_add(other.size_in_bytes())
                .ok_or_else(|| Error::Other("tensor address overflow".into()))?;
            if start < other_end && other_start < end {
                return Err(Error::Other(
                    "quantization outputs may not alias inputs or each other".into(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod int8_tests {
    use super::*;
    use crate::runtime::execution::{graph, transfers, workspace::ExecutionSession};

    #[test]
    #[ignore = "requires an Ascend NPU"]
    fn w8a8_reference_and_changed_input_graph_replay() {
        let ctx = AscendNewContext::new(0).unwrap();
        for (m, k, n) in [(1, 32, 64), (17, 1024, 64), (512, 32, 64), (695, 32, 64)] {
            let mut x = vec![half::bf16::ZERO; m * k];
            for row in 0..m {
                for col in 0..k {
                    let value = if row == 0 && m > 1 {
                        0
                    } else if col == 0 {
                        127
                    } else if col == 1 {
                        -127
                    } else {
                        ((row + col) % 255) as i32 - 127
                    };
                    x[row * k + col] = half::bf16::from_f32(value as f32);
                }
            }
            let w = (0..k * n).map(|i| ((i % 15) as i8) - 7).collect::<Vec<_>>();
            let scale = (0..n).map(|i| (i + 1) as f32 * 0.002).collect::<Vec<_>>();
            let host = Tensor::from_bf16(vec![m, k], &x).unwrap();
            let input = transfers::to_npu(&host, 0).unwrap();
            let weight = transfers::to_npu(&Tensor::from_i8(vec![k, n], &w).unwrap(), 0).unwrap();
            let channels =
                transfers::to_npu(&Tensor::from_f32(vec![n], &scale).unwrap(), 0).unwrap();
            let mut codes = ctx
                .allocate_output(input.shape().clone(), DType::I8)
                .unwrap();
            let mut rows = ctx
                .allocate_output(apxinf_core::Shape::new(vec![m]), DType::F32)
                .unwrap();
            let mut out = ctx
                .allocate_output(apxinf_core::Shape::new(vec![m, n]), DType::BF16)
                .unwrap();
            let mut operation = || {
                dynamic_quantize(&ctx, &input, &mut codes, &mut rows)?;
                let mut args = GemmArgs::new(&codes, &weight, &mut out);
                args.quantization = GemmQuantization::W8A8 {
                    row_scales: &rows,
                    channel_scales: &channels,
                };
                gemm(&ctx, args)
            };
            let session = ExecutionSession::with_capacity(64 * 1024 * 1024, 0).unwrap();
            crate::runtime::execution::workspace::prepare_with_session(&session, &mut operation).unwrap();
            ctx.synchronize().unwrap();
            let eager = transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap();
            let mut expected = vec![0.; m * n];
            for row in 0..m {
                for col in 0..n {
                    let acc: i32 = (0..k)
                        .map(|j| x[row * k + j].to_f32() as i32 * w[j * n + col] as i32)
                        .sum();
                    expected[row * n + col] =
                        half::bf16::from_f32(acc as f32 * scale[col]).to_f32();
                }
            }
            for (actual, expected) in eager.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= 0.01 + 0.01 * expected.abs(),
                    "{actual} vs {expected}"
                );
            }
            // Recreate closure to end mutable borrows before reading output.
            let (captured, ()) = graph::capture(&ctx, &session, || {
                dynamic_quantize(&ctx, &input, &mut codes, &mut rows)?;
                let mut args = GemmArgs::new(&codes, &weight, &mut out);
                args.quantization = GemmQuantization::W8A8 {
                    row_scales: &rows,
                    channel_scales: &channels,
                };
                gemm(&ctx, args)
            })
            .unwrap();
            captured.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(
                transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap(),
                eager
            );
            let negated = x
                .iter()
                .map(|v| half::bf16::from_f32(-v.to_f32()))
                .collect::<Vec<_>>();
            transfers::copy_cpu_to_npu(&Tensor::from_bf16(vec![m, k], &negated).unwrap(), &input)
                .unwrap();
            captured.replay().unwrap();
            ctx.synchronize().unwrap();
            let changed = transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap();
            for (actual, old) in changed.iter().zip(&eager) {
                assert_eq!(*actual, -old);
            }
            let mut alias = input.clone();
            assert!(dynamic_quantize(&ctx, &input, &mut alias, &mut rows).is_err());
            let mut bad = GemmArgs::new(&codes, &weight, &mut out);
            bad.quantization = GemmQuantization::W8A8 {
                row_scales: &channels,
                channel_scales: &channels,
            };
            assert!(gemm(&ctx, bad).is_err());
            drop(captured);
        }
        #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
        {
            check_immutable_w8a8_packing_reference_replay_and_version(&ctx);
            check_bf16_nz_reference_replay(&ctx);
        }
    }
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    fn check_bf16_nz_reference_replay(ctx: &AscendNewContext) {
        for (m, k, n) in [
            (50, 2048, 1024),
            (128, 1152, 1152),
            (768, 1152, 3456),
            (768, 1152, 4304),
        ] {
            let values = (0..m * k)
                .map(|i| half::bf16::from_f32((i % 7) as f32 - 3.))
                .collect::<Vec<_>>();
            let weights = (0..k * n)
                .map(|i| half::bf16::from_f32((i % 5) as f32 - 2.))
                .collect::<Vec<_>>();
            let input =
                transfers::to_npu(&Tensor::from_bf16(vec![m, k], &values).unwrap(), 0).unwrap();
            let weight =
                transfers::to_npu(&Tensor::from_bf16(vec![k, n], &weights).unwrap(), 0).unwrap();
            let mut out = ctx
                .allocate_output(apxinf_core::Shape::new(vec![m, n]), DType::BF16)
                .unwrap();
            let session = ExecutionSession::with_capacity(128 * 1024 * 1024, 0).unwrap();
            let snapshot = out.clone();
            let mut operation = || {
                gemm(
                    ctx,
                    GemmArgs::new(&input, &weight, &mut out)
                        .with_immutable_weight(WeightVersion::new(1)),
                )
            };
            crate::runtime::execution::workspace::prepare_with_session(&session, &mut operation).unwrap();
            ctx.synchronize().unwrap();
            let eager = transfers::to_cpu(&snapshot).unwrap().to_f32_vec().unwrap();
            for row in [0, m / 2, m - 1] {
                for col in [0, n / 2, n - 1] {
                    let acc: f32 = (0..k)
                        .map(|j| values[row * k + j].to_f32() * weights[j * n + col].to_f32())
                        .sum();
                    assert_eq!(eager[row * n + col], half::bf16::from_f32(acc).to_f32());
                }
            }
            let (graph, ()) = graph::capture(ctx, &session, || {
                crate::runtime::execution::workspace::with_session(&session, &mut operation)
            })
            .unwrap();
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(
                eager,
                transfers::to_cpu(&snapshot).unwrap().to_f32_vec().unwrap()
            );
        }
    }
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    fn check_immutable_w8a8_packing_reference_replay_and_version(ctx: &AscendNewContext) {
        for (m, k, n) in [
            (17, 2048, 2048),
            (128, 2048, 2048),
            (183, 2048, 2048),
            (512, 2048, 2048),
            (695, 2048, 2048),
            (951, 2048, 2048),
            (768, 4304, 1152),
            (128, 16384, 2048),
        ] {
            let values = (0..m * k)
                .map(|i| {
                    half::bf16::from_f32(if i % k == 0 {
                        127.
                    } else {
                        (i % 255) as f32 - 127.
                    })
                })
                .collect::<Vec<_>>();
            let weights = (0..k * n).map(|i| (i % 15) as i8 - 7).collect::<Vec<_>>();
            let scales = (0..n)
                .map(|i| (i % 8 + 1) as f32 / 1024.)
                .collect::<Vec<_>>();
            let input =
                transfers::to_npu(&Tensor::from_bf16(vec![m, k], &values).unwrap(), 0).unwrap();
            let weight =
                transfers::to_npu(&Tensor::from_i8(vec![k, n], &weights).unwrap(), 0).unwrap();
            let channels =
                transfers::to_npu(&Tensor::from_f32(vec![n], &scales).unwrap(), 0).unwrap();
            let mut codes = ctx
                .allocate_output(input.shape().clone(), DType::I8)
                .unwrap();
            let mut rows = ctx
                .allocate_output(apxinf_core::Shape::new(vec![m]), DType::F32)
                .unwrap();
            let mut baseline = ctx
                .allocate_output(apxinf_core::Shape::new(vec![m, n]), DType::BF16)
                .unwrap();
            let mut out = ctx
                .allocate_output(baseline.shape().clone(), DType::BF16)
                .unwrap();
            dynamic_quantize(&ctx, &input, &mut codes, &mut rows).unwrap();
            let mut args = GemmArgs::new(&codes, &weight, &mut baseline);
            args.quantization = GemmQuantization::W8A8 {
                row_scales: &rows,
                channel_scales: &channels,
            };
            gemm(&ctx, args).unwrap();
            let session = ExecutionSession::with_capacity(128 * 1024 * 1024, 0).unwrap();
            let mut operation = || {
                dynamic_quantize(&ctx, &input, &mut codes, &mut rows)?;
                let mut args = GemmArgs::new(&codes, &weight, &mut out)
                    .with_immutable_weight(WeightVersion::new(1));
                args.quantization = GemmQuantization::W8A8 {
                    row_scales: &rows,
                    channel_scales: &channels,
                };
                gemm(&ctx, args)
            };
            crate::runtime::execution::workspace::prepare_with_session(&session, &mut operation).unwrap();
            ctx.synchronize().unwrap();
            let eager = transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap();
            let original = transfers::to_cpu(&baseline).unwrap().to_f32_vec().unwrap();
            if m >= 128 {
                let physical = nz_weight(&ctx, &weight, WeightVersion::new(1)).unwrap();
                let host_physical = transfers::to_cpu(&physical).unwrap();
                let bytes = host_physical.as_i8().unwrap();
                for j in 0..k {
                    for col in [0, 1, 17, n / 2, n - 1] {
                        assert_eq!(
                            bytes
                                [((col / 32) * (k / 16) + j / 16) * 512 + (j % 16) * 32 + col % 32],
                            weights[j * n + col],
                            "physical packing mismatch j={j} col={col}"
                        );
                    }
                }
            }
            let cpu_codes = transfers::to_cpu(&codes).unwrap();
            assert!(
                cpu_codes
                    .as_i8()
                    .unwrap()
                    .iter()
                    .zip(&values)
                    .all(|(q, x)| *q == x.to_f32() as i8),
                "activation codes mismatch"
            );
            assert!(
                transfers::to_cpu(&rows)
                    .unwrap()
                    .to_f32_vec()
                    .unwrap()
                    .iter()
                    .all(|s| *s == 1.),
                "activation scales mismatch"
            );
            assert!(eager == original, "ND/packed mismatch m={m} k={k} n={n}");
            for row in 0..m {
                for col in [0, 1, 17, n / 2, n - 1] {
                    let acc: i32 = (0..k)
                        .map(|j| values[row * k + j].to_f32() as i32 * weights[j * n + col] as i32)
                        .sum();
                    let expected = half::bf16::from_f32(acc as f32 * scales[col]).to_f32();
                    assert_eq!(
                        eager[row * n + col],
                        expected,
                        "m={m} k={k} row={row} col={col}"
                    );
                }
            }
            let (captured, ()) = graph::capture(&ctx, &session, || {
                dynamic_quantize(&ctx, &input, &mut codes, &mut rows)?;
                let mut args = GemmArgs::new(&codes, &weight, &mut out)
                    .with_immutable_weight(WeightVersion::new(1));
                args.quantization = GemmQuantization::W8A8 {
                    row_scales: &rows,
                    channel_scales: &channels,
                };
                gemm(&ctx, args)
            })
            .unwrap();
            captured.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(
                transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap(),
                eager
            );
            let negative = values
                .iter()
                .map(|x| half::bf16::from_f32(-x.to_f32()))
                .collect::<Vec<_>>();
            transfers::copy_cpu_to_npu(&Tensor::from_bf16(vec![m, k], &negative).unwrap(), &input)
                .unwrap();
            captured.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(
                transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap(),
                eager.iter().map(|x| -*x).collect::<Vec<_>>()
            );
            drop(captured);
            let negative = weights.iter().map(|x| -*x).collect::<Vec<_>>();
            transfers::copy_cpu_to_npu(&Tensor::from_i8(vec![k, n], &negative).unwrap(), &weight)
                .unwrap();
            // A version change prepares another standalone physical copy; no
            // graph/cache entry is allowed to silently reuse stale contents.
            let mut args = GemmArgs::new(&codes, &weight, &mut out)
                .with_immutable_weight(WeightVersion::new(2));
            args.quantization = GemmQuantization::W8A8 {
                row_scales: &rows,
                channel_scales: &channels,
            };
            gemm(&ctx, args).unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(
                transfers::to_cpu(&out).unwrap().to_f32_vec().unwrap(),
                eager
            );
        }
    }

    #[test]
    #[ignore = "requires an Ascend NPU"]
    fn retained_arena_and_overflow_outputs_outlive_session_and_context() {
        for capacity in [1024, 1] {
            let ctx = AscendNewContext::new(0).unwrap();
            let session = ExecutionSession::with_capacity(capacity, 0).unwrap();
            let out = crate::runtime::execution::workspace::with_session(&session, || {
                ctx.allocate_output(apxinf_core::Shape::new(vec![3]), DType::F32)
            })
            .unwrap();
            transfers::copy_cpu_to_npu(&Tensor::from_f32(vec![3], &[1., -2., 3.]).unwrap(), &out)
                .unwrap();
            ctx.synchronize().unwrap();
            drop(session);
            drop(ctx);
            // A consumer thread restores the context retained with the tensor.
            std::thread::spawn(move || {
                assert_eq!(
                    transfers::to_cpu(&out).unwrap().as_f32().unwrap(),
                    &[1., -2., 3.]
                );
            })
            .join()
            .unwrap();
        }
    }
}

pub fn gemm_bias(ctx: &AscendNewContext, args: GemmBiasArgs<'_>) -> Result<()> {
    match args.gemm.policy.impl_preference {
        GemmImpl::AclnnMatmul => {
            gemm_matmul(ctx, args.gemm.a, args.gemm.b, args.gemm.out)?;
            // out += bias via aclnnAdd
            let stream = ctx.raw_stream();
            let dtype = args.gemm.out.dtype();
            let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(
                device_ptr(args.gemm.out)?,
                args.gemm.out.shape(),
                dtype,
            );
            let acl_bias = crate::runtime::acl_tensor::AclTensor::from_device(
                device_ptr(args.bias)?,
                args.bias.shape(),
                dtype,
            );
            let acl_alpha = crate::runtime::acl_tensor::AclScalar::f32(1.0);
            crate::runtime::acl_tensor::run_op(
                |ws, exec| unsafe {
                    crate::runtime::ffi::aclnn::aclnnAddGetWorkspaceSize(
                        acl_out.raw(),
                        acl_bias.raw(),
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
                "aclnnAdd (gemm_bias)",
            )
            .map_err(|e| Error::Other(format!("gemm_bias add: {e}")))
        }
        GemmImpl::AclnnFusedMatmul => {
            gemm_fused(ctx, args.gemm.a, args.gemm.b, Some(args.bias), None, FUSED_OP_NONE, args.gemm.out)
        }
    }
}


/// `aclnnMatmul` core: `out = a @ b` (no bias, no activation).
fn gemm_matmul(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = a.dtype();

    let acl_a = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(a)?, a.shape(), dtype);
    let acl_b = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(b)?, b.shape(), dtype);
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(out)?, out.shape(), dtype);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnMatmulGetWorkspaceSize(
                acl_a.raw(),
                acl_b.raw(),
                acl_out.raw(),
                0, // cube_math_type: 0 = default
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnMatmul(ws, ws_size, exec, s)
        },
        stream,
        "aclnnMatmul",
    )
    .map_err(|e| Error::Other(format!("gemm_matmul: {e}")))
}

/// `aclnnFusedMatmul` core: `out = a @ b + bias` with optional activation.
///
/// `bias` is None → NULL pointer (no bias). `fused_op` selects activation
/// (empty string = none). `x3` (extra operand for some activations) is NULL.
fn gemm_fused(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    x3: Option<&Tensor>,
    fused_op: &str,
    out: &mut Tensor,
) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = a.dtype();

    let acl_a = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(a)?, a.shape(), dtype);
    let acl_b = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(b)?, b.shape(), dtype);
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(out)?, out.shape(), dtype);
    let acl_bias = bias.map(|t| {
        crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(t).unwrap_or(0), t.shape(), dtype)
    });
    // Extra operand for the `mul` / `add` fused epilogues (`aclnnFusedMatmul`
    // multiplies or adds it to the matmul result). NULL when the epilogue is a
    // plain activation.
    let acl_x3 = x3.map(|t| {
        crate::runtime::acl_tensor::AclTensor::from_device(
            device_ptr(t).unwrap_or(0),
            t.shape(),
            dtype,
        )
    });
    let fused_op_c = std::ffi::CString::new(fused_op).map_err(|_| Error::Other("fused_op contains NUL".into()))?;

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnFusedMatmulGetWorkspaceSize(
                acl_a.raw(),
                acl_b.raw(),
                acl_bias.as_ref().map_or(std::ptr::null(), |t| t.raw()),
                acl_x3.as_ref().map_or(std::ptr::null(), |t| t.raw()),
                fused_op_c.as_ptr(),
                0, // cube_math_type: 0 = default
                acl_out.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnFusedMatmul(ws, ws_size, exec, s)
        },
        stream,
        "aclnnFusedMatmul",
    )
    .map_err(|e| Error::Other(format!("gemm_fused: {e}")))
}

// ── BF16 950 native GEMM family ────────────────────────────────────────
#[cfg(feature = "950-bf16")]
pub fn action_gate_up_raw_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    if !(input.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && bias.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && input.device() == Device::Npu(ctx.device_id())
        && weight.device() == Device::Npu(ctx.device_id())
        && bias.device() == Device::Npu(ctx.device_id())
        && output.device() == Device::Npu(ctx.device_id()))
        || input.shape().dims() != [50, 1024]
        || weight.shape().dims() != [1024, 8192]
        || bias.numel() != 8192
        || output.shape().dims() != [50, 8192]
    {
        return Ok(false);
    }
    run_addmm_weight_nz_950(ctx, input, weight, bias, output, WeightVersion::new(1))?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn action_gate_up_norm_950(
    ctx: &AscendNewContext,
    projected: &Tensor,
    residual: &Tensor,
    gate: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    weight: &Tensor,
    bias: &Tensor,
    hidden: &mut Tensor,
    normalized: &mut Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(projected.dtype() == DType::BF16
        && residual.dtype() == DType::BF16
        && gate.dtype() == DType::BF16
        && norm_weight.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && bias.dtype() == DType::BF16
        && hidden.dtype() == DType::BF16
        && normalized.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && projected.device() == dev
        && residual.device() == dev
        && gate.device() == dev
        && norm_weight.device() == dev
        && weight.device() == dev
        && bias.device() == dev
        && hidden.device() == dev
        && normalized.device() == dev
        && output.device() == dev)
        || projected.shape().dims() != [50, 1024]
        || residual.shape().dims() != [50, 1024]
        || gate.numel() != 1024
        || norm_weight.numel() != 1024
        || weight.shape().dims() != [1024, 8192]
        || bias.numel() != 8192
        || hidden.shape().dims() != [50, 1024]
        || normalized.shape().dims() != [50, 1024]
        || output.shape().dims() != [50, 8192]
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    let packed = nz_bf16_weight(ctx, weight, WeightVersion::new(1))?;
    super::fusions::enqueue_action_gate_up_norm(
        ctx,
        projected,
        residual,
        gate,
        norm_weight,
        hidden,
        normalized,
        &packed,
        bias,
        output,
        eps,
    )?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn action_down_geglu_950(
    ctx: &AscendNewContext,
    gate_up: &Tensor,
    bias: Option<&Tensor>,
    weight: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(gate_up.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && gate_up.device() == dev
        && weight.device() == dev
        && output.device() == dev)
        || gate_up.shape().dims() != [50, 8192]
        || weight.shape().dims() != [4096, 1024]
        || output.shape().dims() != [50, 1024]
    {
        return Ok(false);
    }
    if let Some(b) = bias {
        if b.dtype() != DType::BF16 || b.device() != dev || b.numel() != 8192 {
            return Ok(false);
        }
    }
    let packed = nz_bf16_weight(ctx, weight, WeightVersion::new(1))?;
    let activated = ctx.allocate_output(apxinf_core::Shape::new(vec![50, 4096]), DType::BF16)?;
    super::fusions::enqueue_action_down_geglu(ctx, gate_up, bias, &activated, &packed, output)?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn action_out_norm_euler_950(
    ctx: &AscendNewContext,
    projected: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    weight: &Tensor,
    bias: &Tensor,
    state: &Tensor,
    dt: f32,
    normalized: &Tensor,
    updated: &Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(projected.dtype() == DType::BF16
        && gate.dtype() == DType::BF16
        && residual.dtype() == DType::BF16
        && norm_weight.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && bias.dtype() == DType::BF16
        && state.dtype() == DType::BF16
        && normalized.dtype() == DType::BF16
        && updated.dtype() == DType::BF16
        && projected.device() == dev
        && gate.device() == dev
        && residual.device() == dev
        && norm_weight.device() == dev
        && weight.device() == dev
        && bias.device() == dev
        && state.device() == dev
        && normalized.device() == dev
        && updated.device() == dev)
        || projected.shape().dims() != [50, 1024]
        || residual.shape().dims() != [50, 1024]
        || gate.shape().numel() != 1024
        || norm_weight.shape().numel() != 1024
        || weight.shape().dims() != [1024, 32]
        || bias.numel() != 32
        || state.shape().dims() != [50, 32]
        || normalized.shape().dims() != [50, 1024]
        || updated.shape().dims() != [50, 32]
        || !eps.is_finite()
        || eps <= 0.0
        || !dt.is_finite()
    {
        return Ok(false);
    }
    super::fusions::enqueue_action_out_norm_euler(
        ctx,
        projected,
        gate,
        residual,
        norm_weight,
        eps,
        weight,
        bias,
        state,
        dt,
        normalized,
        updated,
    )?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn lm_down_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(input.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && input.device() == dev
        && weight.device() == dev
        && output.device() == dev)
        || input.shape().dims() != [951, 16384]
        || weight.shape().dims() != [16384, 2048]
        || output.shape().dims() != [951, 2048]
    {
        return Ok(false);
    }
    super::fusions::enqueue_lm_down_950(ctx, input, weight, output)?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn action_output_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(input.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && input.device() == dev
        && weight.device() == dev
        && output.device() == dev)
        || input.shape().dims() != [50, 2048]
        || weight.shape().dims() != [2048, 1024]
        || output.shape().dims() != [50, 1024]
    {
        return Ok(false);
    }
    let packed = nz_bf16_weight(ctx, weight, WeightVersion::new(1))?;
    super::fusions::enqueue_action_output_950(ctx, input, &packed, output)?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn vision_qkv_split_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(input.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && bias.dtype() == DType::BF16
        && q.dtype() == DType::BF16
        && k.dtype() == DType::BF16
        && v.dtype() == DType::BF16
        && input.device() == dev
        && weight.device() == dev
        && bias.device() == dev
        && q.device() == dev
        && k.device() == dev
        && v.device() == dev)
        || input.shape().dims() != [768, 1152]
        || weight.shape().dims() != [1152, 3456]
        || bias.numel() != 3456
        || q.shape().dims() != [768, 16, 72]
        || k.shape().dims() != [768, 16, 72]
        || v.shape().dims() != [768, 16, 72]
    {
        return Ok(false);
    }
    let packed = nz_bf16_weight(ctx, weight, WeightVersion::new(1))?;
    super::fusions::enqueue_vision_qkv_split_950(
        ctx, input, &packed, bias, q, k, v,
    )?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn vision_qkv_split_norm_950(
    ctx: &AscendNewContext,
    x1: &Tensor,
    residual: &Tensor,
    proj_bias: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
    hidden_out: &mut Tensor,
    normalized: &mut Tensor,
    weight: &Tensor,
    bias: &Tensor,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(x1.dtype() == DType::BF16
        && residual.dtype() == DType::BF16
        && proj_bias.dtype() == DType::BF16
        && norm_weight.dtype() == DType::BF16
        && norm_bias.dtype() == DType::BF16
        && hidden_out.dtype() == DType::BF16
        && normalized.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && bias.dtype() == DType::BF16
        && q.dtype() == DType::BF16
        && k.dtype() == DType::BF16
        && v.dtype() == DType::BF16
        && x1.device() == dev
        && residual.device() == dev
        && proj_bias.device() == dev
        && norm_weight.device() == dev
        && norm_bias.device() == dev
        && hidden_out.device() == dev
        && normalized.device() == dev
        && weight.device() == dev
        && bias.device() == dev
        && q.device() == dev
        && k.device() == dev
        && v.device() == dev)
        || x1.shape().dims() != [768, 1152]
        || residual.shape().dims() != [768, 1152]
        || proj_bias.numel() != 1152
        || norm_weight.numel() != 1152
        || norm_bias.numel() != 1152
        || hidden_out.shape().dims() != [768, 1152]
        || normalized.shape().dims() != [768, 1152]
        || weight.shape().dims() != [1152, 3456]
        || bias.numel() != 3456
        || q.shape().dims() != [768, 16, 72]
        || k.shape().dims() != [768, 16, 72]
        || v.shape().dims() != [768, 16, 72]
        || !(eps.is_finite() && eps > 0.0)
    {
        return Ok(false);
    }
    let packed = nz_bf16_weight(ctx, weight, WeightVersion::new(1))?;
    super::fusions::enqueue_vision_qkv_split_norm_950(
        ctx, x1, residual, proj_bias, norm_weight, norm_bias, eps, hidden_out, normalized,
        &packed, bias, q, k, v,
    )?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn vision_fc1_gelu_norm_950(
    ctx: &AscendNewContext,
    x1: &Tensor,
    residual: &Tensor,
    proj_bias: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
    weight: &Tensor,
    bias: &Tensor,
    hidden_out: &mut Tensor,
    normalized: &mut Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(x1.dtype() == DType::BF16
        && residual.dtype() == DType::BF16
        && proj_bias.dtype() == DType::BF16
        && norm_weight.dtype() == DType::BF16
        && norm_bias.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && bias.dtype() == DType::BF16
        && hidden_out.dtype() == DType::BF16
        && normalized.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && x1.device() == dev
        && residual.device() == dev
        && proj_bias.device() == dev
        && norm_weight.device() == dev
        && norm_bias.device() == dev
        && weight.device() == dev
        && bias.device() == dev
        && hidden_out.device() == dev
        && normalized.device() == dev
        && output.device() == dev)
        || x1.shape().dims() != [768, 1152]
        || residual.shape().dims() != [768, 1152]
        || proj_bias.numel() != 1152
        || norm_weight.numel() != 1152
        || norm_bias.numel() != 1152
        || weight.shape().dims() != [1152, 4304]
        || bias.numel() != 4304
        || hidden_out.shape().dims() != [768, 1152]
        || normalized.shape().dims() != [768, 1152]
        || output.shape().dims() != [768, 4304]
        || !(eps.is_finite() && eps > 0.0)
    {
        return Ok(false);
    }
    let packed = nz_bf16_weight(ctx, weight, WeightVersion::new(1))?;
    super::fusions::enqueue_vision_fc1_gelu_norm(
        ctx, x1, residual, proj_bias, norm_weight, norm_bias, eps, hidden_out, normalized,
        &packed, bias, output,
    )?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn language_out_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    if !(input.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && input.device() == dev
        && weight.device() == dev
        && output.device() == dev)
        || input.shape().dims() != [951, 2048]
        || weight.shape().dims() != [2048, 2048]
        || output.shape().dims() != [951, 2048]
    {
        return Ok(false);
    }
    super::fusions::enqueue_language_out_950(ctx, input, weight, output)?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
pub fn gemm_bias_gelu(ctx: &AscendNewContext, args: GemmBiasGeluArgs<'_>) -> Result<()> {
    let a = args.gemm.a.shape().dims();
    let b = args.gemm.b.shape().dims();
    let bias = args.bias.shape().dims();
    if a == [768, 1152]
        && b == [1152, 4304]
        && args.gemm.out.shape().dims() == [768, 4304]
        && bias == [4304]
        && args.gemm.a.dtype() == DType::BF16
        && args.gemm.b.dtype() == DType::BF16
        && args.bias.dtype() == DType::BF16
        && args.gemm.out.dtype() == DType::BF16
    {
        {
            let packed = nz_bf16_weight(ctx, args.gemm.b, WeightVersion::new(1))?;
            return super::fusions::enqueue_vision_fc1_gelu(
                ctx,
                args.gemm.a,
                &packed,
                args.bias,
                args.gemm.out,
            );
        }
    }
    Err(Error::Other(
        "gemm_bias_gelu: unsupported shape/dtype for fused vision FC1 lane".into(),
    ))
}

// BF16 GEMM+bias helper for the 950 kernels.
fn run_addmm_weight_nz_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    output: &mut Tensor,
    version: WeightVersion,
) -> Result<()> {
    use crate::runtime::acl_tensor::{run_op, AclScalar, AclTensor};
    use crate::runtime::ffi::aclnn::{aclnnAddmmWeightNz, aclnnAddmmWeightNzGetWorkspaceSize};
    let packed = nz_bf16_weight(ctx, weight, version)?;
    let nd = |t: &Tensor| -> Result<AclTensor> {
        let storage = t.shape().dims().iter().map(|&d| d as i64).collect::<Vec<_>>();
        Ok(AclTensor::from_device_with_storage(device_ptr(t)?, t.shape(), DType::BF16, &storage))
    };
    let a = nd(input)?;
    let n = output.shape().dims()[1];
    let k = input.shape().dims()[1];
    let b = AclTensor::from_device_nz_bf16(device_ptr(&packed)?, k, n);
    let bias = nd(bias)?;
    let out = nd(output)?;
    let unit = AclScalar::f32(1.0);
    run_op(
        |ws, exec| unsafe {
            aclnnAddmmWeightNzGetWorkspaceSize(
                bias.raw(), a.raw(), b.raw(), unit.raw(), unit.raw(), out.raw(), 0, ws, exec,
            )
        },
        |ws, size, exec, stream| unsafe { aclnnAddmmWeightNz(ws, size, exec, stream) },
        ctx.raw_stream(),
        "aclnnAddmmWeightNz",
    )
    .map_err(|e| Error::Other(format!("gemm_bias_nz: {e}")))
}

// ── MXFP4 GEMM epilogues (950-mxfp4 build) ────────────────────────────────
// Fused bias/residual/multiply/RMSNorm epilogues and the QKV-split GEMM that
// the MXFP4 backbone composes its projections from. Gated by `950-mxfp4`, so
// the BF16 and FP8 builds keep their own op set untouched.

/// Arguments for fused GEMM + bias + residual epilogue:
/// `out = a @ b + bias + residual`.
pub struct GemmBiasAddArgs<'a> {
    pub gemm: GemmArgs<'a>,
    pub bias: Option<&'a Tensor>,
    pub residual: &'a Tensor,
}


/// Arguments for fused GEMM + multiply epilogue: `out = (a @ b) * gate`.
pub struct GemmMulArgs<'a> {
    pub gemm: GemmArgs<'a>,
    pub gate: &'a Tensor,
}


/// GEMM with fused multiply gate, residual add and RMSNorm epilogue:
/// `residual = bf16(projection * gate) + residual`,
/// `out = rms_norm(residual, weight)`.
pub struct GemmMulAddRmsArgs<'a> {
    pub gemm: GemmArgs<'a>,
    pub gate: &'a Tensor,
    pub residual: &'a Tensor,
    pub norm_weight: &'a Tensor,
    pub eps: f32,
}


/// GEMM with fused bias and residual add epilogue:
/// `out = a @ b + bias + residual`.
///
/// Uses `aclnnFusedMatmul`'s `add` epilogue (x3 operand) so the standalone
/// bandwidth-bound residual `aclnnAdd` disappears. The ADD epilogue requires
/// a non-null x3 operand; bias is optional.
pub fn gemm_bias_add(ctx: &AscendNewContext, args: GemmBiasAddArgs<'_>) -> Result<()> {
    let out_shape = args.gemm.out.shape().dims().to_vec();
    let res_shape = args.residual.shape().dims().to_vec();
    if out_shape != res_shape {
        return Err(Error::Other(format!(
            "gemm_bias_add residual shape mismatch: out {out_shape:?} vs residual {res_shape:?}"
        )));
    }
    match args.gemm.policy.impl_preference {
        GemmImpl::AclnnFusedMatmul => gemm_fused(
            ctx,
            args.gemm.a,
            args.gemm.b,
            args.bias,
            Some(args.residual),
            FUSED_OP_ADD,
            args.gemm.out,
        ),
        GemmImpl::AclnnMatmul => {
            match args.bias {
                Some(bias) => gemm_bias(
                    ctx,
                    GemmBiasArgs {
                        gemm: GemmArgs {
                            a: args.gemm.a,
                            b: args.gemm.b,
                            out: &mut *args.gemm.out,
                            quantization: args.gemm.quantization,
                            alpha: args.gemm.alpha,
                            output_scale: args.gemm.output_scale,
                            policy: args.gemm.policy,
                            weight_version: args.gemm.weight_version,
                        },
                        bias,
                    },
                )?,
                None => gemm_matmul(ctx, args.gemm.a, args.gemm.b, args.gemm.out)?,
            }
            let stream = ctx.raw_stream();
            let dtype = args.gemm.out.dtype();
            let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(
                device_ptr(args.gemm.out)?,
                args.gemm.out.shape(),
                dtype,
            );
            let acl_res = crate::runtime::acl_tensor::AclTensor::from_device(
                device_ptr(args.residual)?,
                args.residual.shape(),
                dtype,
            );
            crate::runtime::acl_tensor::run_op(
                |ws, exec| unsafe {
                    crate::runtime::ffi::aclnn::aclnnAddGetWorkspaceSize(
                        acl_out.raw(),
                        acl_res.raw(),
                        crate::runtime::acl_tensor::AclScalar::f32(1.0).raw(),
                        acl_out.raw(),
                        ws,
                        exec,
                    )
                },
                |ws, ws_size, exec, s| unsafe {
                    crate::runtime::ffi::aclnn::aclnnAdd(ws, ws_size, exec, s)
                },
                stream,
                "aclnnAdd (gemm_bias_add)",
            )
            .map_err(|e| Error::Other(format!("gemm_bias_add add: {e}")))
        }
    }
}


/// GEMM with a fused GELU epilogue: `out = gelu(a @ b)`.
///
/// Uses `aclnnFusedMatmul`'s activation epilogue so BF16 activations are
/// produced without a separate bandwidth-bound Gelu launch. Falls back to a
/// plain GEMM followed by an explicit Gelu when the policy selects
/// `AclnnMatmul`.
pub fn gemm_gelu(ctx: &AscendNewContext, args: GemmArgs<'_>) -> Result<()> {
    if args.policy.impl_preference == GemmImpl::AclnnFusedMatmul {
        return gemm_fused(ctx, args.a, args.b, None, None, FUSED_OP_GELU_TANH, args.out);
    }
    gemm_matmul(ctx, args.a, args.b, args.out)?;
    let stream = ctx.raw_stream();
    let dtype = args.out.dtype();
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(
        device_ptr(args.out)?,
        args.out.shape(),
        dtype,
    );
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeluGetWorkspaceSize(
                acl_out.raw(),
                acl_out.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnGelu(ws, ws_size, exec, s)
        },
        stream,
        "aclnnGelu",
    )
    .map_err(|e| Error::Other(format!("gemm_gelu gelu: {e}")))?;
    Ok(())
}


/// GEMM with fused multiply epilogue: `out = (a @ b) * gate`.
///
/// Used to fold the per-step adaptive modulation gate into the projection
/// GEMM, removing one standalone bandwidth-bound Mul launch per application.
pub fn gemm_mul(ctx: &AscendNewContext, args: GemmMulArgs<'_>) -> Result<()> {
    let out_shape = args.gemm.out.shape().dims().to_vec();
    let gate_shape = args.gate.shape().dims().to_vec();
    #[cfg(apxinf_catlass_gemm)]
    if args.gemm.alpha == 1.0
        && args.gemm.output_scale == 1.0
        && matches!(&args.gemm.quantization, GemmQuantization::None)
        && super::fusions::try_action_splitk(
            ctx,
            args.gemm.a,
            args.gemm.b,
            None,
            Some(args.gate),
            args.gemm.out,
        )?
    {
        return Ok(());
    }
    let gate_full = if gate_shape == out_shape {
        None
    } else {
        let mut full = ctx.allocate_output(args.gemm.out.shape().clone(), args.gemm.out.dtype())?;
        let reshaped = if gate_shape.len() == 1 {
            args.gate.reshape(apxinf_core::Shape::new(vec![1, gate_shape[0]]))?
        } else {
            args.gate.clone()
        };
        super::shape_ops::expand(
            ctx,
            &reshaped,
            &[out_shape[0] as i64, out_shape[1] as i64],
            &mut full,
        )?;
        Some(full)
    };
    let gate = gate_full.as_ref().unwrap_or(args.gate);
    match args.gemm.policy.impl_preference {
        GemmImpl::AclnnFusedMatmul => gemm_fused(
            ctx,
            args.gemm.a,
            args.gemm.b,
            None,
            Some(gate),
            FUSED_OP_MUL,
            args.gemm.out,
        ),
        GemmImpl::AclnnMatmul => {
            gemm_matmul(ctx, args.gemm.a, args.gemm.b, args.gemm.out)?;
            let stream = ctx.raw_stream();
            let dtype = args.gemm.out.dtype();
            let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(
                device_ptr(args.gemm.out)?,
                args.gemm.out.shape(),
                dtype,
            );
            let acl_gate = crate::runtime::acl_tensor::AclTensor::from_device(
                device_ptr(gate)?,
                gate.shape(),
                dtype,
            );
            crate::runtime::acl_tensor::run_op(
                |ws, exec| unsafe {
                    crate::runtime::ffi::aclnn::aclnnMulGetWorkspaceSize(
                        acl_out.raw(),
                        acl_gate.raw(),
                        acl_out.raw(),
                        ws,
                        exec,
                    )
                },
                |ws, ws_size, exec, s| unsafe {
                    crate::runtime::ffi::aclnn::aclnnMul(ws, ws_size, exec, s)
                },
                stream,
                "aclnnMul (gemm_mul)",
            )
            .map_err(|e| Error::Other(format!("gemm_mul mul: {e}")))?;
            Ok(())
        }
    }
}


/// GEMM with fused multiply gate, residual add and RMSNorm.
///
/// Returns `Ok(true)` when the fused Catlass split-K epilogue handled the
/// fixed action down-projection shape; `Ok(false)` means the caller must run
/// the regular `gemm_mul` + `inplace_add_rms_norm` pair.
pub fn gemm_mul_add_rms(
    ctx: &AscendNewContext,
    args: GemmMulAddRmsArgs<'_>,
) -> Result<bool> {
    #[cfg(apxinf_catlass_gemm)]
    if args.gemm.alpha == 1.0
        && args.gemm.output_scale == 1.0
        && matches!(&args.gemm.quantization, GemmQuantization::None)
        && super::fusions::try_action_splitk_norm(
            ctx,
            args.gemm.a,
            args.gemm.b,
            args.gate,
            args.residual,
            args.norm_weight,
            args.gemm.out,
            args.eps,
        )?
    {
        return Ok(true);
    }
    let _ = args;
    Ok(false)
}


#[cfg(apxinf_catlass_gemm)]
pub fn gemm_qkv_split(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    head_dim: usize,
    kv_heads: usize,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let Some((m, n)) = qkv_split_shape(a, b, bias, q_heads, head_dim, kv_heads) else {
        return Ok(None);
    };
    let _ = n;
    let mut q = ctx.allocate_output(
        apxinf_core::Shape::new(vec![m, q_heads, head_dim]),
        DType::BF16,
    )?;
    let mut k_t = ctx.allocate_output(
        apxinf_core::Shape::new(vec![m, kv_heads, head_dim]),
        DType::BF16,
    )?;
    let mut v = ctx.allocate_output(
        apxinf_core::Shape::new(vec![m, kv_heads, head_dim]),
        DType::BF16,
    )?;
    gemm_qkv_split_into(ctx, a, b, bias, q_heads, head_dim, kv_heads, &q, &k_t, &v)?;
    Ok(Some((q, k_t, v)))
}


/// Same fused asymmetric Q/K/V projection as [`gemm_qkv_split`], but writes the
/// three destinations into caller-provided buffers (used to stream K/V straight
/// into the persistent prefix cache).
#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_qkv_split_into(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    head_dim: usize,
    kv_heads: usize,
    q: &Tensor,
    k_t: &Tensor,
    v: &Tensor,
) -> Result<bool> {
    let Some((m, n)) = qkv_split_shape(a, b, bias, q_heads, head_dim, kv_heads) else {
        return Ok(false);
    };
    let k = a.shape().dims()[1];
    let split_q = q_heads * head_dim;
    let split_kv = kv_heads * head_dim;
    let launch = vision_qkv_split_launcher()?;
    let bias_ptr = match bias {
        Some(bias) => device_ptr(bias)? as *mut std::ffi::c_void,
        None => std::ptr::null_mut(),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            device_ptr(a)? as *mut std::ffi::c_void,
            device_ptr(b)? as *mut std::ffi::c_void,
            bias_ptr,
            device_ptr(q)? as *mut std::ffi::c_void,
            device_ptr(k_t)? as *mut std::ffi::c_void,
            device_ptr(v)? as *mut std::ffi::c_void,
            m as u32,
            n as u32,
            k as u32,
            split_q as u32,
            split_kv as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass vision QKV split launch failed: {code}"
        )));
    }
    Ok(true)
}

// ── Vision QKV-split GEMM helpers (950-mxfp4 build) ───────────────────────
// The fused vision QKV projection is a CATLASS kernel loaded from the MX GEMM
// library at runtime; `qkv_split_shape` is the shared shape/pointer contract
// check both the plain and the fused entry use before committing.

/// Fused vision QKV projection writing `q`, `k`, `v` directly.
///
/// The GEMM epilogue routes each aligned 128-wide N tile into the buffer
/// belonging to that head group, so the standalone `SplitV` that used to slice
/// the `[rows, 3 * heads * head_dim]` projection is folded into the matmul.
/// Returns `Ok(None)` when the shape/layout is unsupported and the caller must
/// run the regular GEMM + split pair.
#[cfg(apxinf_catlass_gemm)]
type VisionQkvSplitFn = unsafe extern "C" fn(
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
) -> i32;


#[cfg(apxinf_catlass_gemm)]
fn vision_qkv_split_launcher() -> Result<VisionQkvSplitFn> {
    use std::ffi::{c_char, c_void, CString};
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<VisionQkvSplitFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_vision_qkv_split_gemm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, VisionQkvSplitFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass vision QKV split kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}


#[cfg(apxinf_catlass_gemm)]
fn qkv_split_shape(
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    head_dim: usize,
    kv_heads: usize,
) -> Option<(usize, usize)> {
    if a.dtype() != DType::BF16
        || b.dtype() != DType::BF16
        || q_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || head_dim > 256
    {
        return None;
    }
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    if a_dims.len() != 2 || b_dims.len() != 2 {
        return None;
    }
    let (m, k) = (a_dims[0], a_dims[1]);
    let (bk, n) = (b_dims[0], b_dims[1]);
    let split_q = q_heads.checked_mul(head_dim)?;
    let split_kv = kv_heads.checked_mul(head_dim)?;
    let width = split_q.checked_add(split_kv.checked_mul(2)?)?;
    // The epilogue selects Q/K/V per 128-wide global N tile.
    if m == 0
        || k == 0
        || bk != k
        || n != width
        || split_q % 128 != 0
        || split_kv % 128 != 0
        || m > u32::MAX as usize
        || n > u32::MAX as usize
        || k > u32::MAX as usize
    {
        return None;
    }
    if let Some(bias) = bias {
        if bias.dtype() != DType::BF16 || bias.numel() != n {
            return None;
        }
    }
    Some((m, n))
}
