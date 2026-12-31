//! GEMM operations — `aclnnMatmul` and `aclnnGeGlu`.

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

/// Quantization mode for GEMM. Ascend implements None and W8A8.
#[derive(Clone, Debug)]
pub enum GemmQuantization<'a> {
    None,
    Fp8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
    },
    W8A8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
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

/// Fused-op-type string tags for `aclnnFusedMatmul`.
///
/// Empty string = no activation (just matmul + bias). These must match the
/// CANN `aclnnFusedMatmul` documented tags.
const FUSED_OP_NONE: &str = "";
const FUSED_OP_GELU: &str = "Gelu";
const FUSED_OP_GELU_TANH: &str = "GeluTanh";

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
        GemmQuantization::None => {}
        _ => {
            return Err(Error::Other(
                "Ascend GEMM quantization is unsupported".into(),
            ))
        }
    }
    if args.policy.impl_preference == GemmImpl::AclnnFusedMatmul {
        return gemm_fused(ctx, args.a, args.b, None, FUSED_OP_NONE, args.out);
    }
    let stream = ctx.raw_stream();
    let dtype = args.a.dtype();

    let a_ptr = device_ptr(args.a)?;
    let out_ptr = device_ptr(args.out)?;

    let acl_a = crate::runtime::acl_tensor::AclTensor::from_device(a_ptr, args.a.shape(), dtype);
    #[cfg(feature = "910b-selective-int8")]
    let short_nz_weight = args.a.shape().dims().first() == Some(&50)
        && match args.b.shape().dims() {
            [1024, 8192] | [4096, 1024] => true,
            // The action QKV and output projections also favor NZ on 910B4.
            [1024, 2560] | [2048, 1024] => super::super::fusions::is_910b4(),
            _ => false,
        };
    #[cfg(feature = "910b-selective-int8")]
    let use_nz = args.b.dtype() == DType::BF16
        && args.b.shape().dims().len() == 2
        && args.b.shape().dims()[0] % 16 == 0
        && args.b.shape().dims()[1] % 16 == 0
        && ((args.a.shape().dims()[0] >= 128 && args.b.shape().dims()[0] == 1152)
            || short_nz_weight);
    #[cfg(feature = "910b-selective-int8")]
    let acl_b = if use_nz && args.weight_version.is_some() {
        let d = args.b.shape().dims();
        let w = nz_bf16_weight(ctx, args.b, args.weight_version.unwrap())?;
        crate::runtime::acl_tensor::AclTensor::from_device_nz_bf16(device_ptr(&w)?, d[0], d[1])
    } else {
        weight_descriptor(ctx, args.b, args.weight_version)?
    };
    #[cfg(not(feature = "910b-selective-int8"))]
    let acl_b = weight_descriptor(ctx, args.b, args.weight_version)?;
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, args.out.shape(), dtype);

    run_mm(stream, &acl_a, &acl_b, &acl_out)
}

/// BF16 GEMM with an immutable right-hand operand packed outside inference.
#[cfg(feature = "910b-bf16-cann")]
pub fn gemm_weight_nz(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &super::Bf16NzWeight,
    out: &mut Tensor,
) -> Result<()> {
    use crate::runtime::acl_tensor::AclTensor;

    let [m, k] = a.shape().dims() else {
        return Err(Error::Contract("BF16 NZ GEMM input must be a matrix"));
    };
    let [bk, n] = b.logical_shape().dims() else {
        return Err(Error::Contract("BF16 NZ GEMM weight must be a matrix"));
    };
    if k != bk
        || out.shape().dims() != [*m, *n]
        || a.dtype() != DType::BF16
        || out.dtype() != DType::BF16
    {
        return Err(Error::Contract("incompatible BF16 NZ GEMM operands"));
    }
    validate_bindings(ctx, &[a, &b.storage], &[out])?;
    #[cfg(feature = "910b-bf16-native")]
    if super::try_gemm_weight_nz_bf16(ctx, a, b, out)? {
        return Ok(());
    }
    let stream = ctx.raw_stream();
    let acl_a = AclTensor::from_device(device_ptr(a)?, a.shape(), DType::BF16);
    let acl_out = AclTensor::from_device(device_ptr(out)?, out.shape(), DType::BF16);
    let acl_b = b.descriptor()?;
    // Select the dedicated NZ-weight tiling for these projection shapes.
    if !matches!(
        (*m, *k, *n),
        (528, 2048, 12288) | (528, 6144, 2048) | (16, 2048, 1024)
    )
        || !super::super::supports_910b4_1_kernels()
    {
        return run_mm(stream, &acl_a, &acl_b, &acl_out);
    }

    run_mm_weight_nz(stream, &acl_a, &acl_b, &acl_out)
}

#[cfg(feature = "910b-bf16-cann")]
fn run_mm_weight_nz(
    stream: crate::runtime::ffi::acl::aclrtStream,
    a: &crate::runtime::acl_tensor::AclTensor,
    b: &crate::runtime::acl_tensor::AclTensor,
    out: &crate::runtime::acl_tensor::AclTensor,
) -> Result<()> {
    use crate::runtime::acl_tensor::run_op;
    use crate::runtime::ffi::aclnn;

    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnMatmulWeightNzGetWorkspaceSize(a.raw(), b.raw(), out.raw(), 0, ws, exec)
        },
        |ws, size, exec, s| unsafe { aclnn::aclnnMatmulWeightNz(ws, size, exec, s) },
        stream,
        "aclnnMatmulWeightNz",
    )
    .map_err(Error::Other)
}

/// Multiply the same BF16 rows by two equal column groups of an NZ weight.
///
/// The result is a batch-major matrix [2 * M, N]. Each group occupies M
/// contiguous rows, with no column split after the projection.
#[cfg(feature = "910b-bf16-cann")]
pub fn try_gemm_two_column_groups_nz(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &super::Bf16NzWeight,
) -> Result<Option<Tensor>> {
    if input.dtype() != DType::BF16 || !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }
    let (m, k, n) = match (input.shape().dims(), weight.logical_shape().dims()) {
        ([528, 2048], [2048, 12288]) => (528, 2048, 6144),
        ([16, 1024], [1024, 4096]) => {
            return gemm_batched_column_groups_nz(ctx, input, weight, 16, 1024, 2048).map(Some);
        }
        _ => return Ok(None),
    };

    let mut output = ctx.allocate_output((2 * m, n).into(), DType::BF16)?;
    gemm_two_column_groups_nz_into(ctx, input, weight, &mut output)?;
    Ok(Some(output))
}

#[cfg(feature = "910b-bf16-cann")]
pub fn supports_gemm_two_column_groups_nz_into(
    ctx: &AscendNewContext,
    rows: usize,
    inner: usize,
    columns_per_group: usize,
) -> bool {
    if (rows, inner, columns_per_group) != (528, 2048, 6144) {
        return false;
    }
    ctx.ensure_context();
    super::super::supports_910b4_1_kernels()
}

/// Write two equal NZ column groups into consecutive row ranges of a BF16 matrix.
#[cfg(feature = "910b-bf16-cann")]
pub fn gemm_two_column_groups_nz_into(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &super::Bf16NzWeight,
    output: &mut Tensor,
) -> Result<()> {
    use crate::runtime::acl_tensor::AclTensor;
    use crate::runtime::ffi::aclnn;

    let ([m, k], [wk, columns], [om, n]) = (
        input.shape().dims(),
        weight.logical_shape().dims(),
        output.shape().dims(),
    ) else {
        return Err(Error::Contract("grouped NZ GEMM requires matrices"));
    };
    let (m, k, n) = (*m, *k, *n);
    if *wk != k
        || *columns != n.saturating_mul(2)
        || *om != m.saturating_mul(2)
        || input.dtype() != DType::BF16
        || output.dtype() != DType::BF16
        || !supports_gemm_two_column_groups_nz_into(ctx, m, k, n)
    {
        return Err(Error::Contract("incompatible grouped NZ GEMM operands"));
    }
    validate_bindings(ctx, &[input, &weight.storage], &[output])?;
    let weight_ptr = device_ptr(&weight.storage)?;
    let output_ptr = device_ptr(output)?;
    let input = AclTensor::from_device(device_ptr(input)?, input.shape(), DType::BF16);
    let stream = ctx.raw_stream();
    let item_bytes = DType::BF16.size_in_bytes();
    // NZ stores N tiles outermost, so both groups are already contiguous.
    // Use rank-2 descriptors to give each group dedicated NZ matmul tiling.
    for group in 0..2 {
        let rhs = AclTensor::from_device_with_format(
            weight_ptr + group * k * n * item_bytes,
            &(k, n).into(),
            DType::BF16,
            &[(n / 16) as i64, (k / 16) as i64, 16, 16],
            aclnn::aclFormat::ACL_FORMAT_FRACTAL_NZ,
        );
        let out = AclTensor::from_device(
            output_ptr + group * m * n * item_bytes,
            &(m, n).into(),
            DType::BF16,
        );
        run_mm_weight_nz(stream, &input, &rhs, &out)?;
    }
    Ok(())
}

/// A single batched launch exposes both column groups for short inputs.
#[cfg(feature = "910b-bf16-cann")]
fn gemm_batched_column_groups_nz(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &super::Bf16NzWeight,
    m: usize,
    k: usize,
    n: usize,
) -> Result<Tensor> {
    use crate::runtime::acl_tensor::{run_op, AclTensor};
    use crate::runtime::ffi::aclnn;

    let output = ctx.allocate_output((2, m, n).into(), DType::BF16)?;
    validate_bindings(ctx, &[input, &weight.storage], &[&output])?;
    let input = AclTensor::from_device(device_ptr(input)?, &(1, m, k).into(), DType::BF16);
    // N tiles are outermost in the packed matrix, so splitting the N
    // tiles into two batches leaves the immutable weight bytes in place.
    let weight = AclTensor::from_device_with_format(
        device_ptr(&weight.storage)?,
        &(2, k, n).into(),
        DType::BF16,
        &[2, (n / 16) as i64, (k / 16) as i64, 16, 16],
        aclnn::aclFormat::ACL_FORMAT_FRACTAL_NZ,
    );
    let out = AclTensor::from_device(device_ptr(&output)?, output.shape(), DType::BF16);
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnMatmulGetWorkspaceSize(input.raw(), weight.raw(), out.raw(), 0, ws, exec)
        },
        |ws, size, exec, stream| unsafe { aclnn::aclnnMatmul(ws, size, exec, stream) },
        ctx.raw_stream(),
        "aclnnMatmul (batched NZ column groups)",
    )
    .map_err(Error::Other)?;
    output.reshape((2 * m, n))
}

fn run_mm(
    stream: crate::runtime::ffi::acl::aclrtStream,
    a: &crate::runtime::acl_tensor::AclTensor,
    b: &crate::runtime::acl_tensor::AclTensor,
    out: &crate::runtime::acl_tensor::AclTensor,
) -> Result<()> {
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnMmGetWorkspaceSize(
                a.raw(),
                b.raw(),
                out.raw(),
                0, // cube_math_type: 0 = default
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe { crate::runtime::ffi::aclnn::aclnnMm(ws, ws_size, exec, s) },
        stream,
        "aclnnMm",
    )
    .map_err(|e| Error::Other(format!("gemm: {e}")))
}

/// GEMM followed by GeGLU; bounded 910B shapes use a single-output kernel.
///
/// The GEMM produces a [M, 2N] output, then GeGLU splits it into
/// [M, N] = A * Gelu(B).
pub fn gemm_geglu(ctx: &AscendNewContext, args: GemmGegluArgs<'_>) -> Result<()> {
    gemm_geglu_with_scratch(ctx, args, None)
}

/// Run GEMM and GeGLU with optional caller-owned projection storage.
/// Scratch is supported for unquantized projections and can be reused after GeGLU
/// on the same stream.
pub fn gemm_geglu_with_scratch(
    ctx: &AscendNewContext,
    args: GemmGegluArgs<'_>,
    scratch: Option<&mut Tensor>,
) -> Result<()> {
    let a = args.gemm.a.shape().dims();
    let b = args.gemm.b.shape().dims();
    if a.len() != 2
        || b.len() != 2
        || a.contains(&0)
        || b.contains(&0)
        || a[1] != b[0]
        || b[1] % 2 != 0
        || args.gemm.out.shape().dims() != [a[0], b[1] / 2]
        || !matches!(args.gemm.out.dtype(), DType::BF16 | DType::F16)
    {
        return Err(Error::Other(
            "GEMM GeGLU requires [M,K]@[K,2N] -> float [M,N]".into(),
        ));
    }
    let stream = ctx.raw_stream();
    let dtype = args.gemm.out.dtype();

    // GEMM output shape: [M, 2N] (gate + up concatenated)
    let (m, n) = (a[0], b[1]);
    let gemm_out_shape = apxinf_core::Shape::new(vec![m, n]);
    let geglu_out_shape = apxinf_core::Shape::new(vec![m, n / 2]);

    let inputs = [args.gemm.a, args.gemm.b];
    let mut allocated;
    let gemm_out = if let Some(scratch) = scratch {
        if scratch.shape() != &gemm_out_shape
            || scratch.dtype() != dtype
            || !matches!(args.gemm.quantization, GemmQuantization::None)
        {
            return Err(Error::Other("invalid GEMM GeGLU projection scratch".into()));
        }
        validate_bindings(ctx, &inputs, &[args.gemm.out, scratch])?;
        scratch
    } else {
        validate_bindings(ctx, &inputs, &[args.gemm.out])?;
        allocated = ctx.allocate_output(gemm_out_shape.clone(), dtype)?;
        &mut allocated
    };
    let gemm_out_ptr = device_ptr(gemm_out)?;
    let projection = GemmArgs {
        a: args.gemm.a,
        b: args.gemm.b,
        out: gemm_out,
        quantization: args.gemm.quantization,
        alpha: args.gemm.alpha,
        output_scale: args.gemm.output_scale,
        policy: args.gemm.policy,
        weight_version: args.gemm.weight_version,
    };
    #[cfg(apxinf_910b4_action_gate_up)]
    match super::super::fusions::try_action_geglu(ctx, &projection, args.gemm.out)? {
        super::super::fusions::ActionGeglu::Activated => return Ok(()),
        super::super::fusions::ActionGeglu::Projected => {}
        super::super::fusions::ActionGeglu::Unavailable => gemm(ctx, projection)?,
    }
    #[cfg(not(apxinf_910b4_action_gate_up))]
    gemm(ctx, projection)?;

    #[cfg(feature = "910b-selective-int8")]
    if super::super::fusions::try_geglu(ctx, gemm_out, args.gemm.out)? {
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

pub(crate) fn device_ptr(tensor: &Tensor) -> Result<usize> {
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
#[cfg(feature = "910b-selective-int8")]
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
    super::super::shape_ops::transpose(ctx, weight, &[1, 0], &mut packed)?;
    ctx.packed_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(feature = "910b-selective-int8")]
fn nz_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
    packed_k: usize,
) -> Result<Tensor> {
    pack_nz_i8_weight(ctx, weight, version, packed_k, 0)
}

#[cfg(apxinf_910b4_geglu_quant_vector)]
pub(in crate::ops::npu910) fn pack_language_gate_up_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
) -> Result<Tensor> {
    use crate::runtime::execution::buffer::AscendBuffer;
    use apxinf_core::Shape;

    // Match the gate/up tile and column groups in language_gate_up_geglu.cpp.
    const HALF: usize = 64;
    const COLUMN_GROUPS: usize = 4;
    const FRACTAL_K: usize = 32;
    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    // Give the fused Cube layout its own entry beside regular and paired NZ.
    let key = (device_ptr(weight)?, version.get(), k, n, k, n, usize::MAX);
    if let Some((_, packed)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(packed.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other(
            "Language gate/up weights must be packed before graph capture".into(),
        ));
    }
    // Within each group, pair gate/up columns and make each K fractal contiguous.
    let tiles_per_group = n / (COLUMN_GROUPS * 2 * HALF);
    let input = weight.reshape(vec![
        k / FRACTAL_K,
        FRACTAL_K,
        2,
        COLUMN_GROUPS,
        tiles_per_group,
        HALF,
    ])?;
    let packed_shape = Shape::new(vec![
        COLUMN_GROUPS,
        k / FRACTAL_K,
        tiles_per_group,
        2,
        HALF,
        FRACTAL_K,
    ]);
    let buffer = AscendBuffer::alloc_zeros(weight.size_in_bytes(), ctx.device_id())?;
    let mut packed = ctx.retain_output(&buffer.as_tensor(packed_shape, DType::I8)?)?;
    super::super::shape_ops::transpose(ctx, &input, &[3, 0, 4, 2, 5, 1], &mut packed)?;
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(feature = "910b-selective-int8")]
fn pack_nz_i8_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
    packed_k: usize,
    pair_width: usize,
) -> Result<Tensor> {
    use crate::runtime::execution::buffer::AscendBuffer;
    use apxinf_core::Shape;

    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    let key = (device_ptr(weight)?, version.get(), k, n, packed_k, n, pair_width);
    if let Some((_, packed)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(packed.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other(
            "NZ weights must be prepared before capture".into(),
        ));
    }
    let buffer = AscendBuffer::alloc_zeros(packed_k * n, ctx.device_id())?;
    let packed_shape = Shape::new(vec![n / 32, packed_k / 16, 16, 32]);
    let mut packed = ctx.retain_output(&buffer.as_tensor(packed_shape, DType::I8)?)?;
    let input_shape = vec![packed_k / 16, 16, n / 32, 32];
    if pair_width != 0 {
        // Move the gate/up axis inside the group axis during the NZ permutation.
        let input = weight.reshape(vec![k / 16, 16, 2, n / (2 * pair_width), pair_width / 32, 32])?;
        let mut target = packed.reshape(vec![n / (2 * pair_width), 2, pair_width / 32, k / 16, 16, 32])?;
        super::super::shape_ops::transpose(ctx, &input, &[3, 2, 4, 0, 1, 5], &mut target)?;
    } else if packed_k == k {
        let input = weight.reshape(input_shape)?;
        super::super::shape_ops::transpose(ctx, &input, &[2, 0, 1, 3], &mut packed)?;
    } else {
        // Append zero K rows to the immutable codes before packing to NZ.
        let padded = AscendBuffer::alloc_zeros(packed_k * n, ctx.device_id())?;
        let input = padded.as_tensor(Shape::new(input_shape), DType::I8)?;
        let prepared = super::super::aclnn_d2d_copy(
            padded.raw_ptr(),
            device_ptr(weight)?,
            k * n,
            DType::I8,
            ctx.raw_stream(),
        )
        .and_then(|()| super::super::shape_ops::transpose(ctx, &input, &[2, 0, 1, 3], &mut packed));
        // Temporary padding storage can be freed after both preparation operations finish.
        prepared.and(ctx.synchronize())?;
    }
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(feature = "910b-selective-int8")]
pub(crate) fn nz_bf16_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
) -> Result<Tensor> {
    pack_nz_bf16_weight(ctx, weight, version, weight.shape().dims()[1])
}

#[cfg(any(
    apxinf_910b4_action_attention_output,
    apxinf_910b4_action_gate_up,
    apxinf_910b4_action_down,
))]
pub(in crate::ops::npu910) fn pack_bf16_l0b_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
    tile_columns: usize,
) -> Result<Tensor> {
    use apxinf_core::Shape;
    use crate::runtime::execution::buffer::AscendBuffer;

    const FRACTAL: usize = 16;
    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    // The last cache field distinguishes this physical layout from ordinary NZ.
    let key = (device_ptr(weight)?, version.get(), k, n, k, n, tile_columns);
    if let Some((_, packed)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(packed.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other(
            "BF16 L0B weights must be prepared before capture".into(),
        ));
    }
    let buffer = AscendBuffer::alloc_zeros(weight.size_in_bytes(), ctx.device_id())?;
    let input = weight.reshape(vec![
        k / FRACTAL,
        FRACTAL,
        n / tile_columns,
        tile_columns / FRACTAL,
        FRACTAL,
    ])?;
    let mut packed = ctx.retain_output(&buffer.as_tensor(
        Shape::new(vec![
            n / tile_columns,
            k / FRACTAL,
            tile_columns / FRACTAL,
            FRACTAL,
            FRACTAL,
        ]),
        DType::BF16,
    )?)?;
    // Within each column tile, order the fractals by K and store each in L0B order.
    super::super::shape_ops::transpose(ctx, &input, &[2, 0, 3, 4, 1], &mut packed)?;
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(feature = "910b-selective-int8")]
fn pack_nz_bf16_weight(
    ctx: &AscendNewContext,
    weight: &Tensor,
    version: WeightVersion,
    packed_n: usize,
) -> Result<Tensor> {
    let dims = weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    let key = (device_ptr(weight)?, version.get(), k, n, k, packed_n, 0);
    if let Some((_, w)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(w.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other("BF16 NZ must prepare before capture".into()));
    }
    let buffer = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(
        k * packed_n * DType::BF16.size_in_bytes(), ctx.device_id(),
    )?;
    // N grows along the outer NZ dimension, leaving the appended tiles zero.
    let mut active = buffer.as_tensor(
        apxinf_core::Shape::new(vec![n / 16, k / 16, 16, 16]),
        DType::BF16,
    )?;
    let mut packed = ctx.retain_output(&buffer.as_tensor(
        apxinf_core::Shape::new(vec![packed_n / 16, k / 16, 16, 16]),
        DType::BF16,
    )?)?;
    let input = weight.reshape(vec![k / 16, 16, n / 16, 16])?;
    let target = if packed_n == n { &mut packed } else { &mut active };
    super::super::shape_ops::transpose(ctx, &input, &[2, 0, 1, 3], target)?;
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (weight.clone(), packed.clone()));
    Ok(packed)
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
fn pad_vision_fc1_bias(
    ctx: &AscendNewContext,
    bias: &Tensor,
    version: WeightVersion,
    packed_n: usize,
    wide: bool,
) -> Result<Tensor> {
    let n = bias.shape().dims()[0];
    let key = (device_ptr(bias)?, version.get(), 1, n, 1, packed_n, usize::from(wide));
    if let Some((_, padded)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(padded.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other("padded FC1 bias must prepare before capture".into()));
    }
    let dtype = if wide { DType::F32 } else { DType::BF16 };
    let buffer = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(
        packed_n * dtype.size_in_bytes(), ctx.device_id(),
    )?;
    let padded = ctx.retain_output(&buffer.as_tensor(
        apxinf_core::Shape::new(vec![packed_n]), dtype,
    )?)?;
    if wide {
        let mut active = buffer.as_tensor(bias.shape().clone(), dtype)?;
        super::super::shape_ops::cast(ctx, bias, dtype, &mut active)?;
    } else {
        super::super::aclnn_d2d_copy(buffer.raw_ptr(), device_ptr(bias)?, n, dtype, ctx.raw_stream())?;
    }
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (bias.clone(), padded.clone()));
    Ok(padded)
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
    #[cfg(feature = "910b-selective-int8")]
    if weight.dtype() == DType::BF16 && weight.shape().dims() == [16384, 2048] {
        return Ok(crate::runtime::acl_tensor::AclTensor::from_device(
            device_ptr(weight)?, weight.shape(), weight.dtype(),
        ));
    }
    #[cfg(feature = "910b-selective-int8")]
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
        || codes.dtype() != DType::I8
        || codes.shape() != input.shape()
        || scales.dtype() != DType::F32
        || scales.shape().dims() != [dims[0]]
    {
        return Err(Error::Other(
            "dynamic_quantize expects float [M,K], I8 [M,K], F32 [M]".into(),
        ));
    }
    validate_bindings(ctx, &[input], &[codes, scales])?;
    #[cfg(apxinf_910b4_language_dynamic_quant)]
    if dims == [951, 2048]
        && input.dtype() == DType::BF16
        && super::super::fusions::prefer_language_dynamic_quant()
    {
        return super::super::fusions::enqueue_language_dynamic_quant(ctx, input, codes, scales);
    }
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

/// BF16-rounded vision GELU and no-smooth dynamic quantization on Ascend 910B4.
#[cfg(feature = "910b-selective-int8")]
pub fn try_vision_gelu_dynamic_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    if input.shape().dims() == [768, 4304]
        && input.dtype() == DType::BF16
        && super::super::fusions::prefer_vision_gelu_dynamic_quant()
    {
        let mut codes = ctx.allocate_output(input.shape().clone(), DType::I8)?;
        let mut scales = ctx.allocate_output(apxinf_core::Shape::new(vec![768]), DType::F32)?;
        validate_bindings(ctx, &[input], &[&codes, &scales])?;
        super::super::fusions::enqueue_vision_gelu_dynamic_quant(
            ctx, input, &mut codes, &mut scales, false,
        )?;
        return Ok(Some((codes, scales)));
    }
    let _ = (ctx, input);
    Ok(None)
}

/// Temporary storage for the padded vision FFN on one execution stream.
#[cfg(feature = "910b-selective-int8")]
#[derive(Default)]
pub struct VisionFfnScratch {
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    buffers: Option<VisionFfnBuffers>,
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
struct VisionFfnBuffers {
    biased: Tensor,
    codes: Tensor,
    rows: Tensor,
    output: Tensor,
}

/// Zero-pad the BF16 FC1 output and the corresponding W8A8 FC2 reduction.
#[cfg(feature = "910b-selective-int8")]
pub fn try_vision_ffn_padded(
    ctx: &AscendNewContext,
    input: &Tensor,
    fc1_weight: &Tensor,
    fc1_bias: &Tensor,
    fc2_weight: &Tensor,
    fc2_channels: &Tensor,
    version: WeightVersion,
) -> Result<Option<Tensor>> {
    try_vision_ffn_padded_with_scratch(
        ctx, input, fc1_weight, fc1_bias, fc2_weight, fc2_channels, version,
        &mut VisionFfnScratch::default(),
    )
}

/// Run the padded FFN using caller-owned intermediates. Enqueue all consumers
/// of the returned tensor on this stream before using the scratch again.
#[cfg(feature = "910b-selective-int8")]
#[allow(clippy::too_many_arguments)]
pub fn try_vision_ffn_padded_with_scratch(
    ctx: &AscendNewContext,
    input: &Tensor,
    fc1_weight: &Tensor,
    fc1_bias: &Tensor,
    fc2_weight: &Tensor,
    fc2_channels: &Tensor,
    version: WeightVersion,
    scratch: &mut VisionFfnScratch,
) -> Result<Option<Tensor>> {
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    if super::super::fusions::prefer_vision_fc1_addmm(input, fc1_weight)
        && super::super::fusions::prefer_vision_ffn_padded()
        && fc1_bias.shape().dims() == [4304]
        && [input, fc1_weight, fc1_bias].iter().all(|t| t.dtype() == DType::BF16)
        && fc2_weight.shape().dims() == [4304, 1152]
        && fc2_weight.dtype() == DType::I8
        && fc2_channels.shape().dims() == [1152]
        && fc2_channels.dtype() == DType::F32
    {
        use apxinf_core::Shape;

        const PADDED_WIDTH: usize = 4352;
        let VisionFfnBuffers { biased, codes, rows, output } = match &mut scratch.buffers {
            Some(buffers) => buffers,
            slot => {
                let shape = Shape::new(vec![768, PADDED_WIDTH]);
                slot.insert(VisionFfnBuffers {
                    biased: ctx.allocate_output(shape.clone(), DType::BF16)?,
                    codes: ctx.allocate_output(shape, DType::I8)?,
                    rows: ctx.allocate_output(Shape::new(vec![768]), DType::F32)?,
                    output: ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?,
                })
            }
        };
        validate_bindings(
            ctx,
            &[input, fc1_weight, fc1_bias, fc2_weight, fc2_channels],
            &[biased, codes, rows, output],
        )?;
        let fc1 = pack_nz_bf16_weight(ctx, fc1_weight, version, PADDED_WIDTH)?;
        let direct = super::super::fusions::prefer_vision_fc1_cube(input, biased)?;
        let bias = pad_vision_fc1_bias(ctx, fc1_bias, version, PADDED_WIDTH, direct)?;
        let fc2 = nz_weight(ctx, fc2_weight, version, PADDED_WIDTH)?;
        if direct {
            super::super::fusions::enqueue_vision_fc1_cube(ctx, input, &fc1, &bias, biased)?;
        } else {
            run_addmm_weight_nz(ctx, input, &fc1, &bias, biased)?;
        }
        super::super::fusions::enqueue_vision_gelu_dynamic_quant(
            ctx, biased, codes, rows, true,
        )?;
        if !super::super::fusions::try_vision_fc2(ctx, codes, &fc2, rows, fc2_channels, output)? {
            let descriptor = crate::runtime::acl_tensor::AclTensor::from_device_nz_i8(
                device_ptr(&fc2)?, PADDED_WIDTH, 1152,
            );
            run_w8a8(ctx, codes, &descriptor, rows, fc2_channels, output)?;
        }
        return Ok(Some(output.clone()));
    }
    let _ = (ctx, input, fc1_weight, fc1_bias, fc2_weight, fc2_channels, version, scratch);
    Ok(None)
}

/// Wide GeGLU followed by no-smooth dynamic quantization on Ascend 910B4.
#[cfg(feature = "910b-selective-int8")]
pub fn geglu_dynamic_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<()> {
    let [rows, packed_cols] = *input.shape().dims() else {
        return Err(Error::Other(
            "GeGLU dynamic quantization requires a matrix".into(),
        ));
    };
    if input.dtype() != DType::BF16
        || codes.dtype() != DType::I8
        || scales.dtype() != DType::F32
        || codes.shape().dims() != [rows, packed_cols / 2]
        || scales.shape().dims() != [rows]
        || !super::super::fusions::prefer_geglu_dynamic_quant(rows, packed_cols)
    {
        return Err(Error::Other(
            "unsupported GeGLU dynamic quantization geometry or dtype".into(),
        ));
    }
    validate_bindings(ctx, &[input], &[codes, scales])?;
    super::super::fusions::enqueue_geglu_dynamic_quant(ctx, input, codes, scales, false)
}

/// Allocate the BF16 staging matrix shared by the language gate/up projections.
#[cfg(feature = "910b-selective-int8")]
pub fn allocate_geglu_projection_staging(
    ctx: &AscendNewContext,
    rows: usize,
    cols: usize,
) -> Result<Tensor> {
    use apxinf_core::Shape;

    let shape = Shape::new(vec![rows, cols]);
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    if super::super::fusions::prefer_geglu_paired_dynamic_quant(rows, cols) {
        use apxinf_core::{storage::GpuStorageHandle, Storage};

        // Shift the staging address by half a row within the 64 KiB row pitch.
        // Keep the same contiguous row layout for CANN and the GeGLU consumer.
        const PERIOD: usize = 64 * 1024;
        const PHASE: usize = PERIOD / 2;
        let bytes = shape.numel() * DType::BF16.size_in_bytes();
        let backing = ctx.allocate_output(Shape::new(vec![bytes + PERIOD]), DType::I8)?;
        let allocation = backing
            .storage()
            .as_gpu()
            .ok_or_else(|| Error::Other("GeGLU staging requires device storage".into()))?;
        let base = allocation.ptr();
        let offset = (PHASE + PERIOD - base % PERIOD) % PERIOD;
        let device = backing.device();
        // SAFETY: The extra period bounds the offset and the cloned owner
        // retains both the original allocation and its device context.
        return Ok(unsafe {
            let handle = GpuStorageHandle::from_raw_parts(
                base + offset,
                bytes,
                allocation.owner().cloned(),
            );
            Tensor::from_raw_parts_unchecked(
                shape,
                DType::BF16,
                device,
                Storage::Gpu { device, handle },
            )
        });
    }
    ctx.allocate_output(shape, DType::BF16)
}

/// Run a W8A8 up/gate projection and quantize its GeGLU output using paired
/// column groups in the intermediate. Returns false for unsupported bindings.
#[cfg(feature = "910b-selective-int8")]
pub fn try_w8a8_geglu_dynamic_quant(
    ctx: &AscendNewContext,
    gemm: &GemmArgs<'_>,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<bool> {
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    {
        const M: usize = 951;
        const K: usize = 2048;
        const N: usize = 32768;
        // Match the paired Vector kernel's column groups in geglu_quant_vector.cpp.
        const PAIR_WIDTH: usize = 64;
        let GemmQuantization::W8A8 { row_scales, channel_scales } = gemm.quantization else {
            return Ok(false);
        };
        let Some(version) = gemm.weight_version else {
            return Ok(false);
        };
        if super::super::fusions::prefer_geglu_paired_dynamic_quant(M, N)
            && gemm.a.shape().dims() == [M, K] && gemm.a.dtype() == DType::I8
            && gemm.b.shape().dims() == [K, N] && gemm.b.dtype() == DType::I8
            && gemm.out.shape().dims() == [M, N] && gemm.out.dtype() == DType::BF16
            && row_scales.shape().dims() == [M] && row_scales.dtype() == DType::F32
            && channel_scales.shape().dims() == [N] && channel_scales.dtype() == DType::F32
            && codes.shape().dims() == [M, N / 2] && codes.dtype() == DType::I8
            && scales.shape().dims() == [M] && scales.dtype() == DType::F32
            && gemm.alpha == 1.0 && gemm.output_scale == 1.0
        {
            validate_bindings(
                ctx,
                &[gemm.a, gemm.b, row_scales, channel_scales],
                &[gemm.out, codes, scales],
            )?;
            let channels = pair_geglu_channel_scales(ctx, channel_scales, version, PAIR_WIDTH)?;
            if super::super::fusions::try_language_gate_up_geglu(
                ctx, gemm, version, &channels, codes, scales,
            )? {
                return Ok(true);
            }
            let weight = pack_nz_i8_weight(ctx, gemm.b, version, K, PAIR_WIDTH)?;
            let descriptor = crate::runtime::acl_tensor::AclTensor::from_device_nz_i8(
                device_ptr(&weight)?, K, N,
            );
            run_w8a8(ctx, gemm.a, &descriptor, row_scales, &channels, gemm.out)?;
            super::super::fusions::enqueue_geglu_dynamic_quant(ctx, gemm.out, codes, scales, true)?;
            return Ok(true);
        }
    }
    let _ = (ctx, gemm, codes, scales);
    Ok(false)
}

#[cfg(apxinf_910b4_geglu_quant_vector)]
fn pair_geglu_channel_scales(
    ctx: &AscendNewContext,
    scales: &Tensor,
    version: WeightVersion,
    pair_width: usize,
) -> Result<Tensor> {
    use apxinf_core::Shape;

    let n = scales.shape().dims()[0];
    let key = (device_ptr(scales)?, version.get(), 1, n, 1, n, pair_width);
    if let Some((_, packed)) = ctx.nz_weights.borrow().get(&key) {
        return Ok(packed.clone());
    }
    if crate::runtime::capture_active() {
        return Err(Error::Other("paired GeGLU scales must prepare before capture".into()));
    }
    let groups = n / (2 * pair_width);
    let input = scales.reshape(vec![2, groups, pair_width])?;
    let buffer = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(scales.size_in_bytes(), ctx.device_id())?;
    let packed = ctx.retain_output(&buffer.as_tensor(Shape::new(vec![n]), DType::F32)?)?;
    let mut target = packed.reshape(vec![groups, 2, pair_width])?;
    super::super::shape_ops::transpose(ctx, &input, &[1, 0, 2], &mut target)?;
    ctx.nz_weights
        .borrow_mut()
        .insert(key, (scales.clone(), packed.clone()));
    Ok(packed)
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
    #[cfg(feature = "910b-selective-int8")]
    let packed = if let Some(version) = args
        .weight_version
        .filter(|_| a[0] >= 128 && b[0] % 16 == 0 && b[1] % 32 == 0)
    {
        Some(nz_weight(ctx, args.b, version, b[0])?)
    } else {
        None
    };
    #[cfg(all(feature = "910b-selective-int8", apxinf_910b4_language_down))]
    if let Some(weight) = &packed {
        if super::super::fusions::try_language_down(ctx, args, weight, rows, channels)? {
            return Ok(());
        }
    }
    #[cfg(feature = "910b-selective-int8")]
    let b_descriptor = if let Some(weight) = &packed {
        crate::runtime::acl_tensor::AclTensor::from_device_nz_i8(device_ptr(weight)?, b[0], b[1])
    } else {
        w8a8_tensor_desc(args.b)?
    };
    #[cfg(not(feature = "910b-selective-int8"))]
    let b_descriptor = w8a8_tensor_desc(args.b)?;
    run_w8a8(ctx, args.a, &b_descriptor, rows, channels, args.out)
}

/// W8A8 GEMM against a FRACTAL_NZ `[N/32, K/16, 16, 32]` INT8 weight.
#[cfg(feature = "910b-bf16-int8")]
pub fn gemm_w8a8_nz(
    ctx: &AscendNewContext,
    a: &Tensor,
    b_nz: &Tensor,
    row_scales: &Tensor,
    channel_scales: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let a_dims = a.shape().dims();
    let out_dims = out.shape().dims();
    if a_dims.len() != 2 || out_dims.len() != 2 || a_dims[0] != out_dims[0] {
        return Err(Error::Other(
            "W8A8 NZ GEMM requires I8 [M,K] @ NZ[K,N] -> BF16 [M,N]".into(),
        ));
    }
    let (m, k) = (a_dims[0], a_dims[1]);
    let n = out_dims[1];
    if m == 0
        || k == 0
        || n == 0
        || k % 16 != 0
        || n % 32 != 0
        || a.dtype() != DType::I8
        || b_nz.dtype() != DType::I8
        || b_nz.shape().dims() != [n / 32, k / 16, 16, 32]
        || row_scales.dtype() != DType::F32
        || row_scales.shape().dims() != [m]
        || channel_scales.dtype() != DType::F32
        || channel_scales.shape().dims() != [n]
        || !matches!(out.dtype(), DType::BF16 | DType::F16)
    {
        return Err(Error::Other("invalid W8A8 NZ GEMM operands".into()));
    }
    validate_bindings(ctx, &[a, b_nz, row_scales, channel_scales], &[out])?;
    let b = crate::runtime::acl_tensor::AclTensor::from_device_nz_i8(device_ptr(b_nz)?, k, n);
    run_w8a8(ctx, a, &b, row_scales, channel_scales, out)
}

fn w8a8_tensor_desc(tensor: &Tensor) -> Result<crate::runtime::acl_tensor::AclTensor> {
    Ok(crate::runtime::acl_tensor::AclTensor::from_device(
        device_ptr(tensor)?,
        tensor.shape(),
        tensor.dtype(),
    ))
}

fn run_w8a8(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &crate::runtime::acl_tensor::AclTensor,
    rows: &Tensor,
    channels: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let a = w8a8_tensor_desc(a)?;
    let row = w8a8_tensor_desc(rows)?;
    let channel = w8a8_tensor_desc(channels)?;
    let out = w8a8_tensor_desc(out)?;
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

pub(crate) fn validate_bindings(
    ctx: &AscendNewContext,
    inputs: &[&Tensor],
    outputs: &[&Tensor],
) -> Result<()> {
    for t in inputs.iter().chain(outputs) {
        if t.device() != Device::Npu(ctx.device_id()) {
            return Err(Error::Other(
                "operator bindings must be on the context's NPU".into(),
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
                    "operator outputs may not alias inputs or each other".into(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod int8_tests {
    use super::super::*;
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
        #[cfg(feature = "910b-selective-int8")]
        {
            check_immutable_w8a8_packing_reference_replay_and_version(&ctx);
            check_bf16_nz_reference_replay(&ctx);
        }
    }
    #[cfg(feature = "910b-selective-int8")]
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
    #[cfg(feature = "910b-selective-int8")]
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

/// Apply bias in the accumulator before the BF16 writeback.
pub fn gemm_bias_before_rounding(ctx: &AscendNewContext, args: GemmBiasArgs<'_>) -> Result<()> {
    use crate::runtime::acl_tensor::{run_op, AclScalar, AclTensor};
    use crate::runtime::ffi::aclnn::{aclnnAddmm, aclnnAddmmGetWorkspaceSize};

    let GemmBiasArgs { gemm, bias } = args;
    validate_bindings(ctx, &[gemm.a, gemm.b, bias], &[gemm.out])?;
    let stream = ctx.raw_stream();
    let nd = |tensor: &Tensor| -> Result<AclTensor> {
        let dims = tensor.shape().dims().iter().map(|&d| d as i64).collect::<Vec<_>>();
        Ok(AclTensor::from_device_with_storage(
            device_ptr(tensor)?,
            tensor.shape(),
            tensor.dtype(),
            &dims,
        ))
    };
    let a = nd(gemm.a)?;
    let b = nd(gemm.b)?;
    let bias = nd(bias)?;
    let out = nd(gemm.out)?;
    let unit = AclScalar::f32(1.0);
    run_op(
        |ws, exec| unsafe {
            aclnnAddmmGetWorkspaceSize(
                bias.raw(), a.raw(), b.raw(), unit.raw(), unit.raw(), out.raw(), 0, ws, exec,
            )
        },
        |ws, size, exec, stream| unsafe { aclnnAddmm(ws, size, exec, stream) },
        stream,
        "aclnnAddmm",
    )
    .map_err(Error::Other)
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
            gemm_fused(ctx, args.gemm.a, args.gemm.b, Some(args.bias), FUSED_OP_NONE, args.gemm.out)
        }
    }
}

/// Attempt the BF16 NZ projection with bias added before BF16 writeback.
#[cfg(feature = "910b-selective-int8")]
pub fn try_gemm_bias_nz(ctx: &AscendNewContext, args: GemmBiasArgs<'_>) -> Result<bool> {
    let GemmBiasArgs { gemm, bias } = args;
    let Some(version) = gemm.weight_version else {
        return Ok(false);
    };
    let [m, k] = gemm.a.shape().dims() else {
        return Ok(false);
    };
    let [bk, n] = gemm.b.shape().dims() else {
        return Ok(false);
    };
    if *m == 0
        || *k == 0
        || *n == 0
        || k != bk
        || k % 16 != 0
        || n % 16 != 0
        || bias.shape().dims() != [*n]
        || gemm.out.shape().dims() != [*m, *n]
        || !matches!(gemm.quantization, GemmQuantization::None)
        || gemm.alpha != 1.0
        || gemm.output_scale != 1.0
        || [gemm.a, gemm.b, bias, &*gemm.out].iter().any(|t| t.dtype() != DType::BF16)
    {
        return Ok(false);
    }
    validate_bindings(ctx, &[gemm.a, gemm.b, bias], &[gemm.out])?;
    let packed = nz_bf16_weight(ctx, gemm.b, version)?;
    run_addmm_weight_nz(ctx, gemm.a, &packed, bias, gemm.out)?;
    Ok(true)
}

#[cfg(feature = "910b-selective-int8")]
fn run_addmm_weight_nz(
    ctx: &AscendNewContext,
    input: &Tensor,
    packed: &Tensor,
    bias: &Tensor,
    output: &Tensor,
) -> Result<()> {
    use crate::runtime::acl_tensor::{run_op, AclScalar, AclTensor};
    use crate::runtime::ffi::aclnn::{aclnnAddmmWeightNz, aclnnAddmmWeightNzGetWorkspaceSize};

    // AddmmWeightNz validates the storage shapes of its ND bindings.
    let nd = |t: &Tensor| -> Result<AclTensor> {
        let storage = t.shape().dims().iter().map(|&d| d as i64).collect::<Vec<_>>();
        Ok(AclTensor::from_device_with_storage(device_ptr(t)?, t.shape(), DType::BF16, &storage))
    };
    let a = nd(input)?;
    let n = output.shape().dims()[1];
    let k = input.shape().dims()[1];
    let b = AclTensor::from_device_nz_bf16(device_ptr(packed)?, k, n);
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
    let fused_op_c = std::ffi::CString::new(fused_op).map_err(|_| Error::Other("fused_op contains NUL".into()))?;

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnFusedMatmulGetWorkspaceSize(
                acl_a.raw(),
                acl_b.raw(),
                acl_bias.as_ref().map_or(std::ptr::null(), |t| t.raw()),
                std::ptr::null(), // x3 (extra operand, NULL for none/gelu)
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
