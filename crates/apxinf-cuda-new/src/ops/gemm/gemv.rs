//! Fixed single-token GEMV operations.

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::cublas::CublasTranspose;
use crate::ffi::abi::{gemm as abi, status};
use crate::ops::gemm::contracts::{invalid, tensor_storage};
use crate::ops::validation::checked_bytes;
use crate::CudaBuffer;
use crate::CudaContext;

#[derive(Clone, Copy)]
pub struct GemvBlockScales<'a> {
    pub weight: &'a Tensor,
    pub activation: &'a Tensor,
    pub block_size: u32,
}

pub struct GemvArgs<'a> {
    pub weight: &'a Tensor,
    pub activation: &'a Tensor,
    pub output: &'a Tensor,
    pub block_scales: Option<GemvBlockScales<'a>>,
    pub alpha: f32,
}

/// Single-token projection with a bias:
/// `output[n] = bias[n] + sum_k weight[n,k] * activation[k]`.
///
/// The current implementation accepts BF16 tensors and preserves the legacy
/// FP32-accumulator contract: the bias and dot product are combined in FP32,
/// then rounded once when written to the caller-owned output.
pub struct GemvBiasArgs<'a> {
    pub weight: &'a Tensor,
    pub activation: &'a Tensor,
    pub bias: &'a Tensor,
    pub output: &'a Tensor,
}

/// Single-token projection: `y[n] = alpha * sum_k weight[n,k] * a[k]`.
///
/// Unit-scale E4M3 operands use no extra binding. Packed E2M1 operands carry
/// their block scales through `block_scales`. Both preserved CUDA
/// implementations remain private dispatch targets of this one semantic L3.
pub fn gemv(ctx: &CudaContext, args: GemvArgs<'_>) -> Result<()> {
    match args.block_scales {
        None => gemv_unit_scale(ctx, &args),
        Some(scales) => gemv_block_quantized(ctx, &args, scales),
    }
}

pub fn gemv_bias(ctx: &CudaContext, args: GemvBiasArgs<'_>) -> Result<()> {
    let weight_dims = args.weight.shape().dims();
    if weight_dims.len() != 2
        || weight_dims.contains(&0)
        || args.activation.shape().dims() != [weight_dims[1]]
        || args.bias.shape().dims() != [weight_dims[0]]
        || args.output.shape().dims() != [weight_dims[0]]
    {
        return Err(Error::Other(
            "GEMV+bias expects weight[N,K], activation[K], bias[N], output[N]".into(),
        ));
    }
    for tensor in [args.weight, args.activation, args.bias, args.output] {
        if tensor.dtype() != DType::BF16 || tensor.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(
                "GEMV+bias currently requires BF16 tensors on the context device".into(),
            ));
        }
        checked_bytes(DType::BF16, tensor.shape().dims(), "GEMV+bias")?;
    }

    let k = i32::try_from(weight_dims[1])
        .map_err(|_| Error::Other("GEMV+bias input width overflow".into()))?;
    let n = i32::try_from(weight_dims[0])
        .map_err(|_| Error::Other("GEMV+bias output width overflow".into()))?;
    let accumulator = crate::workspace::output_buffer(
        ctx,
        checked_bytes(DType::F32, &[weight_dims[0]], "GEMV+bias accumulator")?,
    )?
    .into_tensor(apxinf_core::Shape::new(vec![weight_dims[0]]), DType::F32);
    crate::ops::quantization::cast(ctx, args.bias, &accumulator)?;

    let weight = CudaBuffer::from_tensor(args.weight).map_err(Error::Cuda)?;
    let activation = CudaBuffer::from_tensor(args.activation).map_err(Error::Cuda)?;
    let accumulator_buffer = CudaBuffer::from_tensor(&accumulator).map_err(Error::Cuda)?;
    ctx.cublas()
        .gemm_bf16_f32_ex(
            CublasTranspose::None,
            CublasTranspose::Transpose,
            1,
            weight_dims[0],
            weight_dims[1],
            1.0,
            &activation,
            k,
            &weight,
            k,
            1.0,
            &accumulator_buffer,
            n,
        )
        .map_err(Error::Cuda)?;
    crate::ops::quantization::cast(ctx, &accumulator, args.output)
}

/// Single-row projection in the checkpoint's own weight layout:
/// `output[n] = alpha * sum_k weight[k,n] * activation[k]`.
///
/// Weight stays `[K, N]`; no repacked copy. FP32 accumulation across the K
/// slices, one rounding to BF16.
pub fn gemv_stream(
    ctx: &CudaContext,
    weight: &Tensor,
    activation: &Tensor,
    output: &Tensor,
    alpha: f32,
) -> Result<()> {
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 || weight_dims.contains(&0) {
        return Err(invalid("BF16 GEMV weight must be [K, N]"));
    }
    let (k, n) = (weight_dims[0], weight_dims[1]);
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, &weight_dims)?;
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.iter().product::<usize>() != k {
        return Err(invalid("BF16 GEMV activation must hold K elements"));
    }
    let activation_buffer = tensor_storage(ctx, activation, DType::BF16, &activation_dims)?;
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("BF16 GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &output_dims)?;
    unsafe {
        status::check(abi::apxinf_gemm_bf16_gemv(
            weight_buffer.ptr(),
            activation_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}

/// Two-row projection in the checkpoint's own weight layout:
/// `output[r, n] = alpha * sum_k weight[k, n] * activation[r, k]` for r in 0..2.
/// Each weight vector is read once and applied to both rows, so a two-row pass
/// streams the matrix once instead of once per row.
pub fn gemv_stream_pair(
    ctx: &CudaContext,
    weight: &Tensor,
    activation: &Tensor,
    output: &Tensor,
    alpha: f32,
) -> Result<()> {
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 || weight_dims.contains(&0) {
        return Err(invalid("BF16 GEMV pair weight must be [K, N]"));
    }
    let (k, n) = (weight_dims[0], weight_dims[1]);
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, &weight_dims)?;
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.iter().product::<usize>() != 2 * k {
        return Err(invalid("BF16 GEMV pair activation must hold 2K elements"));
    }
    let activation_buffer = tensor_storage(ctx, activation, DType::BF16, &activation_dims)?;
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != 2 * n {
        return Err(invalid("BF16 GEMV pair output must hold 2N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &output_dims)?;
    unsafe {
        status::check(abi::apxinf_gemm_bf16_gemv2(
            weight_buffer.ptr(),
            activation_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}

/// Weight-only int8 projection in the checkpoint's own weight layout:
/// `output[n] = alpha * sum_k weight[k, n] * scale[k] * activation[k]`.
///
/// `weight` is int8 with one FP32 scale per input channel (`k`) -- exactly
/// what row-wise quantization of the `[K, N]` matrix produces. The scale is
/// folded into the activation inside the kernel, so the K reduction stays
/// FP32 and no separate dequantization pass exists. Halves the bytes the
/// projection streams against BF16, which is the bound on the decode path.
pub fn gemv_stream_quantized(
    ctx: &CudaContext,
    weight: &Tensor,
    weight_scale: &Tensor,
    activation: &Tensor,
    output: &Tensor,
    alpha: f32,
) -> Result<()> {
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 || weight_dims.contains(&0) {
        return Err(invalid("INT8 GEMV weight must be [K, N]"));
    }
    let (k, n) = (weight_dims[0], weight_dims[1]);
    let weight_buffer = tensor_storage(ctx, weight, DType::I8, &weight_dims)?;
    let scale_dims = weight_scale.shape().dims().to_vec();
    if scale_dims.iter().product::<usize>() != k {
        return Err(invalid("INT8 GEMV weight scale must hold K elements"));
    }
    let scale_buffer = tensor_storage(ctx, weight_scale, DType::F32, &scale_dims)?;
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.iter().product::<usize>() != k {
        return Err(invalid("INT8 GEMV activation must hold K elements"));
    }
    let activation_buffer = tensor_storage(ctx, activation, DType::BF16, &activation_dims)?;
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("INT8 GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &output_dims)?;
    unsafe {
        status::check(abi::apxinf_gemm_i8_gemv(
            weight_buffer.ptr(),
            scale_buffer.ptr(),
            activation_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}

fn gemv_unit_scale(ctx: &CudaContext, args: &GemvArgs<'_>) -> Result<()> {
    let weight_dims = args.weight.shape().dims().to_vec();
    if weight_dims.len() != 2 {
        return Err(invalid("FP8 GEMV weight must be [N, K]"));
    }
    let (n, k) = (weight_dims[0], weight_dims[1]);
    let weight_buffer = tensor_storage(ctx, args.weight, DType::F8E4M3, &weight_dims)?;
    let activation_dims = args.activation.shape().dims().to_vec();
    if activation_dims.iter().product::<usize>() != k {
        return Err(invalid("FP8 GEMV activation must hold K elements"));
    }
    let activation_buffer = tensor_storage(ctx, args.activation, DType::F8E4M3, &activation_dims)?;
    let output_dims = args.output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("FP8 GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, args.output, DType::BF16, &output_dims)?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_fp8_gemv(
            weight_buffer.ptr(),
            activation_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            args.alpha,
            ctx.stream().handle(),
        ))
    }
}

fn gemv_block_quantized(
    ctx: &CudaContext,
    args: &GemvArgs<'_>,
    scales: GemvBlockScales<'_>,
) -> Result<()> {
    let weight_dims = args.weight.shape().dims().to_vec();
    if weight_dims.len() != 2 {
        return Err(invalid("NVFP4 GEMV weight must be [N, K/2]"));
    }
    if scales.block_size != 16 {
        return Err(invalid(
            "block-quantized GEMV currently requires block_size 16",
        ));
    }
    let (n, k) = (weight_dims[0], weight_dims[1] * 2);
    let weight_buffer = tensor_storage(ctx, args.weight, DType::E2M1Pair, &weight_dims)?;
    let weight_scale_dims = scales.weight.shape().dims().to_vec();
    let weight_scale_buffer =
        tensor_storage(ctx, scales.weight, DType::F8E4M3, &weight_scale_dims)?;
    if weight_scale_buffer.len() < n * k / scales.block_size as usize {
        return Err(invalid("block-quantized GEMV weight scales are too short"));
    }
    let activation_dims = args.activation.shape().dims().to_vec();
    let activation_buffer =
        tensor_storage(ctx, args.activation, DType::E2M1Pair, &activation_dims)?;
    if activation_buffer.len() < k / 2 {
        return Err(invalid("NVFP4 GEMV activation must hold K/2 bytes"));
    }
    let activation_scale_dims = scales.activation.shape().dims().to_vec();
    let activation_scale_buffer = tensor_storage(
        ctx,
        scales.activation,
        DType::F8E4M3,
        &activation_scale_dims,
    )?;
    if activation_scale_buffer.len() < k / scales.block_size as usize {
        return Err(invalid(
            "block-quantized GEMV activation scales are too short",
        ));
    }
    let output_dims = args.output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("NVFP4 GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, args.output, DType::BF16, &output_dims)?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_gemv(
            weight_buffer.ptr(),
            weight_scale_buffer.ptr(),
            activation_buffer.ptr(),
            activation_scale_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            args.alpha,
            ctx.stream().handle(),
        ))
    }
}

/// Single-token projection with a residual sum folded into the epilogue:
/// `output[n] = bf16(residual[n] + bf16(alpha * sum_k weight[n,k] * a[k]))`.
/// `residual` and `output` may alias.
pub fn gemv_residual(
    ctx: &CudaContext,
    weight: &Tensor,
    activation: &Tensor,
    output: &Tensor,
    residual: &Tensor,
    alpha: f32,
) -> Result<()> {
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 {
        return Err(invalid("GEMV residual weight must be [N, K]"));
    }
    let (n, k) = (weight_dims[0], weight_dims[1]);
    let weight_buffer = tensor_storage(ctx, weight, DType::F8E4M3, &weight_dims)?;
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.iter().product::<usize>() != k {
        return Err(invalid("GEMV residual activation must hold K elements"));
    }
    let activation_buffer = tensor_storage(ctx, activation, DType::F8E4M3, &activation_dims)?;
    if k % 16 != 0 || (weight_buffer.ptr() as usize | activation_buffer.ptr() as usize) % 16 != 0 {
        return Err(invalid("residual GEMV needs 16-byte aligned FP8 rows"));
    }
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("GEMV residual output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &output_dims)?;
    let residual_buffer = tensor_storage(ctx, residual, DType::BF16, &output_dims)?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_fp8_gemv_residual(
            weight_buffer.ptr(),
            activation_buffer.ptr(),
            output_buffer.ptr(),
            residual_buffer.ptr(),
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}

/// One target of [`gemv_multi`]: an `[n, k]` weight and its BF16 `[n]` output.
pub struct GemvTarget<'a> {
    pub weight: &'a Tensor,
    pub output: &'a Tensor,
    pub alpha: f32,
}

/// Up to four unit-scale projections sharing one activation in a single
/// launch. Each segment's row arithmetic matches [`gemv`].
pub fn gemv_multi(
    ctx: &CudaContext,
    activation: &Tensor,
    targets: &[GemvTarget<'_>],
) -> Result<()> {
    if targets.is_empty() || targets.len() > 4 {
        return Err(invalid("multi GEMV takes one to four targets"));
    }
    let act_dims = activation.shape().dims().to_vec();
    let k = act_dims.iter().product::<usize>();
    if k == 0 || k % 16 != 0 {
        return Err(invalid(
            "multi GEMV activation must hold a positive multiple of 16",
        ));
    }
    let activation_buffer = tensor_storage(ctx, activation, DType::F8E4M3, &act_dims)?;
    let mut weight_buffers = Vec::with_capacity(targets.len());
    let mut output_buffers = Vec::with_capacity(targets.len());
    let mut ns = [0i64; 4];
    let mut alphas = [0.0f32; 4];
    for (index, target) in targets.iter().enumerate() {
        let weight_dims = target.weight.shape().dims().to_vec();
        if weight_dims.len() != 2 || weight_dims[1] != k {
            return Err(invalid("multi GEMV weight must be [n, k]"));
        }
        let n = weight_dims[0];
        if n == 0 {
            return Err(invalid("multi GEMV weight needs positive n"));
        }
        let output_dims = target.output.shape().dims().to_vec();
        if output_dims.iter().product::<usize>() != n {
            return Err(invalid("multi GEMV output must hold n elements"));
        }
        weight_buffers.push(tensor_storage(ctx, target.weight, DType::F8E4M3, &weight_dims)?);
        output_buffers.push(tensor_storage(ctx, target.output, DType::BF16, &output_dims)?);
        ns[index] = n as i64;
        alphas[index] = target.alpha;
    }
    if (activation_buffer.ptr() as usize) % 16 != 0
        || weight_buffers.iter().any(|w| (w.ptr() as usize) % 16 != 0)
    {
        return Err(invalid("multi GEMV needs 16-byte aligned FP8 rows"));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    let mut weight_ptrs = [std::ptr::null::<std::ffi::c_void>(); 4];
    let mut output_ptrs = [std::ptr::null_mut::<std::ffi::c_void>(); 4];
    for index in 0..targets.len() {
        weight_ptrs[index] = weight_buffers[index].ptr();
        output_ptrs[index] = output_buffers[index].ptr();
    }
    unsafe {
        status::check(abi::apxinf_gemm_fp8_gemv_multi(
            weight_ptrs.as_ptr(),
            activation_buffer.ptr(),
            output_ptrs.as_ptr(),
            ns.as_ptr(),
            alphas.as_ptr(),
            targets.len() as i64,
            k as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Unpack a block-scaled activation into int8 values (`2 * value`) plus F32
/// block scales, the operands [`gemv_unpacked_block_scaled`] streams.
pub fn unpack_block_scaled_activation(
    ctx: &CudaContext,
    packed: &Tensor,
    scales: &Tensor,
    values: &Tensor,
    unpacked_scales: &Tensor,
) -> Result<()> {
    let packed_dims = packed.shape().dims().to_vec();
    let k = packed_dims.iter().product::<usize>() * 2;
    if k == 0 || k % 32 != 0 {
        return Err(invalid(
            "block-scaled activation unpack requires K a positive multiple of 32",
        ));
    }
    let packed_buffer = tensor_storage(ctx, packed, DType::E2M1Pair, &packed_dims)?;
    let scale_dims = scales.shape().dims().to_vec();
    let scale_buffer = tensor_storage(ctx, scales, DType::F8E4M3, &scale_dims)?;
    if scale_buffer.len() < k / 16 {
        return Err(invalid("block-scaled activation scales hold too few entries"));
    }
    let i8_dims = values.shape().dims().to_vec();
    let i8_buffer = tensor_storage(ctx, values, DType::I8, &i8_dims)?;
    if i8_buffer.len() < k {
        return Err(invalid("block-scaled int8 activation buffer is too small"));
    }
    let f32_dims = unpacked_scales.shape().dims().to_vec();
    let f32_buffer = tensor_storage(ctx, unpacked_scales, DType::F32, &f32_dims)?;
    if f32_buffer.len() < k / 16 * 4 {
        return Err(invalid("block-scaled F32 activation scale buffer is too small"));
    }
    if (packed_buffer.ptr() as usize) % 2 != 0 || (i8_buffer.ptr() as usize) % 4 != 0 {
        return Err(invalid("unaligned block-scaled activation unpack buffers"));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_unpack_activation(
            packed_buffer.ptr(),
            scale_buffer.ptr(),
            i8_buffer.ptr(),
            f32_buffer.ptr(),
            k as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Single-token block-quantized projection over a pre-unpacked activation.
///
/// `weight` is `[N, K/2]` packed pairs with plain row-major `[N, K/16]`
/// scales. With `residual`, computes `out = bf16(bf16(alpha * y) + residual)`
/// in the same rounding as the separate add.
#[allow(clippy::too_many_arguments)]
pub fn gemv_unpacked_block_scaled(
    ctx: &CudaContext,
    weight: &Tensor,
    weight_scales: &Tensor,
    activation_values: &Tensor,
    activation_scales: &Tensor,
    output: &Tensor,
    residual: Option<&Tensor>,
    alpha: f32,
) -> Result<()> {
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 {
        return Err(invalid("block-scaled GEMV weight must be [N, K/2]"));
    }
    let (n, k) = (weight_dims[0], weight_dims[1] * 2);
    if n == 0 || k == 0 || k % 32 != 0 {
        return Err(invalid("block-scaled GEMV requires N > 0 and K a positive multiple of 32"));
    }
    let weight_buffer = tensor_storage(ctx, weight, DType::E2M1Pair, &weight_dims)?;
    let weight_scale_dims = weight_scales.shape().dims().to_vec();
    let weight_scale_buffer =
        tensor_storage(ctx, weight_scales, DType::F8E4M3, &weight_scale_dims)?;
    if weight_scale_buffer.len() < n * k / 16 {
        return Err(invalid("block-scaled GEMV weight scales must hold N*K/16 entries"));
    }
    let i8_dims = activation_values.shape().dims().to_vec();
    let i8_buffer = tensor_storage(ctx, activation_values, DType::I8, &i8_dims)?;
    if i8_buffer.len() < k {
        return Err(invalid("block-scaled GEMV int8 activation is too small"));
    }
    let scale_dims = activation_scales.shape().dims().to_vec();
    let scale_buffer = tensor_storage(ctx, activation_scales, DType::F32, &scale_dims)?;
    if scale_buffer.len() < k / 16 * 4 {
        return Err(invalid("block-scaled GEMV F32 activation scales are too small"));
    }
    // The CUDA kernel loads uint4, uint16_t, int32_t and float2 respectively.
    if (weight_buffer.ptr() as usize) % 16 != 0
        || (weight_scale_buffer.ptr() as usize) % 2 != 0
        || (i8_buffer.ptr() as usize) % 4 != 0
        || (scale_buffer.ptr() as usize) % 8 != 0
    {
        return Err(invalid("unaligned block-scaled GEMV operands"));
    }
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("block-scaled GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &output_dims)?;
    let residual_buffer = match residual {
        Some(tensor) => {
            let dims = tensor.shape().dims().to_vec();
            let buffer = tensor_storage(ctx, tensor, DType::BF16, &dims)?;
            if tensor.shape().numel() != n {
                return Err(invalid("block-scaled GEMV residual must hold N elements"));
            }
            Some(buffer)
        }
        None => None,
    };
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    let residual_ptr = residual_buffer
        .as_ref()
        .map_or(std::ptr::null_mut(), |buffer| buffer.ptr());
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_gemv_i8(
            weight_buffer.ptr(),
            weight_scale_buffer.ptr(),
            i8_buffer.ptr(),
            scale_buffer.ptr(),
            output_buffer.ptr(),
            residual_ptr,
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}
