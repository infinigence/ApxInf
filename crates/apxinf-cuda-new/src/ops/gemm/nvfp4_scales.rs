use apxinf_core::{DType, Result, Tensor};

use super::contracts::{invalid, tensor_storage};
use crate::ffi::abi::{gemm as abi, status};
use crate::ops::quantization::ScaleLayout;
use crate::CudaContext;

/// Bytes an NVFP4 block-scale buffer occupies in the layout the kernel reads.
///
/// `rows` is M for an activation operand and N for a weight. The layout pads
/// the logical `[rows, k / block_size]` grid up to the kernel's atom
/// boundaries, so the answer is larger than the checkpoint's own scale tensor
/// and has to be queried rather than derived.
pub(crate) fn nvfp4_scale_buffer_bytes(rows: usize, k: usize, block_size: u32) -> Result<usize> {
    if rows == 0 || k == 0 || rows > i32::MAX as usize || k > i32::MAX as usize {
        return Err(invalid("NVFP4 scale buffer needs a nonempty shape"));
    }
    let bytes =
        unsafe { abi::apxinf_gemm_nvfp4_scale_buffer_bytes(rows as i64, k as i64, block_size) };
    if bytes == 0 {
        return Err(invalid(format!(
            "unsupported NVFP4 block size {block_size}"
        )));
    }
    Ok(bytes as usize)
}

/// Rewrite checkpoint-order block scales into the layout the kernel reads.
///
/// `source` is the row-major `[rows, k / block_size]` E4M3 tensor as a
/// checkpoint stores it. `destination` must be an E4M3 tensor holding at least
/// [`nvfp4_scale_buffer_bytes`] bytes.
///
/// The target layout depends only on `block_size`, not on which tactic the
/// autotuner picks, so this runs once when weights are loaded and stays valid
/// for the life of the model.
pub(crate) fn nvfp4_pack_block_scales(
    ctx: &CudaContext,
    source: &Tensor,
    destination: &Tensor,
    rows: usize,
    k: usize,
    block_size: u32,
) -> Result<()> {
    let required = nvfp4_scale_buffer_bytes(rows, k, block_size)?;
    let blocks = k.div_ceil(block_size as usize);

    let source_dims = source.shape().dims().to_vec();
    let source_buffer = tensor_storage(ctx, source, DType::F8E4M3, &source_dims)?;
    if source_buffer.len() < rows * blocks {
        return Err(invalid(format!(
            "NVFP4 scale source holds {} bytes, needs {}",
            source_buffer.len(),
            rows * blocks
        )));
    }

    let destination_dims = destination.shape().dims().to_vec();
    let destination_buffer = tensor_storage(ctx, destination, DType::F8E4M3, &destination_dims)?;
    if destination_buffer.len() < required {
        return Err(invalid(format!(
            "NVFP4 scale destination holds {} bytes, needs {required}",
            destination_buffer.len()
        )));
    }

    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_pack_block_scales(
            source_buffer.ptr(),
            destination_buffer.ptr(),
            rows as i64,
            k as i64,
            block_size,
            ctx.stream().handle(),
        ))
    }
}
impl ScaleLayout {
    fn flag(self) -> i32 {
        match self {
            ScaleLayout::RowMajor => 1,
            ScaleLayout::GemmAtom => 0,
        }
    }

    fn required_bytes(self, rows: usize, k: usize, block_size: u32) -> Result<usize> {
        match self {
            ScaleLayout::RowMajor => Ok(rows * k.div_ceil(block_size as usize)),
            ScaleLayout::GemmAtom => nvfp4_scale_buffer_bytes(rows, k, block_size),
        }
    }
}

/// Quantize a BF16 activation into the operand pair an NVFP4 GEMM consumes.
///
/// `activation` is `[M, K]` BF16. `packed` must be `[M, K/2]` of
/// [`DType::E2M1Pair`], and `scales` an E4M3 buffer of at least
/// [`nvfp4_scale_buffer_bytes`] bytes.
///
/// `input_scale` must be the checkpoint's per-tensor activation scale for this
/// projection. Block scales are stored relative to it, so the GEMM recovers
/// absolute magnitudes by folding `input_scale * weight_scale_2` into `alpha`.
/// Passing a different value silently rescales the layer rather than failing,
/// which is why it is a required argument and not a default.
pub(crate) fn nvfp4_quantize_activation(
    ctx: &CudaContext,
    activation: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    input_scale: f32,
    block_size: u32,
    layout: ScaleLayout,
) -> Result<()> {
    let dims = activation.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(invalid(
            "NVFP4 activation quantization requires a rank-2 tensor",
        ));
    }
    let (rows, k) = (dims[0], dims[1]);
    if block_size == 0 || k % block_size as usize != 0 {
        return Err(invalid("NVFP4 K must be a multiple of the block size"));
    }
    if !(input_scale > 0.0) || !input_scale.is_finite() {
        return Err(invalid("NVFP4 input_scale must be finite and positive"));
    }
    let required = layout.required_bytes(rows, k, block_size)?;

    let source = tensor_storage(ctx, activation, DType::BF16, &dims)?;
    let destination = tensor_storage(ctx, packed, DType::E2M1Pair, &[rows, k / 2])?;
    let scale_dims = scales.shape().dims().to_vec();
    let scale_buffer = tensor_storage(ctx, scales, DType::F8E4M3, &scale_dims)?;
    if scale_buffer.len() < required {
        return Err(invalid(format!(
            "NVFP4 scale destination holds {} bytes, needs {required}",
            scale_buffer.len()
        )));
    }

    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_quantize_activation(
            source.ptr(),
            destination.ptr(),
            scale_buffer.ptr(),
            rows as i64,
            k as i64,
            block_size,
            input_scale,
            layout.flag(),
            ctx.stream().handle(),
        ))
    }
}

/// RMSNorm fused with NVFP4 quantization.
///
/// Equivalent to weight-offset [`crate::ops::NormArgs`] followed by block
/// quantization, but never materializes the normalized BF16 tensor. At prefill
/// widths that round trip dominates both ops' arithmetic.
pub(crate) fn nvfp4_quantize_rms_norm(
    ctx: &CudaContext,
    input: &Tensor,
    norm_weight: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    epsilon: f32,
    input_scale: f32,
    block_size: u32,
    layout: ScaleLayout,
) -> Result<()> {
    let dims = input.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(invalid(
            "fused RMSNorm quantization requires a rank-2 tensor",
        ));
    }
    let (rows, k) = (dims[0], dims[1]);
    if block_size == 0 || k % block_size as usize != 0 {
        return Err(invalid("NVFP4 K must be a multiple of the block size"));
    }
    if !(input_scale > 0.0) || !input_scale.is_finite() {
        return Err(invalid("NVFP4 input_scale must be finite and positive"));
    }
    let required = layout.required_bytes(rows, k, block_size)?;
    let source = tensor_storage(ctx, input, DType::BF16, &dims)?;
    let weight = tensor_storage(ctx, norm_weight, DType::BF16, &[k])?;
    let destination = tensor_storage(ctx, packed, DType::E2M1Pair, &[rows, k / 2])?;
    let scale_dims = scales.shape().dims().to_vec();
    let scale_buffer = tensor_storage(ctx, scales, DType::F8E4M3, &scale_dims)?;
    if scale_buffer.len() < required {
        return Err(invalid(format!(
            "NVFP4 scale destination holds {} bytes, needs {required}",
            scale_buffer.len()
        )));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_quantize_rms_norm(
            source.ptr(),
            weight.ptr(),
            destination.ptr(),
            scale_buffer.ptr(),
            rows as i64,
            k as i64,
            block_size,
            epsilon,
            input_scale,
            layout.flag(),
            ctx.stream().handle(),
        ))
    }
}

/// Residual add fused with [`nvfp4_quantize_rms_norm`].
///
/// `residual[r,c] += addend[r,c]` in BF16 (`__hadd` rounding, the same as
/// `add_into`), and the updated row is normalized with `norm_weight` and
/// quantized to NVFP4 without ever materializing the normalized BF16 tensor.
/// The row is staged in shared memory between the reduction and quantization
/// passes, so it is read once from global instead of twice.
pub(crate) fn nvfp4_quantize_rms_norm_add(
    ctx: &CudaContext,
    addend: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    epsilon: f32,
    input_scale: f32,
    block_size: u32,
    layout: ScaleLayout,
) -> Result<()> {
    let dims = addend.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(invalid(
            "fused residual RMSNorm quantization requires a rank-2 tensor",
        ));
    }
    if residual.shape().dims() != dims.as_slice() {
        return Err(invalid(
            "fused residual RMSNorm quantization requires a matching residual shape",
        ));
    }
    let (rows, k) = (dims[0], dims[1]);
    if block_size == 0 || k % block_size as usize != 0 {
        return Err(invalid("NVFP4 K must be a multiple of the block size"));
    }
    if !(input_scale > 0.0) || !input_scale.is_finite() {
        return Err(invalid("NVFP4 input_scale must be finite and positive"));
    }
    let required = layout.required_bytes(rows, k, block_size)?;
    let addend_buffer = tensor_storage(ctx, addend, DType::BF16, &dims)?;
    let residual_buffer = tensor_storage(ctx, residual, DType::BF16, &dims)?;
    let weight = tensor_storage(ctx, norm_weight, DType::BF16, &[k])?;
    let destination = tensor_storage(ctx, packed, DType::E2M1Pair, &[rows, k / 2])?;
    let scale_dims = scales.shape().dims().to_vec();
    let scale_buffer = tensor_storage(ctx, scales, DType::F8E4M3, &scale_dims)?;
    if scale_buffer.len() < required {
        return Err(invalid(format!(
            "NVFP4 scale destination holds {} bytes, needs {required}",
            scale_buffer.len()
        )));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_quantize_rms_norm_add(
            addend_buffer.ptr(),
            residual_buffer.ptr() as *mut std::ffi::c_void,
            weight.ptr(),
            destination.ptr(),
            scale_buffer.ptr(),
            rows as i64,
            k as i64,
            block_size,
            epsilon,
            input_scale,
            layout.flag(),
            ctx.stream().handle(),
        ))
    }
}

/// Fused NVFP4 gate_up GEMM + SwiGLU + NVFP4 block-scale quantization.
///
/// `weight` rows are interleaved per gate/up pair (row 2*p gate, row 2*p+1
/// up) and `weight_scales` is the matching GemmAtom layout. Writes the packed
/// `[rows, total_k/2]` E2M1 activation and the GemmAtom-layout block scales at
/// `block_offset` blocks directly, without a BF16 intermediate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nvfp4_fused_swiglu_gemm(
    ctx: &CudaContext,
    activation: &Tensor,
    activation_scales: &Tensor,
    weight: &Tensor,
    weight_scales: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    rows: usize,
    n: usize,
    k: usize,
    total_k: usize,
    block_offset: usize,
    alpha: f32,
    down_input_scale: f32,
    block_size: u32,
) -> Result<()> {
    if block_size != 16
        || rows % 128 != 0
        || n % 128 != 0
        || k % 128 != 0
        || total_k % 64 != 0
        || block_offset % 4 != 0
        || block_offset.checked_add(n / 32).map_or(true, |end| end > total_k / 16)
    {
        return Err(invalid("unsupported fused NVFP4 SwiGLU GEMM shape"));
    }
    if !(alpha > 0.0) || !alpha.is_finite() || !(down_input_scale > 0.0)
        || !down_input_scale.is_finite()
    {
        return Err(invalid("NVFP4 scales must be finite and positive"));
    }
    let source = tensor_storage(ctx, activation, DType::E2M1Pair, &[rows, k / 2])?;
    let weight_buffer = tensor_storage(ctx, weight, DType::E2M1Pair, &[n, k / 2])?;
    let destination = tensor_storage(ctx, packed, DType::E2M1Pair, &[rows, total_k / 2])?;
    let scale_storage = |tensor: &Tensor, rows, cols| {
        let required = nvfp4_scale_buffer_bytes(rows, cols, block_size)?;
        if tensor.shape().numel() < required {
            return Err(invalid(format!("fused SwiGLU needs {required} scale bytes")));
        }
        tensor_storage(ctx, tensor, DType::F8E4M3, tensor.shape().dims())
    };
    let activation_scale_buffer = scale_storage(activation_scales, rows, k)?;
    let weight_scale_buffer = scale_storage(weight_scales, n, k)?;
    let scale_buffer = scale_storage(scales, rows, total_k)?;
    if (source.ptr() as usize) % 32 != 0
        || (weight_buffer.ptr() as usize) % 32 != 0
        || (activation_scale_buffer.ptr() as usize) % 16 != 0
        || (weight_scale_buffer.ptr() as usize) % 16 != 0
    {
        return Err(invalid("unaligned fused SwiGLU operands"));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_fused_swiglu_gemm(
            source.ptr(),
            activation_scale_buffer.ptr(),
            weight_buffer.ptr(),
            weight_scale_buffer.ptr(),
            destination.ptr(),
            scale_buffer.ptr(),
            rows as i64,
            n as i64,
            k as i64,
            total_k as i64,
            block_offset as i64,
            alpha,
            down_input_scale,
            ctx.stream().handle(),
        ))
    }
}

/// SwiGLU fused with NVFP4 quantization.
///
/// `fused` is the `[rows, 2*k]` gate/up projection, gate first. Equivalent to
/// [`crate::ops::swiglu_into`] followed by [`nvfp4_quantize_activation`] without the
/// `[rows, k]` BF16 intermediate.
pub(crate) fn nvfp4_quantize_swiglu(
    ctx: &CudaContext,
    fused: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    input_scale: f32,
    block_size: u32,
    layout: ScaleLayout,
) -> Result<()> {
    let dims = fused.shape().dims().to_vec();
    if dims.len() != 2 || dims[1] % 2 != 0 {
        return Err(invalid("fused SwiGLU input must be [rows, 2*k]"));
    }
    let (rows, k) = (dims[0], dims[1] / 2);
    if block_size == 0 || k % block_size as usize != 0 {
        return Err(invalid("NVFP4 K must be a multiple of the block size"));
    }
    if !(input_scale > 0.0) || !input_scale.is_finite() {
        return Err(invalid("NVFP4 input_scale must be finite and positive"));
    }
    let required = layout.required_bytes(rows, k, block_size)?;
    let source = tensor_storage(ctx, fused, DType::BF16, &dims)?;
    let destination = tensor_storage(ctx, packed, DType::E2M1Pair, &[rows, k / 2])?;
    let scale_dims = scales.shape().dims().to_vec();
    let scale_buffer = tensor_storage(ctx, scales, DType::F8E4M3, &scale_dims)?;
    if scale_buffer.len() < required {
        return Err(invalid(format!(
            "NVFP4 scale destination holds {} bytes, needs {required}",
            scale_buffer.len()
        )));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_quantize_swiglu(
            source.ptr(),
            destination.ptr(),
            scale_buffer.ptr(),
            rows as i64,
            k as i64,
            block_size,
            input_scale,
            layout.flag(),
            ctx.stream().handle(),
        ))
    }
}

/// NVFP4 GEMM with fused SwiGLU and NVFP4 requantization.
///
/// This is a fixed operator because its output contract carries two extra
/// scale tensors and three runtime calibration scalars. It stays in the GEMM
/// family, but does not pretend to fit the ordinary GEMM bindings. The native
/// implementation currently supports the production SM110 shape; callers use
/// the unfused GEMM + SwiGLU path for every other shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nvfp4_gemm_swiglu(
    ctx: &CudaContext,
    activation: &Tensor,
    activation_scales: &Tensor,
    weight: &Tensor,
    weight_scales: &Tensor,
    output: &Tensor,
    output_scales: &Tensor,
    alpha: &Tensor,
    input_global_scale: &Tensor,
    down_inverse_global_scale: &Tensor,
) -> Result<()> {
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.len() != 2 {
        return Err(invalid("fused NVFP4 SwiGLU activation must be rank 2"));
    }
    let rows = activation_dims[0];
    let k = activation_dims[1] * 2;
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 || weight_dims[1] * 2 != k || weight_dims[0] % 2 != 0 {
        return Err(invalid("fused NVFP4 SwiGLU weight must be [2*n, k/2]"));
    }
    let n = weight_dims[0] / 2;
    if (rows, n, k) != (2048, 17408, 5120) {
        return Err(invalid(
            "native NVFP4 GEMM SwiGLU supports only [m,n,k] = [2048,17408,5120]",
        ));
    }
    let output_dims = output.shape().dims().to_vec();
    if output_dims != [rows, n / 2] {
        return Err(invalid("fused NVFP4 SwiGLU output must be [rows, n/2]"));
    }

    let activation_buffer = tensor_storage(ctx, activation, DType::E2M1Pair, &activation_dims)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::E2M1Pair, &weight_dims)?;
    let output_buffer = tensor_storage(ctx, output, DType::E2M1Pair, &output_dims)?;
    let activation_scale_dims = activation_scales.shape().dims().to_vec();
    let activation_scale_buffer = tensor_storage(
        ctx,
        activation_scales,
        DType::F8E4M3,
        &activation_scale_dims,
    )?;
    let weight_scale_dims = weight_scales.shape().dims().to_vec();
    let weight_scale_buffer =
        tensor_storage(ctx, weight_scales, DType::F8E4M3, &weight_scale_dims)?;
    let output_scale_dims = output_scales.shape().dims().to_vec();
    let output_scale_buffer =
        tensor_storage(ctx, output_scales, DType::F8E4M3, &output_scale_dims)?;
    if activation_scale_buffer.len() < rows * k / 16
        || weight_scale_buffer.len() < nvfp4_scale_buffer_bytes(2 * n, k, 16)?
        || output_scale_buffer.len() < nvfp4_scale_buffer_bytes(rows, n, 16)?
    {
        return Err(invalid("fused NVFP4 SwiGLU scale buffer is too small"));
    }

    let scalar = |tensor: &Tensor| tensor_storage(ctx, tensor, DType::F32, &[1]);
    let alpha_buffer = scalar(alpha)?;
    let input_scale_buffer = scalar(input_global_scale)?;
    let down_scale_buffer = scalar(down_inverse_global_scale)?;

    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_gemm_nvfp4_swiglu(
            activation_buffer.ptr(),
            weight_buffer.ptr(),
            activation_scale_buffer.ptr(),
            weight_scale_buffer.ptr(),
            output_buffer.ptr(),
            output_scale_buffer.ptr(),
            alpha_buffer.ptr(),
            input_scale_buffer.ptr(),
            down_scale_buffer.ptr(),
            rows as i64,
            n as i64,
            k as i64,
            ctx.stream().handle(),
        ))
    }
}
