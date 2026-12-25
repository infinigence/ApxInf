//! Lossless packed BF16 QKV projection followed by short self-attention with
//! staged BF16 Q/K RMSNorm and RoPE. Intermediate projections stay private.
use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    super::packed_bf16_layout::{pack, Layout},
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Device, Shape},
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::gemm::specialized as abi;

/// Packed weight for a fixed BF16 QKV projection and short self-attention.
pub struct PackedQkv {
    #[cfg(apxinf_segmented_attention_sm110)]
    weight: CudaBuffer,
}

impl PackedQkv {
    pub fn supports(ctx: &CudaContext, rows: usize, heads: usize, head_dim: usize) -> bool {
        cfg!(apxinf_segmented_attention_sm110) && ctx.caps().sm == 110
            && (rows, heads, head_dim) == (10, 8, 96)
    }

    /// Pack a host BF16 checkpoint tensor in [Q | K | V] projection order.
    /// Return `None` when the fixed geometry is unavailable or packing is larger than dense.
    pub fn try_pack(ctx: &CudaContext, weight: &Tensor) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if !Self::supports(ctx, 10, 8, 96) {
                return Ok(None);
            }
            if workspace::is_capturing() || weight.device() != Device::Cpu
                || weight.dtype() != DType::BF16 || weight.shape().dims() != [2304, 768]
            {
                return Err(Error::Other("packed QKV requires BF16 CPU [2304,768] weights before capture".into()));
            }
            let codes: Vec<_> = weight.as_bf16()?.iter().map(|v| v.to_bits()).collect();
            let words = pack(Layout::Qkv { weight: &codes })
                .ok_or_else(|| Error::Other("packed QKV layout size mismatch".into()))?;
            if words.len() * 4 >= weight.size_in_bytes() {
                return Ok(None);
            }
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let weight = CudaBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Cuda)?;
            weight.copy_from_host_on(&bytes, ctx.stream()).map_err(Error::Cuda)?;
            Ok(Some(Self { weight }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, weight);
            Ok(None)
        }
    }

    /// Run on the current stream with separate contiguous [80,96] RoPE tables.
    /// Output is contiguous [10,768] in token-major head order.
    pub fn run(&self, ctx: &CudaContext, input: &Tensor, bias: &Tensor,
               cos: &Tensor, sin: &Tensor, eps: f32) -> Result<Tensor> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if !Self::supports(ctx, 10, 8, 96) || !eps.is_finite() || eps <= 0.0 {
                return Err(Error::Other("unsupported packed QKV context or RMS epsilon".into()));
            }
            for (tensor, shape) in [(input, &[10, 768][..]), (bias, &[2304]),
                                    (cos, &[80, 96]), (sin, &[80, 96])] {
                if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
                    return Err(Error::Other("invalid packed QKV operand shape or dtype".into()));
                }
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let buffer = |t: &Tensor| CudaBuffer::from_tensor(t).map_err(Error::Cuda);
            let (input, bias, cos, sin) = (buffer(input)?, buffer(bias)?, buffer(cos)?, buffer(sin)?);
            let reads = [&self.weight, &input, &bias, &cos, &sin];
            for b in reads {
                if b.device() != ctx.device_id() || b.ptr() as usize % 16 != 0 {
                    return Err(Error::Other("invalid packed QKV device or alignment".into()));
                }
            }
            let q = workspace::output_buffer_uninitialized(ctx, 10 * 768 * 2)?;
            let k = workspace::output_buffer_uninitialized(ctx, 10 * 768 * 2)?;
            let v = workspace::output_buffer_uninitialized(ctx, 10 * 768 * 2)?;
            let lse = workspace::output_buffer_uninitialized(ctx, 10 * 8 * 4)?;
            let out = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let out_buf = buffer(&out)?;
            for b in reads.into_iter().chain([&q, &k, &v, &lse, &out_buf]) {
                workspace::retain_buffer(&b.retained_for_execution());
            }
            if workspace::is_measurement() {
                return Ok(out);
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_packed_qkv_sm110(
                    input.ptr(), self.weight.ptr(), bias.ptr(), q.ptr(), k.ptr(), v.ptr(), stream.handle(),
                ))?;
                raw::check_cuda(abi::apxinf_fa2_bf16_short_self_rms_rope(
                    q.ptr(), k.ptr(), v.ptr(), cos.ptr(), sin.ptr(), out_buf.ptr(), lse.ptr(),
                    (96.0_f32).sqrt().recip(), eps, stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            Ok(out)
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, input, bias, cos, sin, eps);
            Err(Error::Other("packed QKV is not compiled for this build".into()))
        }
    }
}
