//! Fixed BF16 biased SwiGLU with down projection and a residual/RMS epilogue.
//! The N8-major activation and FP32 down planes stay private to the operator.
//! Unsupported devices use the caller's ordinary GEMMs.
#[cfg(apxinf_segmented_attention_sm110)]
use super::packed_bf16_layout as layout;

use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Shape},
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::gemm::specialized as abi;

/// Immutable packed images can only be constructed from validated BF16 weights.
pub struct PackedSwiGluWeights {
    #[cfg(apxinf_segmented_attention_sm110)]
    gate_up: CudaBuffer,
    #[cfg(apxinf_segmented_attention_sm110)]
    down: CudaBuffer,
}

/// One activation table per loaded model. Construct before preparation/capture.
pub struct PackedSwiGlu {
    #[cfg(apxinf_segmented_attention_sm110)]
    lut: CudaBuffer,
}

/// Epilogue inputs for the staged BF16 residual and non-affine RMS modulation.
pub struct ResidualRmsModulation<'a> {
    pub residual: &'a Tensor,
    /// `[1, 3, 768]` style in shift, scale, gate order. Only the gate row is read.
    pub gate_style: &'a Tensor,
    /// The next projection's pre-rounded `1 + scale`, stored once as `[1, 768]`.
    pub scale: &'a Tensor,
    /// The next projection's shift, stored once as `[1, 768]`.
    pub shift: &'a Tensor,
    pub eps: f32,
}

#[cfg(apxinf_segmented_attention_sm110)]
fn bind_epilogue_operand(ctx: &CudaContext, tensor: &Tensor, shape: &[usize]) -> Result<CudaBuffer> {
    if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
        return Err(Error::Other("invalid gated RMS modulation operand".into()));
    }
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.device() != ctx.device_id() || buffer.ptr() as usize % 4 != 0 {
        return Err(Error::Other("invalid gated RMS modulation device or alignment".into()));
    }
    Ok(buffer)
}

impl ResidualRmsModulation<'_> {
    #[cfg(apxinf_segmented_attention_sm110)]
    fn bind(&self, ctx: &CudaContext) -> Result<[CudaBuffer; 4]> {
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::Other("gated RMS epsilon must be finite and positive".into()));
        }
        Ok([
            bind_epilogue_operand(ctx, self.residual, &[10, 768])?,
            bind_epilogue_operand(ctx, self.gate_style, &[1, 3, 768])?,
            bind_epilogue_operand(ctx, self.scale, &[1, 768])?,
            bind_epilogue_operand(ctx, self.shift, &[1, 768])?,
        ])
    }

    /// Apply the staged BF16 epilogue to a dense 10×768 branch on SM110.
    pub fn run(&self, ctx: &CudaContext, branch: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if ctx.caps().sm != 110 {
                return Err(Error::Other("gated RMS modulation requires SM110".into()));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let branch = bind_epilogue_operand(ctx, branch, &[10, 768])?;
            let [residual, gate_style, scale, shift] = self.bind(ctx)?;
            let hidden = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let modulated = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let hidden_buffer = CudaBuffer::from_tensor(&hidden).map_err(Error::Cuda)?;
            let modulated_buffer = CudaBuffer::from_tensor(&modulated).map_err(Error::Cuda)?;
            for buffer in [&branch, &residual, &gate_style, &scale, &shift, &hidden_buffer, &modulated_buffer] {
                workspace::retain_buffer(&buffer.retained_for_execution());
            }
            if workspace::is_measurement() {
                return Ok((hidden, modulated));
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_gated_rms_modulated_sm110(
                    branch.ptr(), residual.ptr(), gate_style.ptr(), scale.ptr(), shift.ptr(),
                    hidden_buffer.ptr(), modulated_buffer.ptr(), self.eps, stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            Ok((hidden, modulated))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, branch);
            Err(Error::Other("gated RMS modulation is not compiled for this build".into()))
        }
    }
}

impl PackedSwiGlu {
    /// The initial implementation supports the fixed 10×768 input and 3072-wide hidden path.
    pub fn supports(ctx: &CudaContext, rows: usize, width: usize, inner: usize) -> bool {
        cfg!(apxinf_segmented_attention_sm110) && ctx.caps().sm == 110
            && (rows, width, inner) == (10, 768, 3072)
    }

    pub fn new(ctx: &CudaContext) -> Result<Self> {
        if !Self::supports(ctx, 10, 768, 3072) {
            return Err(Error::Other("packed SwiGLU requires a native SM110 build".into()));
        }
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if workspace::is_capturing() {
                return Err(Error::Other("prepare packed SwiGLU before capture".into()));
            }
            let lut = CudaBuffer::alloc(65536 * 2, ctx.device_id()).map_err(Error::Cuda)?;
            let stream = ctx.stream();
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_packed_swiglu_fill_sm110(lut.ptr(), stream.handle()))
            }).map_err(Error::Cuda)?;
            // The immutable table is ready even when the caller prepares on another stream.
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(Self { lut })
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        unreachable!()
    }

    /// Pack validated CPU checkpoint weights in [out, in] order. Decline images
    /// that are no smaller than dense storage rather than keeping both copies.
    pub fn try_pack(
        &self, ctx: &CudaContext, gate: &Tensor, up: &Tensor, down: &Tensor,
    ) -> Result<Option<PackedSwiGluWeights>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            use apxinf_core::Device;
            use layout::{pack, Layout};
            if !Self::supports(ctx, 10, 768, 3072) || workspace::is_capturing() {
                return Err(Error::Other("pack SwiGLU weights before capture on SM110".into()));
            }
            for (tensor, shape) in [(gate, [3072, 768]), (up, [3072, 768]), (down, [768, 3072])] {
                if tensor.device() != Device::Cpu || tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
                    return Err(Error::Other("packed SwiGLU expects BF16 CPU checkpoint weights in [out, in] order".into()));
                }
            }
            let codes = |t: &Tensor| -> Result<Vec<u16>> {
                Ok(t.as_bf16()?.iter().map(|v| v.to_bits()).collect())
            };
            let gate_up = pack(Layout::GateUp { gate: &codes(gate)?, up: &codes(up)? });
            let down_image = pack(Layout::Down { weight: &codes(down)? });
            let (Some(gate_up), Some(down_image)) = (gate_up, down_image) else {
                return Err(Error::Other("packed SwiGLU layout size mismatch".into()));
            };
            if gate_up.len() * 4 + down_image.len() * 4 >= gate.size_in_bytes() + up.size_in_bytes() + down.size_in_bytes() {
                return Ok(None);
            }
            let upload = |image: Vec<u32>| -> Result<CudaBuffer> {
                let bytes: Vec<_> = image.into_iter().flat_map(u32::to_le_bytes).collect();
                let out = CudaBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Cuda)?;
                out.copy_from_host_on(&bytes, ctx.stream()).map_err(Error::Cuda)?;
                Ok(out)
            };
            Ok(Some(PackedSwiGluWeights { gate_up: upload(gate_up)?, down: upload(down_image)? }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, gate, up, down);
            Ok(None)
        }
    }

    /// Return the updated residual and the normalized/modulated next input,
    /// both as contiguous BF16 tensors on the current context stream.
    pub fn run(
        &self, ctx: &CudaContext, input: &Tensor, weights: &PackedSwiGluWeights,
        bias: [&Tensor; 3], epilogue: ResidualRmsModulation<'_>,
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if !Self::supports(ctx, 10, 768, 3072) || input.shape().dims() != [10, 768]
                || input.dtype() != DType::BF16
            {
                return Err(Error::Other("invalid packed SwiGLU input".into()));
            }
            for (b, cols) in bias.into_iter().zip([3072, 3072, 768]) {
                if b.shape().dims() != [cols] || b.dtype() != DType::BF16 {
                    return Err(Error::Other("invalid packed SwiGLU bias".into()));
                }
            }
            let [residual, gate_style, scale, shift] = epilogue.bind(ctx)?;
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let buffer = |t: &Tensor| CudaBuffer::from_tensor(t).map_err(Error::Cuda);
            let (a, gb, ub, db) = (buffer(input)?, buffer(bias[0])?, buffer(bias[1])?, buffer(bias[2])?);
            let bindings = [(&a, 16), (&gb, 4), (&ub, 4), (&db, 2), (&self.lut, 2),
                            (&weights.gate_up, 16), (&weights.down, 16)];
            for (b, align) in bindings {
                if b.device() != ctx.device_id() || b.ptr() as usize % align != 0 {
                    return Err(Error::Other("invalid packed SwiGLU device or alignment".into()));
                }
            }
            let product = workspace::output_buffer(ctx, 10 * 3072 * 2)?;
            let partial = workspace::output_buffer(ctx, 3 * 10 * 768 * 4)?;
            let hidden = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let modulated = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let hidden_buffer = buffer(&hidden)?;
            let modulated_buffer = buffer(&modulated)?;
            // Keep graph pointers valid without extending arena suballocation leases.
            for b in bindings.into_iter().map(|(buffer, _)| buffer)
                .chain([&residual, &gate_style, &scale, &shift, &product, &partial, &hidden_buffer, &modulated_buffer]) {
                workspace::retain_buffer(&b.retained_for_execution());
            }
            if workspace::is_measurement() {
                return Ok((hidden, modulated));
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_packed_swiglu_m10_k768_n3072_sm110(
                    a.ptr(), weights.gate_up.ptr(), weights.down.ptr(), self.lut.ptr(),
                    gb.ptr(), ub.ptr(), db.ptr(), product.ptr(), partial.ptr(), residual.ptr(),
                    gate_style.ptr(), scale.ptr(), shift.ptr(), hidden_buffer.ptr(),
                    modulated_buffer.ptr(), epilogue.eps, stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            Ok((hidden, modulated))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, input, weights, bias, epilogue);
            Err(Error::Other("packed SwiGLU is not compiled for this build".into()))
        }
    }
}
