//! SM110 paired BF16 SwiGLU and down projection. The intermediate is private
//! to the chain, in [inner / 256, rows, 256] order.

use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Device, Shape},
    std::{ffi::c_void, ptr::NonNull, rc::Rc},
};

#[cfg(apxinf_segmented_attention_sm110)]
const HIDDEN: usize = 2560;
#[cfg(apxinf_segmented_attention_sm110)]
const INNER: usize = 9728;

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::gemm::specialized as abi;

/// Packed gate, up and down weights for the same fixed planar layout.
pub struct PlanarSwiGluWeights {
    #[cfg(apxinf_segmented_attention_sm110)]
    pair: CudaBuffer,
    #[cfg(apxinf_segmented_attention_sm110)]
    down: CudaBuffer,
}

impl PlanarSwiGluWeights {
    /// Pack contiguous BF16 checkpoint matrices in [output, input] order.
    pub fn try_pack(
        ctx: &CudaContext,
        gate: &Tensor,
        up: &Tensor,
        down: &Tensor,
    ) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if !PlanarSwiGlu::supports_device(ctx) {
                return Ok(None);
            }
            let weights = [
                (gate, [INNER, HIDDEN]),
                (up, [INNER, HIDDEN]),
                (down, [HIDDEN, INNER]),
            ];
            if weights
                .iter()
                .any(|(t, shape)| t.shape().dims() != shape.as_slice() || t.dtype() != DType::BF16)
            {
                return Ok(None);
            }
            if workspace::is_capturing() || weights.iter().any(|(t, _)| t.device() != Device::Cpu) {
                return Err(Error::Other(
                    "planar SwiGLU weights must be packed on the host before capture".into(),
                ));
            }
            let upload = |bytes: &[u8]| -> Result<CudaBuffer> {
                let buffer =
                    CudaBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Cuda)?;
                buffer.copy_from_host(bytes).map_err(Error::Cuda)?;
                Ok(buffer)
            };
            let pair = upload(&pack_panels(
                &[gate.as_bf16()?, up.as_bf16()?],
                INNER,
                HIDDEN,
                64,
            ))?;
            let down = upload(&pack_panels(&[down.as_bf16()?], HIDDEN, INNER, 128))?;
            Ok(Some(Self { pair, down }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, gate, up, down);
            Ok(None)
        }
    }

    /// Materialize dense [input, output] BF16 matrices for an unsupported row count.
    /// Call during request preparation, before binding the dense GEMMs.
    pub fn unpack_dense(&self, ctx: &CudaContext) -> Result<[Tensor; 3]> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if workspace::is_capturing() || self.pair.device() != ctx.device_id() {
                return Err(Error::Other(
                    "planar SwiGLU fallback must be prepared on the weights' device".into(),
                ));
            }
            let allocate =
                || CudaBuffer::alloc(HIDDEN * INNER * 2, ctx.device_id()).map_err(Error::Cuda);
            let (gate, up, down) = (allocate()?, allocate()?, allocate()?);
            let stream = ctx.stream();
            let enqueue = stream
                .with_current_device(|| unsafe {
                    raw::check_cuda(abi::apxinf_planar_swiglu_unpack(
                        self.pair.ptr().cast(),
                        self.down.ptr().cast(),
                        gate.ptr().cast(),
                        up.ptr().cast(),
                        down.ptr().cast(),
                        stream.handle(),
                    ))
                })
                .map_err(Error::Cuda);
            // The paired unpack may have enqueued work before a down-launch error.
            let complete = ctx.synchronize().map_err(Error::Cuda);
            enqueue?;
            complete?;
            Ok([
                gate.into_tensor(Shape::new(vec![HIDDEN, INNER]), DType::BF16),
                up.into_tensor(Shape::new(vec![HIDDEN, INNER]), DType::BF16),
                down.into_tensor(Shape::new(vec![INNER, HIDDEN]), DType::BF16),
            ])
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = ctx;
            Err(Error::Other(
                "planar SwiGLU is unavailable for this build".into(),
            ))
        }
    }
}

// A tile has two 128-column ranks. Each projection contributes two 64-column
// panels per rank. Gate precedes up in the paired image.
#[cfg(apxinf_segmented_attention_sm110)]
fn pack_panels(
    projections: &[&[half::bf16]],
    columns: usize,
    depth: usize,
    depth_tile: usize,
) -> Vec<u8> {
    let mut packed = Vec::with_capacity(projections.len() * columns * depth * 2);
    for column_tile in (0..columns).step_by(256) {
        for k_tile in (0..depth).step_by(depth_tile) {
            for rank in [0, 128] {
                for source in projections {
                    for panel in [0, 64] {
                        let first_column = column_tile + rank + panel;
                        for k in k_tile..k_tile + depth_tile {
                            for n in first_column..first_column + 64 {
                                packed.extend_from_slice(
                                    &source[n * depth + k].to_bits().to_le_bytes(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    packed
}

#[cfg(apxinf_segmented_attention_sm110)]
#[derive(PartialEq, Eq, Hash)]
struct DownBindings {
    rows: usize,
    device: usize,
    stream: usize,
    planar: usize,
    weight: usize,
    output: usize,
}

#[cfg(apxinf_segmented_attention_sm110)]
struct DownPlan {
    native: NonNull<c_void>,
    // Keep the addresses in the descriptors valid without reserving arena slices.
    _storage: [CudaBuffer; 3],
}

#[cfg(apxinf_segmented_attention_sm110)]
impl Drop for DownPlan {
    fn drop(&mut self) {
        unsafe { abi::apxinf_planar_swiglu_down_destroy(self.native.as_ptr()) };
    }
}

#[cfg(apxinf_segmented_attention_sm110)]
fn check(status: i32, operation: &str) -> std::result::Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!(
            "planar SwiGLU {operation} failed with native status {status}"
        ))
    }
}

/// BF16 SwiGLU with a private planar intermediate and BF16 down projection.
pub struct PlanarSwiGlu {
    #[cfg(apxinf_segmented_attention_sm110)]
    table: CudaBuffer,
}

impl PlanarSwiGlu {
    pub fn supports_device(ctx: &CudaContext) -> bool {
        cfg!(apxinf_segmented_attention_sm110)
            && ctx.caps().sm == 110
            && ctx.caps().multiprocessor_count == 20
    }

    pub fn supports_rows(rows: usize) -> bool {
        matches!(rows, 487 | 489 | 497)
    }

    pub fn try_new(ctx: &CudaContext) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if !Self::supports_device(ctx) {
                return Ok(None);
            }
            if workspace::is_capturing() {
                return Err(Error::Other(
                    "planar SwiGLU requires preparation before capture".into(),
                ));
            }
            let table = CudaBuffer::alloc((1 << 16) * 2, ctx.device_id()).map_err(Error::Cuda)?;
            let stream = ctx.stream();
            stream
                .with_current_device(|| unsafe {
                    check(
                        abi::apxinf_planar_swiglu_prepare_lut(table.ptr().cast(), stream.handle()),
                        "SiLU table initialization",
                    )
                })
                .map_err(Error::Cuda)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(Some(Self { table }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = ctx;
            Ok(None)
        }
    }

    /// Run rounded residual addition, weighted RMSNorm and both planar projections.
    /// Returns the BF16 residual and down-projection output.
    pub fn run_residual_rms(
        &self,
        ctx: &CudaContext,
        a: &Tensor,
        b: &Tensor,
        norm_weight: &Tensor,
        eps: f32,
        weights: &PlanarSwiGluWeights,
    ) -> Result<(Tensor, Tensor)> {
        let (residual, normalized) = self.residual_rms(ctx, a, b, norm_weight, eps)?;
        Ok((residual, self.run(ctx, &normalized, weights)?))
    }

    /// Form the rounded residual and its weighted RMS normalization.
    pub fn residual_rms(
        &self,
        ctx: &CudaContext,
        a: &Tensor,
        b: &Tensor,
        norm_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            let &[rows, HIDDEN] = a.shape().dims() else {
                return Err(Error::Other("planar SwiGLU residual requires [rows,2560]".into()));
            };
            if !Self::supports_device(ctx) || !Self::supports_rows(rows) || eps != 1.0e-6
                || b.shape() != a.shape() || norm_weight.shape().dims() != [HIDDEN]
                || [a, b, norm_weight].iter().any(|t| t.dtype() != DType::BF16)
            {
                return Err(Error::Other("unsupported planar SwiGLU residual arguments".into()));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let residual = ctx.allocate_output(a.shape().clone(), DType::BF16)?;
            let normalized = ctx.allocate_output(a.shape().clone(), DType::BF16)?;
            let buffer = |t| CudaBuffer::from_tensor(t).map_err(Error::Cuda);
            let [a, b, w, r, n] = [buffer(a)?, buffer(b)?, buffer(norm_weight)?,
                buffer(&residual)?, buffer(&normalized)?];
            for buffer in [&a, &b, &w, &r, &n] {
                if buffer.device() != ctx.device_id() || buffer.ptr() as usize % 4 != 0 {
                    return Err(Error::Other("invalid residual RMSNorm buffer device or alignment".into()));
                }
                workspace::retain_buffer(&buffer.retained_for_execution());
            }
            if workspace::is_measurement() {
                return Ok((residual, normalized));
            }
            stream.with_current_device(|| unsafe {
                check(abi::apxinf_planar_swiglu_residual_rms(a.ptr(), b.ptr(), w.ptr(), r.ptr(), n.ptr(),
                    rows as i32, eps, stream.handle()), "residual RMSNorm")
            }).map_err(Error::Cuda)?;
            Ok((residual, normalized))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, a, b, norm_weight, eps);
            Err(Error::Other("planar SwiGLU is unavailable for this build".into()))
        }
    }

    pub fn run(
        &self,
        ctx: &CudaContext,
        input: &Tensor,
        weights: &PlanarSwiGluWeights,
    ) -> Result<Tensor> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            let &[rows, HIDDEN] = input.shape().dims() else {
                return Err(Error::Other(
                    "planar SwiGLU requires a [rows,2560] input".into(),
                ));
            };
            if !Self::supports_device(ctx)
                || !Self::supports_rows(rows)
                || input.dtype() != DType::BF16
            {
                return Err(Error::Other(
                    "unsupported planar SwiGLU device, row count or dtype".into(),
                ));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let input = CudaBuffer::from_tensor(input).map_err(Error::Cuda)?;
            let planar = workspace::output_buffer_uninitialized(ctx, rows * INNER * 2)?;
            let output = ctx.allocate_output(Shape::new(vec![rows, HIDDEN]), DType::BF16)?;
            let result = CudaBuffer::from_tensor(&output).map_err(Error::Cuda)?;
            let buffers = [
                &input,
                &weights.pair,
                &weights.down,
                &planar,
                &result,
                &self.table,
            ];
            if buffers
                .iter()
                .any(|b| b.device() != ctx.device_id() || b.ptr() as usize % 32 != 0)
                || self.table.ptr() as usize % 128 != 0
            {
                return Err(Error::Other(
                    "invalid planar SwiGLU buffer device or alignment".into(),
                ));
            }
            if workspace::is_measurement() {
                return Ok(output);
            }
            let key = DownBindings {
                rows,
                device: ctx.device_id(),
                stream: stream.handle() as usize,
                planar: planar.ptr() as usize,
                weight: weights.down.ptr() as usize,
                output: result.ptr() as usize,
            };
            let plan = if let Some(plan) = workspace::lookup_execution::<_, DownPlan>(&key) {
                plan
            } else {
                if !workspace::may_prepare_native_resources() {
                    return Err(Error::Other(
                        "planar SwiGLU capture requires the prepared down bindings".into(),
                    ));
                }
                let native = stream
                    .with_current_device(|| unsafe {
                        let mut handle = std::ptr::null_mut();
                        check(
                            abi::apxinf_planar_swiglu_down_prepare(
                                rows as i32,
                                planar.ptr(),
                                weights.down.ptr(),
                                result.ptr(),
                                stream.handle(),
                                &mut handle,
                            ),
                            "down preparation",
                        )?;
                        NonNull::new(handle)
                            .ok_or_else(|| "planar SwiGLU returned an empty down plan".into())
                    })
                    .map_err(Error::Cuda)?;
                let plan = Rc::new(DownPlan {
                    native,
                    _storage: [&planar, &weights.down, &result]
                        .map(CudaBuffer::retained_for_execution),
                });
                workspace::store_execution(key, Rc::clone(&plan));
                plan
            };
            workspace::use_execution(&plan)?;
            for buffer in buffers {
                workspace::retain_buffer(&buffer.retained_for_execution());
            }
            stream
                .with_current_device(|| unsafe {
                    check(
                        abi::apxinf_planar_swiglu_pair(
                            input.ptr(),
                            weights.pair.ptr(),
                            planar.ptr(),
                            rows as i32,
                            stream.handle(),
                            self.table.ptr().cast(),
                        ),
                        "paired projection",
                    )?;
                    check(
                        abi::apxinf_planar_swiglu_down_enqueue(plan.native.as_ptr(), stream.handle()),
                        "down projection",
                    )
                })
                .map_err(Error::Cuda)?;
            if !workspace::is_capturing() && !workspace::has_active_session() {
                ctx.synchronize().map_err(Error::Cuda)?;
            }
            Ok(output)
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, input, weights);
            Err(Error::Other(
                "planar SwiGLU is unavailable for this build".into(),
            ))
        }
    }
}
