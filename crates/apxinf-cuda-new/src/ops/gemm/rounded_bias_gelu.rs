use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Shape},
    std::{ffi::c_void, ptr::NonNull, rc::Rc},
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::gemm::specialized as abi;

#[cfg(apxinf_segmented_attention_sm110)]
#[derive(Hash, Eq, PartialEq)]
struct Bindings {
    device: usize,
    stream: usize,
    pointers: [usize; 5],
}

#[cfg(apxinf_segmented_attention_sm110)]
struct Plan {
    native: NonNull<c_void>,
    _storage: [CudaBuffer; 5],
}

#[cfg(apxinf_segmented_attention_sm110)]
impl Drop for Plan {
    fn drop(&mut self) {
        unsafe { abi::apxinf_rounded_bias_gelu_destroy(self.native.as_ptr()) };
    }
}

#[cfg(apxinf_segmented_attention_sm110)]
fn check(status: i32, operation: &str) -> std::result::Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("rounded bias GELU {operation} failed with native status {status}"))
    }
}

/// Fixed-shape biased BF16 projection with BF16 rounding before tanh GELU.
pub struct RoundedBiasGelu {
    #[cfg(apxinf_segmented_attention_sm110)]
    table: CudaBuffer,
}

impl RoundedBiasGelu {
    pub fn try_new(ctx: &CudaContext) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if ctx.caps().sm != 110 || ctx.caps().multiprocessor_count != 20 {
                return Ok(None);
            }
            if !workspace::may_prepare_native_resources() {
                return Err(Error::Other("rounded bias GELU requires pre-capture initialization".into()));
            }
            let table = CudaBuffer::alloc(65536 * 2, ctx.device_id()).map_err(Error::Cuda)?;
            let stream = ctx.stream();
            stream.with_current_device(|| unsafe {
                check(abi::apxinf_rounded_bias_gelu_prepare_table(table.ptr().cast(), stream.handle()), "table initialization")
            }).map_err(Error::Cuda)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(Some(Self { table }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = ctx;
            Ok(None)
        }
    }

    pub fn run(&self, ctx: &CudaContext, input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            const ROWS: usize = 1458;
            const HIDDEN: usize = 1152;
            const INNER: usize = 4304;
            if input.shape().dims() != [ROWS, HIDDEN]
                || weight.shape().dims() != [HIDDEN, INNER]
                || bias.shape().dims() != [INNER]
                || [input, weight, bias].iter().any(|tensor| tensor.dtype() != DType::BF16)
                || self.table.device() != ctx.device_id()
            {
                return Err(Error::Other("invalid rounded bias GELU shape, dtype or device".into()));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let input = CudaBuffer::from_tensor(input).map_err(Error::Cuda)?;
            let weight = CudaBuffer::from_tensor(weight).map_err(Error::Cuda)?;
            let bias = CudaBuffer::from_tensor(bias).map_err(Error::Cuda)?;
            let output = workspace::output_buffer_uninitialized(ctx, ROWS * INNER * 2)?;
            let buffers = [&input, &weight, &bias, &output, &self.table];
            if buffers.iter().any(|b| b.device() != ctx.device_id() || b.ptr() as usize % 32 != 0) {
                return Err(Error::Other("invalid rounded bias GELU buffer device or alignment".into()));
            }
            if workspace::is_measurement() {
                return Ok(output.into_tensor(Shape::new(vec![ROWS, INNER]), DType::BF16));
            }
            let key = Bindings {
                device: ctx.device_id(),
                stream: stream.handle() as usize,
                pointers: buffers.map(|buffer| buffer.ptr() as usize),
            };
            let plan = if let Some(plan) = workspace::lookup_execution::<_, Plan>(&key) {
                plan
            } else {
                if !workspace::may_prepare_native_resources() {
                    return Err(Error::Other("rounded bias GELU capture requires prepared bindings".into()));
                }
                let native = stream.with_current_device(|| unsafe {
                    let mut plan = std::ptr::null_mut();
                    check(abi::apxinf_rounded_bias_gelu_prepare(
                        input.ptr(), weight.ptr(), bias.ptr(), output.ptr(), self.table.ptr().cast(),
                        stream.handle(), &mut plan,
                    ), "preparation")?;
                    NonNull::new(plan).ok_or_else(|| "rounded bias GELU returned an empty plan".into())
                }).map_err(Error::Cuda)?;
                let plan = Rc::new(Plan {
                    native,
                    _storage: buffers.map(CudaBuffer::retained_for_execution),
                });
                workspace::store_execution(key, Rc::clone(&plan));
                plan
            };
            workspace::use_execution(&plan)?;
            stream.with_current_device(|| unsafe {
                check(abi::apxinf_rounded_bias_gelu_enqueue(plan.native.as_ptr(), stream.handle()), "enqueue")
            }).map_err(Error::Cuda)?;
            Ok(output.into_tensor(Shape::new(vec![ROWS, INNER]), DType::BF16))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, input, weight, bias);
            Err(Error::Other("rounded bias GELU is unavailable for this build".into()))
        }
    }
}
