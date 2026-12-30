//! CANN `aclnnChunkGatedDeltaRule` for the BF16 gated delta recurrence.
//!
//! The operator takes L2-normalized BF16 query/key/value in TND layout, BF16
//! beta, FP32 log decay, a BF16 initial state and INT32 sequence lengths. It
//! returns the BF16 output and final state. It replaces the fragmented FP32
//! chunked composition for the P448 prompt bucket.

use std::ffi::{c_char, c_void};

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::{
    acl_tensor::{run_op, AclTensor},
    execution::{transfers::to_npu, AscendNewContext},
    ffi::{
        acl::aclrtStream,
        aclnn::{aclOpExecutor, aclTensor, aclnnStatus},
    },
};

use super::{HEADS, WIDTH};

type Workspace = unsafe extern "C" fn(
    query: *const aclTensor,
    key: *const aclTensor,
    value: *const aclTensor,
    beta: *const aclTensor,
    initial_state: *const aclTensor,
    lengths: *const aclTensor,
    log_decay: *const aclTensor,
    scale: f32,
    output: *const aclTensor,
    final_state: *const aclTensor,
    workspace_bytes: *mut u64,
    executor: *mut *mut aclOpExecutor,
) -> aclnnStatus;
type Execute =
    unsafe extern "C" fn(*mut c_void, u64, *mut aclOpExecutor, aclrtStream) -> aclnnStatus;

struct Operators {
    workspace: Workspace,
    execute: Execute,
    _library: Library,
}

impl Operators {
    fn resolve() -> Result<Self> {
        // Releases without the fused operator still fall back to the
        // composed chunked schedule during preparation.
        let handle =
            unsafe { libc::dlopen(c"libopapi.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        let library = Library(std::ptr::NonNull::new(handle).ok_or(Error::UnsupportedOp(
            "CANN ChunkGatedDeltaRule requires libopapi.so",
        ))?);
        let workspace = library.symbol(c"aclnnChunkGatedDeltaRuleGetWorkspaceSize".as_ptr())?;
        let execute = library.symbol(c"aclnnChunkGatedDeltaRule".as_ptr())?;
        Ok(unsafe {
            Self {
                workspace: std::mem::transmute::<*mut c_void, Workspace>(workspace),
                execute: std::mem::transmute::<*mut c_void, Execute>(execute),
                _library: library,
            }
        })
    }
}

struct Library(std::ptr::NonNull<c_void>);

impl Library {
    fn symbol(&self, name: *const c_char) -> Result<*mut c_void> {
        let address = unsafe { libc::dlsym(self.0.as_ptr(), name) };
        if address.is_null() {
            return Err(Error::UnsupportedOp("CANN ChunkGatedDeltaRule"));
        }
        Ok(address)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

/// Fixed-shape CANN recurrence plan for one sequence. Each call starts from
/// zero state; the final state scratch is overwritten on every replay.
pub(super) struct CannDelta<'ctx> {
    ctx: &'ctx AscendNewContext,
    tokens: usize,
    lengths: Tensor,
    initial_state: Tensor,
    final_state: Tensor,
    native: Operators,
}

impl<'ctx> CannDelta<'ctx> {
    pub(super) fn prepare(ctx: &'ctx AscendNewContext, tokens: usize) -> Result<Self> {
        let length = i32::try_from(tokens)
            .ok()
            .filter(|&value| value > 0)
            .ok_or(Error::Contract(
                "gated delta rule requires a positive int32 sequence length",
            ))?;
        crate::ops::validate_device(ctx)?;
        let native = Operators::resolve()?;
        let shape = Shape::from((1, HEADS, WIDTH, WIDTH));
        let initial_state = ctx.retain_output(&to_npu(
            &Tensor::zeros(shape.clone(), DType::BF16),
            ctx.device_id(),
        )?)?;
        let final_state = ctx.allocate_output(shape, DType::BF16)?;
        let lengths = ctx.retain_output(&to_npu(
            &Tensor::from_i32(vec![1], &[length])?,
            ctx.device_id(),
        )?)?;
        let mut plan = Self {
            ctx,
            tokens,
            lengths,
            initial_state,
            final_state,
            native,
        };
        // Probe the operator once during preparation so a missing or
        // incompatible runtime falls back to the composed chunked schedule
        // instead of failing during capture or replay.
        let activations = Shape::from((tokens, HEADS, WIDTH));
        let gates = Shape::from((tokens, HEADS));
        let q = ctx.allocate_output(activations.clone(), DType::BF16)?;
        let k = ctx.allocate_output(activations.clone(), DType::BF16)?;
        let v = ctx.allocate_output(activations.clone(), DType::BF16)?;
        let beta = ctx.allocate_output(gates.clone(), DType::BF16)?;
        let decay = ctx.allocate_output(gates, DType::F32)?;
        let mut output = ctx.allocate_output(activations, DType::BF16)?;
        plan.enqueue(&q, &k, &v, &beta, &decay, &mut output)?;
        ctx.synchronize()?;
        Ok(plan)
    }

    pub(super) fn enqueue(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        output: &mut Tensor,
    ) -> Result<()> {
        let activations = [self.tokens, HEADS, WIDTH];
        let gates = [self.tokens, HEADS];
        let state = [1, HEADS, WIDTH, WIDTH];
        let device = Device::Npu(self.ctx.device_id());
        let output_range = extent(output, &activations, DType::BF16, device)?;
        let operand = |tensor: &Tensor, shape: &[usize], dtype| -> Result<usize> {
            let range = extent(tensor, shape, dtype, device)?;
            if range.start < output_range.end && output_range.start < range.end {
                return Err(Error::Contract("gated delta rule output overlaps an operand"));
            }
            Ok(range.start)
        };
        let (q, k, v, beta, decay) = (
            operand(query, &activations, DType::BF16)?,
            operand(key, &activations, DType::BF16)?,
            operand(value, &activations, DType::BF16)?,
            operand(beta, &gates, DType::BF16)?,
            operand(log_decay, &gates, DType::F32)?,
        );
        let initial = extent(&self.initial_state, &state, DType::BF16, device)?;
        let final_state = extent(&self.final_state, &state, DType::BF16, device)?;
        let lengths = extent(&self.lengths, &[1], DType::I32, device)?;
        let act_shape = Shape::from((self.tokens, HEADS, WIDTH));
        let gate_shape = Shape::from((self.tokens, HEADS));
        let state_shape = Shape::from((1, HEADS, WIDTH, WIDTH));
        let length_shape = Shape::new(vec![1]);
        let q = descriptor(q, &act_shape, DType::BF16)?;
        let k = descriptor(k, &act_shape, DType::BF16)?;
        let v = descriptor(v, &act_shape, DType::BF16)?;
        let beta = descriptor(beta, &gate_shape, DType::BF16)?;
        let decay = descriptor(decay, &gate_shape, DType::F32)?;
        let initial = descriptor(initial.start, &state_shape, DType::BF16)?;
        let lengths = descriptor(lengths.start, &length_shape, DType::I32)?;
        let output = descriptor(output_range.start, &act_shape, DType::BF16)?;
        let final_state = descriptor(final_state.start, &state_shape, DType::BF16)?;
        let stream = self.ctx.raw_stream();
        let scale = 1.0 / (WIDTH as f32).sqrt();
        let native = &self.native;
        run_op(
            |workspace, executor| unsafe {
                (native.workspace)(
                    q.raw(),
                    k.raw(),
                    v.raw(),
                    beta.raw(),
                    initial.raw(),
                    lengths.raw(),
                    decay.raw(),
                    scale,
                    output.raw(),
                    final_state.raw(),
                    workspace,
                    executor,
                )
            },
            |workspace, size, executor, stream| unsafe {
                (native.execute)(workspace, size, executor, stream)
            },
            stream,
            "aclnnChunkGatedDeltaRule",
        )
        .map_err(Error::Other)
    }
}

fn extent(
    tensor: &Tensor,
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> Result<std::ops::Range<usize>> {
    if tensor.shape().dims() != shape || tensor.dtype() != dtype {
        return Err(Error::Contract(
            "gated delta rule tensor shape or dtype mismatch",
        ));
    }
    let Storage::Gpu {
        handle,
        device: storage_device,
    } = tensor.storage()
    else {
        return Err(Error::Contract("gated delta rule needs NPU storage"));
    };
    if *storage_device != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: *storage_device,
        });
    }
    if tensor.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: tensor.device(),
        });
    }
    let bytes = shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |size, &dim| size.checked_mul(dim))
        .ok_or(Error::Contract("gated delta rule tensor size overflow"))?;
    let start = handle.ptr();
    if start == 0 || handle.len() < bytes {
        return Err(Error::Contract(
            "gated delta rule tensor storage is too small",
        ));
    }
    let end = start
        .checked_add(bytes)
        .ok_or(Error::Contract("gated delta rule address overflow"))?;
    Ok(start..end)
}

fn descriptor(address: usize, shape: &Shape, dtype: DType) -> Result<AclTensor> {
    let descriptor = AclTensor::from_device(address, shape, dtype);
    if descriptor.raw().is_null() {
        return Err(Error::Other(
            "failed to describe gated delta rule tensor".into(),
        ));
    }
    Ok(descriptor)
}
