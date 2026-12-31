//! Ascend 950 TND gated delta recurrence.

mod native;

use crate::runtime::acl_tensor::{run_op, AclTensor};
use crate::runtime::execution::{transfers::to_npu, AscendNewContext};
use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

const HEADS: usize = 16;
const HEAD_DIM: usize = 128;

/// Inputs to the causal gated delta recurrence, with Q and K already
/// L2-normalized. Q/K and V/output are contiguous TND BF16. Beta is BF16
/// and log-decay is FP32, both contiguous `[tokens, value_heads]`.
pub struct GatedDeltaRuleArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub beta: &'a Tensor,
    pub log_decay: &'a Tensor,
    pub output: &'a mut Tensor,
}

/// Fixed-shape buffers for a single sequence. Each call starts from zero
/// state. Calls use the context's stream and must be serialized on it.
pub struct GatedDeltaRule<'ctx> {
    ctx: &'ctx AscendNewContext,
    tokens: usize,
    lengths: Tensor,
    initial_state: Tensor,
    final_state: Tensor,
    native: native::Operators,
}

impl<'ctx> GatedDeltaRule<'ctx> {
    /// Allocate the profile buffers and upload the fixed sequence length
    /// before warming up or capturing the model traversal.
    pub fn prepare(
        ctx: &'ctx AscendNewContext,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> Result<Self> {
        let length = i32::try_from(tokens)
            .ok()
            .filter(|&value| value > 0)
            .ok_or(Error::Contract(
                "gated delta rule requires a positive int32 sequence length",
            ))?;
        // The upstream 950DT CANN path admits 16 heads for this core.
        if key_heads != HEADS || value_heads != HEADS {
            return Err(Error::Contract(
                "950 gated delta rule requires 16 key and value heads",
            ));
        }
        super::super::validate_device(ctx)?;
        let native = native::Operators::resolve()?;
        let shape = Shape::new(vec![1, value_heads, HEAD_DIM, HEAD_DIM]);
        let initial_state = ctx.retain_output(&to_npu(
            &Tensor::zeros(shape.clone(), DType::BF16),
            ctx.device_id(),
        )?)?;
        let final_state = ctx.allocate_output(shape, DType::BF16)?;
        let lengths = ctx.retain_output(&to_npu(
            &Tensor::from_i32(vec![1], &[length])?,
            ctx.device_id(),
        )?)?;
        Ok(Self {
            ctx,
            tokens,
            lengths,
            initial_state,
            final_state,
            native,
        })
    }

    /// Submit the recurrence. Keep the profile and bound storage alive
    /// through any queued work or graph replay that reads or writes them.
    pub fn enqueue(&mut self, args: GatedDeltaRuleArgs<'_>) -> Result<()> {
        let activations = [self.tokens, HEADS, HEAD_DIM];
        let gates = [self.tokens, HEADS];
        let state = [1, HEADS, HEAD_DIM, HEAD_DIM];
        let device = Device::Npu(self.ctx.device_id());
        let inputs = [
            (args.query, activations.as_slice(), DType::BF16),
            (args.key, activations.as_slice(), DType::BF16),
            (args.value, activations.as_slice(), DType::BF16),
            (args.beta, gates.as_slice(), DType::BF16),
            (args.log_decay, gates.as_slice(), DType::F32),
            (&self.initial_state, state.as_slice(), DType::BF16),
            (&self.lengths, &[1], DType::I32),
        ];
        let output = extent(args.output, &activations, DType::BF16, device)?;
        let final_state = extent(&self.final_state, &state, DType::BF16, device)?;
        let stream = self.ctx.raw_stream();
        let [q, k, v, beta, decay, initial, lengths] = inputs.map(|(tensor, shape, dtype)| {
            let range = extent(tensor, shape, dtype, device)?;
            if range.start < output.end && output.start < range.end {
                return Err(Error::Contract("gated delta rule output overlaps an input"));
            }
            descriptor(tensor, range.start)
        });
        let (q, k, v, beta, decay, initial, lengths) =
            (q?, k?, v?, beta?, decay?, initial?, lengths?);
        let output = descriptor(args.output, output.start)?;
        let final_state = descriptor(&self.final_state, final_state.start)?;
        run_op(
            |workspace, executor| unsafe {
                (self.native.workspace)(
                    q.raw(),
                    k.raw(),
                    v.raw(),
                    beta.raw(),
                    initial.raw(),
                    lengths.raw(),
                    decay.raw(),
                    1.0 / (HEAD_DIM as f32).sqrt(),
                    output.raw(),
                    final_state.raw(),
                    workspace,
                    executor,
                )
            },
            |workspace, size, executor, stream| unsafe {
                (self.native.execute)(workspace, size, executor, stream)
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
        return Err(Error::Contract("gated delta rule tensor shape or dtype"));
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

fn descriptor(tensor: &Tensor, address: usize) -> Result<AclTensor> {
    let descriptor = AclTensor::from_device(address, tensor.shape(), tensor.dtype());
    if descriptor.raw().is_null() {
        return Err(Error::Other(
            "failed to describe gated delta rule tensor".into(),
        ));
    }
    Ok(descriptor)
}
