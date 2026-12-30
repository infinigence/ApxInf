use crate::runtime::acl_tensor::AclTensor;
use crate::runtime::execution::transfers::{copy_cpu_to_npu, to_npu};
use crate::runtime::execution::AscendNewContext;
use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use super::{AttentionArgs, AttentionMask};

/// Fixed-address [batch, 1, query, key] visibility for grouped-head attention.
/// Callers provide true for visible keys. This type owns the CANN-side mask.
pub struct AttentionVisibility {
    device_mask: Tensor,
    /// Visible prefix length when every query row sees keys `[0, min(row + 1, valid))`.
    prefix_valid: Option<usize>,
}

impl AttentionVisibility {
    pub fn upload(
        ctx: &AscendNewContext,
        batch: usize,
        queries: usize,
        keys: usize,
        visible: &[bool],
    ) -> Result<Self> {
        let shape = Shape::from((batch, 1, queries, keys));
        Self::upload_mask(ctx, pack(shape, visible)?, None)
    }

    /// Batch-one visibility with one nonempty `[start, end)` key range per query.
    pub fn upload_contiguous(
        ctx: &AscendNewContext,
        keys: usize,
        visible: &[[usize; 2]],
    ) -> Result<Self> {
        let shape = Shape::from((1, 1, visible.len(), keys));
        let prefix_valid = canonical_prefix_length(visible, keys);
        Self::upload_mask(ctx, pack_contiguous(shape, visible)?, prefix_valid)
    }

    fn upload_mask(
        ctx: &AscendNewContext,
        cpu: Tensor,
        prefix_valid: Option<usize>,
    ) -> Result<Self> {
        ctx.ensure_context();
        let device_mask = ctx.retain_output(&to_npu(&cpu, ctx.device_id())?)?;
        Ok(Self {
            device_mask,
            prefix_valid,
        })
    }

    /// Refresh mask bytes between synchronized requests, outside capture.
    pub fn update(&mut self, ctx: &AscendNewContext, visible: &[bool]) -> Result<()> {
        self.prefix_valid = None;
        self.update_mask(ctx, |shape| pack(shape, visible))
    }

    /// Refresh a contiguous mask at its existing address, outside capture.
    pub fn update_contiguous(
        &mut self,
        ctx: &AscendNewContext,
        visible: &[[usize; 2]],
    ) -> Result<()> {
        let keys = self.device_mask.shape().dims()[3];
        self.prefix_valid = canonical_prefix_length(visible, keys);
        self.update_mask(ctx, |shape| pack_contiguous(shape, visible))
    }

    /// Canonical cumulative causal visibility with its visible prefix length.
    #[cfg(all(feature = "910b-bf16-native", not(feature = "910b-bf16")))]
    pub(super) fn prefix_causal_valid(&self) -> Option<usize> {
        self.prefix_valid
    }

    fn update_mask(
        &mut self,
        ctx: &AscendNewContext,
        pack: impl FnOnce(Shape) -> Result<Tensor>,
    ) -> Result<()> {
        if self.device_mask.device() != Device::Npu(ctx.device_id()) {
            return Err(Error::Contract("attention mask belongs to another device"));
        }
        ctx.ensure_context();
        let cpu = pack(self.device_mask.shape().clone())?;
        copy_cpu_to_npu(&cpu, &self.device_mask)
    }

    pub(super) fn validate_attention(
        &self,
        ctx: &AscendNewContext,
        args: &AttentionArgs<'_>,
    ) -> Result<()> {
        let &[batch, queries, heads, width] = args.query.shape().dims() else {
            return Err(Error::Contract("masked attention requires BSND query"));
        };
        let &[kv_batch, keys, kv_heads, kv_width] = args.key.shape().dims() else {
            return Err(Error::Contract(
                "masked attention requires BSND key and value",
            ));
        };
        if [batch, queries, heads, width, keys, kv_heads].contains(&0)
            || batch != kv_batch
            || width != kv_width
            || heads % kv_heads != 0
            || args.key.shape() != args.value.shape()
            || args.query.shape() != args.out.shape()
            || self.device_mask.shape().dims() != [batch, 1, queries, keys]
            || args.mask != AttentionMask::None
            || args.output_scale != 1.0
            || args.scale < 0.0
            || !args.scale.is_finite()
        {
            return Err(Error::Contract(
                "incompatible masked attention layouts or options",
            ));
        }
        let device = Device::Npu(ctx.device_id());
        let output = range(args.out, DType::BF16, device)?;
        for (tensor, dtype) in [
            (args.query, DType::BF16),
            (args.key, DType::BF16),
            (args.value, DType::BF16),
            (&self.device_mask, DType::I8),
        ] {
            let input = range(tensor, dtype, device)?;
            if input.start < output.end && output.start < input.end {
                return Err(Error::Contract("masked attention output overlaps an input"));
            }
        }
        Ok(())
    }

    pub(super) fn native_descriptor(&self) -> Result<AclTensor> {
        let address = range(&self.device_mask, DType::I8, self.device_mask.device())?.start;
        let mask = AclTensor::from_device_bool(address, self.device_mask.shape());
        if mask.raw().is_null() {
            return Err(Error::Contract(
                "could not create the attention mask descriptor",
            ));
        }
        Ok(mask)
    }

    #[cfg(all(feature = "910b-bf16-native", not(feature = "910b-bf16")))]
    pub(super) fn device_mask(&self) -> &Tensor {
        &self.device_mask
    }
}

/// Returns the visible prefix length when row `i` sees exactly `[0, min(i + 1, valid))`.
fn canonical_prefix_length(visible: &[[usize; 2]], keys: usize) -> Option<usize> {
    let valid = visible.last()?.get(1).copied()?;
    if valid == 0 || valid > keys {
        return None;
    }
    let canonical = visible
        .iter()
        .enumerate()
        .all(|(row, &[start, end])| start == 0 && end == (row + 1).min(valid));
    canonical.then_some(valid)
}

fn pack(shape: Shape, visible: &[bool]) -> Result<Tensor> {
    let count = elements(&shape)?;
    let keys = shape.dims()[3];
    if count != visible.len() || visible.chunks_exact(keys).any(|row| !row.contains(&true)) {
        return Err(Error::Contract(
            "each attention query must see at least one key",
        ));
    }
    let excluded = visible.iter().map(|&keep| u8::from(!keep)).collect();
    Tensor::from_raw(shape, DType::I8, Device::Cpu, excluded)
}

fn pack_contiguous(shape: Shape, visible: &[[usize; 2]]) -> Result<Tensor> {
    let count = elements(&shape)?;
    let &[1, 1, queries, keys] = shape.dims() else {
        return Err(Error::Contract("contiguous attention requires batch one"));
    };
    if visible.len() != queries {
        return Err(Error::Contract("invalid contiguous attention query count"));
    }
    let mut excluded = vec![1; count];
    for (row, &[start, end]) in excluded.chunks_exact_mut(keys).zip(visible) {
        if start >= end || end > keys {
            return Err(Error::Contract("invalid contiguous attention key range"));
        }
        row[start..end].fill(0);
    }
    Tensor::from_raw(shape, DType::I8, Device::Cpu, excluded)
}

fn elements(shape: &Shape) -> Result<usize> {
    shape.dims().iter().try_fold(1usize, |n, &dim| {
        if dim == 0 || dim > i32::MAX as usize {
            return Err(Error::Contract(
                "masked attention dimension is outside int32",
            ));
        }
        n.checked_mul(dim)
            .filter(|&count| count <= isize::MAX as usize)
            .ok_or(Error::Contract("masked attention tensor size overflow"))
    })
}

fn range(tensor: &Tensor, dtype: DType, device: Device) -> Result<std::ops::Range<usize>> {
    let Storage::Gpu {
        device: storage_device,
        handle,
    } = tensor.storage()
    else {
        return Err(Error::Contract("masked attention requires device storage"));
    };
    let bytes = elements(tensor.shape())?
        .checked_mul(dtype.size_in_bytes())
        .ok_or(Error::Contract("masked attention byte size overflow"))?;
    if tensor.device() != device
        || *storage_device != device
        || tensor.dtype() != dtype
        || handle.ptr() == 0
        || handle.len() < bytes
    {
        return Err(Error::Contract(
            "incompatible masked attention device, dtype or storage",
        ));
    }
    let end = handle
        .ptr()
        .checked_add(bytes)
        .ok_or(Error::Contract("masked attention address overflow"))?;
    Ok(handle.ptr()..end)
}
