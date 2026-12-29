//! Bump allocation of activation tensors from one device allocation.

use std::cell::Cell;
use std::sync::Arc;

use apxinf_core::storage::GpuStorageHandle;
use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};

use crate::runtime::{HipBuffer, HipContext};

/// Every tensor starts on a boundary this large, enough for any vector load.
const ALIGNMENT: usize = 256;

/// One device allocation handed out front to back as tensors.
///
/// An inference calls [`reset`](Self::reset) and then allocates every
/// activation in the same order as the previous run, so each tensor lands at
/// the same address every time — the property a captured HIP graph needs.
///
/// Tensors share ownership of the allocation, so it outlives the arena if a
/// tensor does. After `reset`, though, new tensors reuse the same bytes: a
/// caller must not read a tensor from an earlier run once the next one has
/// started allocating. Results that must survive go to the host or to memory
/// outside the arena.
pub struct HipArena {
    ctx: Arc<HipContext>,
    buffer: Arc<HipBuffer>,
    capacity: usize,
    offset: Cell<usize>,
    peak: Cell<usize>,
}

impl HipArena {
    pub fn new(ctx: &Arc<HipContext>, capacity: usize) -> Result<Self> {
        ctx.bind()?;
        let buffer = Arc::new(ctx.alloc(capacity.max(ALIGNMENT))?);
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer,
            capacity,
            offset: Cell::new(0),
            peak: Cell::new(0),
        })
    }

    /// An uninitialized tensor carved from the arena.
    pub fn tensor(&self, dims: impl Into<Vec<usize>>, dtype: DType) -> Result<Tensor> {
        let shape = Shape::new(dims.into());
        let bytes = shape
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .ok_or(Error::Contract("apxinf-hip arena: tensor size overflows"))?;
        let start = self.offset.get().next_multiple_of(ALIGNMENT);
        let end = start
            .checked_add(bytes)
            .filter(|&end| end <= self.capacity)
            .ok_or_else(|| {
                Error::Other(format!(
                    "apxinf-hip arena: {bytes} bytes requested at offset {start}, capacity {}",
                    self.capacity
                ))
            })?;
        self.offset.set(end);
        self.peak.set(self.peak.get().max(end));
        let owner: Arc<dyn std::any::Any + Send + Sync> = self.buffer.clone();
        // SAFETY: `start..end` lies inside the arena's allocation, which the
        // handle keeps alive through `owner`.
        let handle = unsafe {
            GpuStorageHandle::from_raw_parts(self.buffer.ptr() as usize + start, bytes, Some(owner))
        };
        let device = self.ctx.device();
        // SAFETY: the view holds exactly `numel * size_of(dtype)` bytes.
        Ok(unsafe {
            Tensor::from_raw_parts_unchecked(shape, dtype, device, Storage::Gpu { device, handle })
        })
    }

    /// Start the next inference from the beginning of the arena.
    pub fn reset(&self) {
        self.offset.set(0);
    }

    pub fn used(&self) -> usize {
        self.offset.get()
    }

    /// The most bytes any run has used; size the next arena from this.
    pub fn peak(&self) -> usize {
        self.peak.get()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// A `[rows, width]` BF16 view starting at `row_offset` rows into `packed`.
///
/// The view shares `packed`'s GPU allocation and owner; callers must keep the
/// parent tensor alive for the view's lifetime. Every kernel that consumes a
/// strided view must be told the packed row stride.
pub fn row_view(packed: &Tensor, row_offset: usize, rows: usize, width: usize) -> Result<Tensor> {
    if packed.dtype() != DType::BF16 {
        return Err(Error::UnsupportedDType {
            got: packed.dtype(),
            allowed: "BF16",
        });
    }
    let device = packed.device();
    let Storage::Gpu { handle, .. } = packed.storage() else {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: apxinf_core::Device::Cpu,
        });
    };
    let elements = rows
        .checked_mul(width)
        .ok_or(Error::Contract("apxinf-hip row_view: element count overflows"))?;
    let start_element = row_offset
        .checked_mul(width)
        .ok_or(Error::Contract("apxinf-hip row_view: row offset overflows"))?;
    let end_element = start_element
        .checked_add(elements)
        .ok_or(Error::Contract("apxinf-hip row_view: row range overflows"))?;
    if end_element > packed.numel() {
        return Err(Error::ShapeMismatch {
            expected: format!("rows <= {}", packed.numel() / width.max(1)),
            got: format!("row_offset={row_offset}, rows={rows}, width={width}"),
        });
    }
    let element = DType::BF16.size_in_bytes();
    let byte_offset = start_element
        .checked_mul(element)
        .ok_or(Error::Contract("apxinf-hip row_view: byte offset overflows"))?;
    let bytes = elements
        .checked_mul(element)
        .ok_or(Error::Contract("apxinf-hip row_view: byte size overflows"))?;
    if byte_offset
        .checked_add(bytes)
        .is_none_or(|end| end > handle.len())
    {
        return Err(Error::ShapeMismatch {
            expected: format!("within {} storage bytes", handle.len()),
            got: format!("{byte_offset}..{}", byte_offset.saturating_add(bytes)),
        });
    }
    // SAFETY: the validated byte range lies inside the parent allocation, whose
    // owner the cloned handle retains.
    let view_handle =
        unsafe { GpuStorageHandle::from_raw_parts(handle.ptr() + byte_offset, bytes, handle.owner().cloned()) };
    // SAFETY: the view declares exactly the validated `rows * width` BF16 bytes.
    Ok(unsafe {
        Tensor::from_raw_parts_unchecked(
            Shape::new(vec![rows, width]),
            DType::BF16,
            device,
            Storage::Gpu {
                handle: view_handle,
                device,
            },
        )
    })
}

/// A `[rows, width]` BF16 column view of a `[rows, fused]` packed tensor.
///
/// The view declares the whole remainder of the parent allocation as its
/// storage extent so strided kernels can validate row-stride addressing; its
/// tensor shape still describes the dense `[rows, width]` section.
pub fn column_view(
    packed: &Tensor,
    rows: usize,
    fused: usize,
    column_offset: usize,
    width: usize,
) -> Result<Tensor> {
    if packed.dtype() != DType::BF16 {
        return Err(Error::UnsupportedDType {
            got: packed.dtype(),
            allowed: "BF16",
        });
    }
    let expected = rows
        .checked_mul(fused)
        .ok_or(Error::Contract("apxinf-hip column_view: element count overflows"))?;
    if expected != packed.numel() {
        return Err(Error::ShapeMismatch {
            expected: format!("[{rows}, {fused}]"),
            got: packed.shape().to_string(),
        });
    }
    if column_offset > fused || width > fused - column_offset {
        return Err(Error::ShapeMismatch {
            expected: format!("column_offset={column_offset}, width={width} within fused={fused}"),
            got: format!("[{rows}, {fused}]"),
        });
    }
    let device = packed.device();
    let Storage::Gpu { handle, .. } = packed.storage() else {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: apxinf_core::Device::Cpu,
        });
    };
    let element = DType::BF16.size_in_bytes();
    let available = (packed.numel() - column_offset)
        .checked_mul(element)
        .ok_or(Error::Contract("apxinf-hip column_view: byte size overflows"))?;
    let byte_offset = column_offset
        .checked_mul(element)
        .ok_or(Error::Contract("apxinf-hip column_view: byte offset overflows"))?;
    if byte_offset
        .checked_add(available)
        .is_none_or(|end| end > handle.len())
    {
        return Err(Error::ShapeMismatch {
            expected: format!("within {} storage bytes", handle.len()),
            got: format!("{byte_offset}..{}", byte_offset.saturating_add(available)),
        });
    }
    // SAFETY: `ptr + byte_offset .. ptr + byte_offset + available` lies inside
    // the parent allocation, whose owner the cloned handle retains.
    let view_handle =
        unsafe { GpuStorageHandle::from_raw_parts(handle.ptr() + byte_offset, available, handle.owner().cloned()) };
    // SAFETY: the view holds at least `rows * width` BF16 elements.
    Ok(unsafe {
        Tensor::from_raw_parts_unchecked(
            Shape::new(vec![rows, width]),
            DType::BF16,
            device,
            Storage::Gpu {
                device,
                handle: view_handle,
            },
        )
    })
}
