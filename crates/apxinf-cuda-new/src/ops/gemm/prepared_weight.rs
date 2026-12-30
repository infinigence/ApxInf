//! Shared load-time storage for weight-only GEMM; no activation conversion.
use super::contracts::invalid;
use crate::{transfers, CudaBuffer, CudaContext};
use apxinf_core::{DType, Device, Result, Shape, Tensor};

/// Backend-owned NVFP4 codes and block scales in a GEMM-ready representation.
/// Clones and aligned row slices share allocations. Preparation allocates one
/// compressed copy (9*N*K/16 bytes), never a BF16 weight matrix. Executions and
/// captured graphs keep their own storage leases; dropping this handle is safe.
/// The input checkpoint tensors are read-only; global_scale is supplied live
/// to each GEMM and is not cached here.
#[derive(Clone, Debug)]
pub struct PreparedBlockScaledWeight {
    pub(crate) qweight: Tensor,
    pub(crate) block_scales: Tensor,
}
impl PreparedBlockScaledWeight {
    /// Prepare CPU checkpoint-order [N,K/2] E2M1 and [N,K/16] E4M3 once.
    /// Call during weight loading, before execution/Graph preparation.
    /// Rejects a storage budget below 9*N*K/16 before any packing/allocation.
    pub fn from_checkpoint(
        ctx: &CudaContext,
        qweight: &Tensor,
        scales: &Tensor,
        max_storage_bytes: usize,
    ) -> Result<Self> {
        let dims = qweight.shape().dims();
        if qweight.device() != Device::Cpu
            || scales.device() != Device::Cpu
            || qweight.dtype() != DType::E2M1Pair
            || scales.dtype() != DType::F8E4M3
            || dims.len() != 2
            || dims[0] == 0
            || dims[1] == 0
        {
            return Err(invalid(
                "prepared weight needs CPU E2M1 [N,K/2] and E4M3 [N,K/16]",
            ));
        }
        let (n, k) = (
            dims[0],
            dims[1]
                .checked_mul(2)
                .ok_or_else(|| invalid("prepared weight K overflow"))?,
        );
        if n % 128 != 0
            || k % 64 != 0
            || n > i32::MAX as usize
            || k > i32::MAX as usize
            || scales.shape().dims() != [n, k / 16]
            || !matches!(ctx.caps().sm, 101 | 110)
        {
            return Err(invalid(
                "prepared NVFP4 weight requires SM101/110, N%128=0 and K%64=0",
            ));
        }
        let bytes = n
            .checked_mul(k / 2)
            .ok_or_else(|| invalid("prepared weight size overflow"))?;
        let resident = bytes
            .checked_add(bytes / 8)
            .ok_or_else(|| invalid("prepared weight size overflow"))?;
        if resident > max_storage_bytes {
            return Err(invalid(format!(
                "prepared NVFP4 weight needs {resident} bytes, budget is {max_storage_bytes}"
            )));
        }
        let q = qweight
            .storage()
            .as_cpu()
            .ok_or_else(|| invalid("checkpoint codes need CPU storage"))?;
        let sf = scales
            .storage()
            .as_cpu()
            .ok_or_else(|| invalid("checkpoint scales need CPU storage"))?;
        if q.len() != bytes || sf.len() != bytes / 8 {
            return Err(invalid("checkpoint NVFP4 storage length mismatch"));
        }
        let mut packed_q = vec![0u8; bytes];
        let mut packed_sf = vec![0u8; bytes / 8];
        for row in 0..n {
            for kb in 0..k / 64 {
                let dest = ((row / 128) * (k / 64) + kb) * 128 + row % 128;
                packed_q[dest * 32..dest * 32 + 32]
                    .copy_from_slice(&q[row * k / 2 + kb * 32..row * k / 2 + kb * 32 + 32]);
                packed_sf[dest * 4..dest * 4 + 4]
                    .copy_from_slice(&sf[row * k / 16 + kb * 4..row * k / 16 + kb * 4 + 4]);
            }
        }
        Ok(Self {
            qweight: transfers::to_cuda_on_stream(
                ctx,
                Tensor::from_raw(
                    Shape::new(vec![n, k / 2]),
                    DType::E2M1Pair,
                    Device::Cpu,
                    packed_q,
                )?,
            )?,
            block_scales: transfers::to_cuda_on_stream(
                ctx,
                Tensor::from_raw(
                    Shape::new(vec![n, k / 16]),
                    DType::F8E4M3,
                    Device::Cpu,
                    packed_sf,
                )?,
            )?,
        })
    }
    /// Share a contiguous set of complete 128-row tiles, without allocation.
    pub fn slice_rows(&self, start: usize, rows: usize) -> Result<Self> {
        let n = self.qweight.shape().dims()[0];
        let k = self.qweight.shape().dims()[1] * 2;
        if start % 128 != 0
            || rows == 0
            || rows % 128 != 0
            || start.checked_add(rows).is_none_or(|end| end > n)
        {
            return Err(invalid(
                "prepared NVFP4 row slice must contain complete in-range 128-row tiles",
            ));
        }
        let view = |t: &Tensor, width: usize| -> Result<Tensor> {
            CudaBuffer::from_tensor(t)
                .map_err(apxinf_core::Error::Cuda)?
                .view(start * width, rows * width)
                .map_err(apxinf_core::Error::Cuda)?
                .as_tensor(Shape::new(vec![rows, width]), t.dtype())
                .map_err(apxinf_core::Error::Cuda)
        };
        Ok(Self {
            qweight: view(&self.qweight, k / 2)?,
            block_scales: view(&self.block_scales, k / 16)?,
        })
    }
    /// Bytes in this view; clones/slices do not add resident storage.
    pub fn storage_bytes(&self) -> usize {
        self.qweight.shape().dims()[0] * self.qweight.shape().dims()[1] * 9 / 8
    }
}
