use half::{bf16, f16};

use crate::{DType, Device, Error, Result, Shape, Storage};

/// A multi-dimensional array of elements stored contiguously in row-major order.
#[derive(Debug, Clone)]
pub struct Tensor {
    shape: Shape,
    dtype: DType,
    device: Device,
    storage: Storage,
}

impl Tensor {
    // ── Constructors ────────────────────────────────────────────────

    /// Create a tensor from raw bytes. Caller must ensure `data` length
    /// matches `shape.numel() * dtype.size_in_bytes()`.
    pub fn from_raw(shape: Shape, dtype: DType, device: Device, data: Vec<u8>) -> Result<Self> {
        if device != Device::Cpu {
            return Err(Error::UnsupportedDevice(device));
        }
        let expected = shape.numel() * dtype.size_in_bytes();
        if data.len() != expected {
            return Err(Error::DataLengthMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self {
            shape,
            dtype,
            device,
            storage: Storage::cpu_from_bytes(data),
        })
    }

    /// Create a tensor directly from components.
    ///
    /// This compatibility constructor is retained while the existing CUDA
    /// backend and `apxinf-cuda-new` coexist. New device backends should call
    /// [`Tensor::from_raw_parts_unchecked`] so the raw-storage safety boundary
    /// remains explicit at their call site. Lazy array backends should use
    /// `from_opaque_parts` instead. This constructor does not validate opaque
    /// metadata; the owning backend must validate it before every use.
    pub fn from_raw_parts(shape: Shape, dtype: DType, device: Device, storage: Storage) -> Self {
        // This method intentionally preserves the legacy API. The old backend
        // owns its allocation through `GpuStorageHandle::_prevent_leak`.
        unsafe { Self::from_raw_parts_unchecked(shape, dtype, device, storage) }
    }

    /// Create a tensor directly from backend-owned storage.
    ///
    /// # Safety
    ///
    /// `storage` must belong to `device` and remain valid for the returned
    /// tensor's lifetime. CPU/GPU storage must contain at least
    /// `shape.numel() * dtype.size_in_bytes()` accessible bytes without
    /// arithmetic overflow. For opaque storage, the owner must retain a native
    /// array matching `device`, `dtype` and element count, with its recorded
    /// logical byte extent equal to that product. No allocation pointer or
    /// accessible-byte guarantee is required for a lazy array. Its owning
    /// backend must still validate the native representation before every use.
    pub unsafe fn from_raw_parts_unchecked(
        shape: Shape,
        dtype: DType,
        device: Device,
        storage: Storage,
    ) -> Self {
        Self {
            shape,
            dtype,
            device,
            storage,
        }
    }

    /// Retain a thread-affine backend array without pretending it is a pointer.
    ///
    /// Checks that `device` is Metal and `num_bytes` exactly matches the
    /// metadata's logical byte extent, not an allocation capacity. This is an
    /// advisory metadata check: core cannot inspect `owner`, and the legacy
    /// raw-parts constructor can rebuild different metadata around the same
    /// storage. The owning backend's downcast and native dtype/device/extent
    /// validation before every use is authoritative. CPU data uses `from_raw`.
    #[cfg(all(feature = "opaque-storage", target_os = "macos", target_arch = "aarch64"))]
    pub fn from_opaque_parts(
        shape: Shape,
        dtype: DType,
        device: Device,
        num_bytes: usize,
        owner: std::rc::Rc<dyn std::any::Any>,
    ) -> Result<Self> {
        if !matches!(device, Device::Metal(_)) {
            return Err(Error::UnsupportedDevice(device));
        }
        let expected = shape.dims().iter().try_fold(dtype.size_in_bytes(), |n, &d| {
            if d == 0 {
                return Err(Error::Contract("opaque storage rejects empty dimensions"));
            }
            n.checked_mul(d)
                .ok_or(Error::Contract("opaque storage byte size overflow"))
        })?;
        if num_bytes != expected {
            return Err(Error::DataLengthMismatch {
                expected,
                got: num_bytes,
            });
        }
        Ok(Self {
            shape,
            dtype,
            device,
            storage: Storage::Opaque {
                device,
                handle: crate::storage::OpaqueStorageHandle::new(owner, num_bytes),
            },
        })
    }

    /// Create a zero-filled tensor on CPU.
    pub fn zeros(shape: impl Into<Shape>, dtype: DType) -> Self {
        let shape = shape.into();
        let num_bytes = shape.numel() * dtype.size_in_bytes();
        Self {
            shape,
            dtype,
            device: Device::Cpu,
            storage: Storage::cpu_zeros(num_bytes),
        }
    }

    /// Create a tensor from an f32 slice.
    pub fn from_f32(shape: impl Into<Shape>, data: &[f32]) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(Error::DataLengthMismatch {
                expected: shape.numel() * 4,
                got: data.len() * 4,
            });
        }
        let bytes: Vec<u8> = bytemuck::cast_slice(data).to_vec();
        Ok(Self {
            shape,
            dtype: DType::F32,
            device: Device::Cpu,
            storage: Storage::cpu_from_bytes(bytes),
        })
    }

    /// Create a tensor from a bf16 slice.
    pub fn from_bf16(shape: impl Into<Shape>, data: &[bf16]) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(Error::DataLengthMismatch {
                expected: shape.numel() * 2,
                got: data.len() * 2,
            });
        }
        let bytes: Vec<u8> = bytemuck::cast_slice(data).to_vec();
        Ok(Self {
            shape,
            dtype: DType::BF16,
            device: Device::Cpu,
            storage: Storage::cpu_from_bytes(bytes),
        })
    }

    /// Create a tensor from an IEEE fp16 slice.
    pub fn from_f16(shape: impl Into<Shape>, data: &[f16]) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(Error::DataLengthMismatch {
                expected: shape.numel() * 2,
                got: data.len() * 2,
            });
        }
        let bytes: Vec<u8> = bytemuck::cast_slice(data).to_vec();
        Ok(Self {
            shape,
            dtype: DType::F16,
            device: Device::Cpu,
            storage: Storage::cpu_from_bytes(bytes),
        })
    }

    /// Create a tensor containing raw CUDA-compatible E4M3 bytes.
    pub fn from_f8_e4m3(shape: impl Into<Shape>, data: &[u8]) -> Result<Self> {
        Self::from_raw(shape.into(), DType::F8E4M3, Device::Cpu, data.to_vec())
    }

    /// Create a tensor containing signed INT8 values.
    pub fn from_i8(shape: impl Into<Shape>, data: &[i8]) -> Result<Self> {
        Self::from_raw(
            shape.into(),
            DType::I8,
            Device::Cpu,
            bytemuck::cast_slice(data).to_vec(),
        )
    }

    /// Create a tensor of packed FP4 pairs.
    ///
    /// `shape` is physical: its trailing extent counts bytes, so the operand
    /// it encodes is twice as wide.
    pub fn from_e2m1_pairs(shape: impl Into<Shape>, data: &[u8]) -> Result<Self> {
        Self::from_raw(shape.into(), DType::E2M1Pair, Device::Cpu, data.to_vec())
    }

    /// Create a tensor of E8M0 scale bytes (`exponent + 127`).
    ///
    /// `shape` is physical: for MXFP4/MXFP8 operands of logical width `K` the
    /// scale tensor carries `K/32` bytes per row.
    pub fn from_e8m0(shape: impl Into<Shape>, data: &[u8]) -> Result<Self> {
        Self::from_raw(shape.into(), DType::E8M0, Device::Cpu, data.to_vec())
    }

    /// Create a tensor containing signed INT32 values.
    pub fn from_i32(shape: impl Into<Shape>, data: &[i32]) -> Result<Self> {
        Self::from_raw(
            shape.into(),
            DType::I32,
            Device::Cpu,
            bytemuck::cast_slice(data).to_vec(),
        )
    }

    /// Create a tensor containing INT64 values.
    ///
    /// Used by the offline FP8 cast-only recipe: `aclnnQuantMatmulV4` takes the
    /// per-channel weight scale in the `npu_trans_quant_param` bit layout when
    /// no per-token scale is supplied, stored here as raw INT64 words.
    pub fn from_i64(shape: impl Into<Shape>, data: &[i64]) -> Result<Self> {
        Self::from_raw(
            shape.into(),
            DType::I64,
            Device::Cpu,
            bytemuck::cast_slice(data).to_vec(),
        )
    }

    // ── Accessors ───────────────────────────────────────────────────

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    /// Total bytes used by this tensor's data.
    pub fn size_in_bytes(&self) -> usize {
        self.numel() * self.dtype.size_in_bytes()
    }

    // ── CPU data access ─────────────────────────────────────────────

    /// Mutably borrow CPU data without changing the tensor's shape, dtype or storage.
    pub fn as_cpu_bytes_mut(&mut self) -> Result<&mut [u8]> {
        self.ensure_cpu()?;
        self.storage
            .as_cpu_mut()
            .ok_or_else(|| Error::Other("CPU tensor does not contain host storage".into()))
    }

    /// View the data as f32 slice (panics if dtype != F32 or not on CPU).
    pub fn as_f32(&self) -> Result<&[f32]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::F32)?;
        let bytes = self.storage.as_cpu().unwrap();
        Ok(bytemuck::cast_slice(bytes))
    }

    /// View the data as mutable f32 slice.
    pub fn as_f32_mut(&mut self) -> Result<&mut [f32]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::F32)?;
        let bytes = self.storage.as_cpu_mut().unwrap();
        Ok(bytemuck::cast_slice_mut(bytes))
    }

    /// View the data as bf16 slice.
    pub fn as_bf16(&self) -> Result<&[bf16]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::BF16)?;
        let bytes = self.storage.as_cpu().unwrap();
        Ok(bytemuck::cast_slice(bytes))
    }

    pub fn as_f16(&self) -> Result<&[f16]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::F16)?;
        Ok(bytemuck::cast_slice(self.storage.as_cpu().unwrap()))
    }

    pub fn as_f8_e4m3(&self) -> Result<&[u8]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::F8E4M3)?;
        Ok(self.storage.as_cpu().unwrap())
    }

    pub fn as_i8(&self) -> Result<&[i8]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::I8)?;
        Ok(bytemuck::cast_slice(self.storage.as_cpu().unwrap()))
    }

    /// Raw packed-FP4 bytes, two E2M1 values per byte, low nibble first.
    pub fn as_e2m1_pairs(&self) -> Result<&[u8]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::E2M1Pair)?;
        Ok(self.storage.as_cpu().unwrap())
    }

    /// Raw E8M0 scale bytes (`exponent + 127`, one per 32-element block).
    pub fn as_e8m0(&self) -> Result<&[u8]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::E8M0)?;
        Ok(self.storage.as_cpu().unwrap())
    }

    pub fn as_i32(&self) -> Result<&[i32]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::I32)?;
        Ok(bytemuck::cast_slice(self.storage.as_cpu().unwrap()))
    }

    pub fn as_i64(&self) -> Result<&[i64]> {
        self.ensure_cpu()?;
        self.ensure_dtype(DType::I64)?;
        Ok(bytemuck::cast_slice(self.storage.as_cpu().unwrap()))
    }

    /// Convert data to f32 regardless of stored dtype (copies if bf16).
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        self.ensure_cpu()?;
        match self.dtype {
            DType::F32 => Ok(self.as_f32()?.to_vec()),
            DType::F16 => Ok(self.as_f16()?.iter().map(|x| x.to_f32()).collect()),
            DType::BF16 => Ok(self.as_bf16()?.iter().map(|x| x.to_f32()).collect()),
            DType::F8E4M3 => Err(Error::Other(
                "raw E4M3 conversion requires an explicit quantization scale".into(),
            )),
            DType::I8 => Err(Error::Other(
                "raw INT8 conversion requires an explicit quantization scale".into(),
            )),
            DType::I32 => Ok(self.as_i32()?.iter().map(|&x| x as f32).collect()),
            DType::I64 => Err(Error::Other(
                "raw INT64 conversion requires an explicit decode".into(),
            )),
            DType::E2M1Pair => Err(Error::Other(
                "raw FP4 conversion requires explicit block scales".into(),
            )),
            DType::E8M0 => Err(Error::Other(
                "raw E8M0 conversion requires an exponent decode".into(),
            )),
        }
    }

    // ── Shape operations ────────────────────────────────────────────

    /// Reshape the tensor (must preserve total element count).
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        let count = |shape: &Shape| {
            shape.dims().iter().try_fold(1usize, |n, &d| {
                n.checked_mul(d)
                    .ok_or(Error::Contract("reshape element count overflow"))
            })
        };
        let dst_numel = count(&new_shape)?;
        let src_numel = count(&self.shape)?;
        if dst_numel != src_numel {
            return Err(Error::ReshapeError {
                src_numel,
                dst_numel,
            });
        }
        // For CPU tensors, share the data (clone the bytes).
        // For GPU tensors, share the handle (zero-copy metadata reshape).
        match &self.storage {
            Storage::Cpu(data) => Ok(Self {
                shape: new_shape,
                dtype: self.dtype,
                device: self.device,
                storage: Storage::Cpu(data.clone()),
            }),
            Storage::Gpu { device, handle } => Ok(Self {
                shape: new_shape,
                dtype: self.dtype,
                device: *device,
                storage: Storage::Gpu {
                    device: *device,
                    handle: handle.clone(),
                },
            }),
            #[cfg(all(feature = "opaque-storage", target_os = "macos", target_arch = "aarch64"))]
            Storage::Opaque { device, handle } => Ok(Self {
                shape: new_shape,
                dtype: self.dtype,
                device: *device,
                storage: Storage::Opaque {
                    device: *device,
                    handle: handle.clone(),
                },
            }),
        }
    }

    /// Transpose the last two dimensions (for matmul).
    pub fn transpose_last_two(&self) -> Result<Self> {
        if self.ndim() < 2 {
            return Err(Error::Other(
                "transpose requires at least 2D tensor".to_string(),
            ));
        }
        let mut new_dims = self.shape.dims().to_vec();
        let n = new_dims.len();
        new_dims.swap(n - 1, n - 2);
        // Note: this only updates the shape metadata. For actual transposed
        // access we'd need stride-aware indexing. For now, we do a physical
        // transpose for CPU f32 tensors.
        self.ensure_cpu()?;
        let new_shape = Shape::new(new_dims);
        let src = self.to_f32_vec()?;
        let rows = self.shape.dims()[self.ndim() - 2];
        let cols = self.shape.dims()[self.ndim() - 1];
        let batch_size: usize = self.shape.dims()[..self.ndim() - 2].iter().product();
        let batch_size = if batch_size == 0 { 1 } else { batch_size };

        let mut dst = vec![0.0f32; src.len()];
        for b in 0..batch_size {
            let off = b * rows * cols;
            for r in 0..rows {
                for c in 0..cols {
                    dst[off + c * rows + r] = src[off + r * cols + c];
                }
            }
        }
        Tensor::from_f32(new_shape, &dst)
    }

    // ── Internal helpers ────────────────────────────────────────────

    fn ensure_cpu(&self) -> Result<()> {
        if self.device != Device::Cpu {
            return Err(Error::UnsupportedDevice(self.device));
        }
        Ok(())
    }

    fn ensure_dtype(&self, expected: DType) -> Result<()> {
        if self.dtype != expected {
            return Err(Error::DTypeMismatch {
                expected,
                got: self.dtype,
            });
        }
        Ok(())
    }

    /// Replace the device and storage metadata without validating their
    /// relationship.
    ///
    /// # Safety
    ///
    /// `storage` must belong to `device` and remain alive for this tensor.
    /// CPU/GPU storage must contain enough accessible bytes for its shape and
    /// dtype, without arithmetic overflow. An opaque owner must instead retain
    /// a native array matching this tensor's dtype and element count on `device`,
    /// with exactly the corresponding logical byte extent. The owning backend
    /// must validate that representation before every use; a lazy array does
    /// not promise accessible allocation bytes.
    pub unsafe fn set_device_and_storage(&mut self, device: Device, storage: Storage) {
        self.device = device;
        self.storage = storage;
    }
}

impl std::fmt::Display for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Tensor(shape={}, dtype={}, device={})",
            self.shape, self.dtype, self.device
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros() {
        let t = Tensor::zeros(vec![2, 3], DType::F32);
        assert_eq!(t.numel(), 6);
        assert_eq!(t.size_in_bytes(), 24);
        let data = t.as_f32().unwrap();
        assert!(data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_from_f32() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = Tensor::from_f32(vec![2, 3], &data).unwrap();
        assert_eq!(t.shape(), &Shape::new(vec![2, 3]));
        assert_eq!(t.as_f32().unwrap(), &data);
    }

    #[test]
    fn test_from_raw_rejects_gpu_device_for_cpu_bytes() {
        let result = Tensor::from_raw(Shape::new(vec![1]), DType::F32, Device::Cuda(0), vec![0; 4]);
        assert!(matches!(
            result,
            Err(Error::UnsupportedDevice(Device::Cuda(0)))
        ));
    }

    #[test]
    fn test_from_bf16() {
        let data: Vec<bf16> = vec![1.0, 2.0, 3.0, 4.0]
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let t = Tensor::from_bf16(vec![2, 2], &data).unwrap();
        assert_eq!(t.dtype(), DType::BF16);
        assert_eq!(t.numel(), 4);
    }

    #[test]
    fn test_to_f32_vec_from_bf16() {
        let data: Vec<bf16> = vec![1.0, 2.0, 3.0]
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let t = Tensor::from_bf16(vec![3], &data).unwrap();
        let f32_data = t.to_f32_vec().unwrap();
        assert_eq!(f32_data, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_reshape() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = Tensor::from_f32(vec![2, 3], &data).unwrap();
        let t2 = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(t2.shape(), &Shape::new(vec![3, 2]));
        assert_eq!(t2.as_f32().unwrap(), &data);
    }

    #[test]
    fn test_reshape_mismatch() {
        let t = Tensor::zeros(vec![2, 3], DType::F32);
        assert!(t.reshape(vec![2, 4]).is_err());
    }

    #[test]
    fn test_transpose_2d() {
        let a = Tensor::from_f32(vec![2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let at = a.transpose_last_two().unwrap();
        assert_eq!(at.shape(), &Shape::new(vec![3, 2]));
        let data = at.as_f32().unwrap();
        assert_eq!(data, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_display() {
        let t = Tensor::zeros(vec![2, 3], DType::F32);
        assert_eq!(
            format!("{t}"),
            "Tensor(shape=[2, 3], dtype=f32, device=cpu)"
        );
    }
}
