#[cfg(feature = "910b-bf16")]
mod packed_bf16;
#[cfg(not(feature = "910b-bf16"))]
mod standard;

#[cfg(feature = "910b-bf16")]
pub use packed_bf16::*;
#[cfg(not(feature = "910b-bf16"))]
pub use standard::*;

#[cfg(feature = "910b-bf16-native")]
mod gate_up_swiglu;
#[cfg(feature = "910b-bf16-native")]
pub use gate_up_swiglu::*;

#[cfg(feature = "910b-bf16-native")]
mod bias_gelu;
#[cfg(feature = "910b-bf16-native")]
pub use bias_gelu::*;

#[cfg(feature = "910b-bf16-native")]
mod projection;
#[cfg(feature = "910b-bf16-native")]
pub use projection::*;

#[cfg(feature = "910b-selective-int8")]
pub(super) mod native;

#[cfg(feature = "910b-bf16-int8")]
mod int8_native;
#[cfg(feature = "910b-bf16-int8")]
pub use int8_native::*;

#[cfg(any(feature = "910b-bf16", feature = "910b-bf16-cann"))]
mod nz_weight {
    use std::ffi::CStr;

    use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};

    use crate::runtime::acl_tensor::{self, AclTensor};
    use crate::runtime::execution::context::AscendNewContext;
    use crate::runtime::ffi::{acl, aclnn};

    #[cfg(feature = "910b-bf16")]
    use super::packed_bf16::device_ptr;
    #[cfg(not(feature = "910b-bf16"))]
    use super::standard::device_ptr;

    /// BF16 RHS with 16×16 FRACTAL_NZ storage and a logical [K, N] shape.
    #[derive(Debug)]
    pub struct Bf16NzWeight {
        pub(super) storage: Tensor,
        logical_shape: Shape,
        physical_dims: [i64; 4],
    }

    impl Bf16NzWeight {
        /// The NZ path is validated on the Ascend 910B family.
        pub fn supported(ctx: &AscendNewContext) -> bool {
            ctx.ensure_context();
            let name = unsafe { acl::aclrtGetSocName() };
            !name.is_null()
                && unsafe { CStr::from_ptr(name) }
                    .to_bytes()
                    .starts_with(b"Ascend910B")
        }

        /// Convert an immutable weight before inference or graph capture.
        pub fn pack(ctx: &AscendNewContext, weight: &Tensor) -> Result<Self> {
            let &[k, n] = weight.shape().dims() else {
                return Err(Error::Other("BF16 NZ packing requires a matrix".into()));
            };
            if weight.dtype() != DType::BF16
                || weight.device() != Device::Npu(ctx.device_id())
                || k == 0
                || n == 0
                || k % 16 != 0
                || n % 16 != 0
                || acl_tensor::is_in_session()
            {
                return Err(Error::Other(
                    "BF16 NZ packing requires an aligned device matrix outside a session".into(),
                ));
            }

            let physical_dims = [(n / 16) as i64, (k / 16) as i64, 16, 16];
            let storage =
                ctx.allocate_output(Shape::new(vec![n / 16, k / 16, 16, 16]), DType::BF16)?;
            let packed = Self {
                storage,
                logical_shape: weight.shape().clone(),
                physical_dims,
            };
            let src = AclTensor::from_device_with_storage(
                device_ptr(weight)?,
                weight.shape(),
                DType::BF16,
                &[k as i64, n as i64],
            );
            let dst = packed.descriptor()?;
            acl_tensor::run_op(
                |ws, exec| unsafe {
                    aclnn::aclnnNpuFormatCastGetWorkspaceSize(src.raw(), dst.raw(), ws, exec)
                },
                |ws, size, exec, stream| unsafe {
                    aclnn::aclnnNpuFormatCast(ws, size, exec, stream)
                },
                ctx.raw_stream(),
                "aclnnNpuFormatCast",
            )
            .map_err(Error::Other)?;
            ctx.inner().synchronize_stream().map_err(Error::Other)?;
            Ok(packed)
        }

        pub fn logical_shape(&self) -> &Shape {
            &self.logical_shape
        }

        pub fn storage_ptr(&self) -> usize {
            self.storage
                .storage()
                .as_gpu()
                .expect("NZ device weight")
                .ptr()
        }

        pub(super) fn descriptor(&self) -> Result<AclTensor> {
            Ok(AclTensor::from_device_with_format(
                device_ptr(&self.storage)?,
                &self.logical_shape,
                DType::BF16,
                &self.physical_dims,
                aclnn::aclFormat::ACL_FORMAT_FRACTAL_NZ,
            ))
        }
    }
}

#[cfg(any(feature = "910b-bf16", feature = "910b-bf16-cann"))]
pub use nz_weight::Bf16NzWeight;
