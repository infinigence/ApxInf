mod device;
#[cfg(feature = "ascend-910b-bf16-int8")]
mod int8;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use device::DeviceWeights;
pub(super) use device::PatchWeights;
mod host;

pub use host::CheckpointWeights;

#[cfg(feature = "ascend-910b-bf16-int8")]
pub(super) use int8::weight_dims;
