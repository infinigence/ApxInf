mod inputs;
mod prepare;

pub use inputs::ActionVisibility;
pub use prepare::VisionPatchProjection;

#[cfg(feature = "ascend-910b-bf16-cann")]
mod canonical;
#[cfg(feature = "ascend-910b-bf16-cann")]
mod runner;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub use canonical::{NanoBf16Request, VisionPatchPosition};
#[cfg(feature = "ascend-910b-bf16-cann")]
pub use runner::{NanoBf16Runner, PreparedNanoBf16};
