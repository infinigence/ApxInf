//! Apple Silicon Metal/MLX (and optional Core ML) model implementations.

#![cfg_attr(not(test), deny(unsafe_code))]

#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_clef;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_d3;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_minicpm5;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_qwen3;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_qwen3_tts;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_qwen_image;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod mlx_decode;

pub mod trace {
    #[cfg(all(feature = "signpost", target_os = "macos", target_arch = "aarch64"))]
    pub use apxinf_mlx::signpost::{range, Range};

    #[cfg(not(all(feature = "signpost", target_os = "macos", target_arch = "aarch64")))]
    pub struct Range;

    #[cfg(not(all(feature = "signpost", target_os = "macos", target_arch = "aarch64")))]
    #[inline]
    pub fn range(_name: &str) -> Range {
        Range
    }
}

/// Register the MLX backend factory, signpost trace hook (when enabled), and
/// all Metal model implementations.
pub fn register() {
    #[cfg(all(feature = "signpost", target_os = "macos", target_arch = "aarch64"))]
    apxinf_model_api::profiling::trace::register_range_factory(|name| {
        Box::new(apxinf_mlx::signpost::range(name))
    });

    #[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
    {
        use std::sync::Arc;

        use apxinf_core::{Device, Error};
        use apxinf_model_api::registry::{self, DeviceKind};

        registry::register_backend(DeviceKind::Metal, |device, _online_tune, _cache_dir| {
            match device {
                Device::Metal(id) => Ok(Arc::new(apxinf_mlx::MlxBackend::new(id)?)),
                other => Err(Error::UnsupportedDevice(other)),
            }
        });
        registry::register("metal_clef", metal_clef::load);
        registry::register("metal_d3", metal_d3::load);
        registry::register("metal_minicpm5", metal_minicpm5::load);
        registry::register("metal_qwen3", metal_qwen3::load);
        registry::register("metal_qwen_image", metal_qwen_image::load);
        registry::register("metal_qwen3_tts", metal_qwen3_tts::load);
    }
}
