//! Built-in model registrations delegating to each enabled backend model crate.

use apxinf_core::Error;
use apxinf_model_api::registry::{self, DeviceKind};

/// Register every model implementation enabled by Cargo features in this facade.
/// Re-registering is harmless and keeps `AutoModel::load_model` self-contained.
pub fn register_builtin_models() {
    apxinf_models_cpu::register();
    apxinf_models_cuda::register();

    #[cfg(feature = "hip")]
    apxinf_models_hip::register();
    #[cfg(not(feature = "hip"))]
    {
        registry::register_direct(DeviceKind::Hip, "pi05", |_path, _device, _options| {
            Err(Error::Other(
                "PI0.5 requires CPU, CUDA, HIP, DCU or MACA support".into(),
            ))
        });
        registry::register_direct(DeviceKind::Hip, "pi05-hip", |_path, _device, _options| {
            Err(Error::Other(
                "PI0.5 requires CPU, CUDA, HIP, DCU or MACA support".into(),
            ))
        });
    }

    #[cfg(feature = "dcu")]
    apxinf_models_dcu::register();
    #[cfg(not(feature = "dcu"))]
    {
        registry::register_direct(DeviceKind::Dcu, "pi05", |_path, _device, _options| {
            Err(Error::Other(
                "DCU support not compiled in; enable the dcu feature".into(),
            ))
        });
        registry::register_direct(DeviceKind::Dcu, "pi05-dcu", |_path, _device, _options| {
            Err(Error::Other(
                "DCU support not compiled in; enable the dcu feature".into(),
            ))
        });
    }

    #[cfg(feature = "maca")]
    apxinf_models_maca::register();
    #[cfg(not(feature = "maca"))]
    registry::register_direct(DeviceKind::Maca, "pi05", |_path, _device, _options| {
        Err(Error::Other(
            "MACA support not compiled in; enable the maca feature".into(),
        ))
    });

    #[cfg(feature = "mlx")]
    apxinf_models_mlx::register();
}
