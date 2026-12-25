//! AMD ROCm/HIP model implementations (`hip_pi05`, `hip_gr00t`).

#![cfg_attr(not(test), deny(unsafe_code))]

use std::sync::Arc;

use apxinf_core::{Device, Error};
use apxinf_model_api::registry::{self, DeviceKind};

pub mod hip_gr00t;
pub mod hip_pi05;

/// Register the HIP backend factory and all HIP model implementations.
pub fn register() {
    registry::register_backend(DeviceKind::Hip, |device, _online_tune, _cache_dir| {
        match device {
            Device::Hip(id) => Ok(Arc::new(apxinf_hip::HipBackend::new(id)?)),
            other => Err(Error::UnsupportedDevice(other)),
        }
    });
    registry::register_direct(DeviceKind::Hip, "pi05", hip_pi05::load_direct);
    registry::register_direct(DeviceKind::Hip, "pi05-hip", hip_pi05::load_direct);
    hip_gr00t::register_builtin();
}
