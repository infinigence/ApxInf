//! Hygon DCU (DTK) model implementations (`dcu_pi05`).

#![cfg_attr(not(test), deny(unsafe_code))]

use std::sync::Arc;

use apxinf_core::{Device, Error};
use apxinf_model_api::registry::{self, DeviceKind};

pub mod dcu_pi05;

/// Register the DCU backend factory and all DCU model implementations.
pub fn register() {
    registry::register_backend(DeviceKind::Dcu, |device, _online_tune, _cache_dir| {
        match device {
            Device::Dcu(id) => Ok(Arc::new(apxinf_dcu::DcuBackend::new(id)?)),
            other => Err(Error::UnsupportedDevice(other)),
        }
    });
    registry::register_direct(DeviceKind::Dcu, "pi05", dcu_pi05::load_direct);
    registry::register_direct(DeviceKind::Dcu, "pi05-dcu", dcu_pi05::load_direct);
}
