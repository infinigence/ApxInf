//! MetaX MACA model implementations (`maca_pi05`).

#![cfg_attr(not(test), deny(unsafe_code))]

use apxinf_model_api::registry::{self, DeviceKind};

pub mod maca_pi05;

/// Register all MetaX MACA model implementations.
pub fn register() {
    registry::register_direct(DeviceKind::Maca, "pi05", maca_pi05::load_direct);
}
