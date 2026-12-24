//! A fixed-shape plan keeps all buffers alive for the lifetime of its graph.

mod prepare;
mod runner;

use super::{Config, DcuPi05Model};
use apxinf_model_api::vla::InferenceSpec;
use apxinf_core::{NormalGenerator, Tensor};
use apxinf_dcu::graph::DcuGraph;
use apxinf_dcu::native::{DcuArena, DcuDeviceBytes};
pub use runner::DcuPi05Runner;
use std::cell::RefCell;
use std::rc::Rc;

/// One fixed-shape plan: device inputs at fixed addresses, the arena, and the
/// generator that fills the noise buffer in place.
pub struct DcuPi05Prepared {
    spec: InferenceSpec,
    // Retire the graph before the model, arena and inputs whose addresses it records.
    graph: Option<(DcuGraph, Tensor)>,
    fallback_reason: Option<String>,
    model: Rc<DcuPi05Model>,
    arena: DcuArena,
    patches: Tensor,
    images: Option<DcuDeviceBytes>,
    token_ids: DcuDeviceBytes,
    noise: Tensor,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
}

fn patch_shape(config: &Config) -> Vec<usize> {
    vec![
        config.num_views * config.patches_per_view(),
        3 * config.patch_size * config.patch_size,
    ]
}

fn noise_shape(config: &Config) -> Vec<usize> {
    vec![config.action_horizon, config.action_dim]
}

fn image_bytes(config: &Config) -> usize {
    config.num_views * 3 * config.image_size * config.image_size
}
