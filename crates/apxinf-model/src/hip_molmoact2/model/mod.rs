//! The forward math: vision tower, adapter, text backbone and action expert.

mod model;

pub use model::{ActionContext, HipMolmoAct2Model, LayerKv, Prefill};
