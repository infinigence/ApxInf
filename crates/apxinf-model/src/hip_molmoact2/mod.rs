//! MolmoAct2 on AMD GPUs, written directly against HIP (`apxinf_hip::native`).
//!
//! A self-contained port: it owns its config ([`config`]), checkpoint reader,
//! device weights, layer computations, inference plan and loader, and imports
//! no other model module. Agreement with the reference implementation comes
//! from both passing the same accuracy fixtures, not from shared code.
//!
//! The model is three subnetworks plus an adapter, and the port keeps that
//! shape:
//!
//! ```text
//! images ──▶ ViT (25 SigLIP blocks) ──▶ adapter ──▶ 392 image tokens
//!                                                      │
//! prompt tokens ───────────────────────────────────────┴──▶ text backbone
//!                                                            (36 Qwen3 layers)
//!                                                                 │ per-layer K/V
//!                                                                 ▼
//!                     noise ──▶ action expert (36 blocks, flow matching) ──▶ actions
//! ```
//!
//! Non-think inference is the deployment target: the prompt is evaluated once,
//! its per-layer K/V feeds the action expert's cross-attention, and the flow
//! loop runs `num_flow_steps` times. The depth-reasoning path (102 additional
//! autoregressive decode steps that re-read the whole text backbone per token)
//! is not part of the performance budget; see the port's roofline notes.
//!
//! Module layout mirrors π0.5: `model/` owns the forward math,
//! `model_runner/` owns request validation, the plan cache and graph capture,
//! `weights/` owns checkpoint mapping and the device weight tree.

pub mod config;
mod load;
mod model;
pub mod model_runner;
pub mod weights;

pub use config::Config;
pub use load::{load_runner, register_builtin};
pub use model::{ActionContext, HipMolmoAct2Model, LayerKv, Prefill};
pub use model_runner::{image_spans, HipMolmoAct2Prepared, HipMolmoAct2Runner};
pub use weights::Checkpoint;
