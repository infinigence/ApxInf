//! Huawei Ascend NPU backend for ApxInf.
//!
//! Model code uses the typed execution and operator interfaces in [`l3`].
//! The portable [`AscendBackend`] adapter remains available to existing callers.

#![cfg(any(
    feature = "910b-selective-int8",
    feature = "910b-bf16",
    feature = "950-bf16",
    feature = "950-fp8",
    feature = "950-mxfp4"
))]

pub mod backend;
pub mod kv_cache;
pub mod l3;
mod ops;
mod runtime;
pub mod sampling;

#[doc(hidden)]
pub use crate::runtime::{acl_tensor, buffer, context, ffi, stream, transfers};
pub use crate::runtime::{AscendContext, reset_h2d_diagnostics, print_h2d_diagnostics};
pub use crate::runtime::{
    WorkspacePool, SessionGuard, enter_session, is_in_session, current_workspace_pool,
    reset_diagnostics, print_diagnostics, diag_mem_enabled, note_output_overflow,
    output_overflow_stats, get_mem_info, set_capture_active, capture_active,
};
pub use backend::AscendBackend;
pub use buffer::AscendBuffer;
