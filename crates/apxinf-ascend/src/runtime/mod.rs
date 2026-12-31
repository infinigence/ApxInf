//! CANN runtime ownership and launch infrastructure for the Ascend backend.

#[doc(hidden)]
pub mod acl_tensor;
pub mod buffer;
pub mod context;
#[doc(hidden)]
pub mod ffi;
pub mod execution;
pub mod stream;
pub mod transfers;

pub use context::AscendContext;
pub use acl_tensor::{
    WorkspacePool, SessionGuard, enter_session, is_in_session, current_workspace_pool,
    reset_diagnostics, print_diagnostics, diag_mem_enabled, note_output_overflow,
    output_overflow_stats, get_mem_info, set_capture_active, capture_active,
};
pub use transfers::{reset_h2d_diagnostics, print_h2d_diagnostics};
