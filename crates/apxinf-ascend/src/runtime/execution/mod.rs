//! Typed allocations, execution sessions and Runtime Instance graphs.

pub mod buffer;
pub mod context;
pub mod graph;
pub mod pinned_replay;
pub mod sampling;
pub mod transfers;
pub mod workspace;

pub use buffer::AscendBuffer;
pub use context::AscendNewContext;
pub use graph::{capture, CapturedGraph};
pub use workspace::ExecutionSession;
