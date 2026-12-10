//! One-dimensional convolution family in two shapes:
//!
//! - [`conv1d`] over channel-last `[batch, time, channels]` tensors, covering
//!   `Conv1d` and `ConvTranspose1d` for every supported dtype through the
//!   provider/execution path ([`contracts`]).
//! - [`vocoder`], the fixed FP32 channel-first `[batch, channels, time]`
//!   `conv1d`/`conv_transpose1d`/`snake_beta` operators of waveform decoders.
pub(crate) mod contracts;
mod conv1d;
mod execution;
pub mod vocoder;

pub use contracts::{transpose_output_length, Conv1dAccumulation, Conv1dArgs, Conv1dSemantic};
pub use conv1d::conv1d;

#[cfg(test)]
pub(crate) const DOC_IDS: &[&str] = &["Conv1d", "ConvTranspose1d", "SnakeBeta"];
