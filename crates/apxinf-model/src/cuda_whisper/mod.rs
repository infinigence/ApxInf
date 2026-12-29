//! Whisper automatic speech recognition family (large-v3-turbo first).

pub mod config;
pub mod shape;
pub(crate) mod decode_graph;
pub(crate) mod decoder;
pub(crate) mod encoder;
pub(crate) mod frontend;
pub(crate) mod generation;
pub mod load;
mod model;
mod ops;
mod weights;

pub use model::WhisperModel;

#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod decoder_tests;
#[cfg(test)]
mod encoder_tests;
#[cfg(test)]
mod frontend_tests;
#[cfg(test)]
mod generation_tests;
