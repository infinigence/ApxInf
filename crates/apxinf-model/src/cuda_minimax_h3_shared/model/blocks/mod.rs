//! Operator compositions both families run unchanged: the streamed text-encoder layers and the token refiner.
pub(crate) mod refiner;
pub(crate) mod text;
pub(crate) mod util;

pub(crate) use refiner::{refine_text, Refiner};
pub(crate) use text::TextBlocks;
pub(crate) use util::{alloc_like, rows};
