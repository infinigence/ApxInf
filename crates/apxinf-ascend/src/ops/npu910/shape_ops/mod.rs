#[cfg(feature = "910b-bf16")]
mod packed_bf16;
#[cfg(not(feature = "910b-bf16"))]
mod standard;

#[cfg(feature = "910b-bf16")]
pub use packed_bf16::*;
#[cfg(not(feature = "910b-bf16"))]
pub use standard::*;

mod slice;
pub use slice::{
    slice, split_columns, try_cast_bf16_column_pair, try_i32_row_view_of_f32, try_row_view,
    try_widen_with_prefix,
};
