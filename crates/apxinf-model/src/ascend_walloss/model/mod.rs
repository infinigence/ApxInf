pub(crate) mod flow;

mod blocks;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use blocks::{supports_vision_frame_batching, supports_vision_half_rotation};
pub(super) use blocks::PatchEmbedding;

#[cfg(feature = "ascend-910b-bf16-cann")]
mod model;
#[cfg(feature = "ascend-910b-bf16-cann")]
use crate::ascend_walloss::backend::AttentionVisibility;
#[cfg(feature = "ascend-910b-bf16-cann")]
use apxinf_core::Tensor;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use model::{NanoModel, PreparedForward};

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(in crate::ascend_walloss) struct Inputs {
    pub patches: Tensor,
    pub image_spans: Vec<(usize, usize)>,
    pub vision_bias: Tensor,
    pub vision_cos: Tensor,
    pub vision_sin: Tensor,
    pub vision_mask: AttentionVisibility,
    pub vision_frame_batched: bool,
    pub token_ids: Tensor,
    pub prompt_live: Tensor,
    pub prompt_valid: usize,
    pub prompt_cos: Tensor,
    pub prompt_signed_sin: Tensor,
    pub prompt_mask: AttentionVisibility,
    pub prompt_mask_short: Option<AttentionVisibility>,
    pub conv_zero: Tensor,
    pub action_cos: Tensor,
    pub action_signed_sin: Tensor,
    pub action_mask: AttentionVisibility,
    pub request_values: Tensor,
    pub noise: Tensor,
    pub dof: Tensor,
    pub uncommanded: Tensor,
    pub padding_action: Tensor,
    pub pinned: Option<Tensor>,
    pub times: Tensor,
    pub rtc_condition_rows: Option<Tensor>,
}
