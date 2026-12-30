//! Validate a checkpoint and assemble the standard 910 BF16 runner.

use std::path::Path;

use super::{
    backend::{self, Context},
    model::NanoModel,
    weights::DeviceWeights,
    CheckpointWeights, NanoBf16Runner,
};
use apxinf_core::{Error, Result};

pub(super) fn load(root: &Path, device: usize, action_shape: [usize; 2]) -> Result<NanoBf16Runner> {
    let checkpoint = CheckpointWeights::load(root, action_shape[1])?;
    let geometry = checkpoint.geometry();
    let text = geometry.text();
    let action = geometry.action();
    if action_shape[0] == 0
        || action.action_hidden_size < 4
        || action.action_hidden_size % 2 != 0
        || action.adarms_cond_dim != action.action_hidden_size
        || [text.linear_num_key_heads, text.linear_num_value_heads] != [16, 16]
        || [text.linear_key_head_dim, text.linear_value_head_dim] != [128, 128]
    {
        return Err(Error::Contract("unsupported geometry for Nano 910 BF16"));
    }
    let ctx = Context::new(device)?;
    backend::ops::validate_device(&ctx)?;
    let weights = DeviceWeights::load(&ctx, &checkpoint, action_shape[0])?;
    let (geometry, visual_positions, vocabulary) = checkpoint.into_preparation_assets()?;
    Ok(NanoBf16Runner::new(
        NanoModel::new(geometry, weights),
        visual_positions,
        vocabulary,
        ctx,
        action_shape,
    ))
}
