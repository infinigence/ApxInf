//! Checkpoint and position contracts for ordered still images. No device work here.
use super::vision_config::*;
use apxinf_core::{Error, Result};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub num_position_embeddings: usize,
    pub hidden_act: String,
    pub dtype: String,
    pub model_type: String,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}
impl VisionConfig {
    pub fn validate(&self) -> Result<()> {
        if self.depth != VISION_DEPTH
            || self.hidden_size != VISION_HIDDEN
            || self.intermediate_size != VISION_INTERMEDIATE
            || self.num_heads != VISION_HEADS
            || self.in_channels != VISION_CHANNELS
            || self.out_hidden_size != VISION_OUT_HIDDEN
            || self.patch_size != VISION_PATCH_SIZE
            || self.spatial_merge_size != VISION_MERGE
            || self.temporal_patch_size != VISION_TEMPORAL_PATCH_SIZE
            || self.num_position_embeddings != VISION_POSITIONS
            || self.hidden_act != "gelu_pytorch_tanh"
            || self.dtype != "bfloat16"
            || !matches!(
                self.model_type.as_str(),
                "qwen3_5_moe_vision" | "qwen3_5_moe"
            )
            || !self.deepstack_visual_indexes.is_empty()
        {
            return Err(invalid("unsupported Qwen3.5 MoE vision configuration"));
        }
        Ok(())
    }
}

/// Packed image boundaries. Each still image owns an independent attention span.
pub(crate) fn image_patch_offsets(grids: &[[u32; 3]]) -> Result<Vec<u32>> {
    if grids.is_empty() || grids.len() > super::MAX_IMAGES {
        return Err(invalid("vision input requires 1..=16 image grids"));
    }
    let mut offsets = Vec::with_capacity(grids.len() + 1);
    offsets.push(0u32);
    for &[t, h, w] in grids {
        if t != 1 || h == 0 || w == 0 || h % 2 != 0 || w % 2 != 0 {
            return Err(invalid(
                "image grids must be still, nonzero and merge-aligned",
            ));
        }
        let patches = h
            .checked_mul(w)
            .ok_or_else(|| invalid("image grid overflow"))?;
        let next = offsets
            .last()
            .unwrap()
            .checked_add(patches)
            .filter(|&value| value <= i32::MAX as u32)
            .ok_or_else(|| invalid("image patch count exceeds native bounds"))?;
        offsets.push(next);
    }
    Ok(offsets)
}

fn invalid(message: &str) -> Error {
    Error::Other(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> VisionConfig {
        serde_json::from_value(serde_json::json!({
            "depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,
            "in_channels":3,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,
            "temporal_patch_size":2,"num_position_embeddings":2304,
            "hidden_act":"gelu_pytorch_tanh","dtype":"bfloat16","model_type":"qwen3_5_moe_vision"
        }))
        .unwrap()
    }
    #[test]
    fn rejects_a_27b_projection_and_unsupported_vision_config() {
        let valid = config();
        assert!(valid.validate().is_ok());
        let mut changed = valid.clone();
        changed.out_hidden_size = 5120;
        assert!(changed.validate().is_err());
        let mut changed = valid.clone();
        changed.deepstack_visual_indexes = vec![8];
        assert!(changed.validate().is_err());
        let mut changed = valid;
        changed.dtype = "float16".into();
        assert!(changed.validate().is_err());
    }
    #[test]
    fn packed_still_images_reject_overflow_video_and_count_bounds() {
        assert_eq!(
            image_patch_offsets(&[[1, 2, 2], [1, 2, 4]]).unwrap(),
            vec![0, 4, 12]
        );
        for grids in [
            vec![],
            vec![[1, 2, 2]; 17],
            vec![[2, 2, 2]],
            vec![[1, 3, 2]],
            vec![[1, u32::MAX - 1, u32::MAX - 1]],
        ] {
            assert!(image_patch_offsets(&grids).is_err());
        }
    }

    #[test]
    fn accepts_both_checkpoint_vision_names_without_rewriting_config() {
        // Original Qwen3.5 checkpoint vision metadata, including its legacy
        // model_type. Deserialize and validate it without caller rewriting.
        let raw35 = r#"{
            "deepstack_visual_indexes": [], "depth": 27, "dtype": "bfloat16",
            "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
            "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304,
            "model_type": "qwen3_5_moe", "num_heads": 16,
            "num_position_embeddings": 2304, "out_hidden_size": 2048,
            "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2
        }"#;
        let original35: VisionConfig = serde_json::from_str(raw35).unwrap();
        assert_eq!(original35.model_type, "qwen3_5_moe");
        for mut value in [original35, config()] {
            assert!(value.validate().is_ok());
            value.out_hidden_size = 5120;
            assert!(value.validate().is_err());
        }
        let mut value = config();
        value.model_type = "qwen3_5".into();
        assert!(value.validate().is_err());
    }
}
