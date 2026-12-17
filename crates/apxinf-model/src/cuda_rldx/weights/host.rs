use std::{collections::HashMap, path::Path};

use apxinf_core::{DType, Error, Result, Tensor};

pub(crate) struct HostWeights {
    pub tensors: HashMap<String, Tensor>,
}

impl HostWeights {
    pub fn load(path: &Path) -> Result<Self> {
        let (tensors, _) =
            apxinf_loader::safetensors::load_native_path(path).map_err(Error::Other)?;
        if tensors.len() != 722 || tensors.values().any(|tensor| tensor.dtype() != DType::BF16) {
            return Err(Error::Other(
                "RLDX RC365 requires the 722-tensor BF16 checkpoint".into(),
            ));
        }
        for (name, shape) in [
            (
                "backbone.qwen_model.model.visual.pos_embed.weight",
                vec![2304, 1152],
            ),
            (
                "backbone.qwen_model.model.visual.patch_embed.proj.weight",
                vec![1152, 3, 2, 16, 16],
            ),
            (
                "backbone.qwen_model.model.language_model.embed_tokens.weight",
                vec![153720, 4096],
            ),
            ("backbone.cog_emb", vec![64, 4096]),
            ("action_model.state_encoder.layer1.W", vec![36, 64, 1024]),
            ("action_model.action_decoder.layer2.W", vec![36, 1024, 64]),
        ] {
            if tensors.get(name).map(|tensor| tensor.shape().dims()) != Some(shape.as_slice()) {
                return Err(Error::Other(format!(
                    "RLDX checkpoint shape mismatch: {name}"
                )));
            }
        }
        Ok(Self { tensors })
    }
}
