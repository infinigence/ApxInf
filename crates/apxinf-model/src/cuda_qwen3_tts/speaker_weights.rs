use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::{CudaContext, transfers};

pub(super) struct ConvWeights {
    pub weight: Tensor,
    pub bias: Tensor,
}

pub(super) struct Res2Weights {
    pub input: ConvWeights,
    pub splits: [ConvWeights; 7],
    pub output: ConvWeights,
    pub squeeze: ConvWeights,
    pub excite: ConvWeights,
}

pub(super) struct SpeakerWeights {
    pub stem: ConvWeights,
    pub blocks: [Res2Weights; 3],
    pub aggregate: ConvWeights,
    pub attention: ConvWeights,
    pub attention_logits: ConvWeights,
    pub project: ConvWeights,
}

impl SpeakerWeights {
    pub(super) fn load(ctx: &CudaContext, checkpoint: &HashMap<String, Tensor>) -> Result<Self> {
        let tensor = |key: &str, dims: &[usize]| -> Result<Tensor> {
            let key = format!("speaker_encoder.{key}");
            let tensor = checkpoint
                .get(&key)
                .ok_or_else(|| Error::Other(format!("missing weight {key}")))?;
            if tensor.shape().dims() != dims || tensor.dtype() != DType::BF16 {
                return Err(Error::Other(format!(
                    "invalid weight {key}: expected BF16 {dims:?}"
                )));
            }
            transfers::to_cuda_on(ctx, tensor)
        };
        let conv = |key: &str, input: usize, output: usize, width: usize| -> Result<ConvWeights> {
            Ok(ConvWeights {
                weight: tensor(&format!("{key}.weight"), &[output, input, width])?,
                bias: tensor(&format!("{key}.bias"), &[output])?,
            })
        };
        let block = |i: usize| -> Result<Res2Weights> {
            let prefix = format!("blocks.{i}");
            let splits = (0..7)
                .map(|j| {
                    conv(
                        &format!("{prefix}.res2net_block.blocks.{j}.conv"),
                        64,
                        64,
                        3,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let splits = splits
                .try_into()
                .map_err(|_| Error::Other("invalid speaker split count".into()))?;
            Ok(Res2Weights {
                input: conv(&format!("{prefix}.tdnn1.conv"), 512, 512, 1)?,
                splits,
                output: conv(&format!("{prefix}.tdnn2.conv"), 512, 512, 1)?,
                squeeze: conv(&format!("{prefix}.se_block.conv1"), 512, 128, 1)?,
                excite: conv(&format!("{prefix}.se_block.conv2"), 128, 512, 1)?,
            })
        };
        Ok(Self {
            stem: conv("blocks.0.conv", 128, 512, 5)?,
            blocks: [block(1)?, block(2)?, block(3)?],
            aggregate: conv("mfa.conv", 1536, 1536, 1)?,
            attention: conv("asp.tdnn.conv", 4608, 128, 1)?,
            attention_logits: conv("asp.conv", 128, 1536, 1)?,
            project: conv("fc", 3072, 2048, 1)?,
        })
    }
}
