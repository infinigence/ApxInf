use std::collections::HashMap;

use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::transfers;

use super::host::HostWeights;

pub(crate) fn upload(host: &HostWeights, device: usize) -> Result<HashMap<String, Tensor>> {
    let mut tensors = HashMap::new();
    let source =
        host.tensors["backbone.qwen_model.model.visual.patch_embed.proj.weight"].as_bf16()?;
    let packed = (0..512)
        .flat_map(|position| {
            (0..3).flat_map(move |channel| {
                (0..1152).map(move |output| source[output * 1536 + channel * 512 + position])
            })
        })
        .collect::<Vec<_>>();
    tensors.insert(
        "rldx.patch_projection.weight".into(),
        transfers::to_cuda(&Tensor::from_bf16(vec![1536, 1152], &packed)?, device)?,
    );
    for (name, value) in &host.tensors {
        let shape = value.shape().dims();
        let selected = if name.ends_with(".W") || name.ends_with(".b") {
            if shape.first() != Some(&36) {
                return Err(Error::Other(format!(
                    "RLDX invalid embodiment bank: {name}"
                )));
            }
            let shape = shape[1..].to_vec();
            let count = shape.iter().product::<usize>();
            Tensor::from_bf16(shape, &value.as_bf16()?[..count])?
        } else if name.ends_with("patch_embed.proj.weight") {
            value.reshape(vec![1152, 1536])?
        } else {
            value.clone()
        };
        let selected = if selected.shape().dims().len() == 2
            && name.ends_with(".weight")
            && !name.contains("embed_tokens")
            && !name.contains("pos_embed")
            && !name.contains("position_embedding")
        {
            let dimensions = selected.shape().dims();
            let source = selected.as_bf16()?;
            let transposed = (0..dimensions[1])
                .flat_map(|column| {
                    (0..dimensions[0]).map(move |row| source[row * dimensions[1] + column])
                })
                .collect::<Vec<_>>();
            Tensor::from_bf16(vec![dimensions[1], dimensions[0]], &transposed)?
        } else {
            selected
        };
        tensors.insert(name.clone(), transfers::to_cuda(&selected, device)?);
    }
    Ok(tensors)
}
