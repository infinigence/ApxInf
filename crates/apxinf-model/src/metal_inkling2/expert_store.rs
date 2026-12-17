//! Text-only Small weights. No application cache or speculative reads.
//! One routing download per layer determines all file rows for that step.

mod checkpoint;

use super::{config::QuantSpec, weights::ExpertProjWeight, Config};
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MetalFiles, Stream};
pub(super) use checkpoint::validate_config;
use checkpoint::{Layer, Layout};
use std::{collections::HashMap, path::Path, rc::Rc};

const EXPERTS: usize = 384;

/// Checkpoint byte counts, excluding vision and draft tensors. These are
/// payload sizes, independent of allocator overhead or operating system caches.
#[derive(Debug, PartialEq, Eq)]
pub struct StreamingInfo {
    pub shards: usize,
    pub resident_bytes: usize,
    pub expert_bytes: usize,
}

/// Validate the configuration and shard headers without creating an MLX stream
/// or reading tensor payloads. This does not test Metal I/O or model execution.
pub fn inspect_streaming(dir: &Path) -> Result<StreamingInfo> {
    let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    Ok(Layout::scan(dir, &config)?.info)
}

pub(super) struct StreamedExperts {
    files: Rc<MetalFiles>,
    layer: Layer,
    global: Option<(Array, Array)>,
}

pub(super) fn load(
    stream: &Stream,
    dir: &Path,
    config: &Config,
) -> Result<(HashMap<String, Array>, Vec<StreamedExperts>)> {
    let layout = Layout::scan(dir, config)?;
    let files = Rc::new(MetalFiles::open(stream, &layout.paths)?);
    let mut fixed = HashMap::new();
    for chunk in layout.resident.chunks(64) {
        // Treat an entire resident tensor as one row. This avoids a host
        // staging copy, including for the embedding and output tables.
        let fields: Vec<_> = chunk
            .iter()
            .map(|(_, t)| {
                let mut field = t.clone();
                field.shape.insert(0, 1);
                field
            })
            .collect();
        let arrays = files.read_rows(&fields, &[0])?;
        for ((name, t), array) in chunk.iter().zip(arrays) {
            fixed.insert(name.clone(), array.reshape(&t.shape)?);
        }
    }
    let mut experts = Vec::with_capacity(layout.layers.len());
    for (i, layer) in layout.layers.into_iter().enumerate() {
        let global = if layer.spec == QuantSpec::NVFP4 {
            let mut scale = |proj: &str| {
                fixed
                    .remove(&format!("model.layers.{i}.mlp.experts.{proj}.global_scale"))
                    .ok_or(Error::Contract("missing expert global scale"))
            };
            Some((scale("w13")?, scale("w2")?))
        } else {
            None
        };
        experts.push(StreamedExperts {
            files: Rc::clone(&files),
            layer,
            global,
        });
    }
    Ok((fixed, experts))
}

// Sort for locality and keep a compact, order-preserving index for gather_qmm.
fn remap(ids: &[u32]) -> Result<(Vec<u32>, Vec<u32>)> {
    if ids.is_empty() || ids.iter().any(|&id| id as usize >= EXPERTS) {
        return Err(Error::Contract("invalid Small router output"));
    }
    let mut unique = ids.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let mut positions = [0u32; EXPERTS];
    for (i, &id) in unique.iter().enumerate() {
        positions[id as usize] = i as u32;
    }
    let local = ids.iter().map(|&id| positions[id as usize]).collect();
    Ok((unique, local))
}

impl StreamedExperts {
    pub(super) fn gather(
        &self,
        stream: &Stream,
        indices: &Array,
    ) -> Result<(ExpertProjWeight, ExpertProjWeight, Array)> {
        let (unique, local) = remap(&indices.to_u32_vec()?)?;
        let arrays = self.files.read_rows(&self.layer.fields, &unique)?;
        let (g13, g2) = if let Some((g13, g2)) = &self.global {
            let rows = Array::from_u32(stream, &[unique.len()], &unique)?;
            (Some(g13.take(&rows, 0)?), Some(g2.take(&rows, 0)?))
        } else {
            (None, None)
        };
        let spec = self.layer.spec;
        let mut fields = arrays.into_iter();
        let mut field = || {
            fields
                .next()
                .ok_or(Error::Contract("missing Small expert field"))
        };
        let mut projection = |global_scale| -> Result<ExpertProjWeight> {
            Ok(ExpertProjWeight {
                weight: field()?,
                scales: field()?,
                biases: if spec == QuantSpec::AFFINE_Q4_G64 {
                    Some(field()?)
                } else {
                    None
                },
                global_scale,
                mode: spec.mode,
                bits: spec.bits,
                group_size: spec.group_size,
            })
        };
        Ok((
            projection(g13)?,
            projection(g2)?,
            Array::from_u32(stream, indices.shape(), &local)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_routes_reconstruct_global_order() -> Result<()> {
        let raw = [383, 7, 9, 0, 7, 383, 7, 8, 8, 9, 0];
        let (rows, indices) = remap(&raw)?;
        assert_eq!(rows, [0, 7, 8, 9, 383]);
        let reconstructed: Vec<_> = indices.into_iter().map(|i| rows[i as usize]).collect();
        assert_eq!(reconstructed, raw);
        assert!(remap(&[]).is_err());
        assert!(remap(&[384]).is_err());
        assert!(remap(&[u32::MAX]).is_err());
        Ok(())
    }

    #[test]
    fn dense_prefill_and_single_token_routes_have_the_same_mapping() -> Result<()> {
        let route: Vec<_> = (0..EXPERTS as u32).rev().cycle().take(1024).collect();
        let (rows, ids) = remap(&route)?;
        assert_eq!(rows.len(), EXPERTS);
        for (chunk, mapped) in route.chunks_exact(8).zip(ids.chunks_exact(8)) {
            let (step_rows, step) = remap(chunk)?;
            for (&a, &b) in mapped.iter().zip(&step) {
                assert_eq!(rows[a as usize], step_rows[b as usize]);
            }
        }
        Ok(())
    }
}
