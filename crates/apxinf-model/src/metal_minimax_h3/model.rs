use super::weights::{DitProjections, FFN, HIDDEN, INNER};
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{GroupedHeadNorm, ModulatedRms, PackedInt8Rows, RowInt8, SiluF32};
use apxinf_mlx::{Array, MlxDType, Stream};
use std::rc::Rc;

pub(super) struct BlockOps {
    linear: RowInt8,
    silu: SiluF32,
    heads: GroupedHeadNorm,
    pub modulation: ModulatedRms,
}

impl BlockOps {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            linear: RowInt8::new(stream)?,
            silu: SiluF32::new(stream)?,
            heads: GroupedHeadNorm::new(stream)?,
            modulation: ModulatedRms::new(stream)?,
        })
    }

    pub fn forward(self: &Rc<Self>, inputs: &[Array]) -> Result<Array> {
        let [hidden, indices, cosines, sines, parameters, attention_gain, mlp_gain, query_gain, key_gain, query_words, query_scales, out_words, out_scales, up_words, up_scales, down_words, down_scales] =
            inputs
        else {
            return Err(Error::Contract("incomplete joint DiT layer"));
        };
        let layer = DitBlock {
            ops: self.clone(),
            projections: DitProjections {
                qkv: PackedInt8Rows::from_arrays(query_words, query_scales)?,
                attention_out: PackedInt8Rows::from_arrays(out_words, out_scales)?,
                gate_up: PackedInt8Rows::from_arrays(up_words, up_scales)?,
                down: PackedInt8Rows::from_arrays(down_words, down_scales)?,
            },
        };
        let rows = hidden.shape()[0];
        let normalized =
            self.modulation
                .normalize(hidden, attention_gain, parameters, indices, 0)?;
        let mut queries = Vec::new();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for start in (0..rows).step_by(8192) {
            let end = (start + 8192).min(rows);
            let projection = self.linear.linear(
                &normalized.slice_axis(0, start, end)?,
                &layer.projections.qkv,
                HIDDEN,
                MlxDType::BF16,
            )?;
            let rotary = [
                cosines.slice_axis(0, start, end)?,
                sines.slice_axis(0, start, end)?,
            ];
            let [query, key, value] =
                self.heads
                    .call(&projection, query_gain, key_gain, Some(&rotary))?;
            queries.push(query);
            keys.push(key);
            values.push(value);
        }
        let join = |mut parts: Vec<Array>| -> Result<Array> {
            if parts.len() == 1 {
                Ok(parts.remove(0))
            } else {
                Array::concat(&parts.iter().collect::<Vec<_>>(), 0)
            }
        };
        let heads = join(queries)?.mps_self_attention_bf16(&join(keys)?, &join(values)?)?;
        let attention = self.linear.linear(
            &heads.reshape(&[rows, INNER])?,
            &layer.projections.attention_out,
            INNER,
            MlxDType::BF16,
        )?;
        let residual = self
            .modulation
            .gate(hidden, &attention, parameters, indices, 2)?;
        let normalized = self
            .modulation
            .normalize(&residual, mlp_gain, parameters, indices, 3)?;
        let mut branches = Vec::new();
        for start in (0..rows).step_by(8192) {
            branches.push(layer.feed_forward(&normalized.slice_axis(
                0,
                start,
                (start + 8192).min(rows),
            )?)?);
        }
        self.modulation
            .gate(&residual, &join(branches)?, parameters, indices, 5)
    }
}

pub struct DitBlock {
    projections: DitProjections,
    ops: Rc<BlockOps>,
}

impl DitBlock {
    pub fn new(stream: &Stream, projections: DitProjections) -> Result<Self> {
        Ok(Self {
            projections,
            ops: Rc::new(BlockOps::new(stream)?),
        })
    }

    pub fn qkv(&self, hidden: &Array) -> Result<[Array; 3]> {
        let projected =
            self.ops
                .linear
                .linear(hidden, &self.projections.qkv, HIDDEN, MlxDType::BF16)?;
        let rows = projected.shape()[0];
        let interleaved = projected.reshape(&[rows, 56, 3, 128])?;
        let head_major = |index| {
            interleaved
                .slice_axis(2, index, index + 1)?
                .reshape(&[rows, 56, 128])?
                .transpose(&[1, 0, 2])?
                .contiguous()
        };
        Ok([head_major(0)?, head_major(1)?, head_major(2)?])
    }

    pub fn attention_output(&self, heads: &Array) -> Result<Array> {
        let [56, rows, 128] = *heads.shape() else {
            return Err(Error::Contract(
                "MiniMax-H3 attention expects [56, rows, 128]",
            ));
        };
        let values = heads.transpose(&[1, 0, 2])?.reshape(&[rows, INNER])?;
        self.ops.linear.linear(
            &values,
            &self.projections.attention_out,
            INNER,
            MlxDType::BF16,
        )
    }

    pub fn feed_forward(&self, hidden: &Array) -> Result<Array> {
        let pair =
            self.ops
                .linear
                .linear(hidden, &self.projections.gate_up, HIDDEN, MlxDType::F32)?;
        let gate = pair
            .slice_axis(1, 0, FFN)?
            .cast(MlxDType::BF16)?
            .cast(MlxDType::F32)?;
        let up = pair.slice_axis(1, FFN, 2 * FFN)?;
        let silu = self.ops.silu.call(&gate)?;
        let activated = silu.mul(&up)?.cast(MlxDType::BF16)?;
        self.ops
            .linear
            .linear(&activated, &self.projections.down, 1024, MlxDType::BF16)
    }
}
