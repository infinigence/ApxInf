use super::weights::{DitProjections, FFN, HIDDEN, INNER};
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{GroupedHeadNorm, ModulatedRms, PackedInt8Rows, RowInt8, SiluF32};
use apxinf_mlx::{Array, MlxDType, Stream};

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

    pub fn forward(&self, inputs: &[Array]) -> Result<Array> {
        let [hidden, indices, cosines, sines, parameters, attention_gain, mlp_gain, query_gain, key_gain, query_words, query_scales, out_words, out_scales, up_words, up_scales, down_words, down_scales] =
            inputs
        else {
            return Err(Error::Contract("incomplete joint DiT layer"));
        };
        let projections = DitProjections {
            qkv: PackedInt8Rows::from_arrays(query_words, query_scales)?,
            attention_out: PackedInt8Rows::from_arrays(out_words, out_scales)?,
            gate_up: PackedInt8Rows::from_arrays(up_words, up_scales)?,
            down: PackedInt8Rows::from_arrays(down_words, down_scales)?,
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
                &projections.qkv,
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
            &projections.attention_out,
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
            let chunk = normalized.slice_axis(0, start, (start + 8192).min(rows))?;
            branches.push(self.feed_forward(&chunk, &projections)?);
        }
        self.modulation
            .gate(&residual, &join(branches)?, parameters, indices, 5)
    }

    fn feed_forward(&self, hidden: &Array, projections: &DitProjections) -> Result<Array> {
        let pair = self
            .linear
            .linear(hidden, &projections.gate_up, HIDDEN, MlxDType::F32)?;
        let gate = pair
            .slice_axis(1, 0, FFN)?
            .cast(MlxDType::BF16)?
            .cast(MlxDType::F32)?;
        let up = pair.slice_axis(1, FFN, 2 * FFN)?;
        let silu = self.silu.call(&gate)?;
        let activated = silu.mul(&up)?.cast(MlxDType::BF16)?;
        self.linear
            .linear(&activated, &projections.down, 1024, MlxDType::BF16)
    }
}
