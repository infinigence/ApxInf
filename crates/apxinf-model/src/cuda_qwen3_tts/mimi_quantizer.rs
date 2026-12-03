use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::{CudaContext, ops, transfers};
use half::bf16;

use super::mimi_transformer::{linear, linear_weight};

const HIDDEN: usize = 512;
const CODEBOOK_DIM: usize = 256;
const VOCAB: usize = 2048;
const GROUPS: usize = 16;
const SCORE_WIDTH: usize = CODEBOOK_DIM + 8;

pub(super) struct MimiQuantizer {
    semantic_projection: Tensor,
    acoustic_projection: Tensor,
    tables: Vec<Codebook>,
}

struct Codebook {
    embeddings: Tensor,
    scores: Tensor,
}

impl MimiQuantizer {
    pub(super) fn load(ctx: &CudaContext, raw: &HashMap<String, Tensor>) -> Result<Self> {
        let semantic = "encoder.quantizer.semantic_residual_vector_quantizer";
        let acoustic = "encoder.quantizer.acoustic_residual_vector_quantizer";
        let projection = |prefix| {
            linear_weight(
                ctx,
                raw,
                &format!("{prefix}.input_proj.weight"),
                HIDDEN,
                CODEBOOK_DIM,
            )
        };
        let mut tables = Vec::with_capacity(GROUPS);
        tables.push(Codebook::load(ctx, raw, semantic, 0)?);
        for i in 0..GROUPS - 1 {
            tables.push(Codebook::load(ctx, raw, acoustic, i)?);
        }
        Ok(Self {
            semantic_projection: projection(semantic)?,
            acoustic_projection: projection(acoustic)?,
            tables,
        })
    }

    pub(super) fn score_addend(ctx: &CudaContext, rows: usize) -> Result<Tensor> {
        let mut values = vec![bf16::ZERO; rows * 8];
        for row in values.chunks_exact_mut(8) {
            row[0] = bf16::ONE;
        }
        transfers::to_cuda_on(ctx, &Tensor::from_bf16(vec![rows, 8], &values)?)
    }

    pub(super) fn encode(
        &self,
        ctx: &CudaContext,
        hidden: &Tensor,
        addend: &Tensor,
    ) -> Result<Tensor> {
        let &[rows, HIDDEN] = hidden.shape().dims() else {
            return Err(Error::Other("invalid Mimi quantizer input shape".into()));
        };
        if addend.shape().dims() != [rows, 8] {
            return Err(Error::Other(
                "Mimi score geometry does not match waveform".into(),
            ));
        }
        let output = ctx.allocate_output(vec![rows, GROUPS].into(), DType::I32)?;
        let mut residual = linear(ctx, hidden, &self.semantic_projection)?;
        for (i, table) in self.tables.iter().enumerate() {
            if i == 1 {
                residual = linear(ctx, hidden, &self.acoustic_projection)?;
            }
            let extended = ops::elementwise::concat_columns(ctx, &[&residual, addend])?;
            let extended_f32 = ctx.allocate_output(extended.shape().clone(), DType::F32)?;
            ops::quantization::cast(ctx, &extended, &extended_f32)?;
            let mut scores = ctx.allocate_output(vec![rows, VOCAB].into(), DType::F32)?;
            ops::gemm(
                ctx,
                ops::GemmArgs::new(&extended_f32, &table.scores, &mut scores),
            )?;
            let indices = ctx.allocate_output(vec![rows].into(), DType::I32)?;
            ops::argmax_rows(ctx, &scores, &indices)?;
            transfers::copy_i32_column(ctx, &indices, &output, i)?;
            if i > 0 && i + 1 < self.tables.len() {
                let neg_embedding = ctx.allocate_output(residual.shape().clone(), DType::BF16)?;
                ops::embedding_gather(ctx, &table.embeddings, &indices, &neg_embedding)?;
                let next = ctx.allocate_output(residual.shape().clone(), DType::BF16)?;
                ops::elementwise_add(ctx, &residual, &neg_embedding, &next)?;
                residual = next;
            }
        }
        Ok(output)
    }
}

impl Codebook {
    fn load(
        ctx: &CudaContext,
        raw: &HashMap<String, Tensor>,
        prefix: &str,
        layer: usize,
    ) -> Result<Self> {
        let prefix = format!("{prefix}.layers.{layer}.codebook");
        let read = |key: &str, dims: &[usize]| -> Result<&[f32]> {
            let key = format!("{prefix}.{key}");
            let tensor = raw
                .get(&key)
                .ok_or_else(|| Error::Other(format!("missing Mimi codebook {key}")))?;
            if tensor.dtype() != DType::F32 || tensor.shape().dims() != dims {
                return Err(Error::Other(format!("invalid Mimi codebook weight {key}")));
            }
            tensor.as_f32()
        };
        let counts = read("cluster_usage", &[VOCAB])?;
        let sums = read("embed_sum", &[VOCAB, CODEBOOK_DIM])?;
        let mut neg_embeddings = Vec::with_capacity(VOCAB * CODEBOOK_DIM);
        let mut scores = vec![0.0; SCORE_WIDTH * VOCAB];
        for (i, (sum, &count)) in sums.chunks_exact(CODEBOOK_DIM).zip(counts).enumerate() {
            let count = bf16::from_f32(count)
                .to_f32()
                .max(bf16::from_f32(1e-5).to_f32());
            let mut norm = 0.0;
            for (j, &value) in sum.iter().enumerate() {
                let value = bf16::from_f32(bf16::from_f32(value).to_f32() / count).to_f32();
                if !value.is_finite() {
                    return Err(Error::Other(format!("non-finite Mimi codebook {prefix}")));
                }
                neg_embeddings.push(bf16::from_f32(-value));
                scores[j * VOCAB + i] = 2.0 * value;
                norm += value * value;
            }
            scores[CODEBOOK_DIM * VOCAB + i] = -norm;
        }
        Ok(Self {
            embeddings: transfers::to_cuda_on(
                ctx,
                &Tensor::from_bf16(vec![VOCAB, CODEBOOK_DIM], &neg_embeddings)?,
            )?,
            scores: transfers::to_cuda_on(
                ctx,
                &Tensor::from_f32(vec![SCORE_WIDTH, VOCAB], &scores)?,
            )?,
        })
    }
}
