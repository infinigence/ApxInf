//! MiniCPM5-2B checkpoint mapping. Copied from `llama/weights.rs` and renamed
//! for this family: explicit 2B shapes, BF16-only, untied embedding/head.
use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};

use super::config::Config;

pub struct Weights {
    pub token_embedding: Tensor,
    pub layers: Vec<LayerWeights>,
    pub output_norm_weight: Tensor,
    pub output_weight: Tensor,
}

pub struct LayerWeights {
    pub attn_norm_weight: Tensor,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub ffn_norm_weight: Tensor,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
    /// Fused `[hidden, q_dim + 2*kv_dim]` = concat(wq, wk, wv).
    pub qkv_packed: Option<Tensor>,
    /// Fused `[hidden, 2*intermediate]` = concat(w_gate, w_up).
    pub gate_up_packed: Option<Tensor>,
    /// `[hidden, 2*intermediate]` with each gate256 tile immediately followed
    /// by its matching up256 tile: the weight layout the fused SwiGLU epilogue
    /// consumes. Column order differs from `gate_up_packed`; both exist because
    /// the plain GEMM is still faster above `FUSED_SWIGLU_MAX_M`.
    pub gate_up_fused: Option<Tensor>,
}

impl Weights {
    pub fn load(config: &Config, mut tensors: HashMap<String, Tensor>) -> Result<Self> {
        let hidden = config.hidden_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            layers.push(LayerWeights {
                attn_norm_weight: take_vector(
                    &mut tensors,
                    &format!("{prefix}.input_layernorm.weight"),
                    hidden,
                )?,
                wq: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    q_dim,
                    hidden,
                )?,
                wk: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    kv_dim,
                    hidden,
                )?,
                wv: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    kv_dim,
                    hidden,
                )?,
                wo: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.self_attn.o_proj.weight"),
                    hidden,
                    q_dim,
                )?,
                ffn_norm_weight: take_vector(
                    &mut tensors,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    hidden,
                )?,
                w_gate: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.mlp.gate_proj.weight"),
                    inter,
                    hidden,
                )?,
                w_up: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.mlp.up_proj.weight"),
                    inter,
                    hidden,
                )?,
                w_down: take_matrix(
                    &mut tensors,
                    &format!("{prefix}.mlp.down_proj.weight"),
                    hidden,
                    inter,
                )?,
                qkv_packed: None,
                gate_up_packed: None,
                gate_up_fused: None,
            });
        }

        let output_weight = take_matrix(&mut tensors, "lm_head.weight", vocab, hidden)?;
        // Embedding gather is row lookup on the checkpoint [vocab, hidden] table.
        let token_embedding =
            take_vector_2d(&mut tensors, "model.embed_tokens.weight", vocab, hidden)?;
        Ok(Weights {
            token_embedding,
            layers,
            output_norm_weight: take_vector(&mut tensors, "model.norm.weight", hidden)?,
            output_weight,
        })
    }
}

fn take_vector(map: &mut HashMap<String, Tensor>, name: &str, len: usize) -> Result<Tensor> {
    let tensor = map
        .remove(name)
        .ok_or_else(|| Error::Other(format!("missing MiniCPM5 weight {name}")))?;
    if tensor.dtype() != DType::BF16 || tensor.shape().dims() != [len] {
        return Err(Error::Other(format!(
            "MiniCPM5 weight {name}: expected BF16 [{len}], got {} {:?}",
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(tensor)
}

fn take_vector_2d(
    map: &mut HashMap<String, Tensor>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Tensor> {
    let tensor = map
        .remove(name)
        .ok_or_else(|| Error::Other(format!("missing MiniCPM5 weight {name}")))?;
    if tensor.dtype() != DType::BF16 || tensor.shape().dims() != [rows, cols] {
        return Err(Error::Other(format!(
            "MiniCPM5 weight {name}: expected BF16 [{rows}, {cols}], got {} {:?}",
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(tensor)
}

/// Hugging Face linear weights are `[out, in]`; the family stores `[in, out]`.
fn take_matrix(
    map: &mut HashMap<String, Tensor>,
    name: &str,
    out: usize,
    input: usize,
) -> Result<Tensor> {
    let tensor = map
        .remove(name)
        .ok_or_else(|| Error::Other(format!("missing MiniCPM5 weight {name}")))?;
    if tensor.dtype() != DType::BF16 || tensor.shape().dims() != [out, input] {
        return Err(Error::Other(format!(
            "MiniCPM5 weight {name}: expected BF16 [{out}, {input}], got {} {:?}",
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    transpose_bf16(&tensor)
}

fn transpose_bf16(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    let [rows, cols] = [dims[0], dims[1]];
    let data = tensor.as_bf16()?;
    let mut out = vec![half::bf16::from_f32(0.0); rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = data[i * cols + j];
        }
    }
    Tensor::from_bf16(vec![cols, rows], &out)
}
