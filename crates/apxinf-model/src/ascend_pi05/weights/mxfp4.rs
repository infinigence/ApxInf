//! MXFP4 (W4A4) preparation for the PI0.5 towers (Ascend 950PR).
//!
//! Unlike `fp8_static`, there is no quantized checkpoint: the canonical BF16
//! language weights are RTN-quantized at load time into packed E2M1 codes
//! (low nibble first) plus OCP-MX E8M0 block scales (one byte per 32-element
//! block, `byte = exponent + 127`, `exponent = floor(log2(amax)) - 2`). The
//! recipe and quantization rules match the `aclnnDynamicMxQuant` kernel
//! bit-exactly (verified against the CANN 9.1.0 probe on Ascend950PR).
//!
//! An offline MXFP4 checkpoint (the same `qweight`/`weight_scale` schema the
//! `fp8-mixed6` recipe uses: packed E2M1 codes as `U8 [out, in/2]` plus E8M0
//! scale bytes `U8 [out, in/32]`) is auto-detected and loaded untouched,
//! skipping the load-time RTN entirely. [`offline_checkpoint_present`] probes
//! the language tower; [`offline_checkpoint_full_present`] probes all three
//! towers. The online RTN path remains the legacy fallback for canonical BF16
//! checkpoints (language-only scope).
//!
//! Scope (full-domain recipe, aligned with the offline exporter's
//! `ckpt_mxfp4_w4a4`): all 414 quantizable Linear sites — ViT 162 (27 layers ×
//! q/k/v/out_proj/fc1/fc2), LLM 126 (18 × 7), DiT/action expert 126 (18 × 7).
//! Connector, ActionIO (action_in/out_proj, time_mlp_in/out), adarms_dense,
//! norms/embed/lm_head stay BF16. Weights: MXFP4 E2M1 block-32 with E8M0
//! scales, pure RTN (smooth off). Activations: runtime dynamic per-token MX
//! quantization (block 32). Runtime dispatch happens in
//! `model/blocks/mxfp4.rs` / `model/blocks/bf16_cann.rs` via
//! `aclnnDynamicMxQuant` + `aclnnQuantMatmulV5`.
//!
//! Layout: weights keep the reference `[N, K]` (out, in) orientation, so the
//! packed codes are `[N, K/2]` and scales `[N, K/32]`; `aclnnQuantMatmulV5`
//! consumes them with `transposeX2`. `K % 64 == 0` is required by the MX
//! block-scale layout (`[K/64, 2]` scale groups).
use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};

use super::host::{add_one, take, transpose_2d};
use super::{
    ActionLayerWeights, Bf16DeviceActionLayer, Bf16DeviceLanguageLayer, Bf16DeviceLayerNorm,
    Bf16DeviceVisionBlock, Bf16LinearWeights, GemmaAttentionWeights, GemmaMlpWeights,
    LanguageLayerWeights, LayerNormWeights, LinearWeights, VisionBlockWeights,
};
use crate::ascend_pi05::backend::{self, Context};
use crate::ascend_pi05::Pi05Config;

// --- Host side: RTN quantization of canonical BF16 weights ---

/// E2M1 representable magnitudes (OCP MX FP4).
const E2M1_VALS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Encode one value to its 4-bit E2M1 code; midpoints round away from zero
/// (matching the `round` mode of `aclnnDynamicMxQuant`).
fn encode_e2m1(v: f32) -> u8 {
    let sign = if v < 0.0 { 8 } else { 0 };
    let a = v.abs().min(6.0);
    let mut best = 0usize;
    let mut best_dist = f32::MAX;
    for (i, &cand) in E2M1_VALS.iter().enumerate() {
        let d = (a - cand).abs();
        if d < best_dist - 1e-9 || (d - best_dist).abs() <= 1e-9 && cand > E2M1_VALS[best] {
            best_dist = d;
            best = i;
        }
    }
    (sign | best as u8) as u8
}

/// RTN-quantize `n x k` F32 values (exact BF16 payloads) into packed E2M1
/// codes (`n * k/2` bytes, low nibble first) and E8M0 scales (`n * k/32`
/// bytes). Mirrors the verified `aclnnDynamicMxQuant` reference.
fn rtn_quantize_mx(values: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if k == 0 || k % 64 != 0 || values.len() != n * k {
        return Err(Error::Other(format!(
            "MXFP4 RTN requires n*k == {} values with k%64==0 (got {})",
            n * k,
            values.len()
        )));
    }
    let mut codes = vec![0u8; n * (k / 2)];
    let mut scales = vec![0u8; n * (k / 32)];
    for r in 0..n {
        for b in 0..k / 32 {
            let block = &values[r * k + b * 32..r * k + b * 32 + 32];
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let exp = if amax == 0.0 {
                0
            } else {
                (amax.log2().floor() as i32 - 2).clamp(-127, 127)
            };
            scales[r * (k / 32) + b] = (exp + 127) as u8;
            let scale = (exp as f32).exp2();
            for i in 0..32 {
                let q = (block[i] / scale).clamp(-6.0, 6.0);
                let code = encode_e2m1(q);
                let byte = r * (k / 2) + b * 16 + i / 2;
                if i % 2 == 0 {
                    codes[byte] = code;
                } else {
                    codes[byte] |= code << 4;
                }
            }
        }
    }
    Ok((codes, scales))
}

/// Quantize one canonical `[N, K]` BF16 weight into MXFP4 payloads.
fn quantize_linear(weight: &Tensor, name: &str) -> Result<LinearWeights> {
    let dims = weight.shape().dims();
    if dims.len() != 2 || weight.dtype() != DType::BF16 || dims[1] % 64 != 0 {
        return Err(Error::Other(format!(
            "MXFP4 weight {name}: expected BF16 [N, K] with K%64==0, got {:?} {:?}",
            weight.dtype(),
            dims
        )));
    }
    let (n, k) = (dims[0] as usize, dims[1] as usize);
    let values = weight.to_f32_vec()?;
    let (codes, scales) = rtn_quantize_mx(&values, n, k)?;
    Ok(LinearWeights {
        weight: Tensor::from_e2m1_pairs(vec![n, k / 2], &codes)?,
        bias: None,
        weight_scale: Tensor::from_e8m0(vec![n, k / 32], &scales)?,
        fp8_dynamic: false,
    })
}

/// Load and online-quantize the 126 language linears of the MXFP4 recipe.
///
/// Norm scales keep the learned `1 + weight` form and are applied at runtime;
/// they are never folded into the quantized weights (same policy as
/// `fp8_static`).
pub(super) fn load_language_layers(
    config: &Pi05Config,
    tensors: &mut HashMap<String, Tensor>,
    language_prefix: &str,
) -> Result<Vec<LanguageLayerWeights>> {
    let mut layers = Vec::with_capacity(config.language.depth);
    for layer in 0..config.language.depth {
        let p = format!("{language_prefix}.layers.{layer}");
        let attention_scale = add_one(take(tensors, &format!("{p}.input_layernorm.weight"))?)?;
        let mlp_scale =
            add_one(take(tensors, &format!("{p}.post_attention_layernorm.weight"))?)?;
        let mut mx_linear = |name: &str| -> Result<LinearWeights> {
            let weight = take(tensors, &format!("{p}.{name}.weight"))?;
            quantize_linear(&weight, name)
        };
        layers.push(LanguageLayerWeights {
            input_norm_scale: attention_scale,
            attention: GemmaAttentionWeights {
                q: mx_linear("self_attn.q_proj")?,
                k: mx_linear("self_attn.k_proj")?,
                v: mx_linear("self_attn.v_proj")?,
                output: mx_linear("self_attn.o_proj")?,
            },
            post_attention_norm_scale: mlp_scale,
            mlp: GemmaMlpWeights {
                gate: mx_linear("mlp.gate_proj")?,
                up: mx_linear("mlp.up_proj")?,
                down: mx_linear("mlp.down_proj")?,
            },
        });
    }
    Ok(layers)
}

/// True when the checkpoint stores pre-quantized MXFP4 payloads
/// (`{language_prefix}.layers.0.self_attn.q_proj.qweight`) instead of the
/// canonical BF16 weights. SafeTensors has no sub-byte float dtype, so the
/// packed E2M1 codes travel as `U8` and the loader maps them to
/// [`DType::E2M1Pair`]; the `qweight` suffix is the schema marker shared with
/// the offline `fp8-mixed6` recipe.
pub(super) fn offline_checkpoint_present(
    tensors: &HashMap<String, Tensor>,
    language_prefix: &str,
) -> bool {
    tensors.contains_key(&format!(
        "{language_prefix}.layers.0.self_attn.q_proj.qweight"
    ))
}

/// Take a checkpoint `weight_scale` tensor and re-tag it as [`DType::E8M0`].
///
/// SafeTensors stores the E8M0 exponent bytes as `U8`, which
/// `apxinf_loader::safetensors::parse_dtype` maps to `E2M1Pair` (the mapping
/// assumes every `U8` tensor is packed FP4). The payload is identical — one
/// byte per 32-element block — so the re-tag is a zero-copy view of the same
/// bytes; a checkpoint that already carries a true `E8M0` tensor passes
/// through untouched.
fn take_e8m0_scale(tensors: &mut HashMap<String, Tensor>, name: &str) -> Result<Tensor> {
    let tensor = take(tensors, name)?;
    match tensor.dtype() {
        DType::E8M0 => Ok(tensor),
        DType::E2M1Pair => {
            Tensor::from_e8m0(tensor.shape().dims().to_vec(), tensor.as_e2m1_pairs()?)
        }
        other => Err(Error::Other(format!(
            "MXFP4 offline weight_scale {name}: expected U8 (E8M0) bytes, got {other}"
        ))),
    }
}

/// Load the 126 language linears from an offline MXFP4 checkpoint: the packed
/// E2M1 codes and E8M0 block scales are uploaded untouched, exactly like
/// [`super::fp8_static::load_language_layers`] does for `fp8-mixed6`. No
/// quantization happens here, so load time is bounded by safetensors IO plus
/// the H2D upload instead of the load-time RTN scan.
///
/// Contract (matches the offline exporter, `linear_mx.py`):
/// - `{p}.{name}.qweight`: `U8 [out, in/2]` packed E2M1 codes, reference
///   `[N, K]` orientation (not transposed);
/// - `{p}.{name}.weight_scale`: `U8 [out, in/32]` E8M0 exponent bytes;
/// - norm weights keep the learned `1 + weight` form, applied at runtime.
pub(super) fn load_language_layers_offline(
    config: &Pi05Config,
    tensors: &mut HashMap<String, Tensor>,
    language_prefix: &str,
) -> Result<Vec<LanguageLayerWeights>> {
    let mut layers = Vec::with_capacity(config.language.depth);
    for layer in 0..config.language.depth {
        let p = format!("{language_prefix}.layers.{layer}");
        let attention_scale = add_one(take(tensors, &format!("{p}.input_layernorm.weight"))?)?;
        let mlp_scale =
            add_one(take(tensors, &format!("{p}.post_attention_layernorm.weight"))?)?;
        let mut mx_linear = |name: &str| -> Result<LinearWeights> {
            let weight = take(tensors, &format!("{p}.{name}.qweight"))?;
            if weight.dtype() != DType::E2M1Pair {
                return Err(Error::Other(format!(
                    "MXFP4 offline weight {name}: expected packed E2M1 codes \
                     (U8 [out, in/2]), got {:?} {:?}",
                    weight.dtype(),
                    weight.shape().dims()
                )));
            }
            let weight_scale = take_e8m0_scale(tensors, &format!("{p}.{name}.weight_scale"))?;
            Ok(LinearWeights {
                weight,
                bias: None,
                weight_scale,
                fp8_dynamic: false,
            })
        };
        layers.push(LanguageLayerWeights {
            input_norm_scale: attention_scale,
            attention: GemmaAttentionWeights {
                q: mx_linear("self_attn.q_proj")?,
                k: mx_linear("self_attn.k_proj")?,
                v: mx_linear("self_attn.v_proj")?,
                output: mx_linear("self_attn.o_proj")?,
            },
            post_attention_norm_scale: mlp_scale,
            mlp: GemmaMlpWeights {
                gate: mx_linear("mlp.gate_proj")?,
                up: mx_linear("mlp.up_proj")?,
                down: mx_linear("mlp.down_proj")?,
            },
        });
    }
    Ok(layers)
}

// --- Full-domain offline MXFP4 (ViT + LLM + DiT, 414 sites) ---

/// The MX ops consume K padded to a multiple of 64 (E8M0 scale bytes are fed
/// to the op as pairs, `[K/64, 2]`). A site whose logical K is not a multiple
/// of 64 (PI0.5 ViT fc2: 4304 -> 4352) is stored zero-padded in the
/// checkpoint, and the runtime zero-pads activations to the same width before
/// `aclnnDynamicMxQuant`. Mirrors lerobot `lowbit_kernel.mx_padded_in_features`.
pub(super) fn mx_padded_in_features(in_features: usize) -> usize {
    (in_features + 63) / 64 * 64
}

/// True when the checkpoint carries the full-domain offline MXFP4 schema:
/// every probe key exists (one `q_proj.qweight` per tower: ViT, LLM, DiT).
pub(super) fn offline_checkpoint_full_present(
    tensors: &HashMap<String, Tensor>,
    probes: &[String],
) -> bool {
    probes
        .iter()
        .all(|probe| tensors.contains_key(probe))
}

/// Take one offline MXFP4 linear: packed E2M1 `qweight` `[N, K/2]` + E8M0
/// `weight_scale` `[N, K/32]` (+ optional BF16 `bias`; the ViT quantized
/// sites carry one, gemma-style expert/language sites do not). K is the
/// kernel (zero-padded) width as stored by the exporter.
pub(super) fn take_mx_linear(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    has_bias: bool,
) -> Result<LinearWeights> {
    let weight = take(tensors, &format!("{name}.qweight"))?;
    if weight.dtype() != DType::E2M1Pair {
        return Err(Error::Other(format!(
            "MXFP4 offline weight {name}: expected packed E2M1 codes (U8 [out, in/2]), got {:?} {:?}",
            weight.dtype(),
            weight.shape().dims()
        )));
    }
    let weight_scale = take_e8m0_scale(tensors, &format!("{name}.weight_scale"))?;
    let bias = if has_bias {
        Some(take(tensors, &format!("{name}.bias"))?)
    } else {
        None
    };
    Ok(LinearWeights {
        weight,
        bias,
        weight_scale,
        fp8_dynamic: false,
    })
}

// --- Device side: host weights -> Bf16LinearWeights with MXFP4 payloads ---

/// Upload one MXFP4 linear: packed E2M1 codes plus E8M0 block scales.
pub(super) fn from_host(linear: &LinearWeights, ctx: &Context) -> Result<Bf16LinearWeights> {
    from_host_parts(&[linear], ctx)
}

/// Concatenate projections along the output (row) dimension and upload the
/// combined codes with concatenated scales. Mirrors `fp8_static::from_host_parts`:
/// rows stack along `N`, keeping the packed `[N, K/2]` / `[N, K/32]` layout.
pub(super) fn from_host_parts(
    linears: &[&LinearWeights],
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    if linears.is_empty() {
        return Err(Error::Other("cannot pack an empty MXFP4 linear group".into()));
    }
    if !linears
        .iter()
        .all(|l| l.weight.dtype() == DType::E2M1Pair && l.bias.is_none())
    {
        return Err(Error::Other(
            "MXFP4 linear groups require E2M1Pair weights and no bias".into(),
        ));
    }
    let weight = backend::to_device(
        ctx,
        &concat_mx_rows(
            &linears
                .iter()
                .map(|linear| &linear.weight)
                .collect::<Vec<_>>(),
        )?,
    )?;
    let scale_total: usize = linears
        .iter()
        .map(|l| l.weight_scale.shape().dims()[0] as usize)
        .sum();
    let mut scale_values = Vec::with_capacity(scale_total * (linears[0].weight_scale.shape().dims()[1] as usize));
    for linear in linears {
        if linear.weight_scale.dtype() != DType::E8M0 {
            return Err(Error::Other("MXFP4 linear groups require E8M0 scales".into()));
        }
        scale_values.extend_from_slice(linear.weight_scale.as_e8m0()?);
    }
    let scale_cols = linears[0].weight_scale.shape().dims()[1] as usize;
    let scale_host = Tensor::from_e8m0(vec![scale_total, scale_cols], &scale_values)?;
    Ok(Bf16LinearWeights {
        weight,
        channel_scales: Some(backend::to_device(ctx, &scale_host)?),
        bias: None,
    })
}

/// Pack the gate and up projections with their columns interleaved in blocks of
/// `chunk`, keeping the packed MXFP4 payload (E2M1 code bytes + E8M0 block
/// scales). Column blocks are interleaved as
/// `[gate_chunk0 | up_chunk0 | gate_chunk1 | up_chunk1 ...]`, exactly the layout
/// [`Bf16LinearWeights::from_host_gate_up_interleaved`] produces for the BF16
/// build, so the GeGLU consumers (`gelu(left) * right`) read the same activation
/// columns without a permutation kernel.
///
/// Codes pack two elements per byte, so a `chunk`-column block owns `chunk / 2`
/// code bytes; E8M0 scales carry one byte per 32-element block, so it owns
/// `chunk / 32` scale bytes.
pub(super) fn from_host_gate_up_interleaved_mx(
    up: &LinearWeights,
    gate: &LinearWeights,
    chunk: usize,
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    for (name, l) in [("up", up), ("gate", gate)] {
        if l.weight.dtype() != DType::E2M1Pair {
            return Err(Error::Other(format!(
                "MXFP4 interleaved gate/up: {name} must carry packed E2M1 codes, got {:?}",
                l.weight.dtype()
            )));
        }
        if l.weight_scale.dtype() != DType::E8M0 {
            return Err(Error::Other(format!(
                "MXFP4 interleaved gate/up: {name} must carry E8M0 scales, got {:?}",
                l.weight_scale.dtype()
            )));
        }
        if l.bias.is_some() {
            return Err(Error::Other(
                "MXFP4 interleaved gate/up requires bias-free projections".into(),
            ));
        }
    }
    if chunk == 0 || chunk % 64 != 0 {
        return Err(Error::Other(format!(
            "MXFP4 interleaved gate/up: chunk {chunk} must be a nonzero multiple of 64"
        )));
    }
    // Packed MXFP4 payloads keep the reference `[N, K/2]` orientation, so the
    // interleaved axis is the output axis N (rows of the code matrix), exactly
    // like the BF16 packer interleaves its `[K, N]` output columns.
    let dims = up.weight.shape().dims().to_vec();
    let gdims = gate.weight.shape().dims().to_vec();
    if dims.len() != 2 || gdims != dims {
        return Err(Error::Other(format!(
            "interleaved gate/up weights must share a 2-D shape: {dims:?} vs {gdims:?}"
        )));
    }
    let (n, code_cols) = (dims[0], dims[1]);
    if n % chunk != 0 {
        return Err(Error::Other(format!(
            "MXFP4 interleaved gate/up: chunk {chunk} does not divide the output width {n}"
        )));
    }
    let blocks = n / chunk;
    let gate_codes = gate.weight.as_e2m1_pairs()?;
    let up_codes = up.weight.as_e2m1_pairs()?;
    let gate_scales = gate.weight_scale.as_e8m0()?;
    let up_scales = up.weight_scale.as_e8m0()?;
    let scale_cols = gate.weight_scale.shape().dims()[1] as usize;
    let mut codes = Vec::with_capacity(2 * n * code_cols);
    let mut scales_v = Vec::with_capacity(2 * n * scale_cols);
    for b in 0..blocks {
        let src_row = b * chunk;
        let src_code = src_row * code_cols;
        let src_scale = src_row * scale_cols;
        let span_code = chunk * code_cols;
        let span_scale = chunk * scale_cols;
        codes.extend_from_slice(&gate_codes[src_code..src_code + span_code]);
        codes.extend_from_slice(&up_codes[src_code..src_code + span_code]);
        scales_v.extend_from_slice(&gate_scales[src_scale..src_scale + span_scale]);
        scales_v.extend_from_slice(&up_scales[src_scale..src_scale + span_scale]);
    }
    let weight_host = Tensor::from_e2m1_pairs(vec![2 * n, code_cols], &codes)?;
    let scale_host = Tensor::from_e8m0(vec![2 * n, scale_cols], &scales_v)?;
    Ok(Bf16LinearWeights {
        weight: backend::to_device(ctx, &weight_host)?,
        channel_scales: Some(backend::to_device(ctx, &scale_host)?),
        bias: None,
    })
}

/// Concatenate packed-E2M1 matrices along their output axis: each row is one
/// output channel (`K/2` bytes), so codes stack along axis 0. All inputs must
/// share `K`.
fn concat_mx_rows(tensors: &[&Tensor]) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::Other("empty tensor concatenation".into()))?;
    let dims = first.shape().dims();
    if dims.len() != 2 || first.dtype() != DType::E2M1Pair {
        return Err(Error::Other(
            "MXFP4 packed groups require 2D E2M1Pair codes".into(),
        ));
    }
    let cols = dims[1];
    let mut total_rows = 0usize;
    let mut output = Vec::new();
    for tensor in tensors {
        let d = tensor.shape().dims();
        if d.len() != 2 || d[1] != cols || tensor.dtype() != DType::E2M1Pair {
            return Err(Error::Other(
                "MXFP4 packed group column dimensions differ".into(),
            ));
        }
        total_rows += d[0];
        output.extend_from_slice(tensor.as_e2m1_pairs()?);
    }
    Tensor::from_e2m1_pairs(vec![total_rows, cols], &output)
}

// --- Language layer assembly (device tree) ---

/// Materialize one fully-MXFP4 language layer: QKV and gate/up are packed into
/// single GEMMs; the split gate/up halves mirror the BF16 assembly so the
/// language block's `channel_scales` probe keeps this layer on the MXFP4 GeGLU
/// dispatch.
///
/// The checkpoint path pre-quantizes in [`load_language_layers`]; the
/// synthetic-weights path hands us canonical BF16 linears, so any BF16 weight
/// still present is RTN-quantized here (both paths converge on E2M1Pair).
pub(super) fn device_language_layer(
    weights: &LanguageLayerWeights,
    ctx: &Context,
) -> Result<Bf16DeviceLanguageLayer> {
    let mx = |l: &LinearWeights| -> Result<LinearWeights> {
        if l.weight.dtype() == DType::BF16 {
            // Synthetic/BF16 canonical weights arrive as `[in, out]` (with an
            // optional bias); the MX recipe consumes `[out, in]` codes with
            // `transposeX2` and carries no bias, so transpose and drop it.
            let t = transpose_2d(&l.weight)?;
            quantize_linear(&t, "language")
        } else if l.weight.dtype() == DType::E2M1Pair {
            Ok(LinearWeights {
                weight: l.weight.clone(),
                bias: None,
                weight_scale: l.weight_scale.clone(),
                fp8_dynamic: false,
            })
        } else {
            Err(Error::Other(format!(
                "mxfp4 language linear has unsupported dtype {}",
                l.weight.dtype()
            )))
        }
    };
    let q = mx(&weights.attention.q)?;
    let k = mx(&weights.attention.k)?;
    let v = mx(&weights.attention.v)?;
    let o = mx(&weights.attention.output)?;
    let gate = mx(&weights.mlp.gate)?;
    let up = mx(&weights.mlp.up)?;
    let down = mx(&weights.mlp.down)?;
    Ok(Bf16DeviceLanguageLayer {
        input_norm_scale: super::bf16_to_device(&weights.input_norm_scale, ctx)?,
        qkv: from_host_parts(&[&q, &k, &v], ctx)?,
        output: from_host(&o, ctx)?,
        post_attention_norm_scale: super::bf16_to_device(&weights.post_attention_norm_scale, ctx)?,
        // `[up | gate]` row concatenation: the MXFP4 GeGLU consumers
        // (`gate_up_geglu_mx_quant`, `action_gateup_geglu_quant`) read the first
        // half as the linear branch and the second as the GELU branch, matching
        // the reference MXFP4 assembly. This differs from the BF16 backbone,
        // whose kernels want the two halves interleaved in 128-column chunks.
        gate_up: from_host_parts(&[&up, &gate], ctx)?,
        gate: from_host(&gate, ctx)?,
        up: from_host(&up, ctx)?,
        down: from_host(&down, ctx)?,
        // FP8-only fused gate/up payloads; the MXFP4 path packs gate_up above.
        gate_up_packed_weight: None,
        gate_up_packed_scales: None,
    })
}

// --- Full-domain device assembly (ViT + DiT) ---

/// Upload one MX linear: packed E2M1 codes + E8M0 block scales (+ packed BF16
/// bias when the site carries one). A synthetic BF16 linear is uploaded
/// untouched — the runtime dtype dispatch then keeps it on the BF16 kernels,
/// so synthetic probes never RTN-quantize ViT/DiT weights.
fn mx_linear_to_device(l: &LinearWeights, ctx: &Context) -> Result<Bf16LinearWeights> {
    if l.weight.dtype() == DType::E2M1Pair {
        if l.bias.is_some() {
            from_host_parts_bias(&[l], ctx)
        } else {
            from_host(l, ctx)
        }
    } else {
        Bf16LinearWeights::from_host(l, ctx)
    }
}

/// Convert a BF16 bias vector to F32 for the MXFP4 QMM bias operand (the
/// vendor `aclnnQuantMatmulV5` MX path only accepts DT_FLOAT bias). Runs at
/// load time, outside the captured graph.
fn cast_bias_f32(linear: Bf16LinearWeights, ctx: &Context) -> Result<Bf16LinearWeights> {
    let Some(bias) = linear.bias.as_ref() else {
        return Ok(linear);
    };
    if bias.dtype() == DType::F32 {
        return Ok(linear);
    }
    let mut out = ctx.allocate_output(bias.shape().clone(), DType::F32)?;
    crate::ascend_pi05::backend::ops::cast(ctx, bias, DType::F32, &mut out)?;
    Ok(Bf16LinearWeights {
        weight: linear.weight,
        channel_scales: linear.channel_scales,
        bias: Some(out),
    })
}

/// Like [`from_host_parts`] but keeps a packed BF16 bias when every member
/// carries one (the ViT quantized sites). Bias order matches the code-row
/// stacking ([q, k, v] etc.).
pub(super) fn from_host_parts_bias(
    linears: &[&LinearWeights],
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    if linears.is_empty() {
        return Err(Error::Other("cannot pack an empty MXFP4 linear group".into()));
    }
    for linear in linears {
        if linear.weight.dtype() != DType::E2M1Pair {
            return Err(Error::Other("MXFP4 linear groups require E2M1Pair weights".into()));
        }
        if linear.weight_scale.dtype() != DType::E8M0 {
            return Err(Error::Other("MXFP4 linear groups require E8M0 scales".into()));
        }
    }
    let any_bias = linears.iter().any(|l| l.bias.is_some());
    if any_bias && !linears.iter().all(|l| l.bias.is_some()) {
        return Err(Error::Other("cannot pack MXFP4 projections with mixed bias presence".into()));
    }
    let weight = backend::to_device(
        ctx,
        &concat_mx_rows(
            &linears
                .iter()
                .map(|linear| &linear.weight)
                .collect::<Vec<_>>(),
        )?,
    )?;
    let scale_total: usize = linears
        .iter()
        .map(|l| l.weight_scale.shape().dims()[0] as usize)
        .sum();
    let scale_cols = linears[0].weight_scale.shape().dims()[1] as usize;
    let mut scale_values = Vec::with_capacity(scale_total * scale_cols);
    for linear in linears {
        scale_values.extend_from_slice(linear.weight_scale.as_e8m0()?);
    }
    let scale_host = Tensor::from_e8m0(vec![scale_total, scale_cols], &scale_values)?;
    let bias = if any_bias {
        let mut values = Vec::new();
        for linear in linears {
            let b = linear
                .bias
                .as_ref()
                .ok_or_else(|| Error::Other("mixed MXFP4 bias presence".into()))?;
            if b.dtype() != DType::BF16 || b.shape().dims().len() != 1 {
                return Err(Error::Other("MXFP4 packed biases must be BF16 vectors".into()));
            }
            values.extend_from_slice(b.as_bf16()?);
        }
        Some(backend::to_device(
            ctx,
            &Tensor::from_bf16(vec![values.len()], &values)?,
        )?)
    } else {
        None
    };
    Ok(Bf16LinearWeights {
        weight,
        channel_scales: Some(backend::to_device(ctx, &scale_host)?),
        bias,
    })
}

/// Materialize one MXFP4 vision block. ViT quantized sites carry BF16 bias:
/// qkv packs [q, k, v] with the packed bias; output/fc1/fc2 keep their own
/// biases (QMM V5 has no bias epilogue — the block code adds them after the
/// GEMM). fc2's codes/scales use the zero-padded kernel width (4304 -> 4352).
pub(super) fn device_vision_block(
    weights: &VisionBlockWeights,
    ctx: &Context,
) -> Result<Bf16DeviceVisionBlock> {
    let is_mx = |l: &LinearWeights| l.weight.dtype() == DType::E2M1Pair;
    let norm = |n: &LayerNormWeights| -> Result<Bf16DeviceLayerNorm> {
        Ok(Bf16DeviceLayerNorm {
            weight: super::bf16_to_device(&n.weight, ctx)?,
            bias: super::bf16_to_device(&n.bias, ctx)?,
        })
    };
    let qkv = if is_mx(&weights.q) {
        from_host_parts_bias(&[&weights.q, &weights.k, &weights.v], ctx)?
    } else {
        Bf16LinearWeights::from_host_parts(&[&weights.q, &weights.k, &weights.v], ctx)?
    };
    let fc1 = mx_linear_to_device(&weights.fc1, ctx)?;
    let fc2 = mx_linear_to_device(&weights.fc2, ctx)?;
    Ok(Bf16DeviceVisionBlock {
        norm1: norm(&weights.norm1)?,
        qkv,
        output: mx_linear_to_device(&weights.output, ctx)?,
        norm2: norm(&weights.norm2)?,
        fc1: if is_mx(&weights.fc1) { cast_bias_f32(fc1, ctx)? } else { fc1 },
        fc2: if is_mx(&weights.fc2) { cast_bias_f32(fc2, ctx)? } else { fc2 },
    })
}

/// Decode packed E2M1 codes + E8M0 block scales back into the exact BF16
/// `[N, K]` effective weight `W_eff` the W4A4 GEMM computes with. Mirrors
/// `rtn_quantize_mx`'s packing: 16 code bytes per 32-element block, low
/// nibble first, scale byte = exponent + 127.
fn dequant_mx_to_bf16(weight: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let cd = weight.shape().dims();
    if cd.len() != 2 || weight.dtype() != DType::E2M1Pair {
        return Err(Error::Other(
            "dequant expects E2M1Pair codes [N, K/2]".into(),
        ));
    }
    let sd = scale.shape().dims();
    if sd.len() != 2 || scale.dtype() != DType::E8M0 || sd[1] * 32 != cd[1] * 2 {
        return Err(Error::Other(format!(
            "dequant scale/codes geometry mismatch: codes {cd:?} scales {sd:?}"
        )));
    }
    let (n, k) = (cd[0], cd[1] * 2);
    let code_bytes = weight.as_e2m1_pairs()?;
    let scale_bytes = scale.as_e8m0()?;
    let mut out = Vec::with_capacity(n * k);
    for r in 0..n {
        for b in 0..k / 32 {
            let exp = scale_bytes[r * (k / 32) + b] as i32 - 127;
            let scale_f = (exp.clamp(-127, 127) as f32).exp2();
            for i in 0..32 {
                let byte = code_bytes[r * (k / 2) + b * 16 + i / 2];
                let code = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let mag = E2M1_VALS[(code & 0x07) as usize];
                let v = if code & 0x08 != 0 { -mag } else { mag };
                out.push(half::bf16::from_f32(v * scale_f));
            }
        }
    }
    Tensor::from_bf16(vec![n, k], &out)
}

/// Build one load-time shift-fold weight copy for an MX packed group:
/// dequantize each member `[N, K]` to BF16, row-stack in packing order,
/// then transpose to the `[in, Σout]` orientation `fold_shift_batched`
/// consumes. Host-side, one-time at upload (~11M elements per expert
/// layer for pi05).
fn fold_weight_from(linears: &[&LinearWeights], ctx: &Context) -> Result<Bf16LinearWeights> {
    let rows: Vec<Tensor> = linears
        .iter()
        .map(|l| dequant_mx_to_bf16(&l.weight, &l.weight_scale))
        .collect::<Result<Vec<_>>>()?;
    let cols = rows[0].shape().dims()[1];
    let total: usize = rows.iter().map(|t| t.shape().dims()[0]).sum();
    let mut values = Vec::with_capacity(total * cols);
    for row in &rows {
        values.extend_from_slice(row.as_bf16()?);
    }
    let stacked = Tensor::from_bf16(vec![total, cols], &values)?;
    let transposed = transpose_2d(&stacked)?;
    Ok(Bf16LinearWeights {
        weight: backend::to_device(ctx, &transposed)?,
        channel_scales: None,
        bias: None,
    })
}

/// Materialize one MXFP4 action-expert layer. Gemma-style sites carry no
/// bias (the adarms-folded qkv/gate_up biases are runtime tensors added by
/// the block code). gate_up packs [up, gate] exactly like the BF16/FP8
/// assembly so the standalone GeGLU computes up * gelu(gate).
pub(super) fn device_action_layer(
    weights: &ActionLayerWeights,
    ctx: &Context,
) -> Result<Bf16DeviceActionLayer> {
    let is_mx = |l: &LinearWeights| l.weight.dtype() == DType::E2M1Pair;
    let qkv = if is_mx(&weights.attention.q) {
        from_host_parts(
            &[&weights.attention.q, &weights.attention.k, &weights.attention.v],
            ctx,
        )?
    } else {
        Bf16LinearWeights::from_host_parts(
            &[&weights.attention.q, &weights.attention.k, &weights.attention.v],
            ctx,
        )?
    };
    // `[up | gate]` row concatenation, the layout the MXFP4 expert kernels read
    // (first half linear, second half GELU). The BF16 expert interleaves its
    // halves in 512-column chunks instead, so the two backbones do not share
    // this packing.
    let gate_up = if is_mx(&weights.mlp.up) {
        from_host_parts(&[&weights.mlp.up, &weights.mlp.gate], ctx)?
    } else {
        Bf16LinearWeights::from_host_gate_up_interleaved(
            &weights.mlp.up,
            &weights.mlp.gate,
            512,
            ctx,
        )?
    };
    // Shift-fold precompute copies: the load-time adarms fold GEMMs consume the
    // dequantized BF16 effective weights, never the packed codes.
    let fold_qkv = if is_mx(&weights.attention.q) {
        Some(fold_weight_from(
            &[
                &weights.attention.q,
                &weights.attention.k,
                &weights.attention.v,
            ],
            ctx,
        )?)
    } else {
        None
    };
    let fold_gate_up = if is_mx(&weights.mlp.up) {
        Some(fold_weight_from(&[&weights.mlp.up, &weights.mlp.gate], ctx)?)
    } else {
        None
    };
    Ok(Bf16DeviceActionLayer {
        input_modulation: Bf16LinearWeights::from_host(&weights.input_norm.modulation, ctx)?,
        qkv,
        output: mx_linear_to_device(&weights.attention.output, ctx)?,
        post_attention_modulation: Bf16LinearWeights::from_host(
            &weights.post_attention_norm.modulation,
            ctx,
        )?,
        gate_up,
        gate: mx_linear_to_device(&weights.mlp.gate, ctx)?,
        up: mx_linear_to_device(&weights.mlp.up, ctx)?,
        down: mx_linear_to_device(&weights.mlp.down, ctx)?,
        fold_qkv,
        fold_gate_up,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascend_pi05::GemmaVariantConfig;

    /// Minimal offline-schema fixture: depth-1 language tower whose linears
    /// all have K=64 (K/2 = 32 code bytes, K/32 = 2 scale bytes per row).
    /// `weight_scale` is stored as `E2M1Pair` to simulate the loader's
    /// `U8 -> E2M1Pair` mapping of the checkpoint's uint8 scale bytes.
    fn offline_fixture() -> (Pi05Config, HashMap<String, Tensor>) {
        let mut config = Pi05Config::default();
        config.language = GemmaVariantConfig {
            width: 64,
            depth: 1,
            mlp_dim: 64,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 64,
        };
        let prefix = "test.language_model";
        let mut tensors = HashMap::new();
        tensors.insert(
            format!("{prefix}.layers.0.input_layernorm.weight"),
            Tensor::from_f32(vec![64], &vec![0.0f32; 64]).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.layers.0.post_attention_layernorm.weight"),
            Tensor::from_f32(vec![64], &vec![0.0f32; 64]).unwrap(),
        );
        let codes = vec![0xABu8; 64 * 32];
        let scales = vec![127u8; 64 * 2];
        for name in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            tensors.insert(
                format!("{prefix}.layers.0.{name}.qweight"),
                Tensor::from_e2m1_pairs(vec![64, 32], &codes).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.layers.0.{name}.weight_scale"),
                Tensor::from_e2m1_pairs(vec![64, 2], &scales).unwrap(),
            );
        }
        (config, tensors)
    }

    #[test]
    fn offline_schema_is_detected() {
        let (config, tensors) = offline_fixture();
        let _ = &config;
        assert!(offline_checkpoint_present(&tensors, "test.language_model"));
        let mut canonical = HashMap::new();
        canonical.insert(
            "test.language_model.layers.0.self_attn.q_proj.weight".to_string(),
            Tensor::from_f32(vec![64, 64], &[0.0; 64 * 64]).unwrap(),
        );
        assert!(!offline_checkpoint_present(
            &canonical,
            "test.language_model"
        ));
    }

    #[test]
    fn offline_load_retains_payloads_and_retags_scales() {
        let (config, mut tensors) = offline_fixture();
        let layers =
            load_language_layers_offline(&config, &mut tensors, "test.language_model").unwrap();
        assert_eq!(layers.len(), 1);
        let gate = &layers[0].mlp.gate;
        // Packed codes pass through untouched (bytes + shape).
        assert_eq!(gate.weight.dtype(), DType::E2M1Pair);
        assert_eq!(gate.weight.shape().dims(), &[64, 32]);
        assert_eq!(gate.weight.as_e2m1_pairs().unwrap()[0], 0xAB);
        // uint8 scales are re-tagged E8M0 with identical payload.
        assert_eq!(gate.weight_scale.dtype(), DType::E8M0);
        assert_eq!(gate.weight_scale.shape().dims(), &[64, 2]);
        assert_eq!(gate.weight_scale.as_e8m0().unwrap(), &[127u8; 64 * 2]);
        assert!(!gate.fp8_dynamic);
        // Norm scales keep the learned `1 + weight` form.
        assert_eq!(layers[0].input_norm_scale.as_f32().unwrap(), &[1.0f32; 64]);
        // Every checkpoint tensor the loader knows was consumed.
        assert!(tensors.is_empty());
    }

    #[test]
    fn offline_load_passes_through_true_e8m0_scales() {
        let (config, mut tensors) = offline_fixture();
        // Replace one layer's q_proj scale with a true E8M0 tensor.
        tensors.insert(
            "test.language_model.layers.0.self_attn.q_proj.weight_scale".to_string(),
            Tensor::from_e8m0(vec![64, 2], &[126u8; 64 * 2]).unwrap(),
        );
        let layers =
            load_language_layers_offline(&config, &mut tensors, "test.language_model").unwrap();
        let q = &layers[0].attention.q;
        assert_eq!(q.weight_scale.dtype(), DType::E8M0);
        assert_eq!(q.weight_scale.as_e8m0().unwrap(), &[126u8; 64 * 2]);
    }

    #[test]
    fn offline_load_rejects_bf16_qweight() {
        let (config, mut tensors) = offline_fixture();
        tensors.insert(
            "test.language_model.layers.0.self_attn.q_proj.qweight".to_string(),
            Tensor::from_f32(vec![64, 32], &[0.0; 64 * 32]).unwrap(),
        );
        let err =
            load_language_layers_offline(&config, &mut tensors, "test.language_model").unwrap_err();
        assert!(
            err.to_string().contains("expected packed E2M1 codes"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn mx_padded_rounds_up_to_64() {
        assert_eq!(mx_padded_in_features(4304), 4352); // ViT fc2
        assert_eq!(mx_padded_in_features(1152), 1152); // already aligned
        assert_eq!(mx_padded_in_features(2048), 2048);
        assert_eq!(mx_padded_in_features(64), 64);
    }

    #[test]
    fn full_domain_probe_needs_all_three_towers() {
        let (config, tensors) = offline_fixture();
        let _ = config;
        let probes = vec![
            "test.language_model.layers.0.self_attn.q_proj.qweight".to_string(),
            "test.vision.encoder.layers.0.self_attn.q_proj.qweight".to_string(),
            "test.expert.layers.0.self_attn.q_proj.qweight".to_string(),
        ];
        // The fixture only carries the language tower.
        assert!(!offline_checkpoint_full_present(&tensors, &probes));
        let mut full = tensors.clone();
        let codes = vec![0u8; 4];
        for prefix in ["test.vision.encoder", "test.expert"] {
            full.insert(
                format!("{prefix}.layers.0.self_attn.q_proj.qweight"),
                Tensor::from_e2m1_pairs(vec![2, 2], &codes).unwrap(),
            );
        }
        assert!(offline_checkpoint_full_present(&full, &probes));
    }

    #[test]
    fn take_mx_linear_reads_bias_and_padded_geometry() {
        let mut tensors = HashMap::new();
        // fc2-style site: N=4, logical K=4304 is padded to 4352 by the
        // exporter -> codes [4, 2176], scales [4, 136], bias [4].
        tensors.insert(
            "test.fc2.qweight".to_string(),
            Tensor::from_e2m1_pairs(vec![4, 2176], &vec![0u8; 4 * 2176]).unwrap(),
        );
        tensors.insert(
            "test.fc2.weight_scale".to_string(),
            Tensor::from_e2m1_pairs(vec![4, 136], &vec![127u8; 4 * 136]).unwrap(),
        );
        tensors.insert(
            "test.fc2.bias".to_string(),
            Tensor::from_f32(vec![4], &[0.0; 4]).unwrap(),
        );
        let linear = take_mx_linear(&mut tensors, "test.fc2", true).unwrap();
        assert_eq!(linear.weight.dtype(), DType::E2M1Pair);
        assert_eq!(linear.weight.shape().dims(), &[4, 2176]);
        assert_eq!(linear.weight_scale.dtype(), DType::E8M0);
        assert_eq!(linear.weight_scale.shape().dims(), &[4, 136]);
        assert!(linear.bias.is_some());
        assert_eq!(
            mx_padded_in_features(4304),
            linear.weight.shape().dims()[1] * 2
        );
    }
}
