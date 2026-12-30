//! Symmetric per-output-channel RTN for the WALL-OSS Nano prefix projections.
//!
//! The checkpoint stays BF16; weights are quantized once at load, matching the
//! partner 910B W8A8 reference (`int8_rtn.py`): scale is the channel amax over
//! 127 with a 1e-8 floor and codes round to nearest even.

use apxinf_core::{Error, Result, Tensor};

/// Quantize a canonical `[K, N]` BF16/FP32 weight into I8 codes `[K, N]` and
/// F32 per-output-channel scales `[N]`.
pub fn quantize_weight(weight: &Tensor) -> Result<(Tensor, Tensor)> {
    let dims = weight.shape().dims();
    if dims.len() != 2 || dims.contains(&0) {
        return Err(Error::Other(
            "Nano INT8 weight must be a nonempty [K,N] matrix".into(),
        ));
    }
    let n = dims[1];
    let values = weight.to_f32_vec()?;
    let mut scales = vec![0f32; n];
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::Other(
                "Nano INT8 weight contains nonfinite values".into(),
            ));
        }
        let scale = &mut scales[index % n];
        *scale = scale.max(value.abs());
    }
    for scale in &mut scales {
        *scale = (*scale / 127.0).max(1e-8);
    }
    let codes = values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            (value / scales[index % n])
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8
        })
        .collect::<Vec<_>>();
    Ok((
        Tensor::from_i8(dims.to_vec(), &codes)?,
        Tensor::from_f32(vec![n], &scales)?,
    ))
}

/// Permute canonical `[K, N]` INT8 codes into the 910B FRACTAL_NZ layout
/// `[N/32, K/16, 16, 32]` used by the native and aclnn NZ W8A8 GEMMs.
pub fn pack_nz(codes: &Tensor) -> Result<Tensor> {
    let dims = codes.shape().dims();
    let &[k, n] = dims else {
        return Err(Error::Other(
            "Nano INT8 NZ packing requires a matrix".into(),
        ));
    };
    if codes.dtype() != apxinf_core::DType::I8 || k == 0 || n == 0 || k % 16 != 0 || n % 32 != 0 {
        return Err(Error::Other(
            "Nano INT8 NZ packing requires an aligned I8 [K,N] matrix".into(),
        ));
    }
    let source = codes.as_i8()?;
    let blocks = n / 32;
    let mut packed = vec![0i8; k * n];
    for block in 0..blocks {
        let dst_base = block * k * 32;
        let column = block * 32;
        for row in 0..k {
            let src = row * n + column;
            let dst = dst_base + row * 32;
            packed[dst..dst + 32].copy_from_slice(&source[src..src + 32]);
        }
    }
    Tensor::from_i8(vec![blocks, k / 16, 16, 32], &packed)
}

/// Logical `[K, N]` dimensions of an ND or FRACTAL_NZ INT8 weight tensor.
pub fn weight_dims(weight: &Tensor) -> Option<(usize, usize)> {
    if weight.dtype() != apxinf_core::DType::I8 {
        return None;
    }
    match weight.shape().dims() {
        &[k, n] => Some((k, n)),
        &[n1, k1, 16, 32] => Some((k1.checked_mul(16)?, n1.checked_mul(32)?)),
        _ => None,
    }
}

/// Whether a checkpoint projection belongs to the partner W8A8 prefix set.
/// Action-expert, output (`o_proj`/`out_proj`), gate (`in_proj_b`/`in_proj_a`),
/// vision and norm tensors stay BF16. The last full-attention layer only
/// computes KV, so its MLP and query projection stay BF16 as well.
pub fn is_prefix_projection(key: &str, last_full_attention: usize) -> bool {
    let Some(rest) = key.strip_prefix("model.language_model.layers.") else {
        return false;
    };
    let Some((index, name)) = rest.split_once('.') else {
        return false;
    };
    let Ok(index) = index.parse::<usize>() else {
        return false;
    };
    if index > last_full_attention {
        return false;
    }
    match name {
        "mlp.gate_up_proj.weight" | "mlp.down_proj.weight" => index < last_full_attention,
        "linear_attn.in_proj_qkv.weight" | "linear_attn.in_proj_z.weight" => true,
        "self_attn.q_proj.weight" => index < last_full_attention,
        "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_channel_rtn_matches_reference_rounding_and_floor() {
        let weight =
            Tensor::from_f32(vec![3, 3], &[127., 254., 0., 0.5, 1., 0., -1.5, -3., 0.]).unwrap();
        let (codes, scales) = quantize_weight(&weight).unwrap();
        assert_eq!(scales.as_f32().unwrap(), &[1., 2., 1e-8]);
        assert_eq!(codes.as_i8().unwrap(), &[127, 127, 0, 0, 0, 0, -2, -2, 0]);
        assert!(quantize_weight(&Tensor::from_f32(vec![1, 1], &[f32::NAN]).unwrap()).is_err());
    }

    #[test]
    fn nz_packing_round_trips_fractal_order() {
        let k = 32;
        let n = 64;
        let codes: Vec<i8> = (0..k * n).map(|i| (i % 251) as i8 - 125).collect();
        let source = Tensor::from_i8(vec![k, n], &codes).unwrap();
        let packed = pack_nz(&source).unwrap();
        assert_eq!(packed.shape().dims(), &[2, 2, 16, 32]);
        assert_eq!(weight_dims(&packed), Some((k, n)));
        assert_eq!(weight_dims(&source), Some((k, n)));
        let bytes = packed.as_i8().unwrap();
        for row in 0..k {
            for col in 0..n {
                let block = col / 32;
                let offset = (block * k + row) * 32 + col % 32;
                assert_eq!(bytes[offset], codes[row * n + col]);
            }
        }
    }

    #[test]
    fn prefix_projection_set_matches_partner_w8a8_reference() {
        let last = 23;
        let selected = [
            "model.language_model.layers.0.mlp.gate_up_proj.weight",
            "model.language_model.layers.22.mlp.down_proj.weight",
            "model.language_model.layers.3.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.5.linear_attn.in_proj_z.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "model.language_model.layers.3.self_attn.v_proj.weight",
            "model.language_model.layers.23.self_attn.k_proj.weight",
            "model.language_model.layers.23.self_attn.v_proj.weight",
        ];
        let excluded = [
            "model.language_model.layers.23.mlp.gate_up_proj.weight",
            "model.language_model.layers.23.mlp.down_proj.weight",
            "model.language_model.layers.23.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.3.self_attn.q_proj_action.weight",
            "model.language_model.layers.3.mlp_action_expert.gate_up_proj.weight",
            "model.language_model.layers.3.linear_attn.in_proj_b.weight",
            "model.language_model.layers.3.linear_attn.in_proj_a.weight",
            "model.language_model.layers.3.linear_attn.out_proj.weight",
            "model.language_model.layers.3.input_layernorm.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.action_processor.w1.weight",
        ];
        for key in selected {
            assert!(is_prefix_projection(key, last), "{key}");
        }
        for key in excluded {
            assert!(!is_prefix_projection(key, last), "{key}");
        }
    }
}
