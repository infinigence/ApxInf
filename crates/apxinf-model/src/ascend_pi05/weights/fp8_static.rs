//! Offline FP8 (`fp8-mixed6`) preparation for the PI0.5 language backbone.
//!
//! The BF16 residual tree stores pre-quantized F8E4M3 codes and per-output-
//! channel scales only for the language backbone; vision and the action expert
//! stay BF16. Quantization happens offline in the checkpoint, so loading uploads
//! the codes and scales untouched and the runtime language block dispatches the
//! FP8 GEMM by weight dtype (mirrors `int8_dynamic`).
//!
//! Layout: the checkpoint keeps each language linear in the reference `[N,K]`
//! (out, in) `nd` layout. The codes are *not* transposed; `aclnnQuantMatmulV4`
//! consumes them with `transposeB`, which also keeps the `[M,2N]` GeGLU contract
//! of the packed gate/up projection (rows concatenate along `N`).
//!
//! Per-output-channel scales come in two forms: an F32 scale marks a per-token
//! dynamic site (the runtime quantizes the activation and passes
//! `pertokenScale`), while an I64 scale is the pre-encoded cast-only form
//! `aclnnQuantMatmulV4` requires when `pertokenScale` is null.
use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};

use super::host::{add_one, take};
use super::{
    Bf16DeviceLanguageLayer, Bf16LinearWeights, GemmaAttentionWeights, GemmaMlpWeights,
    LanguageLayerWeights, LinearWeights,
};
use crate::ascend_pi05::backend::{self, Context};
use crate::ascend_pi05::Pi05Config;

/// Offline FP8 recipe sites: `language_model.layers.{i}.mlp.down_proj` for `i`
/// in `0, 13, 14, 15, 16, 17` — the six per-token dynamic layers of the
/// `fp8-mixed6` checkpoint. Returns normalized `layers.{i}.mlp.<name>` markers.
pub(super) fn default_dynamic_sites() -> Vec<String> {
    const DYNAMIC_LAYERS: [usize; 6] = [0, 13, 14, 15, 16, 17];
    DYNAMIC_LAYERS
        .iter()
        .map(|i| format!("layers.{i}.mlp.down_proj"))
        .collect()
}

// --- Host side: checkpoint tensors -> typed host weights ---

/// Load the 126 language linears of the offline FP8 recipe. Every LLM linear is
/// pre-quantized to F8E4M3 codes with a per-output-channel RTN scale (no
/// smoothing, no rotation). Cast-only sites carry `weight_scale = 1` and need
/// the INT64-encoded form `aclnnQuantMatmulV4` requires when `pertokenScale` is
/// null; the six dynamic `down_proj` sites keep the raw F32 scale and receive a
/// per-token runtime activation scale.
///
/// The RMSNorm `1 + weight` scale is NOT folded into the (already quantized)
/// weights and is applied at runtime by the language block.
pub(super) fn load_language_layers(
    config: &Pi05Config,
    tensors: &mut HashMap<String, Tensor>,
    language_prefix: &str,
    dynamic_sites: &Option<Vec<String>>,
) -> Result<Vec<LanguageLayerWeights>> {
    let mut layers = Vec::with_capacity(config.language.depth);
    for layer in 0..config.language.depth {
        let p = format!("{language_prefix}.layers.{layer}");
        let attention_scale = add_one(take(tensors, &format!("{p}.input_layernorm.weight"))?)?;
        let mlp_scale = add_one(take(
            tensors,
            &format!("{p}.post_attention_layernorm.weight"),
        )?)?;
        let mut fp8_linear = |name: &str, dynamic: bool| -> Result<LinearWeights> {
            let qweight = take(tensors, &format!("{p}.{name}.qweight"))?;
            let scale = take(tensors, &format!("{p}.{name}.weight_scale"))?;
            // A dynamic site keeps the raw F32 per-output-channel scale: the
            // runtime then runs `DynamicQuant` on the activation and feeds the
            // resulting per-token scale to `aclnnQuantMatmulV4` as
            // `pertokenScale`. Every other language site is cast-only and needs
            // the INT64 `npu_trans_quant_param` form (null `pertokenScale`).
            //
            // The cast-only decision comes from the `fp8_dynamic_layers` list,
            // NOT from the on-disk dtype: `fp8-mixed6` stores F32 scales for
            // every site and distinguishes cast-only by a unit (1.0) vector,
            // while a dynamic site carries real per-output-channel values.
            let weight_scale = if dynamic {
                if scale.dtype() != DType::F32 {
                    return Err(Error::Other(format!(
                        "FP8 dynamic site {p}.{name} needs an F32 weight_scale, got {}",
                        scale.dtype()
                    )));
                }
                scale
            } else {
                encode_fp8_cast_scale(&scale)?
            };
            Ok(LinearWeights {
                weight: qweight,
                bias: None,
                weight_scale,
                fp8_dynamic: dynamic,
            })
        };
        let down_dynamic = dynamic_sites.as_ref().is_some_and(|sites| {
            sites
                .iter()
                .any(|s| s == &format!("layers.{layer}.mlp.down_proj"))
        });
        layers.push(LanguageLayerWeights {
            input_norm_scale: attention_scale,
            attention: GemmaAttentionWeights {
                q: fp8_linear("self_attn.q_proj", false)?,
                k: fp8_linear("self_attn.k_proj", false)?,
                v: fp8_linear("self_attn.v_proj", false)?,
                output: fp8_linear("self_attn.o_proj", false)?,
            },
            post_attention_norm_scale: mlp_scale,
            mlp: GemmaMlpWeights {
                gate: fp8_linear("mlp.gate_proj", false)?,
                up: fp8_linear("mlp.up_proj", false)?,
                down: fp8_linear("mlp.down_proj", down_dynamic)?,
            },
        });
    }
    Ok(layers)
}

/// Read one **offline-quantized** linear (`qweight` F8E4M3 `[N,K]` +
/// `weight_scale` + optional `bias`) from the checkpoint map.
///
/// `fp8-mixed6` pre-quantizes the vision tower and the action expert too, so
/// their projections no longer carry a BF16 `weight`. Every such site is
/// cast-only: the scale is a unit (1.0) F32 vector and is re-encoded into the
/// INT64 `npu_trans_quant_param` form the runtime consumes when it passes no
/// `pertokenScale`.
pub(super) fn take_offline_fp8_linear(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
) -> Result<LinearWeights> {
    let qweight = take(tensors, &format!("{prefix}.qweight"))?;
    let scale = take(tensors, &format!("{prefix}.weight_scale"))?;
    if qweight.dtype() != DType::F8E4M3 {
        return Err(Error::Other(format!(
            "offline FP8 `{prefix}.qweight` must be F8E4M3, got {}",
            qweight.dtype()
        )));
    }
    let dims = qweight.shape().dims();
    if dims.len() != 2 || scale.shape().dims() != [dims[0]] {
        return Err(Error::Other(format!(
            "offline FP8 `{prefix}` needs `[N,K]` codes and an `[N]` scale"
        )));
    }
    let bias = tensors.remove(&format!("{prefix}.bias"));
    Ok(LinearWeights {
        weight: qweight,
        bias,
        weight_scale: encode_fp8_cast_scale(&scale)?,
        fp8_dynamic: false,
    })
}

/// True when `prefix` carries the offline FP8 schema (`qweight`) rather than a
/// canonical BF16 `weight`. `fp8-mixed6` quantizes vision and the expert
/// offline; the older `fp8` checkpoint keeps them BF16 and quantizes at upload.
pub(super) fn has_offline_fp8(tensors: &HashMap<String, Tensor>, prefix: &str) -> bool {
    tensors.contains_key(&format!("{prefix}.qweight"))
}

/// Normalize a cast-only FP8 per-channel scale into the INT64 form
/// `aclnnQuantMatmulV4` consumes when `pertokenScale` is null:
/// `(1u64 << 48) | f32_bits` (matches `npu_trans_quant_param`).
///
/// A checkpoint that already stores the encoded INT64 vector is kept as-is; an
/// F32 vector (cast-only sites carry scale 1.0) is encoded here.
fn encode_fp8_cast_scale(scale: &Tensor) -> Result<Tensor> {
    if scale.dtype() == DType::I64 {
        return Ok(scale.clone());
    }
    if scale.dtype() != DType::F32 {
        return Err(Error::Other(format!(
            "FP8 cast-only weight_scale must be F32 or I64, got {}",
            scale.dtype()
        )));
    }
    let values = scale.to_f32_vec()?;
    let encoded: Vec<i64> = values
        .iter()
        .map(|v| (0x0000_4000_0000_0000u64 | v.to_bits() as u64) as i64)
        .collect();
    Tensor::from_i64(scale.shape().dims().to_vec(), &encoded)
}

// --- Device side: host weights -> Bf16LinearWeights with FP8 payloads ---

/// Quantize a group of BF16 `[K,N]` linears to F8E4M3 `[N,K]` codes with one
/// symmetric per-output-channel RTN scale each, so the existing FP8 projection
/// path (`aclnnQuantMatmulV4`, transposeB) can consume BF16-trained tensors such
/// as the action expert without an offline checkpoint conversion.
///
/// `cast_only` selects the INT64 `npu_trans_quant_param` encoding for sites
/// whose activation is already an F8 code vector with unit scale (the expert
/// down projection consumes the GeGLU epilogue's F8 output); otherwise the scale
/// stays F32 and the activation gets a runtime per-token scale.
pub(super) fn quantize_bf16_fp8_group(
    linears: &[&LinearWeights],
    ctx: &Context,
    cast_only: bool,
) -> Result<Bf16LinearWeights> {
    quantize_bf16_fp8_group_layout(linears, ctx, cast_only, true)
}

/// Same offline RTN quantization, but lets the caller choose the F8 weight
/// layout: `transpose_b=true` emits `[N,K]` (the language/expert convention),
/// `false` emits plain `[K,N]` for sites where the reverse layout tiles better.
pub(super) fn quantize_bf16_fp8_group_layout(
    linears: &[&LinearWeights],
    ctx: &Context,
    cast_only: bool,
    transpose_b: bool,
) -> Result<Bf16LinearWeights> {
    if linears.is_empty() {
        return Err(Error::Other("cannot quantize an empty FP8 linear group".into()));
    }
    // Reuse the BF16 uploader for bias packing; only the weight payload changes.
    let mut packed = super::bf16::Bf16LinearWeights::from_host_parts(linears, ctx)?;
    let host = super::packing::concat_host_2d(
        &linears
            .iter()
            .map(|linear| &linear.weight)
            .collect::<Vec<_>>(),
    )?;
    let dims = host.shape().dims();
    if dims.len() != 2 || dims.contains(&0) {
        return Err(Error::Other(
            "BF16 expert weight must be a nonempty [K,N] matrix".into(),
        ));
    }
    let (k, n) = (dims[0], dims[1]);
    let values = host.to_f32_vec()?;
    let mut scales = vec![0f32; n];
    for (i, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(Error::Other("FP8 weight contains nonfinite values".into()));
        }
        let channel = i % n;
        scales[channel] = scales[channel].max(x.abs());
    }
    for s in &mut scales {
        *s = (*s / super::fp8_static_calibration::E4M3_MAX).max(1e-8);
    }
    // Emit [N,K] transposeB codes (one row per output channel) or [K,N].
    let mut codes = vec![0u8; n * k];
    for channel in 0..n {
        let inv = scales[channel].recip();
        for row in 0..k {
            let idx = if transpose_b {
                channel * k + row
            } else {
                row * n + channel
            };
            codes[idx] = super::fp8_static_calibration::encode_e4m3(
                values[row * n + channel] * inv,
            );
        }
    }
    let codes = if transpose_b {
        Tensor::from_f8_e4m3(vec![n, k], &codes)?
    } else {
        Tensor::from_f8_e4m3(vec![k, n], &codes)?
    };
    let scales = Tensor::from_f32(vec![n], &scales)?;
    let scale_device = if cast_only {
        backend::to_device(ctx, &encode_fp8_cast_scale(&scales)?)?
    } else {
        backend::to_device(ctx, &scales)?
    };
    packed.weight = backend::to_device(ctx, &codes)?;
    packed.channel_scales = Some(scale_device);
    Ok(packed)
}

/// Quantize the vision QKV projection to cast-only FP8 and produce a
/// pre-scaled FP32 bias for the AIC-only fused kernel.
///
/// The fused kernel injects the bias through the cube bias table (BT) before
/// Fixpipe applies the per-output-channel weight scale, so the BT value must be
/// `bias / weight_scale` to make the final output `acc * scale + bias`.
pub(super) fn quantize_bf16_fp8_vision_qkv(
    linears: &[&LinearWeights],
    ctx: &Context,
    cast_only: bool,
) -> Result<Bf16LinearWeights> {
    let packed = quantize_bf16_fp8_group_layout(linears, ctx, cast_only, true)?;
    let host = super::packing::concat_host_2d(
        &linears
            .iter()
            .map(|linear| &linear.weight)
            .collect::<Vec<_>>(),
    )?;
    let dims = host.shape().dims();
    if dims.len() != 2 || dims.contains(&0) {
        return Err(Error::Other(
            "vision QKV weight must be a nonempty [K,N] matrix".into(),
        ));
    }
    let (k, n) = (dims[0], dims[1]);
    let values = host.to_f32_vec()?;
    let mut scales = vec![0f32; n];
    for (i, &x) in values.iter().enumerate() {
        let channel = i % n;
        scales[channel] = scales[channel].max(x.abs());
    }
    for s in &mut scales {
        *s = (*s / super::fp8_static_calibration::E4M3_MAX).max(1e-8);
    }
    let mut bias_scaled = Vec::with_capacity(n);
    for linear in linears {
        let bias = linear
            .bias
            .as_ref()
            .ok_or_else(|| Error::Other("vision QKV bias missing".into()))?;
        bias_scaled.extend(bias.to_f32_vec()?);
    }
    if bias_scaled.len() != n {
        return Err(Error::Other("vision QKV bias length mismatch".into()));
    }
    for (v, scale) in bias_scaled.iter_mut().zip(scales.iter()) {
        *v /= *scale;
    }
    let bias = backend::to_device(ctx, &Tensor::from_f32(vec![n], &bias_scaled)?)?;
    Ok(Bf16LinearWeights {
        weight: packed.weight,
        channel_scales: packed.channel_scales,
        bias: Some(bias),
    })
}

/// Offline-FP8 counterpart of [`quantize_bf16_fp8_vision_qkv`]: concatenate the
/// pre-quantized `qweight` codes and produce the pre-scaled FP32 bias the fused
/// kernel's cube bias table needs (`bias / weight_scale`).
///
/// `fp8-mixed6` already stores the codes and scales, so this only re-packs them
/// into the fused layout contract; no re-quantization happens.
pub(super) fn vision_qkv_offline(
    linears: &[&LinearWeights],
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    let packed = from_host_parts_with_bias(linears, ctx)
        .map_err(|e| Error::Other(format!("vision qkv pack: {e}")))?;
    let scale_i64 = packed
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("vision QKV scales missing".into()))?;
    if scale_i64.dtype() != DType::I64 {
        return Err(Error::Other(
            "vision QKV offline scales must be the I64 cast-only form".into(),
        ));
    }
    let n = scale_i64.shape().dims()[0];
    // Decode `(1 << 48) | f32_bits` back to the raw per-channel scale. The
    // packed scales are already on device, so read them back explicitly.
    let host_scales = backend::to_cpu(scale_i64)
        .map_err(|e| Error::Other(format!("vision qkv scale d2h: {e}")))?;
    let packed_scales: Vec<f32> = host_scales
        .as_i64()
        .map_err(|e| Error::Other(format!("vision qkv scale i64: {e}")))?
        .iter()
        .map(|&v| f32::from_bits((v as u64 & 0xFFFF_FFFF) as u32))
        .collect();
    if packed_scales.len() != n {
        return Err(Error::Other("vision QKV scale length mismatch".into()));
    }
    let mut bias_scaled = Vec::with_capacity(n);
    for linear in linears {
        let bias = linear
            .bias
            .as_ref()
            .ok_or_else(|| Error::Other("vision QKV bias missing".into()))?;
        bias_scaled.extend(bias.to_f32_vec()?);
    }
    if bias_scaled.len() != n {
        return Err(Error::Other("vision QKV bias length mismatch".into()));
    }
    for (v, scale) in bias_scaled.iter_mut().zip(packed_scales.iter()) {
        *v /= *scale;
    }
    let bias = backend::to_device(ctx, &Tensor::from_f32(vec![n], &bias_scaled)?)?;
    Ok(Bf16LinearWeights {
        weight: packed.weight,
        channel_scales: packed.channel_scales,
        bias: Some(bias),
    })
}

/// Offline-FP8 counterpart of [`quantize_bf16_fp8_kernel_parts`]: re-pack the
/// checkpoint's `[N,K]` row-major codes into the panel-major layout the 950
/// fused MIX kernels read, folding `prefix_scale` into the first
/// `scale_prefix_rows` channels (the Q `1/sqrt(head_dim)` factor).
///
/// The codes and scales are already quantized, so no re-quantization happens:
/// only the byte permutation and the scale fold the upload-time path would
/// otherwise do.
#[cfg(feature = "ascend-950-fp8")]
pub(super) fn reorder_offline_fp8_kernel_parts(
    linears: &[&LinearWeights],
    ctx: &Context,
    tile_rows: usize,
    tile_out_cols: usize,
    paired_gate_up: bool,
    scale_prefix_rows: usize,
    prefix_scale: f32,
) -> Result<Bf16LinearWeights> {
    const KP: usize = 256;
    if linears.is_empty() || tile_rows == 0 || tile_out_cols == 0 {
        return Err(Error::Other("packed FP8 kernel reorder contract mismatch".into()));
    }
    // Concatenate the per-projection `[N,K]` codes along the output axis.
    let weight_rows: usize = linears.iter().map(|l| l.weight.shape().dims()[0]).sum();
    let k = linears[0].weight.shape().dims()[1];
    let n = weight_rows;
    if k % KP != 0 || n % tile_out_cols != 0 {
        return Err(Error::Other(format!(
            "packed FP8 kernel reorder shape mismatch: K={k}, N={n}"
        )));
    }
    let mut code_rows = Vec::with_capacity(n * k);
    let mut scales = Vec::with_capacity(n);
    for l in linears {
        let dims = l.weight.shape().dims();
        if dims.len() != 2 || dims[1] != k || l.weight.dtype() != DType::F8E4M3 {
            return Err(Error::Other("offline FP8 codes disagree on K or dtype".into()));
        }
        code_rows.extend_from_slice(l.weight.as_f8_e4m3()?);
        // `take_offline_fp8_linear` already encoded cast-only scales into the
        // INT64 `npu_trans_quant_param` form; decode back to the raw F32 vector
        // so the permutation below can fold `prefix_scale` into it.
        let host_scale: Vec<f32> = match l.weight_scale.dtype() {
            DType::F32 => l.weight_scale.to_f32_vec()?,
            DType::I64 => l
                .weight_scale
                .as_i64()?
                .iter()
                .map(|&v| f32::from_bits((v as u64 & 0xFFFF_FFFF) as u32))
                .collect(),
            other => {
                return Err(Error::Other(format!(
                    "offline FP8 scale must be F32 or I64, got {other}"
                )))
            }
        };
        if host_scale.len() != dims[0] {
            return Err(Error::Other("offline FP8 scale length mismatch".into()));
        }
        scales.extend_from_slice(&host_scale);
    }
    // Re-pack the checkpoint's `[N,K]` row-major codes as `[K,N]` row-major so
    // the permutation below can use the same `(k * n) + channel` indexing as the
    // upload-time path (`concat_host_2d` also hands it a `[K,N]` buffer).
    let mut kn = vec![0u8; n * k];
    for row in 0..n {
        let src = row * k;
        for col in 0..k {
            kn[col * n + row] = code_rows[src + col];
        }
    }
    let codes = kn;
    if paired_gate_up && (tile_rows != 2 * tile_out_cols || n % 2 != 0) {
        return Err(Error::Other("paired gate/up reorder expects 2x tile rows".into()));
    }
    let half = n / 2;
    let tiles = if paired_gate_up {
        half / tile_out_cols
    } else {
        n / tile_rows
    };
    let mut bytes = vec![0u8; n * k];
    let mut out = 0usize;
    for j in 0..tiles {
        for p in 0..(k / KP) {
            for kb in 0..(KP / 32) {
                let k0 = p * KP + kb * 32;
                for row in 0..tile_rows {
                    let channel = if paired_gate_up {
                        if row < tile_out_cols {
                            j * tile_out_cols + row
                        } else {
                            half + j * tile_out_cols + (row - tile_out_cols)
                        }
                    } else {
                        j * tile_rows + row
                    };
                    for t in 0..32 {
                        bytes[out] = codes[(k0 + t) * n + channel];
                        out += 1;
                    }
                }
            }
        }
    }
    let mut packed_scales: Vec<f32> = if paired_gate_up {
        let mut ps = Vec::with_capacity(n);
        for j in 0..tiles {
            ps.extend_from_slice(&scales[j * tile_out_cols..(j + 1) * tile_out_cols]);
            ps.extend_from_slice(
                &scales[half + j * tile_out_cols..half + (j + 1) * tile_out_cols],
            );
        }
        ps
    } else {
        scales
    };
    let prefix = scale_prefix_rows.min(n);
    if prefix > 0 {
        for s in &mut packed_scales[..prefix] {
            *s *= prefix_scale;
        }
    }
    let weight_device = backend::to_device(ctx, &Tensor::from_f8_e4m3(vec![n, k], &bytes)?)?;
    let scales_device = backend::to_device(ctx, &encode_fp8_cast_scale(
        &Tensor::from_f32(vec![n], &packed_scales)?,
    )?)?;
    Ok(Bf16LinearWeights {
        weight: weight_device,
        channel_scales: Some(scales_device),
        bias: None,
    })
}

/// Quantize BF16 `[K,N]` linears exactly like `quantize_bf16_fp8_group_layout`
/// (transposeB codes, symmetric per-output-channel RTN I64 scales), but emit the
/// weight/scale layout consumed by the 950 fused MIX kernels directly, in the
/// same device allocation footprint:
///   * `paired_gate_up` pairs 128 `up` rows with 128 `gate` rows per 128-column
///     output tile (total `tile_rows = 256`, `out_cols = 128`);
///   * otherwise each tile is `tile_out_cols` contiguous output channels.
/// Every weight tile is stored panel-major: for each K panel `KP=256`, blocks of
/// `[KP/32][tile_rows][32]` bytes with K bytes contiguous.
#[cfg(feature = "ascend-950-fp8")]
pub(super) fn quantize_bf16_fp8_kernel_parts(
    linears: &[&LinearWeights],
    ctx: &Context,
    tile_rows: usize,
    tile_out_cols: usize,
    paired_gate_up: bool,
    scale_prefix_rows: usize,
    prefix_scale: f32,
) -> Result<Bf16LinearWeights> {
    const KP: usize = 256;
    if linears.is_empty() || tile_rows == 0 || tile_out_cols == 0 {
        return Err(Error::Other("packed FP8 kernel quantization contract mismatch".into()));
    }
    let host = super::packing::concat_host_2d(
        &linears.iter().map(|linear| &linear.weight).collect::<Vec<_>>(),
    )?;
    let dims = host.shape().dims();
    if dims.len() != 2 || dims.contains(&0) {
        return Err(Error::Other("BF16 linear weight must be a nonempty [K,N] matrix".into()));
    }
    let (k, n) = (dims[0], dims[1]);
    if k % KP != 0 || n % tile_out_cols != 0 {
        return Err(Error::Other(format!(
            "packed FP8 kernel quantization shape mismatch: K={k}, N={n}"
        )));
    }
    let values = host.to_f32_vec()?;
    let mut scales = vec![0f32; n];
    for (i, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(Error::Other("FP8 weight contains nonfinite values".into()));
        }
        let channel = i % n;
        scales[channel] = scales[channel].max(x.abs());
    }
    for s in &mut scales {
        *s = (*s / super::fp8_static_calibration::E4M3_MAX).max(1e-8);
    }
    let prefix = scale_prefix_rows.min(n);
    if paired_gate_up && (tile_rows != 2 * tile_out_cols || n != 2 * (n / 2)) {
        return Err(Error::Other("paired gate/up quantization expects 2x tile rows".into()));
    }
    let half = n / 2;
    let tiles = if paired_gate_up {
        half / tile_out_cols
    } else {
        n / tile_rows
    };
    let mut bytes = vec![0u8; n * k];
    let mut out = 0usize;
    let panel_tile = tile_rows * KP;
    for j in 0..tiles {
        for p in 0..(k / KP) {
            for kb in 0..(KP / 32) {
                let k0 = p * KP + kb * 32;
                for row in 0..tile_rows {
                    let channel = if paired_gate_up {
                        if row < tile_out_cols {
                            j * tile_out_cols + row
                        } else {
                            half + j * tile_out_cols + (row - tile_out_cols)
                        }
                    } else {
                        j * tile_rows + row
                    };
                    let inv = scales[channel].recip();
                    for t in 0..32 {
                        bytes[out] = super::fp8_static_calibration::encode_e4m3(
                            values[(k0 + t) * n + channel] * inv,
                        );
                        out += 1;
                    }
                }
            }
        }
        debug_assert_eq!(out, (j + 1) * panel_tile * (k / KP));
    }
    let weight = Tensor::from_f8_e4m3(vec![n, k], &bytes)?;
    let mut packed_scales: Vec<f32> = if paired_gate_up {
        let mut ps = Vec::with_capacity(n);
        for j in 0..tiles {
            ps.extend_from_slice(&scales[j * tile_out_cols..(j + 1) * tile_out_cols]);
            ps.extend_from_slice(
                &scales[half + j * tile_out_cols..half + (j + 1) * tile_out_cols],
            );
        }
        ps
    } else {
        scales
    };
    // Fold an output scaling factor (e.g. the 1/sqrt(head_dim) attention scale
    // for Q) into the exported per-channel scales after the weight codes were
    // quantized against the unscaled scales.
    if prefix > 0 {
        for s in &mut packed_scales[..prefix] {
            *s *= prefix_scale;
        }
    }
    let weight_device = backend::to_device(ctx, &weight)?;
    let scales_device = backend::to_device(ctx, &encode_fp8_cast_scale(
        &Tensor::from_f32(vec![n], &packed_scales)?,
    )?)?;
    Ok(Bf16LinearWeights {
        weight: weight_device,
        channel_scales: Some(scales_device),
        bias: None,
    })
}

/// Upload one already-FP8 linear: the F8E4M3 codes plus its per-output-channel
/// scale (F32 for a dynamic site, I64 cast-only otherwise). This recipe has no
/// projection biases.
pub(super) fn from_host(linear: &LinearWeights, ctx: &Context) -> Result<Bf16LinearWeights> {
    from_host_parts(&[linear], ctx)
}

/// Upload one already-FP8 linear that may carry a BF16 bias.
///
/// `fp8-mixed6` pre-quantizes the vision tower, whose projections keep their
/// `bias` alongside `qweight`/`weight_scale`. `from_host_parts` rejects biases,
/// so the single site takes this path: the codes are uploaded as-is (they are
/// already `[N,K]`, no concatenation needed) and the bias is copied to device
/// for the downstream GEMM epilogue.
pub(super) fn from_host_with_bias(
    linear: &LinearWeights,
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    from_host_parts_with_bias(&[linear], ctx)
}

/// Transpose an offline F8 `[N,K]` code matrix into the plain `[K,N]` layout that
/// `quantize_bf16_fp8_group_layout(.., transpose_b = false)` produces.
///
/// The vision output projection is square (`[1152,1152]`), so
/// `project_with_prequant` cannot infer `transposeB` from the shapes alone: it
/// falls back to `transpose_b = false` and therefore requires the `[K,N]` form.
/// Uploading the raw `[N,K]` codes there would silently read the transposed
/// matrix — which is exactly the accuracy collapse this helper avoids.
fn transpose_f8_codes(codes: &Tensor) -> Result<Tensor> {
    let dims = codes.shape().dims();
    if dims.len() != 2 || codes.dtype() != DType::F8E4M3 {
        return Err(Error::Other(
            "FP8 transpose requires a 2D F8E4M3 code matrix".into(),
        ));
    }
    let (n, k) = (dims[0], dims[1]);
    let src = codes.as_f8_e4m3()?;
    let mut dst = vec![0u8; src.len()];
    for row in 0..n {
        for col in 0..k {
            dst[col * n + row] = src[row * k + col];
        }
    }
    Tensor::from_f8_e4m3(vec![k, n], &dst)
}

/// Offline-FP8 vision output projection: emit the `[K,N]` code layout the
/// square-GEMM inference path requires, with the bias kept in BF16.
pub(super) fn from_host_with_bias_transposed(
    linear: &LinearWeights,
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    let scales = encode_fp8_cast_scale(&linear.weight_scale)
        .map_err(|e| Error::Other(format!("vision out transp scale: {e}")))?;
    let transposed = transpose_f8_codes(&linear.weight)
        .map_err(|e| Error::Other(format!("vision out transp codes: {e}")))?;
    let weight = backend::to_device(ctx, &transposed)
        .map_err(|e| Error::Other(format!("vision out transp h2d: {e}")))?;
    let scales = backend::to_device(ctx, &scales)
        .map_err(|e| Error::Other(format!("vision out transp scale h2d: {e}")))?;
    let bias = linear
        .bias
        .as_ref()
        .map(|b| backend::to_device(ctx, b))
        .transpose()
        .map_err(|e| Error::Other(format!("vision out transp bias h2d: {e}")))?;
    Ok(Bf16LinearWeights {
        weight,
        channel_scales: Some(scales),
        bias,
    })
}

/// Multi-tensor form of [`from_host_with_bias`]: concatenate the offline F8
/// codes along the output axis (the vision QKV triple shares one `[3456,1152]`
/// kernel) and concatenate the per-projection BF16 biases the same way.
pub(super) fn from_host_parts_with_bias(
    linears: &[&LinearWeights],
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    if linears.is_empty() {
        return Err(Error::Other("cannot pack an empty FP8 linear group".into()));
    }
    for l in linears {
        if l.weight.dtype() != DType::F8E4M3 {
            return Err(Error::Other(format!(
                "offline FP8 linear requires F8E4M3 codes, got {}",
                l.weight.dtype()
            )));
        }
        if l.fp8_dynamic {
            return Err(Error::Other(
                "offline FP8 linear with bias must be cast-only".into(),
            ));
        }
        if l.weight_scale.dtype() != DType::I64 && l.weight_scale.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "offline FP8 weight_scale must be F32 or I64, got {}",
                l.weight_scale.dtype()
            )));
        }
    }
    let scale_encoded: Vec<Tensor> = linears
        .iter()
        .map(|l| encode_fp8_cast_scale(&l.weight_scale))
        .collect::<Result<_>>()?;
    let scales_same = scale_encoded
        .iter()
        .all(|s| s.dtype() == scale_encoded[0].dtype());
    if !scales_same {
        return Err(Error::Other(
            "FP8 linear groups cannot mix cast-only and dynamic scale formats".into(),
        ));
    }
    let weight = backend::to_device(
        ctx,
        &concat_f8e4m3_rows(
            &linears
                .iter()
                .map(|linear| &linear.weight)
                .collect::<Vec<_>>(),
        )?,
    )?;
    let scale_total: usize = scale_encoded
        .iter()
        .map(|s| s.shape().dims()[0])
        .sum();
    let values: Vec<i64> = scale_encoded
        .iter()
        .flat_map(|s| s.as_i64().expect("encoded I64 scale").iter().copied())
        .collect();
    if values.len() != scale_total {
        return Err(Error::Other("FP8 scale concatenation mismatch".into()));
    }
    let scales = backend::to_device(ctx, &Tensor::from_i64(vec![scale_total], &values)?)?;
    // Biases are all-or-nothing across the group: the packed kernel applies one
    // concatenated vector, and the vision QKV triple always carries all three.
    let with_bias: Vec<&Tensor> = linears.iter().filter_map(|l| l.bias.as_ref()).collect();
    if with_bias.len() != linears.len() && !with_bias.is_empty() {
        return Err(Error::Other(
            "FP8 linear group must carry biases for every member or none".into(),
        ));
    }
    let bias = if with_bias.is_empty() {
        None
    } else {
        let dtype = with_bias[0].dtype();
        if !with_bias.iter().all(|b| b.dtype() == dtype) {
            return Err(Error::Other("FP8 bias group mixes dtypes".into()));
        }
        let total: usize = with_bias.iter().map(|b| b.numel()).sum();
        let host = match dtype {
            DType::F32 => {
                let values: Vec<f32> = with_bias
                    .iter()
                    .map(|b| b.to_f32_vec())
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect();
                Tensor::from_f32(vec![total], &values)?
            }
            DType::BF16 => {
                let values: Vec<half::bf16> = with_bias
                    .iter()
                    .map(|b| b.as_bf16())
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .copied()
                    .collect();
                Tensor::from_bf16(vec![total], &values)?
            }
            other => {
                return Err(Error::Other(format!(
                    "FP8 bias group must be F32 or BF16, got {other}"
                )))
            }
        };
        Some(backend::to_device(ctx, &host)?)
    };
    Ok(Bf16LinearWeights {
        weight,
        channel_scales: Some(scales),
        bias,
    })
}

/// Concatenate projections along their output (row) dimension and upload the
/// combined F8E4M3 codes with a single concatenated per-channel scale vector.
/// This yields graph-ready QKV and gate/up matrices without runtime
/// concatenation or mixed descales.
pub(super) fn from_host_parts(
    linears: &[&LinearWeights],
    ctx: &Context,
) -> Result<Bf16LinearWeights> {
    if linears.is_empty() {
        return Err(Error::Other("cannot pack an empty FP8 linear group".into()));
    }
    if !linears
        .iter()
        .all(|l| l.weight.dtype() == DType::F8E4M3 && l.bias.is_none())
    {
        return Err(Error::Other(
            "FP8 linear groups require F8E4M3 weights and no bias".into(),
        ));
    }
    let weight = backend::to_device(
        ctx,
        &concat_f8e4m3_rows(
            &linears
                .iter()
                .map(|linear| &linear.weight)
                .collect::<Vec<_>>(),
        )?,
    )?;
    let scales_same = linears
        .iter()
        .all(|l| l.weight_scale.dtype() == linears[0].weight_scale.dtype());
    let dynamic_same = linears
        .iter()
        .all(|l| l.fp8_dynamic == linears[0].fp8_dynamic);
    if !scales_same || !dynamic_same {
        return Err(Error::Other(
            "FP8 linear groups cannot mix cast-only and dynamic scale formats".into(),
        ));
    }
    let scale_total: usize = linears
        .iter()
        .map(|l| l.weight_scale.shape().dims()[0])
        .sum();
    let scale_host = if linears[0].weight_scale.dtype() == DType::I64 {
        let values: Vec<i64> = linears
            .iter()
            .flat_map(|l| l.weight_scale.as_i64().expect("I64 scale").iter().copied())
            .collect();
        Tensor::from_i64(vec![scale_total], &values)?
    } else {
        let values: Vec<f32> = linears
            .iter()
            .flat_map(|l| l.weight_scale.to_f32_vec().expect("F32 scale"))
            .collect();
        Tensor::from_f32(vec![scale_total], &values)?
    };
    Ok(Bf16LinearWeights {
        weight,
        channel_scales: Some(backend::to_device(ctx, &scale_host)?),
        bias: None,
    })
}

/// Concatenate F8E4M3 matrices along their output axis for the `[N,K]`
/// transposeB layout: each packed row is one output channel, so the per-
/// projection codes stack along axis 0 (the BF16 `[in,out]` weights instead use
/// `concat_host_2d`, which stacks along axis 1). All inputs must share K.
fn concat_f8e4m3_rows(tensors: &[&Tensor]) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::Other("empty tensor concatenation".into()))?;
    let dims = first.shape().dims();
    if dims.len() != 2 || first.dtype() != DType::F8E4M3 {
        return Err(Error::Other(
            "FP8 packed groups require 2D F8E4M3 codes".into(),
        ));
    }
    let cols = dims[1];
    let mut total_rows = 0;
    let mut output = Vec::new();
    for tensor in tensors {
        let d = tensor.shape().dims();
        if d.len() != 2 || d[1] != cols || tensor.dtype() != DType::F8E4M3 {
            return Err(Error::Other(
                "FP8 packed group column dimensions differ".into(),
            ));
        }
        total_rows += d[0];
        output.extend_from_slice(tensor.as_f8_e4m3()?);
    }
    Tensor::from_f8_e4m3(vec![total_rows, cols], &output)
}

/// Pair-pack the language gate/up F8 weight and I64 scales for the 950 fused
/// gate/up+GeGLU kernel. Per 128 output columns: 128 `up` rows then 128 `gate`
/// rows (the original packed layout is [up all | gate all]).
#[cfg(feature = "ascend-950-fp8")]
fn pack_gate_up_for_kernel(
    up: &LinearWeights,
    gate: &LinearWeights,
) -> Result<(Tensor, Tensor)> {
    const TO: usize = 128;
    const H: usize = 16384;
    const K: usize = 2048;
    let upw = up.weight.as_f8_e4m3()?;
    let gw = gate.weight.as_f8_e4m3()?;
    if upw.len() != H * K || gw.len() != H * K {
        return Err(Error::Other("language gate_up packing shape mismatch".into()));
    }
    // The 950 fused kernel consumes each K-panel of a tile as a contiguous
    // [Kp/32][256 rows][32 K-bytes] block, with tile rows paired [128 up|128 gate].
    const KP: usize = 256;
    const TN: usize = 2 * TO;
    let mut bytes = vec![0u8; 2 * H * K];
    let mut out = 0usize;
    for j in 0..(H / TO) {
        for p in 0..(K / KP) {
            for kb in 0..(KP / 32) {
                let k0 = p * KP + kb * 32;
                for n in 0..TN {
                    let row = if n < TO { j * TO + n } else { j * TO + n - TO };
                    let src = if n < TO { upw } else { gw };
                    let start = row * K + k0;
                    bytes[out..out + 32].copy_from_slice(&src[start..start + 32]);
                    out += 32;
                }
            }
        }
    }
    let weight = Tensor::from_f8_e4m3(vec![2 * H, K], &bytes)?;
    let encode = |t: &Tensor| -> Result<Vec<i64>> {
        if t.dtype() == DType::I64 {
            Ok(t.as_i64()?.to_vec())
        } else if t.dtype() == DType::F32 {
            Ok(t.to_f32_vec()?
                .iter()
                .map(|v| (0x0000_4000_0000_0000u64 | v.to_bits() as u64) as i64)
                .collect())
        } else {
            Err(Error::Other("unexpected gate_up weight_scale dtype".into()))
        }
    };
    let us = encode(&up.weight_scale)?;
    let gs = encode(&gate.weight_scale)?;
    if us.len() != H || gs.len() != H {
        return Err(Error::Other("language gate_up scale length mismatch".into()));
    }
    let mut psc = Vec::with_capacity(2 * H);
    for j in 0..(H / TO) {
        psc.extend_from_slice(&us[j * TO..(j + 1) * TO]);
        psc.extend_from_slice(&gs[j * TO..(j + 1) * TO]);
    }
    let scales = Tensor::from_i64(vec![2 * H], &psc)?;
    Ok((weight, scales))
}

// --- Language layer assembly (device tree) ---

/// Materialize one fully-FP8 language layer: the norm scale is the learned
/// `1 + weight` and is applied at runtime; it is never folded into the
/// pre-quantized weights. QKV and gate/up are packed into single GEMMs.
pub(super) fn device_language_layer(
    weights: &LanguageLayerWeights,
    ctx: &Context,
) -> Result<Bf16DeviceLanguageLayer> {
    let is_fp8 = |l: &LinearWeights| l.weight.dtype() == DType::F8E4M3;
    if !is_fp8(&weights.attention.q)
        || !is_fp8(&weights.attention.k)
        || !is_fp8(&weights.attention.v)
        || !is_fp8(&weights.attention.output)
        || !is_fp8(&weights.mlp.gate)
        || !is_fp8(&weights.mlp.up)
        || !is_fp8(&weights.mlp.down)
    {
        return Err(Error::Other(
            "fp8_static PI0.5 requires a fully FP8 language layer".into(),
        ));
    }
    let input_norm_scale = super::bf16_to_device(&weights.input_norm_scale, ctx)?;
    let qkv = from_host_parts(
        &[
            &weights.attention.q,
            &weights.attention.k,
            &weights.attention.v,
        ],
        ctx,
    )?;
    let output = from_host(&weights.attention.output, ctx)?;
    let post_attention_norm_scale =
        super::bf16_to_device(&weights.post_attention_norm_scale, ctx)?;
    #[cfg(feature = "ascend-950-fp8")]
    let (gate_up, gate_up_packed_weight, gate_up_packed_scales) = {
        // Replace the original [up all | gate all] layout in place so the
        // device allocation footprint and upload order stay unchanged.
        let (pw, ps) = pack_gate_up_for_kernel(&weights.mlp.up, &weights.mlp.gate)?;
        let weight = backend::to_device(ctx, &pw)?;
        let scales = backend::to_device(ctx, &ps)?;
        (
            Bf16LinearWeights {
                weight: weight.clone(),
                channel_scales: Some(scales.clone()),
                bias: None,
            },
            Some(weight),
            Some(scales),
        )
    };
    #[cfg(not(feature = "ascend-950-fp8"))]
    let (gate_up, gate_up_packed_weight, gate_up_packed_scales): (
        Bf16LinearWeights,
        Option<Tensor>,
        Option<Tensor>,
    ) = (
        from_host_parts(&[&weights.mlp.up, &weights.mlp.gate], ctx)?,
        None,
        None,
    );
    let down = from_host(&weights.mlp.down, ctx)?;
    Ok(Bf16DeviceLanguageLayer {
        input_norm_scale,
        qkv,
        output,
        post_attention_norm_scale,
        gate_up,
        // FP8 keeps the fused gate/up payload; the split halves are uploaded for
        // the backbones that read them (they are otherwise untouched).
        gate: from_host_parts(&[&weights.mlp.gate], ctx)?,
        up: from_host_parts(&[&weights.mlp.up], ctx)?,
        down,
        gate_up_packed_weight,
        gate_up_packed_scales,
    })
}
