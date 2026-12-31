//! bf16 device weights: model aggregates and linear storage (Ascend NPU).
//!
//! Identical logic to `pi05::weights::bf16` — only the backend import differs.

mod linear {
    use apxinf_core::{DType, Error, Result, Tensor};

    use crate::ascend_pi05::backend::{self, Context};
    use crate::ascend_pi05::weights::packing::concat_host_2d;
    use crate::ascend_pi05::LinearWeights;

    #[derive(Debug)]
    pub struct Bf16LinearWeights {
        pub weight: Tensor,
        /// F32 per-output-channel scales when weight contains INT8 codes.
        pub channel_scales: Option<Tensor>,
        pub bias: Option<Tensor>,
    }

    impl Bf16LinearWeights {
        pub fn from_host(linear: &LinearWeights, context: &Context) -> Result<Self> {
            Self::from_host_parts(&[linear], context)
        }

        /// Wrap a plain BF16 device weight (no FP8/INT8 recipe). Used where the
        /// block code holds a raw weight tensor instead of a typed linear; the
        /// tensor handle is moved, not copied.
        pub fn new_without_fp8(weight: Tensor) -> Self {
            Self {
                weight,
                channel_scales: None,
                bias: None,
            }
        }

        pub fn from_host_parts(linears: &[&LinearWeights], context: &Context) -> Result<Self> {
            if linears.is_empty() {
                return Err(Error::Other(
                    "cannot pack an empty BF16 linear group".into(),
                ));
            }
            let plain_weight = concat_host_2d(
                &linears
                    .iter()
                    .map(|linear| &linear.weight)
                    .collect::<Vec<_>>(),
            )?;
            let bf16_weight = to_bf16_host(&plain_weight)?;
            let weight = backend::to_device(context, &bf16_weight)?;
            let bias = if linears.iter().all(|linear| linear.bias.is_none()) {
                None
            } else if linears.iter().all(|linear| linear.bias.is_some()) {
                Some(backend::to_device(
                    context,
                    &concat_biases_bf16(
                        &linears
                            .iter()
                            .map(|linear| linear.bias.as_ref().unwrap())
                            .collect::<Vec<_>>(),
                    )?,
                )?)
            } else {
                return Err(Error::Other(
                    "cannot pack BF16 projections with mixed bias presence".into(),
                ));
            };
            Ok(Self {
                weight,
                bias,
                channel_scales: None,
            })
        }
        /// Pack gate and up projections with columns interleaved in blocks of
        /// `chunk`: `[gate_chunk0 | up_chunk0 | gate_chunk1 | up_chunk1 ...]`.
        /// The CANN `aclnnGeluMul` path reads each 2*chunk row slice as
        /// `gelu(left) * right`; this layout produces the canonical activation
        /// columns without extra transpose or permutation kernels.
        pub fn from_host_gate_up_interleaved(
            up: &LinearWeights,
            gate: &LinearWeights,
            chunk: usize,
            context: &Context,
        ) -> Result<Self> {
            let up_t = to_bf16_host(&up.weight)?;
            let gate_t = to_bf16_host(&gate.weight)?;
            let dims = up_t.shape().dims().to_vec();
            let gdims = gate_t.shape().dims().to_vec();
            if dims.len() != 2 || gdims != dims {
                return Err(Error::Other(format!(
                    "interleaved gate/up weights must share a 2-D shape: {dims:?} vs {gdims:?}"
                )));
            }
            let (rows, cols) = (dims[0], dims[1]);
            if chunk == 0 || cols % chunk != 0 {
                return Err(Error::Other(format!(
                    "interleaved gate/up: chunk {chunk} does not divide {cols}"
                )));
            }
            let gate_v = gate_t.as_bf16()?;
            let up_v = up_t.as_bf16()?;
            let chunks = cols / chunk;
            let mut weight_v = vec![half::bf16::ZERO; rows * 2 * cols];
            for row in 0..rows {
                let src = row * cols;
                let dst = row * 2 * cols;
                for c in 0..chunks {
                    let s = src + c * chunk;
                    let d = dst + 2 * c * chunk;
                    weight_v[d..d + chunk].copy_from_slice(&gate_v[s..s + chunk]);
                    weight_v[d + chunk..d + 2 * chunk].copy_from_slice(&up_v[s..s + chunk]);
                }
            }
            let weight_t = Tensor::from_bf16(vec![rows, 2 * cols], &weight_v)?;
            let bias = match (up.bias.as_ref(), gate.bias.as_ref()) {
                (None, None) => None,
                (Some(ub), Some(gb)) => {
                    let ub_t = to_bf16_host(ub)?;
                    let gb_t = to_bf16_host(gb)?;
                    let uv = ub_t.as_bf16()?;
                    let gv = gb_t.as_bf16()?;
                    if uv.len() != cols || gv.len() != cols {
                        return Err(Error::Other(format!(
                            "interleaved gate/up bias length mismatch: {} and {} vs {cols}",
                            uv.len(),
                            gv.len()
                        )));
                    }
                    let mut bias_v = vec![half::bf16::ZERO; 2 * cols];
                    for c in 0..chunks {
                        let s = c * chunk;
                        let d = 2 * c * chunk;
                        bias_v[d..d + chunk].copy_from_slice(&gv[s..s + chunk]);
                        bias_v[d + chunk..d + 2 * chunk].copy_from_slice(&uv[s..s + chunk]);
                    }
                    Some(backend::to_device(
                        context,
                        &Tensor::from_bf16(vec![2 * cols], &bias_v)?,
                    )?)
                }
                _ => {
                    return Err(Error::Other(
                        "cannot pack BF16 projections with mixed bias presence".into(),
                    ))
                }
            };
            Ok(Self {
                weight: backend::to_device(context, &weight_t)?,
                bias,
                channel_scales: None,
            })
        }
    }

    fn to_bf16_host(tensor: &Tensor) -> Result<Tensor> {
        if tensor.dtype() == DType::F8E4M3 {
            return Err(Error::Other(
                "cannot convert scale-less E4M3 data to BF16".into(),
            ));
        }
        // Fast path: already BF16, no conversion needed.
        if tensor.dtype() == DType::BF16 {
            return Ok(tensor.clone());
        }
        let values = tensor
            .to_f32_vec()?
            .into_iter()
            .map(half::bf16::from_f32)
            .collect::<Vec<_>>();
        Tensor::from_bf16(tensor.shape().dims().to_vec(), &values)
    }

    pub fn bf16_to_device(tensor: &Tensor, context: &Context) -> Result<Tensor> {
        backend::to_device(context, &to_bf16_host(tensor)?)
    }

    fn concat_biases_bf16(tensors: &[&Tensor]) -> Result<Tensor> {
        // Fast path: all BF16, concat raw bytes directly.
        if tensors.iter().all(|t| t.dtype() == DType::BF16) {
            let total: usize = tensors.iter().map(|t| t.shape().numel()).sum();
            let mut values = Vec::with_capacity(total);
            for tensor in tensors {
                values.extend_from_slice(tensor.as_bf16()?);
            }
            return Tensor::from_bf16(vec![values.len()], &values);
        }
        // Fallback: convert via f32.
        let mut values = Vec::new();
        for tensor in tensors {
            if tensor.shape().dims().len() != 1 || tensor.dtype() == DType::F8E4M3 {
                return Err(Error::Other(
                    "packed BF16 biases must be non-FP8 vectors".into(),
                ));
            }
            values.extend(tensor.to_f32_vec()?.into_iter().map(half::bf16::from_f32));
        }
        Tensor::from_bf16(vec![values.len()], &values)
    }

}
pub use linear::*;

// Fully materialized native-BF16 PI0.5 weights (Ascend device).

use crate::ascend_pi05::backend::Context;
use apxinf_core::{DType, Result, Tensor};

use crate::ascend_pi05::{
    ActionLayerWeights, AdaRmsNormWeights, LanguageLayerWeights, LayerNormWeights, Pi05Weights,
    VisionBlockWeights,
};

#[derive(Debug)]
pub struct Bf16DeviceLayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

#[derive(Debug)]
pub struct Bf16DeviceVisionBlock {
    pub norm1: Bf16DeviceLayerNorm,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub norm2: Bf16DeviceLayerNorm,
    pub fc1: Bf16LinearWeights,
    pub fc2: Bf16LinearWeights,
}

#[derive(Debug)]
pub struct Bf16DeviceLanguageLayer {
    pub input_norm_scale: Tensor,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub post_attention_norm_scale: Tensor,
    pub gate_up: Bf16LinearWeights,
    /// Split MLP halves: gate carries the GELU epilogue, up is linear.
    /// Only the MXFP4 MX-quantized path and the BF16 `bf16_cann` backbone read
    /// them; the FP8 recipe keeps the fused `gate_up` payload instead.
    pub gate: Bf16LinearWeights,
    pub up: Bf16LinearWeights,
    pub down: Bf16LinearWeights,
    /// Packed FP8 gate/up weight ([32768,2048], paired 128-up/128-gate rows)
    /// and matching I64 per-channel scales for the 950 fused gate/up+GeGLU kernel.
    pub gate_up_packed_weight: Option<Tensor>,
    pub gate_up_packed_scales: Option<Tensor>,
}

#[derive(Debug)]
pub struct Bf16DeviceActionLayer {
    pub input_modulation: Bf16LinearWeights,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub post_attention_modulation: Bf16LinearWeights,
    pub gate_up: Bf16LinearWeights,
    pub gate: Bf16LinearWeights,
    pub up: Bf16LinearWeights,
    pub down: Bf16LinearWeights,
    /// Exact BF16 dequantization of the packed expert QKV codes, row-stacked in
    /// packing order and transposed to `[in, sum(out)]`. Only the MXFP4 recipe
    /// populates it: the load-time adarms shift-fold GEMMs need BF16 operands
    /// while the runtime path keeps the packed codes.
    pub fold_qkv: Option<Bf16LinearWeights>,
    /// Same idea for the expert gate/up pair.
    pub fold_gate_up: Option<Bf16LinearWeights>,
}

#[derive(Debug)]
pub struct Bf16Weights {
    pub patch_embedding: Bf16LinearWeights,
    pub position_embedding: Tensor,
    pub vision_layers: Vec<Bf16DeviceVisionBlock>,
    pub vision_post_norm: Bf16DeviceLayerNorm,
    pub multimodal_projector: Bf16LinearWeights,
    pub token_embedding: Tensor,
    pub language_layers: Vec<Bf16DeviceLanguageLayer>,
    pub language_final_norm_scale: Tensor,
    pub action_layers: Vec<Bf16DeviceActionLayer>,
    pub action_final_modulation: Bf16LinearWeights,
    pub action_in: Bf16LinearWeights,
    pub action_out: Bf16LinearWeights,
    pub time_mlp_in: Bf16LinearWeights,
    pub time_mlp_out: Bf16LinearWeights,
}

impl Bf16Weights {
    pub fn from_host(weights: &Pi05Weights, backend: &Context) -> Result<Self> {
        Self::from_host_with_recipe(weights, backend, false, false)
    }

    pub fn from_host_selective_int8(weights: &Pi05Weights, backend: &Context) -> Result<Self> {
        Self::from_host_with_recipe(weights, backend, true, false)
    }

    /// Offline FP8 (`fp8-mixed6`): the language layers upload their
    /// pre-quantized F8E4M3 codes/scales, everything else stays BF16.
    pub fn from_host_fp8_static(weights: &Pi05Weights, backend: &Context) -> Result<Self> {
        Self::from_host_with_recipe(weights, backend, false, true)
    }

    /// MXFP4 W4A4 (`mxfp4`): the offline `ckpt_mxfp4_w4a4` payloads upload
    /// untouched through `weights::mxfp4`, covering all three towers.
    #[cfg(feature = "ascend-950-mxfp4")]
    pub fn from_host_mxfp4(weights: &Pi05Weights, backend: &Context) -> Result<Self> {
        Self::from_host_with_recipe_mxfp4(weights, backend, true)
    }

    fn from_host_with_recipe(
        weights: &Pi05Weights,
        backend: &Context,
        int8: bool,
        fp8: bool,
    ) -> Result<Self> {
        Self::from_host_with_recipe_inner(weights, backend, int8, fp8, false)
    }

    #[cfg(feature = "ascend-950-mxfp4")]
    fn from_host_with_recipe_mxfp4(
        weights: &Pi05Weights,
        backend: &Context,
        mxfp4: bool,
    ) -> Result<Self> {
        Self::from_host_with_recipe_inner(weights, backend, false, false, mxfp4)
    }

    fn from_host_with_recipe_inner(
        weights: &Pi05Weights,
        backend: &Context,
        int8: bool,
        fp8: bool,
        #[allow(unused_variables)] mxfp4: bool,
    ) -> Result<Self> {
        Ok(Self {
            patch_embedding: Bf16LinearWeights::from_host(
                &weights.vision.patch_embedding,
                backend,
            )?,
            position_embedding: bf16_to_device(&weights.vision.position_embedding, backend)?,
            vision_layers: weights
                .vision
                .blocks
                .iter()
                .map(|layer| Bf16DeviceVisionBlock::from_host(layer, backend, int8, fp8, mxfp4))
                .collect::<Result<Vec<_>>>()?,
            vision_post_norm: Bf16DeviceLayerNorm::from_host(
                &weights.vision.post_layer_norm,
                backend,
            )?,
            multimodal_projector: Bf16LinearWeights::from_host(
                &weights.vision.multimodal_projector,
                backend,
            )?,
            token_embedding: bf16_to_device(&weights.vision.token_embedding, backend)?,
            language_layers: weights
                .language_layers
                .iter()
                .map(|layer| Bf16DeviceLanguageLayer::from_host(layer, backend, int8, fp8, mxfp4))
                .collect::<Result<Vec<_>>>()?,
            language_final_norm_scale: bf16_to_device(&weights.language_final_norm_scale, backend)?,
            action_layers: weights
                .action_layers
                .iter()
                .map(|layer| Bf16DeviceActionLayer::from_host(layer, backend, fp8, mxfp4))
                .collect::<Result<Vec<_>>>()?,
            action_final_modulation: modulation_to_device(&weights.action_final_norm, backend)?,
            action_in: Bf16LinearWeights::from_host(&weights.action_in, backend)?,
            action_out: Bf16LinearWeights::from_host(&weights.action_out, backend)?,
            time_mlp_in: Bf16LinearWeights::from_host(&weights.time_mlp_in, backend)?,
            time_mlp_out: Bf16LinearWeights::from_host(&weights.time_mlp_out, backend)?,
        })
    }
}

impl Bf16DeviceLayerNorm {
    fn from_host(weights: &LayerNormWeights, backend: &Context) -> Result<Self> {
        Ok(Self {
            weight: bf16_to_device(&weights.weight, backend)?,
            bias: bf16_to_device(&weights.bias, backend)?,
        })
    }
}

impl Bf16DeviceVisionBlock {
    fn from_host(
        weights: &VisionBlockWeights,
        backend: &Context,
        int8: bool,
        fp8: bool,
        #[allow(unused_variables)] mxfp4: bool,
    ) -> Result<Self> {
        // MXFP4 vision: packed E2M1 codes + E8M0 block scales upload through
        // `weights::mxfp4` (full-domain offline checkpoint).
        #[cfg(feature = "ascend-950-mxfp4")]
        if mxfp4 {
            return super::mxfp4::device_vision_block(weights, backend);
        }
        // FP8 recipe: `fp8-mixed6` pre-quantizes every vision projection, so the
        // offline `qweight`/`weight_scale` pair is uploaded as-is (bias kept in
        // BF16 and applied by the downstream Gelu/add-residual kernels, so the
        // execution schedule is unchanged). The older `fp8` checkpoint keeps
        // vision BF16 and only its large MLP pair is quantized at upload.
        let offline = fp8 && weights.q.weight.dtype() == DType::F8E4M3;
        Ok(Self {
            norm1: Bf16DeviceLayerNorm::from_host(&weights.norm1, backend)?,
            qkv: if offline {
                // Fused `vision_qkv_fused` consumes the row-major `[3456,1152]`
                // `[N,K]` code block plus a pre-scaled F32 bias.
                super::fp8_static::vision_qkv_offline(
                    &[&weights.q, &weights.k, &weights.v],
                    backend,
                )?
            } else if fp8 {
                super::fp8_static::quantize_bf16_fp8_vision_qkv(
                    &[&weights.q, &weights.k, &weights.v],
                    backend,
                    true,
                )?
            } else {
                Bf16LinearWeights::from_host_parts(
                    &[&weights.q, &weights.k, &weights.v],
                    backend,
                )?
            },
            output: if offline {
                // Offline codes already carry the checkpoint's per-channel scales
                // and a BF16 bias; upload them verbatim so the GEMM sees the same
                // `[N,K]` transposeB contract as the language layers.
                super::fp8_static::from_host_with_bias(&weights.output, backend)?
            } else if fp8 {
                super::fp8_static::quantize_bf16_fp8_group_layout(
                    &[&weights.output],
                    backend,
                    true,
                    false,
                )?
            } else {
                Bf16LinearWeights::from_host(&weights.output, backend)?
            },
            norm2: Bf16DeviceLayerNorm::from_host(&weights.norm2, backend)?,
            fc1: if offline {
                super::fp8_static::from_host_with_bias(&weights.fc1, backend)?
            } else if fp8 {
                super::fp8_static::quantize_bf16_fp8_group(&[&weights.fc1], backend, true)?
            } else {
                Bf16LinearWeights::from_host(&weights.fc1, backend)?
            },
            fc2: if offline {
                // The upload path emits fc2 in the plain `[K,N]` layout
                // (`transpose_b = false`), so the offline `[N=1152, K=4304]`
                // codes must be transposed to match.
                super::fp8_static::from_host_with_bias_transposed(&weights.fc2, backend)?
            } else if fp8 {
                super::fp8_static::quantize_bf16_fp8_group_layout(
                    &[&weights.fc2],
                    backend,
                    true,
                    false,
                )?
            } else {
                selective_linear(&[&weights.fc2], backend, int8)?
            },
        })
    }
}

impl Bf16DeviceLanguageLayer {
    /// Device pointer of the packed gate/up weight, used by the calibration
    /// observer to attach a per-site name to the resident weight buffer.
    pub(in crate::ascend_pi05) fn gate_up_storage_ptr(&self) -> Result<usize> {
        self.gate_up
            .weight
            .storage()
            .as_gpu()
            .map(|handle| handle.ptr)
            .ok_or_else(|| {
                apxinf_core::Error::Other("PI0.5 gate/up weight is not on NPU".into())
            })
    }

    fn from_host(
        weights: &LanguageLayerWeights,
        backend: &Context,
        int8: bool,
        fp8: bool,
        #[allow(unused_variables)] mxfp4: bool,
    ) -> Result<Self> {
        // MXFP4 language: the online-RTN codes/scales live in `mxfp4`.
        #[cfg(feature = "ascend-950-mxfp4")]
        if mxfp4 {
            return super::mxfp4::device_language_layer(weights, backend);
        }
        // FP8 language layers: the offline codes/scales live in `fp8_static`.
        if fp8 {
            return super::fp8_static::device_language_layer(weights, backend);
        }
        Ok(Self {
            input_norm_scale: bf16_to_device(&weights.input_norm_scale, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[
                    &weights.attention.q,
                    &weights.attention.k,
                    &weights.attention.v,
                ],
                backend,
            )?,
            output: selective_linear(&[&weights.attention.output], backend, int8)?,
            post_attention_norm_scale: bf16_to_device(&weights.post_attention_norm_scale, backend)?,
            gate_up: if cfg!(feature = "ascend-950-bf16") {
                // [gate_chunk(128) | up_chunk(128)] column interleave, matching the
                // fused gate/up+GeGLU kernel and its GeluMul fallback.
                Bf16LinearWeights::from_host_gate_up_interleaved(
                    &weights.mlp.up,
                    &weights.mlp.gate,
                    128,
                    backend,
                )?
            } else {
                selective_linear(&[&weights.mlp.up, &weights.mlp.gate], backend, int8)?
            },
            gate: selective_linear(&[&weights.mlp.gate], backend, int8)?,
            up: selective_linear(&[&weights.mlp.up], backend, int8)?,
            down: selective_linear(&[&weights.mlp.down], backend, int8)?,
            gate_up_packed_weight: None,
            gate_up_packed_scales: None,
        })
    }
}

impl Bf16DeviceActionLayer {
    fn from_host(
        weights: &ActionLayerWeights,
        backend: &Context,
        fp8: bool,
        #[allow(unused_variables)] mxfp4: bool,
    ) -> Result<Self> {
        // Full-domain MXFP4: the offline DiT payloads upload through `mxfp4`.
        #[cfg(feature = "ascend-950-mxfp4")]
        if mxfp4 {
            return super::mxfp4::device_action_layer(weights, backend);
        }
        let qkv_parts = [
            &weights.attention.q,
            &weights.attention.k,
            &weights.attention.v,
        ];
        let gate_up_parts = [&weights.mlp.up, &weights.mlp.gate];
        // FP8 recipe: `fp8-mixed6` pre-quantizes every expert projection, so the
        // offline codes are uploaded as-is; the older `fp8` checkpoint keeps the
        // expert BF16 and quantizes qkv/gate-up/down at upload in the cast-only
        // (INT64 weight scale) form. Gate/up consumes AdaRMS F8 codes directly;
        // down consumes the GeGLU F8 epilogue codes; qkv is fed the next-layer
        // AdaRMS F8 codes (the residual/norm launch emits them).
        //
        // The output projection joins the FP8 group only for the offline recipe.
        // round-0025 showed this site was a net loss when the BF16->F8 cast ran
        // per layer; the offline quantisation removes the upload-time cost but
        // keeps that runtime cast, so the benchmark reports the real price of
        // this alignment instead of assuming a gain.
        let offline = fp8 && weights.attention.q.weight.dtype() == DType::F8E4M3;
        let fp8_qkv = if fp8 {
            if offline {
                // The fused expert kernel reads a panel-major code layout with
                // the Q `1/sqrt(head_dim)` factor folded into its scales, so the
                // offline codes are re-permuted exactly like the upload path.
                #[cfg(feature = "ascend-950-fp8")]
                let packed = super::fp8_static::reorder_offline_fp8_kernel_parts(
                    &qkv_parts, backend, 256, 256, false, 2048, 0.0625,
                )?;
                #[cfg(not(feature = "ascend-950-fp8"))]
                let packed = super::fp8_static::from_host_parts(&qkv_parts, backend)?;
                packed
            } else {
                #[cfg(feature = "ascend-950-fp8")]
                let packed = super::fp8_static::quantize_bf16_fp8_kernel_parts(
                    &qkv_parts, backend, 256, 256, false, 2048, 0.0625,
                )?;
                #[cfg(not(feature = "ascend-950-fp8"))]
                let packed = super::fp8_static::quantize_bf16_fp8_group(&qkv_parts, backend, true)?;
                packed
            }
        } else {
            Bf16LinearWeights::from_host_parts(&qkv_parts, backend)?
        };
        let fp8_gate_up = if fp8 {
            if offline {
                #[cfg(feature = "ascend-950-fp8")]
                let packed = super::fp8_static::reorder_offline_fp8_kernel_parts(
                    &gate_up_parts, backend, 256, 128, true, 0, 1.0,
                )?;
                #[cfg(not(feature = "ascend-950-fp8"))]
                let packed = super::fp8_static::from_host_parts(&gate_up_parts, backend)?;
                packed
            } else {
                #[cfg(feature = "ascend-950-fp8")]
                let packed = super::fp8_static::quantize_bf16_fp8_kernel_parts(
                    &gate_up_parts, backend, 256, 128, true, 0, 1.0,
                )?;
                #[cfg(not(feature = "ascend-950-fp8"))]
                let packed =
                    super::fp8_static::quantize_bf16_fp8_group(&gate_up_parts, backend, true)?;
                packed
            }
        } else if cfg!(any(feature = "ascend-950-bf16", feature = "ascend-950-fp8")) {
            // [gate_chunk(512) | up_chunk(512)] column interleave: the 950
            // gate/up+RMSNorm kernel and the aclnnGeluMul fallback both read
            // each 2*chunk slice as `gelu(left) * right`.
            Bf16LinearWeights::from_host_gate_up_interleaved(
                &weights.mlp.up,
                &weights.mlp.gate,
                512,
                backend,
            )?
        } else {
            Bf16LinearWeights::from_host_parts(&gate_up_parts, backend)?
        };
        let (qkv, output, gate_up, down) = if fp8 {
            let output_weights = if offline {
                // `fp8-mixed6` stores the expert o_proj as cast-only codes, so it
                // joins the FP8 group. round-0025 kept this site BF16 because the
                // upload-time BF16->F8 cast dominated at M=50; the offline recipe
                // removes that cast.
                super::fp8_static::from_host(&weights.attention.output, backend)?
            } else {
                super::fp8_static::quantize_bf16_fp8_group(
                    &[&weights.attention.output],
                    backend,
                    true,
                )?
            };
            // Round-0021: cast-only activation form (INT64 weight scale).
            // RMS-normalized activations are ~unit magnitude, so the E4M3
            // relative precision does not need a per-row absmax rescale;
            // dropping it removes the reduction chain from AdaRMS.
            let down_weights = if offline {
                super::fp8_static::from_host(&weights.mlp.down, backend)?
            } else {
                super::fp8_static::quantize_bf16_fp8_group(&[&weights.mlp.down], backend, true)?
            };
            (fp8_qkv, output_weights, fp8_gate_up, down_weights)
        } else {
            (
                fp8_qkv,
                Bf16LinearWeights::from_host(&weights.attention.output, backend)?,
                fp8_gate_up,
                Bf16LinearWeights::from_host(&weights.mlp.down, backend)?,
            )
        };
        Ok(Self {
            input_modulation: modulation_to_device(&weights.input_norm, backend)?,
            qkv,
            output,
            post_attention_modulation: modulation_to_device(&weights.post_attention_norm, backend)?,
            gate_up,
            // The standalone gate/up copies feed the paths that read one half of
            // the packed projection. `fp8-mixed6` stores them as offline F8
            // codes, so they upload through the FP8 path rather than the BF16
            // packer, which cannot interpret scale-less E4M3 data.
            gate: if offline {
                super::fp8_static::from_host(&weights.mlp.gate, backend)?
            } else {
                Bf16LinearWeights::from_host(&weights.mlp.gate, backend)?
            },
            up: if offline {
                super::fp8_static::from_host(&weights.mlp.up, backend)?
            } else {
                Bf16LinearWeights::from_host(&weights.mlp.up, backend)?
            },
            down,
            // Only the MXFP4 recipe keeps packed codes, so only it needs the
            // dequantized fold twins.
            fold_qkv: None,
            fold_gate_up: None,
        })
    }
}

fn modulation_to_device(
    weights: &AdaRmsNormWeights,
    backend: &Context,
) -> Result<Bf16LinearWeights> {
    Bf16LinearWeights::from_host(&weights.modulation, backend)
}

fn selective_linear(
    parts: &[&crate::ascend_pi05::LinearWeights],
    ctx: &Context,
    int8: bool,
) -> Result<Bf16LinearWeights> {
    if int8 {
        super::int8_dynamic::from_host_parts(parts, ctx)
    } else {
        Bf16LinearWeights::from_host_parts(parts, ctx)
    }
}
