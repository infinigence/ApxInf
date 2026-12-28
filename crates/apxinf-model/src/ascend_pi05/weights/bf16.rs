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
use apxinf_core::{Result, Tensor};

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

    fn from_host_with_recipe(
        weights: &Pi05Weights,
        backend: &Context,
        int8: bool,
        fp8: bool,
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
                .map(|layer| Bf16DeviceVisionBlock::from_host(layer, backend, int8, fp8))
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
                .map(|layer| Bf16DeviceLanguageLayer::from_host(layer, backend, int8, fp8))
                .collect::<Result<Vec<_>>>()?,
            language_final_norm_scale: bf16_to_device(&weights.language_final_norm_scale, backend)?,
            action_layers: weights
                .action_layers
                .iter()
                .map(|layer| Bf16DeviceActionLayer::from_host(layer, backend, fp8))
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
    ) -> Result<Self> {
        // FP8 recipe (`fp8_static`): like the action expert, quantize only the
        // large vision MLP pair at upload. The FC1/FC2 GEMMs dominate the BF16
        // vision block ([768,1152]x[1152,4304] and the reverse), while the QKV
        // and output projections are small enough that a per-layer runtime
        // DynamicQuant launch would outweigh the FP8 GEMM saving. The biases
        // stay on the packed linear and are applied by the existing downstream
        // Gelu/add-residual kernels, so the execution schedule is unchanged.
        Ok(Self {
            norm1: Bf16DeviceLayerNorm::from_host(&weights.norm1, backend)?,
            // The fused `vision_qkv_fused` kernel injects the bias through the
            // cube bias table *before* Fixpipe applies the per-channel scale, so
            // the quantiser must emit `bias / weight_scale` as F32.
            qkv: if fp8 {
                super::fp8_static::quantize_bf16_fp8_vision_qkv(
                    &[&weights.q, &weights.k, &weights.v],
                    backend,
                    true,
                    true,
                )?
            } else {
                Bf16LinearWeights::from_host_parts(
                    &[&weights.q, &weights.k, &weights.v],
                    backend,
                )?
            },
            output: Bf16LinearWeights::from_host(&weights.output, backend)?,
            norm2: Bf16DeviceLayerNorm::from_host(&weights.norm2, backend)?,
            fc1: if fp8 {
                super::fp8_static::quantize_bf16_fp8_group(&[&weights.fc1], backend, true)?
            } else {
                Bf16LinearWeights::from_host(&weights.fc1, backend)?
            },
            fc2: if fp8 {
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
    ) -> Result<Self> {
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
            gate_up: selective_linear(&[&weights.mlp.up, &weights.mlp.gate], backend, int8)?,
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
    ) -> Result<Self> {
        let qkv_parts = [
            &weights.attention.q,
            &weights.attention.k,
            &weights.attention.v,
        ];
        let gate_up_parts = [&weights.mlp.up, &weights.mlp.gate];
        // FP8 recipe: qkv, gate/up and down projections are quantized at upload in
        // the cast-only (INT64 weight scale) form. Gate/up consumes AdaRMS F8
        // codes directly; down consumes the GeGLU F8 epilogue codes; qkv is
        // fed the next-layer AdaRMS F8 codes (the residual/norm launch emits
        // them). The output projection stays BF16: its FP8 cast launch costs
        // more than the FP8 GEMM saves at M=50 (round-0025 profile).
        // BF16 activations are bounded, so the cast-only recipe avoids
        // the per-row absmax rescale chain and the extra DynamicQuant launches.
        #[cfg(feature = "ascend-950-bf16")]
        let fp8_qkv = super::fp8_static::quantize_bf16_fp8_kernel_parts(
            &qkv_parts, backend, 256, 256, false, 2048, 0.0625,
        )?;
        #[cfg(not(feature = "ascend-950-bf16"))]
        let fp8_qkv = super::fp8_static::quantize_bf16_fp8_group(&qkv_parts, backend, true)?;
        #[cfg(feature = "ascend-950-bf16")]
        let fp8_gate_up = super::fp8_static::quantize_bf16_fp8_kernel_parts(
            &gate_up_parts, backend, 256, 128, true, 0, 1.0,
        )?;
        #[cfg(not(feature = "ascend-950-bf16"))]
        let fp8_gate_up = super::fp8_static::quantize_bf16_fp8_group(
            &gate_up_parts, backend, true,
        )?;
        // The offline FP8 recipe quantizes the *language* backbone only. The
        // action expert stays BF16 end to end: its AdaRMS prologue feeds the
        // QKV GEMM from a modulation-modulated residual that this block does not
        // emit as F8 codes, and its M=50 GEMMs are small enough that the FP8
        // cast traffic cancels the GEMM saving (round-0025 profile on the FP8
        // branch measured the same split — 597 BF16 expert matmuls per replay
        // against only the language/vision 79 FP8 GEMMs).
        let _ = (&fp8_qkv, &fp8_gate_up);
        let (qkv, output, gate_up, down) = (
            Bf16LinearWeights::from_host_parts(&qkv_parts, backend)?,
            Bf16LinearWeights::from_host(&weights.attention.output, backend)?,
            Bf16LinearWeights::from_host_parts(&gate_up_parts, backend)?,
            Bf16LinearWeights::from_host(&weights.mlp.down, backend)?,
        );
        Ok(Self {
            input_modulation: modulation_to_device(&weights.input_norm, backend)?,
            qkv,
            output,
            post_attention_modulation: modulation_to_device(&weights.post_attention_norm, backend)?,
            gate_up,
            gate: Bf16LinearWeights::from_host(&weights.mlp.gate, backend)?,
            up: Bf16LinearWeights::from_host(&weights.mlp.up, backend)?,
            down,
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
