//! bf16 device weights: model aggregates and linear storage (Ascend NPU).
//!
//! The 910B path can prepack selected BF16 projections in FRACTAL_NZ or transposed ND.

mod linear {
    use apxinf_core::{DType, Error, Result, Shape, Tensor};

    use crate::ascend_pi05::backend::{self, ops::gemm::Bf16NzWeight, Context};
    use crate::ascend_pi05::weights::packing::concat_host_2d;
    use crate::ascend_pi05::LinearWeights;

    #[derive(Debug)]
    pub struct Bf16LinearWeights {
        pub weight: Tensor,
        pub bias: Option<Tensor>,
        pub nz_weight: Option<Bf16NzWeight>,
        pub transposed_weight: Option<Tensor>,
    }

    impl Bf16LinearWeights {
        pub fn from_host(linear: &LinearWeights, context: &Context) -> Result<Self> {
            Self::from_host_parts(&[linear], context)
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
                Some(backend::to_device(context, &concat_biases_bf16(
                    &linears
                        .iter()
                        .map(|linear| linear.bias.as_ref().unwrap())
                        .collect::<Vec<_>>(),
                )?)?)
            } else {
                return Err(Error::Other(
                    "cannot pack BF16 projections with mixed bias presence".into(),
                ));
            };
            Ok(Self {
                weight,
                bias,
                nz_weight: None,
                transposed_weight: None,
            })
        }

        pub(super) fn with_nz_weight(
            mut self,
            context: &Context,
            use_nz: bool,
            shape: [usize; 2],
        ) -> Result<Self> {
            if use_nz && self.weight.shape().dims() == shape {
                self.nz_weight = Some(Bf16NzWeight::pack(context, &self.weight)?);
            }
            Ok(self)
        }

        pub(super) fn with_transposed_weight(
            mut self,
            context: &Context,
            enabled: bool,
            shape: [usize; 2],
        ) -> Result<Self> {
            if enabled && self.weight.shape().dims() == shape {
                let [k, n] = shape;
                let mut weight =
                    context.allocate_output(Shape::new(vec![n, k]), DType::BF16)?;
                backend::ops::transpose(context, &self.weight, &[1, 0], &mut weight)?;
                backend::synchronize(context)?;
                self.transposed_weight = Some(weight);
            }
            Ok(self)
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

use apxinf_core::{Error, Result, Tensor};
use crate::ascend_pi05::backend::{ops::gemm::{action_weight_nz_supported, pack_prefix_gate_up_pairs, Bf16NzWeight}, Context};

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
    pub fc1_nz: Option<Bf16NzWeight>,
    pub fc2: Bf16LinearWeights,
}

#[derive(Debug)]
pub enum Bf16LanguageGateUp {
    Nd(Tensor),
    Nz(Bf16NzWeight),
}

impl Bf16LanguageGateUp {
    pub fn storage_ptr(&self) -> Result<usize> {
        match self {
            Self::Nd(weight) => weight
                .storage()
                .as_gpu()
                .map(|handle| handle.ptr)
                .ok_or_else(|| Error::Other("PI0.5 gate/up weight is not on NPU".into())),
            Self::Nz(weight) => Ok(weight.storage_ptr()),
        }
    }
}

#[derive(Debug)]
pub struct Bf16DeviceLanguageLayer {
    pub input_norm_scale: Tensor,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub post_attention_norm_scale: Tensor,
    pub gate_up: Bf16LanguageGateUp,
    pub paired_gate_up: Option<Tensor>,
    pub down: Bf16LinearWeights,
}

#[derive(Debug)]
pub struct Bf16DeviceActionLayer {
    pub input_modulation: Bf16LinearWeights,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub post_attention_modulation: Bf16LinearWeights,
    pub gate_up: Bf16LinearWeights,
    pub down: Bf16LinearWeights,
    pub packed_down: Option<Bf16NzWeight>,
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
        let use_nz = Bf16NzWeight::supported(backend);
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
                .map(|layer| Bf16DeviceVisionBlock::from_host(layer, backend, use_nz))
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
                .enumerate()
                .map(|(index, layer)| {
                    let has_tail = index + 1 < weights.language_layers.len();
                    Bf16DeviceLanguageLayer::from_host(layer, backend, use_nz, has_tail)
                })
                .collect::<Result<Vec<_>>>()?,
            language_final_norm_scale: bf16_to_device(&weights.language_final_norm_scale, backend)?,
            action_layers: weights
                .action_layers
                .iter()
                .map(|layer| Bf16DeviceActionLayer::from_host(layer, backend, use_nz))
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
    fn from_host(weights: &VisionBlockWeights, backend: &Context, use_nz: bool) -> Result<Self> {
        let fc1 = Bf16LinearWeights::from_host(&weights.fc1, backend)?;
        let fc1_nz = if use_nz && fc1.weight.shape().dims() == [1152, 4304] {
            Some(Bf16NzWeight::pack(backend, &fc1.weight)?)
        } else {
            None
        };
        Ok(Self {
            norm1: Bf16DeviceLayerNorm::from_host(&weights.norm1, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[&weights.q, &weights.k, &weights.v],
                backend,
            )?
            .with_nz_weight(backend, use_nz, [1152, 3456])?,
            output: Bf16LinearWeights::from_host(&weights.output, backend)?
                .with_transposed_weight(backend, use_nz, [1152, 1152])?,
            norm2: Bf16DeviceLayerNorm::from_host(&weights.norm2, backend)?,
            fc1,
            fc1_nz,
            fc2: Bf16LinearWeights::from_host(&weights.fc2, backend)?
                .with_nz_weight(backend, use_nz, [4304, 1152])?,
        })
    }
}

impl Bf16DeviceLanguageLayer {
    pub(in crate::ascend_pi05) fn gate_up_storage_ptr(&self) -> Result<usize> {
        self.gate_up.storage_ptr()
    }

    fn from_host(
        weights: &LanguageLayerWeights,
        backend: &Context,
        use_prepacked: bool,
        has_tail: bool,
    ) -> Result<Self> {
        let use_nz = use_prepacked && has_tail;
        let gate_up = Bf16LinearWeights::from_host_parts(
            &[&weights.mlp.up, &weights.mlp.gate],
            backend,
        )?
        .weight;
        let gate_up = if use_nz && gate_up.shape().dims() == [2048, 32768] {
            Bf16LanguageGateUp::Nz(Bf16NzWeight::pack(backend, &gate_up)?)
        } else {
            Bf16LanguageGateUp::Nd(gate_up)
        };
        let paired_gate_up = match &gate_up {
            Bf16LanguageGateUp::Nz(weight) => pack_prefix_gate_up_pairs(backend, weight)?,
            Bf16LanguageGateUp::Nd(_) => None,
        };
        Ok(Self {
            input_norm_scale: bf16_to_device(&weights.input_norm_scale, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[
                    &weights.attention.q,
                    &weights.attention.k,
                    &weights.attention.v,
                ],
                backend,
            )?
            .with_transposed_weight(backend, use_prepacked, [2048, 2560])?,
            output: Bf16LinearWeights::from_host(&weights.attention.output, backend)?
                .with_transposed_weight(backend, use_nz, [2048, 2048])?,
            post_attention_norm_scale: bf16_to_device(&weights.post_attention_norm_scale, backend)?,
            gate_up,
            paired_gate_up,
            down: Bf16LinearWeights::from_host(&weights.mlp.down, backend)?
                .with_nz_weight(backend, use_nz, [16384, 2048])?,
        })
    }
}

impl Bf16DeviceActionLayer {
    fn from_host(weights: &ActionLayerWeights, backend: &Context, use_nz: bool) -> Result<Self> {
        let use_packed_action = use_nz && action_weight_nz_supported(backend);
        let down = Bf16LinearWeights::from_host(&weights.mlp.down, backend)?
            .with_transposed_weight(backend, use_nz, [4096, 1024])?;
        let packed_down = if use_packed_action
            && down.weight.shape().dims() == [4096, 1024]
            && down.bias.is_none()
        {
            Some(Bf16NzWeight::pack(backend, &down.weight)?)
        } else {
            None
        };
        Ok(Self {
            input_modulation: modulation_to_device(&weights.input_norm, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[
                    &weights.attention.q,
                    &weights.attention.k,
                    &weights.attention.v,
                ],
                backend,
            )?
            .with_nz_weight(backend, use_packed_action, [1024, 2560])?
            .with_transposed_weight(backend, use_nz && !use_packed_action, [1024, 2560])?,
            output: Bf16LinearWeights::from_host(&weights.attention.output, backend)?
                .with_nz_weight(backend, use_nz, [2048, 1024])?,
            post_attention_modulation: modulation_to_device(&weights.post_attention_norm, backend)?,
            gate_up: Bf16LinearWeights::from_host_parts(
                &[&weights.mlp.up, &weights.mlp.gate],
                backend,
            )?
            .with_nz_weight(backend, use_nz, [1024, 8192])?,
            down,
            packed_down,
        })
    }
}

fn modulation_to_device(
    weights: &AdaRmsNormWeights,
    backend: &Context,
) -> Result<Bf16LinearWeights> {
    Bf16LinearWeights::from_host(&weights.modulation, backend)
}
