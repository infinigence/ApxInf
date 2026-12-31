use apxinf_core::{DType, Error, Result, Storage, Tensor};

use super::{math::Math, Inputs};
use crate::ascend_walloss::{
    backend::{ops, transfers::copy_cpu_to_npu, GemmArgs},
    CheckpointGeometry, LayerKind,
};
use ops::{
    gemm,
    linear_attention::GatedDeltaRule,
    norm::{self, RmsNormArgs},
    pointwise::arithmetic::{binary, sum_rows, unary, Binary, Unary},
};

const LANGUAGE: &str = "model.language_model";
const QK_L2_EPS: f32 = 1e-6;

/// Normalized layer input. When the fused add/RMS/quantization kernel ran,
/// the BF16 tensor is only materialized for consumers that still read it.
pub(super) struct Normed {
    bf16: Option<Tensor>,
    quant: Option<(Tensor, Tensor)>,
}

impl Normed {
    pub(super) fn from_bf16(tensor: Tensor) -> Self {
        Self {
            bf16: Some(tensor),
            quant: None,
        }
    }

    fn bf16(&self) -> Result<&Tensor> {
        self.bf16
            .as_ref()
            .ok_or(Error::Contract("missing normalized Nano BF16 input"))
    }
}

struct DeltaConstants {
    taps: Vec<Tensor>,
    dt_bias: Tensor,
    negative_decay: Tensor,
}

/// Scratch and per-row constants for one prefill row count (448 or 384).
pub(super) struct PrefillRows {
    rows: usize,
    delta: Vec<Option<DeltaConstants>>,
    convolution: Option<ConvolutionScratch>,
    mlp: Option<MlpScratch>,
    cos: Tensor,
    sin: Tensor,
    token_ids: Tensor,
}

impl PrefillRows {
    fn prepare(
        math: &Math<'_>,
        cfg: &CheckpointGeometry,
        inputs: &Inputs,
        rows: usize,
        require_native_mlp: bool,
    ) -> Result<Option<Self>> {
        let prompt = inputs.token_ids.numel();
        let last = cfg
            .prompt_kv_layers()
            .last()
            .ok_or(Error::Contract("missing full-attention layer"))?;
        let mut delta = Vec::with_capacity(last + 1);
        for (index, kind) in cfg.text().layer_types.iter().take(last + 1).enumerate() {
            let constants = match kind {
                LayerKind::LinearAttention => {
                    let name = format!("{LANGUAGE}.layers.{index}.linear_attn");
                    Some(DeltaConstants::prepare(math, &name, rows)?)
                }
                LayerKind::FullAttention => None,
            };
            delta.push(constants);
        }
        let history_rows = delta
            .iter()
            .flatten()
            .map(|layer| layer.taps.len() - 1)
            .max()
            .unwrap_or(0);
        let convolution = if history_rows > 0 {
            ConvolutionScratch::prepare(math, rows, &inputs.conv_zero, history_rows)?
        } else {
            None
        };
        let mlp = if last > 0 {
            MlpScratch::prepare(
                math,
                rows,
                cfg.text().hidden_size,
                cfg.text().intermediate_size,
            )?
        } else {
            None
        };
        if require_native_mlp {
            #[cfg(feature = "ascend-910b-bf16-native")]
            if !matches!(
                &mlp,
                Some(MlpScratch {
                    activation: MlpActivationScratch::Native(_),
                    ..
                })
            ) {
                return Ok(None);
            }
            #[cfg(not(feature = "ascend-910b-bf16-native"))]
            return Ok(None);
        }
        let (cos, sin, token_ids) = if rows == prompt {
            (
                inputs.prompt_cos.clone(),
                inputs.prompt_signed_sin.clone(),
                inputs.token_ids.clone(),
            )
        } else {
            let prompt_cos = inputs.prompt_cos.reshape((prompt, 64))?;
            let prompt_sin = inputs.prompt_signed_sin.reshape((prompt, 64))?;
            let view = |tensor: &Tensor| -> Result<Option<Tensor>> {
                ops::shape_ops::try_row_view(math.ctx, tensor, 0, rows)?
                    .map(|view| view.reshape((rows, 1, 64)))
                    .transpose()
            };
            let (Some(cos), Some(sin)) = (view(&prompt_cos)?, view(&prompt_sin)?) else {
                return Ok(None);
            };
            let ids = inputs.token_ids.reshape((prompt, 1))?;
            let Some(token_ids) = ops::shape_ops::try_row_view(math.ctx, &ids, 0, rows)? else {
                return Ok(None);
            };
            (cos, sin, token_ids.reshape(vec![rows])?)
        };
        Ok(Some(Self {
            rows,
            delta,
            convolution,
            mlp,
            cos,
            sin,
            token_ids,
        }))
    }
}

pub(super) struct PrefillConstants {
    last: usize,
    full: PrefillRows,
    #[cfg(feature = "ascend-910b-bf16-native")]
    short: Option<PrefillRows>,
    #[cfg(feature = "ascend-910b-bf16-int8")]
    suffix: Option<SuffixRows>,
}

impl PrefillConstants {
    pub(super) fn prepare(
        math: &Math<'_>,
        cfg: &CheckpointGeometry,
        inputs: &Inputs,
    ) -> Result<Self> {
        let prompt = inputs.token_ids.numel();
        let last = cfg
            .prompt_kv_layers()
            .last()
            .ok_or(Error::Contract("missing full-attention layer"))?;
        let full = PrefillRows::prepare(math, cfg, inputs, prompt, false)?
            .ok_or(Error::Contract("missing Nano prefill constants"))?;
        #[cfg(feature = "ascend-910b-bf16-native")]
        let short = {
            let text = cfg.text();
            let geometry_supported = prompt == 448
                && last > 0
                && text.hidden_size == 2048
                && text.intermediate_size == 6144
                && text.num_attention_heads == 8
                && text.num_key_value_heads == 2
                && text.head_dim == 256
                && text.linear_num_key_heads == 16
                && text.linear_num_value_heads == 16
                && text.linear_key_head_dim == 128
                && text.linear_value_head_dim == 128
                && text.linear_conv_kernel_dim == 4;
            let spans_fit = inputs
                .image_spans
                .iter()
                .all(|&(start, count)| start.checked_add(count).is_some_and(|end| end <= 384));
            if geometry_supported && spans_fit && inputs.prompt_mask_short.is_some() {
                PrefillRows::prepare(math, cfg, inputs, 384, true)?
            } else {
                None
            }
        };
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let suffix = if short.is_some() {
            SuffixRows::prepare(math, cfg, inputs, 320, last)?
        } else {
            None
        };
        Ok(Self {
            last,
            full,
            #[cfg(feature = "ascend-910b-bf16-native")]
            short,
            #[cfg(feature = "ascend-910b-bf16-int8")]
            suffix,
        })
    }

    pub(super) fn short_available(&self) -> bool {
        #[cfg(feature = "ascend-910b-bf16-native")]
        {
            self.short.is_some()
        }
        #[cfg(not(feature = "ascend-910b-bf16-native"))]
        {
            false
        }
    }

    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub(super) fn suffix(&self) -> Option<&SuffixRows> {
        self.suffix.as_ref()
    }

    pub(super) fn rows(&self, short: bool) -> &PrefillRows {
        #[cfg(feature = "ascend-910b-bf16-native")]
        if short {
            if let Some(rows) = &self.short {
                return rows;
            }
        }
        let _ = short;
        &self.full
    }

    pub(super) fn last(&self) -> usize {
        self.last
    }
}


/// Per-layer scratch and row views for the 320-row cached-prefix suffix
/// prefill (prompt rows 64..383).
#[cfg(feature = "ascend-910b-bf16-int8")]
pub(super) struct SuffixRows {
    rows: usize,
    delta: Vec<Option<DeltaConstants>>,
    /// Per DeltaNet layer padded [3 + rows, 6144] conv scratch whose first
    /// three rows hold the cached prefix history and are filled by the seed.
    convolutions: Vec<Option<ConvolutionScratch>>,
    /// Per DeltaNet layer FP32 recurrent state [16, 128, 128] after row 63.
    states: Vec<Option<Tensor>>,
    mlp: Option<MlpScratch>,
    cos: Tensor,
    sin: Tensor,
    token_ids: Tensor,
    image_spans: Vec<(usize, usize)>,
    mask: ops::attention::AttentionVisibility,
}

#[cfg(feature = "ascend-910b-bf16-int8")]
impl SuffixRows {
    fn int8_matrix_ok(math: &Math<'_>, name: &str, dims: (usize, usize)) -> bool {
        use crate::ascend_walloss::weights::weight_dims;
        math.weights
            .optional(&format!("{name}.weight"))
            .is_some_and(|weight| {
                weight.dtype() == DType::I8 && weight_dims(weight) == Some(dims)
            })
            && math
                .weights
                .optional(&format!("{name}.weight_scale"))
                .is_some_and(|scale| {
                    scale.dtype() == DType::F32 && scale.shape().dims() == [dims.1]
                })
    }

    fn bf16_nz_ok(math: &Math<'_>, name: &str, dims: [usize; 2]) -> bool {
        math.weights
            .nz_weight(&format!("{name}.weight"))
            .is_some_and(|weight| weight.logical_shape().dims() == dims)
    }

    fn prepare(
        math: &Math<'_>,
        cfg: &CheckpointGeometry,
        inputs: &Inputs,
        rows: usize,
        last: usize,
    ) -> Result<Option<Self>> {
        let text = cfg.text();
        let prompt = inputs.token_ids.numel();
        if prompt < 64 || rows != 320 || text.hidden_size != 2048 || math.int8_scratch.is_none() {
            return Ok(None);
        }
        let Some(prefix_mask) = inputs.prompt_mask_short.as_ref() else {
            return Ok(None);
        };
        let Some(mask) = prefix_mask.try_causal_suffix_view(math.ctx, 64, rows)? else {
            return Ok(None);
        };
        let mut image_spans = Vec::with_capacity(inputs.image_spans.len());
        for &(start, count) in &inputs.image_spans {
            let Some(shifted) = start.checked_sub(64) else {
                return Ok(None);
            };
            if shifted + count > rows {
                return Ok(None);
            }
            image_spans.push((shifted, count));
        }
        let mut delta = Vec::with_capacity(last + 1);
        let mut convolutions = Vec::with_capacity(last + 1);
        let mut states = Vec::with_capacity(last + 1);
        let channels = text.linear_num_value_heads * text.linear_value_head_dim;
        let mlp_ready = |prefix: &str| -> bool {
            SuffixRows::int8_matrix_ok(math, &format!("{prefix}.gate_up_proj"), (2048, 12288))
                && SuffixRows::int8_matrix_ok(math, &format!("{prefix}.down_proj"), (6144, 2048))
        };
        for (index, kind) in text.layer_types.iter().take(last + 1).enumerate() {
            let layer = format!("{LANGUAGE}.layers.{index}");
            match kind {
                LayerKind::LinearAttention => {
                    let name = format!("{layer}.linear_attn");
                    let ok = SuffixRows::int8_matrix_ok(
                        math,
                        &format!("{name}.in_proj_qkv"),
                        (2048, 3 * channels),
                    ) && SuffixRows::int8_matrix_ok(
                        math,
                        &format!("{name}.in_proj_z"),
                        (2048, 2048),
                    ) && SuffixRows::bf16_nz_ok(math, &format!("{name}.in_proj_ab"), [2048, 32])
                        && SuffixRows::bf16_nz_ok(math, &format!("{name}.out_proj"), [2048, 2048])
                        && mlp_ready(&format!("{layer}.mlp"))
                        && math
                            .weights
                            .optional(&format!("{name}.norm.weight"))
                            .is_some();
                    if !ok {
                        return Ok(None);
                    }
                    delta.push(Some(DeltaConstants::prepare(math, &name, rows)?));
                    convolutions.push(ConvolutionScratch::prepare(
                        math,
                        rows,
                        &inputs.conv_zero,
                        3,
                    )?);
                    let Some(state) = math
                        .output(
                            (
                                text.linear_num_value_heads,
                                text.linear_value_head_dim,
                                text.linear_value_head_dim,
                            ),
                            DType::F32,
                        )
                        .ok()
                    else {
                        return Ok(None);
                    };
                    states.push(Some(state));
                }
                LayerKind::FullAttention => {
                    let name = format!("{layer}.self_attn");
                    let weights_ok = if index == last {
                        SuffixRows::int8_matrix_ok(math, &format!("{name}.k_proj"), (2048, 512))
                            && SuffixRows::int8_matrix_ok(
                                math,
                                &format!("{name}.v_proj"),
                                (2048, 512),
                            )
                            && math
                                .weights
                                .optional(&format!("{name}.k_norm.weight"))
                                .is_some()
                    } else {
                        let qkv_ok = math
                            .weights
                            .int8_qkv_weight(&format!("{name}.qkv_proj.weight"))
                            .is_some_and(|(codes, scales)| {
                                use crate::ascend_walloss::weights::weight_dims;
                                weight_dims(codes) == Some((2048, 5120))
                                    && scales.dtype() == DType::F32
                                    && scales.shape().dims() == [5120]
                            });
                        qkv_ok
                            && SuffixRows::bf16_nz_ok(math, &format!("{name}.o_proj"), [2048, 2048])
                            && math
                                .weights
                                .optional(&format!("{name}.q_norm.weight"))
                                .is_some()
                            && math
                                .weights
                                .optional(&format!("{name}.k_norm.weight"))
                                .is_some()
                            && mlp_ready(&format!("{layer}.mlp"))
                    };
                    if !weights_ok {
                        return Ok(None);
                    }
                    delta.push(None);
                    convolutions.push(None);
                    states.push(None);
                }
            }
        }
        let prompt_cos = inputs.prompt_cos.reshape((prompt, 64))?;
        let prompt_sin = inputs.prompt_signed_sin.reshape((prompt, 64))?;
        let view = |tensor: &Tensor| -> Result<Option<Tensor>> {
            ops::shape_ops::try_row_view(math.ctx, tensor, 64, rows)?
                .map(|view| view.reshape((rows, 1, 64)))
                .transpose()
        };
        let (Some(cos), Some(sin)) = (view(&prompt_cos)?, view(&prompt_sin)?) else {
            return Ok(None);
        };
        let ids = inputs.token_ids.reshape((prompt, 1))?;
        let Some(token_ids) = ops::shape_ops::try_row_view(math.ctx, &ids, 64, rows)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            rows,
            delta,
            convolutions,
            states,
            mlp: None,
            cos,
            sin,
            token_ids: token_ids.reshape(vec![rows])?,
            image_spans,
            mask,
        }))
    }
}

pub(super) struct MlpScratch {
    activation: MlpActivationScratch,
    down: Tensor,
    width: usize,
}

enum MlpActivationScratch {
    Cann {
        projected: Tensor,
        gate: Tensor,
        up: Tensor,
        silu: Tensor,
    },
    #[cfg(feature = "ascend-910b-bf16-native")]
    Native(gemm::SwiGluMlpBf16Scratch),
}

impl MlpScratch {
    pub(super) fn prepare(
        math: &Math<'_>,
        rows: usize,
        hidden: usize,
        width: usize,
    ) -> Result<Option<Self>> {
        #[cfg(feature = "ascend-910b-bf16-native")]
        if let Some(scratch) =
            gemm::try_allocate_swiglu_mlp_bf16_scratch(math.ctx, rows, hidden, width)?
        {
            return Ok(Some(Self {
                activation: MlpActivationScratch::Native(scratch),
                down: math.output((rows, hidden), DType::BF16)?,
                width,
            }));
        }
        if !gemm::supports_gemm_two_column_groups_nz_into(math.ctx, rows, hidden, width) {
            return Ok(None);
        }
        let projected = math.output((2 * rows, width), DType::BF16)?;
        let Some(gate) = ops::shape_ops::try_row_view(math.ctx, &projected, 0, rows)? else {
            return Ok(None);
        };
        let Some(up) = ops::shape_ops::try_row_view(math.ctx, &projected, rows, rows)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            activation: MlpActivationScratch::Cann {
                projected,
                gate,
                up,
                silu: math.output((rows, width), DType::BF16)?,
            },
            down: math.output((rows, hidden), DType::BF16)?,
            width,
        }))
    }

    pub(super) fn project(&self, math: &Math<'_>, input: &Normed, name: &str) -> Result<Tensor> {
        let gate_up_key = format!("{name}.gate_up_proj.weight");
        let Some(down) = math.weights.nz_weight(&format!("{name}.down_proj.weight")) else {
            return math.mlp_with_quant(
                input.bf16.as_ref(),
                name,
                self.width,
                input.quant.as_ref(),
            );
        };
        let input_bf16 = input.bf16()?;
        let mut output = self.down.clone();
        match &self.activation {
            MlpActivationScratch::Cann {
                projected,
                gate,
                up,
                silu,
            } => {
                let Some(gate_up) = math.weights.nz_weight(&gate_up_key) else {
                    return math.mlp_with_quant(
                        input.bf16.as_ref(),
                        name,
                        self.width,
                        input.quant.as_ref(),
                    );
                };
                let mut projected = projected.clone();
                gemm::gemm_two_column_groups_nz_into(
                    math.ctx,
                    input_bf16,
                    gate_up,
                    &mut projected,
                )?;
                let mut silu = silu.clone();
                unary(math.ctx, Unary::Silu, gate, &mut silu)?;
                // SiLU has consumed the original gate. Its BF16 output and
                // the up rows are disjoint from the product's destination.
                let mut product = gate.clone();
                binary(math.ctx, Binary::Multiply, &silu, up, &mut product)?;
                gemm::gemm_weight_nz(math.ctx, &product, down, &mut output)?;
            }
            #[cfg(feature = "ascend-910b-bf16-native")]
            MlpActivationScratch::Native(scratch) => {
                let gate_up = if let Some(interleaved) =
                    math.weights.interleaved_gate_up_weight(&gate_up_key)
                {
                    gemm::GateUpSwiGluWeight::Interleaved(interleaved)
                } else if let Some(split) = math.weights.nz_weight(&gate_up_key) {
                    gemm::GateUpSwiGluWeight::Split(split)
                } else {
                    return math.mlp_with_quant(
                        input.bf16.as_ref(),
                        name,
                        self.width,
                        input.quant.as_ref(),
                    );
                };
                gemm::gemm_swiglu_mlp_bf16(
                    math.ctx,
                    input_bf16,
                    gate_up,
                    down,
                    scratch,
                    &mut output,
                )?;
            }
        }
        Ok(output)
    }
}

struct ConvolutionScratch {
    padded: Tensor,
    projected: Tensor,
}

impl ConvolutionScratch {
    fn prepare(
        math: &Math<'_>,
        rows: usize,
        zero: &Tensor,
        history_rows: usize,
    ) -> Result<Option<Self>> {
        let [zero_rows, channels] = *zero.shape().dims() else {
            return Ok(None);
        };
        if zero.dtype() != DType::F32
            || history_rows > zero_rows
            || channels == 0
            || channels % 16 != 0
        {
            return Ok(None);
        }
        // A four-tap convolution uses exactly three history rows, which is
        // also the input layout required by the 910B fused path.
        let padded_rows = history_rows
            .checked_add(rows)
            .filter(|&n| {
                n.checked_mul(channels)
                    .and_then(|n| n.checked_mul(DType::BF16.size_in_bytes()))
                    .is_some()
            })
            .ok_or(Error::Contract("Nano convolution scratch size overflow"))?;
        let padded = math.output((padded_rows, channels), DType::BF16)?;
        let Some(prefix) = ops::shape_ops::try_row_view(math.ctx, &padded, 0, history_rows)? else {
            return Ok(None);
        };
        let Some(projected) = ops::shape_ops::try_row_view(math.ctx, &padded, history_rows, rows)?
        else {
            return Ok(None);
        };
        // The prefix stays zero for the lifetime of the plan. Each layer
        // overwrites only the projected rows after the previous layer reads them
        // on the same stream.
        copy_cpu_to_npu(
            &Tensor::zeros((history_rows, channels), DType::BF16),
            &prefix,
        )?;
        Ok(Some(Self { padded, projected }))
    }
}

impl DeltaConstants {
    fn prepare(math: &Math<'_>, name: &str, rows: usize) -> Result<Self> {
        let filter = math.weights.get(&format!("{name}.conv1d.weight"))?;
        let channels = filter.shape().dims()[0];
        let tap_count = filter.shape().dims()[2];
        let active = tap_count.min(rows);
        if active == 0 {
            return Err(Error::Contract("empty Nano convolution"));
        }
        let filter = math.cast(filter, DType::F32)?;
        // Store the coefficient for delay zero first, matching the accumulation order.
        let taps = if tap_count == 4 && active == 4 {
            math.split_last(&filter.reshape((channels, tap_count))?, [1; 4])?
                .into_iter()
                .rev()
                .map(|tap| tap.reshape((1, channels)))
                .collect::<Result<_>>()?
        } else {
            (tap_count - active..tap_count)
                .rev()
                .map(|col| math.slice(&filter, 2, col, 1)?.reshape((1, channels)))
                .collect::<Result<_>>()?
        };
        let dt_bias = math.cast(math.weights.get(&format!("{name}.dt_bias"))?, DType::F32)?;
        let a_log = math.cast(math.weights.get(&format!("{name}.A_log"))?, DType::F32)?;
        let negative_decay = math.unary(
            Unary::MultiplyScalar(-1.0),
            &math.unary(Unary::Exp, &a_log)?,
        )?;
        Ok(Self {
            taps,
            dt_bias,
            negative_decay,
        })
    }
}

pub(super) struct Kv {
    pub key: Tensor,
    pub value: Tensor,
    /// Optional FRACTAL_NZ mirror of prompt rows for the short Action GQA path.
    #[allow(dead_code)]
    pub packed: Option<PackedKv>,
}

pub(super) struct PackedKv {
    #[allow(dead_code)]
    pub key_nz: Tensor,
    #[allow(dead_code)]
    pub value_nz: Tensor,
}

impl Kv {
    fn write_key(&mut self, math: &Math<'_>, start: usize, key: &Tensor) -> Result<()> {
        ops::cache::write_rows(math.ctx, &mut self.key, start, key)
    }

    fn project_value(
        &mut self,
        math: &Math<'_>,
        x: &Tensor,
        name: &str,
        start: usize,
        shape: (usize, usize, usize),
    ) -> Result<Tensor> {
        let weight = math.weights.get(&format!("{name}.weight"))?;
        let (rows, heads, depth) = shape;
        let width = heads * depth;
        if x.dtype() == DType::BF16
            && weight.dtype() == DType::BF16
            && weight.shape().dims() == [x.shape().dims()[1], width]
            && math.weights.optional(&format!("{name}.bias")).is_none()
        {
            let cache = self.value.reshape((self.value.shape().dims()[0], width))?;
            if let Some(mut output) = ops::shape_ops::try_row_view(math.ctx, &cache, start, rows)? {
                // The projection input and weight are separate from the cache.
                // All readers of these rows follow the GEMM on the bound stream.
                ops::gemm::gemm(math.ctx, GemmArgs::new(x, weight, &mut output))?;
                return output.reshape(shape);
            }
        }
        let value = math.linear(x, name)?.reshape(shape)?;
        ops::cache::write_rows(math.ctx, &mut self.value, start, &value)?;
        Ok(value)
    }
}

pub(super) struct Qkv {
    pub query: Tensor,
    pub kv: Kv,
    pub gate: Tensor,
}

fn norm_head_f32(math: &Math<'_>, x: &Tensor, weight: &str, eps: f32) -> Result<Tensor> {
    let width = x.shape().dims()[2];
    math.rms(
        &x.reshape((x.numel() / width, width))?,
        math.weights.get(weight)?,
        eps,
    )
}

fn project_kv(
    math: &Math<'_>,
    x: Option<&Tensor>,
    quantized: Option<&(Tensor, Tensor)>,
    name: &str,
    suffix: &str,
    geometry: &CheckpointGeometry,
    (cache, start): (&mut Kv, usize),
) -> Result<Kv> {
    let cfg = geometry.text();
    let rows = match (x, quantized) {
        (Some(x), _) => x.shape().dims()[0],
        (None, Some((codes, _))) => codes.shape().dims()[0],
        (None, None) => return Err(Error::Contract("missing Nano KV projection input")),
    };
    let shape = (rows, cfg.num_key_value_heads, cfg.head_dim);
    let key_name = format!("{name}.k_proj{suffix}");
    let key = math
        .linear_with_quant(&key_name, quantized, x)?
        .reshape(shape)?;
    let value_name = format!("{name}.v_proj{suffix}");
    let quantized_value = {
        #[cfg(feature = "ascend-910b-bf16-int8")]
        {
            quantized.is_some()
                && math
                    .weights
                    .optional(&format!("{value_name}.weight"))
                    .is_some_and(|weight| weight.dtype() == DType::I8)
        }
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        {
            false
        }
    };
    let value = if quantized_value {
        let value = math
            .linear_with_quant(&value_name, quantized, x)?
            .reshape(shape)?;
        ops::cache::write_rows(math.ctx, &mut cache.value, start, &value)?;
        value
    } else {
        cache.project_value(
            math,
            x.ok_or(Error::Contract("missing Nano KV BF16 input"))?,
            &value_name,
            start,
            shape,
        )?
    };
    Ok(Kv {
        key,
        value,
        packed: None,
    })
}

fn split_packed_qkv(
    math: &Math<'_>,
    packed: &Tensor,
    q_shape: (usize, usize, usize),
    kv_shape: (usize, usize, usize),
    (cache, start): (&mut Kv, usize),
) -> Result<(Tensor, Tensor, Kv)> {
    let (rows, q_heads, width) = q_shape;
    let q_cols = q_heads * width;
    let kv_cols = kv_shape.1 * width;
    let mut query = math.output((rows, q_cols), DType::BF16)?;
    let mut gate = math.output((rows, q_cols), DType::BF16)?;
    let mut key = math.output((rows, kv_cols), DType::BF16)?;
    // The split can write V directly to these disjoint cache rows.
    let cache_matrix = cache
        .value
        .reshape((cache.value.shape().dims()[0], kv_cols))?;
    let value_view = ops::shape_ops::try_row_view(math.ctx, &cache_matrix, start, rows)?;
    let writes_cache = value_view.is_some();
    let mut value = match value_view {
        Some(view) => view,
        None => math.output((rows, kv_cols), DType::BF16)?,
    };
    ops::shape_ops::split_columns(
        math.ctx,
        packed,
        &mut [&mut query, &mut gate, &mut key, &mut value],
    )?;
    let value = value.reshape(kv_shape)?;
    if !writes_cache {
        ops::cache::write_rows(math.ctx, &mut cache.value, start, &value)?;
    }
    let key = key.reshape(kv_shape)?;
    Ok((
        query.reshape(q_shape)?,
        gate,
        Kv {
            key,
            value,
            packed: None,
        },
    ))
}

pub(super) fn qkv(
    math: &Math<'_>,
    x: Option<&Tensor>,
    quantized: Option<&(Tensor, Tensor)>,
    name: &str,
    suffix: &str,
    geometry: &CheckpointGeometry,
    cos: &Tensor,
    signed_sin: &Tensor,
    cache_rows: (&mut Kv, usize),
) -> Result<Qkv> {
    let cfg = geometry.text();
    let rows = match (x, quantized) {
        (Some(x), _) => x.shape().dims()[0],
        (None, Some((codes, _))) => codes.shape().dims()[0],
        (None, None) => return Err(Error::Contract("missing Nano QKV input")),
    };
    let width = cfg.head_dim;
    let (cache, start) = cache_rows;
    let q_cols = cfg.num_attention_heads * width;
    let k_cols = cfg.num_key_value_heads * width;
    let packed_weight = math
        .weights
        .nz_weight(&format!("{name}.qkv_proj{suffix}.weight"));
    let packed_projection: Option<Tensor> = if let Some(weight) = packed_weight {
        let x = math.cast(
            x.ok_or(Error::Contract("missing Nano QKV BF16 input"))?,
            DType::BF16,
        )?;
        let mut packed = math.output((rows, 2 * (q_cols + k_cols)), DType::BF16)?;
        ops::gemm::gemm_weight_nz(math.ctx, &x, weight, &mut packed)?;
        Some(packed)
    } else {
        #[cfg(feature = "ascend-910b-bf16-int8")]
        {
            if suffix.is_empty() {
                if let Some((codes_weight, channel_scales)) = math
                    .weights
                    .int8_qkv_weight(&format!("{name}.qkv_proj.weight"))
                {
                    let (codes, row_scales) = match quantized {
                        Some((codes, scales)) => (codes.clone(), scales.clone()),
                        None => {
                            let x = math.cast(
                                x.ok_or(Error::Contract("missing Nano QKV input"))?,
                                DType::BF16,
                            )?;
                            math.quantize_input(&x)?
                        }
                    };
                    let (_, cols) = crate::ascend_walloss::weights::weight_dims(codes_weight)
                        .ok_or(Error::Contract("invalid Nano INT8 QKV weight shape"))?;
                    let mut packed = math.output((rows, cols), DType::BF16)?;
                    math.w8a8_gemm_into(
                        &codes,
                        &row_scales,
                        codes_weight,
                        channel_scales,
                        &mut packed,
                    )?;
                    Some(packed)
                } else {
                    None
                }
            } else {
                None
            }
        }
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        {
            None
        }
    };
    let (q, gate, Kv { key, value, .. }) = if let Some(packed) = packed_projection {
        #[cfg(feature = "ascend-910b-bf16-native")]
        if (cfg.num_attention_heads, cfg.num_key_value_heads, width) == (8, 2, 256)
            && matches!(rows, 16 | 320 | 384 | 448 | 528)
        {
            let key_matrix = cache.key.reshape((cache.key.shape().dims()[0], k_cols))?;
            let value_matrix = cache
                .value
                .reshape((cache.value.shape().dims()[0], k_cols))?;
            if let (Some(key), Some(value)) = (
                ops::shape_ops::try_row_view(math.ctx, &key_matrix, start, rows)?,
                ops::shape_ops::try_row_view(math.ctx, &value_matrix, start, rows)?,
            ) {
                let mut key = key.reshape((rows, cfg.num_key_value_heads, width))?;
                let mut value = value.reshape(key.shape().clone())?;
                let weights = [
                    math.weights.get(&format!("{name}.q_norm{suffix}.weight"))?,
                    math.weights.get(&format!("{name}.k_norm{suffix}.weight"))?,
                ];
                if let Some([query, gate]) = ops::rope::try_packed_qkv_rms_partial_rope_bf16(
                    math.ctx,
                    &packed,
                    weights,
                    [cos, signed_sin],
                    [&mut key, &mut value],
                    cfg.rms_norm_eps,
                )? {
                    return Ok(Qkv {
                        query,
                        kv: Kv {
                            key,
                            value,
                            packed: None,
                        },
                        gate,
                    });
                }
            }
        }
        split_packed_qkv(
            math,
            &packed,
            (rows, cfg.num_attention_heads, width),
            (rows, cfg.num_key_value_heads, width),
            (cache, start),
        )?
    } else {
        let x = x.ok_or(Error::Contract("missing Nano QKV fallback input"))?;
        let q = math
            .linear(x, &format!("{name}.q_proj{suffix}"))?
            .reshape((rows, cfg.num_attention_heads, 2 * width))?;
        let [q, gate] = math.split_last(&q, [width; 2])?;
        let kv = project_kv(math, Some(x), None, name, suffix, geometry, (cache, start))?;
        (q, gate.reshape((rows, q_cols))?, kv)
    };
    let q = norm_head_f32(
        math,
        &q,
        &format!("{name}.q_norm{suffix}.weight"),
        cfg.rms_norm_eps,
    )?;
    let key = norm_head_f32(
        math,
        &key,
        &format!("{name}.k_norm{suffix}.weight"),
        cfg.rms_norm_eps,
    )?;
    // Write the rotated key directly to the cache before attention reads it.
    let cache_matrix = cache.key.reshape((cache.key.shape().dims()[0], k_cols))?;
    let key_output = ops::shape_ops::try_row_view(math.ctx, &cache_matrix, start, rows)?;
    #[cfg(feature = "ascend-910b-bf16-native")]
    if let Some(key_output) = &key_output {
        let q = q.reshape((rows, cfg.num_attention_heads, width))?;
        let k = key.reshape((rows, cfg.num_key_value_heads, width))?;
        let mut key_out = key_output.reshape(k.shape().clone())?;
        if let Some(query) =
            ops::rope::try_cast_partial_rope_bf16(math.ctx, &q, &k, cos, signed_sin, &mut key_out)?
        {
            return Ok(Qkv {
                query,
                kv: Kv {
                    key: key_out,
                    value,
                    packed: None,
                },
                gate,
            });
        }
    }

    // Both normalization results still round to BF16 before rotary math.
    let qk = if let Some(qk) = ops::shape_ops::try_cast_bf16_column_pair(
        math.ctx,
        &q.reshape((rows, q_cols))?,
        &key.reshape((rows, k_cols))?,
    )? {
        qk.reshape((
            rows,
            cfg.num_attention_heads + cfg.num_key_value_heads,
            width,
        ))?
    } else {
        let q = math
            .cast(&q, DType::BF16)?
            .reshape((rows, cfg.num_attention_heads, width))?;
        let key = math
            .cast(&key, DType::BF16)?
            .reshape((rows, cfg.num_key_value_heads, width))?;
        math.cat(&[&q, &key], 1)?
    };
    let writes_cache = key_output.is_some();
    let [query, key] = math.rotate_qk(
        &qk,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cos,
        signed_sin,
        key_output,
    )?;
    if !writes_cache {
        cache.write_key(math, start, &key)?;
    }
    Ok(Qkv {
        query,
        kv: Kv {
            key,
            value,
            packed: None,
        },
        gate,
    })
}

fn l2(math: &Math<'_>, input: &Tensor) -> Result<Tensor> {
    let width = *input
        .shape()
        .dims()
        .last()
        .expect("rank checked at device admission");
    let x = input.reshape((input.numel() / width, width))?;
    let squared = math.mul(&x, &x)?;
    // Both the squares and their row sums round to BF16 before epsilon.
    let mut norm = math.output((x.shape().dims()[0], 1), x.dtype())?;
    sum_rows(math.ctx, &squared, &mut norm)?;
    let norm = math.unary(Unary::AddScalar(QK_L2_EPS), &norm)?;
    let norm = math.unary(Unary::Rsqrt, &norm)?;
    math.mul(&x, &norm)?.reshape(input.shape().clone())
}

fn try_project_with_prefix(
    math: &Math<'_>,
    x: &Tensor,
    pre_quant: Option<&(Tensor, Tensor)>,
    name: &str,
    scratch: &ConvolutionScratch,
    quantized: &mut Option<(Tensor, Tensor)>,
) -> Result<Option<(Tensor, Tensor)>> {
    let _ = &quantized;
    let [rows, hidden] = *x.shape().dims() else {
        return Ok(None);
    };
    let channels = scratch.projected.shape().dims()[1];
    if x.dtype() != DType::BF16
        || scratch.projected.shape().dims()[0] != rows
        || math.weights.optional(&format!("{name}.bias")).is_some()
    {
        return Ok(None);
    }
    let weight_name = format!("{name}.weight");
    let mut projected = scratch.projected.clone();
    if let Some(weight) = math.weights.nz_weight(&weight_name) {
        if weight.logical_shape().dims() != [hidden, channels] {
            return Ok(None);
        }
        ops::gemm::gemm_weight_nz(math.ctx, x, weight, &mut projected)?;
    } else {
        let weight = math.weights.get(&weight_name)?;
        #[cfg(feature = "ascend-910b-bf16-int8")]
        if weight.dtype() == DType::I8 {
            if crate::ascend_walloss::weights::weight_dims(weight) != Some((hidden, channels)) {
                return Ok(None);
            }
            let (codes, row_scales) = match pre_quant {
                Some((codes, scales)) => (codes.clone(), scales.clone()),
                None => math.quantize_input(x)?,
            };
            let channel_scales = math.weights.get(&format!("{name}.weight_scale"))?;
            math.w8a8_gemm_into(&codes, &row_scales, weight, channel_scales, &mut projected)?;
            *quantized = Some((codes, row_scales));
            return Ok(Some((projected, scratch.padded.clone())));
        }
        if weight.dtype() != DType::BF16 || weight.shape().dims() != [hidden, channels] {
            return Ok(None);
        }
        ops::gemm::gemm(math.ctx, GemmArgs::new(x, weight, &mut projected))?;
    }
    Ok(Some((projected, scratch.padded.clone())))
}

fn projected_causal_convolution(
    math: &Math<'_>,
    x: &Tensor,
    projection: &str,
    taps: &[Tensor],
    zero: &Tensor,
    prefixed: Option<(Tensor, Tensor)>,
) -> Result<Tensor> {
    let rows = x.shape().dims()[0];
    let (first, delayed) = taps
        .split_first()
        .ok_or(Error::Contract("empty Nano convolution"))?;
    let padding = match &prefixed {
        Some((_, padded)) => padded.shape().dims()[0] - rows,
        None => zero.shape().dims()[0],
    };
    if padding < delayed.len() {
        return Err(Error::Contract("insufficient Nano convolution padding"));
    }
    let (x, padded, multiply) = if let Some((x, padded)) = prefixed {
        #[cfg(feature = "ascend-910b-bf16-native")]
        if let Some(output) = ops::pointwise::try_causal_conv4_silu_bf16(math.ctx, &padded, taps)? {
            return Ok(output);
        }
        (x, Some(padded), Binary::MultiplyPromoteBf16)
    } else {
        let projected = math.linear(x, projection)?;
        let (x, padded) = if delayed.is_empty() {
            (math.cast(&projected, DType::F32)?, None)
        } else if let Some((x, padded)) =
            ops::shape_ops::try_widen_with_prefix(math.ctx, &projected, zero)?
        {
            (x, Some(padded))
        } else {
            let x = math.cast(&projected, DType::F32)?;
            let padded = math.cat(&[zero, &x], 0)?;
            (x, Some(padded))
        };
        (x, padded, Binary::Multiply)
    };
    let channels = x.shape().dims()[1];
    let mut total = math.output((rows, channels), DType::F32)?;
    binary(math.ctx, multiply, &x, first, &mut total)?;
    if let Some(padded) = padded {
        let mut product = math.output((rows, channels), DType::F32)?;
        let (
            Storage::Gpu { handle: sum, .. },
            Storage::Gpu {
                handle: scratch, ..
            },
        ) = (total.storage(), product.storage())
        else {
            return Err(Error::Contract(
                "Nano convolution scratch needs NPU storage",
            ));
        };
        let (sum, scratch) = (sum.ptr(), scratch.ptr());
        let stream = math.ctx.raw_stream();
        // All taps use this stream. Each add consumes the product before the
        // next multiply overwrites it, and both operations round in FP32.
        for (index, tap) in delayed.iter().enumerate() {
            let start = padding - index - 1;
            let input = math.row_view_or_slice(&padded, start, rows)?;
            binary(math.ctx, multiply, &input, tap, &mut product)?;
            ops::aclnn_inplace_add(
                sum,
                scratch,
                total.shape(),
                product.shape(),
                DType::F32,
                stream,
            )?;
        }
    }
    math.unary(Unary::Silu, &math.cast(&total, DType::BF16)?)
}

/// Per-layer prefix-cache hooks for one DeltaNet layer.
#[allow(dead_code)]
struct DeltaExtras<'a> {
    /// Cached FP32 state after row 63 (320-row suffix path).
    initial_state: Option<&'a Tensor>,
    /// Prefix-seed capture destinations: the projected rows 61..63 history and
    /// the FP32 state after chunk 0.
    seed_state: Option<&'a Tensor>,
    seed_history: Option<&'a Tensor>,
}

/// Copy projected rows 61..63 (padded rows 64..66) into a suffix layer's
/// three leading convolution history rows.
#[cfg(feature = "ascend-910b-bf16-int8")]
fn copy_seed_history(math: &Math<'_>, padded: &Tensor, history: &Tensor) -> Result<()> {
    const HISTORY_ROW: usize = 64;
    const CHANNELS: usize = 6144;
    let (Storage::Gpu { handle: source, .. }, Storage::Gpu { handle: target, .. }) =
        (padded.storage(), history.storage())
    else {
        return Err(Error::Contract("prefix seed history needs NPU storage"));
    };
    let source_ptr = source.ptr() + HISTORY_ROW * CHANNELS * DType::BF16.size_in_bytes();
    ops::aclnn_d2d_copy(
        target.ptr(),
        source_ptr,
        3 * CHANNELS,
        DType::BF16,
        math.ctx.raw_stream(),
    )
}

fn delta(
    math: &Math<'_>,
    x_normed: &Normed,
    name: &str,
    input: &Inputs,
    cfg: &CheckpointGeometry,
    recurrence: &mut GatedDeltaRule<'_>,
    constants: &DeltaConstants,
    convolution: Option<&ConvolutionScratch>,
    extras: &DeltaExtras<'_>,
) -> Result<Tensor> {
    let x = x_normed.bf16()?;
    let pre_quant = x_normed.quant.as_ref();
    let cfg = cfg.text();
    let rows = x.shape().dims()[0];
    let heads = cfg.linear_num_value_heads;
    let width = cfg.linear_value_head_dim;
    let channels = heads * width;
    // Padded prompt rows are a trailing suffix isolated by the causal mask and
    // never read by the action attention mask. Skip the per-layer zeroing mul.
    let projection = format!("{name}.in_proj_qkv");
    let mut quantized_input: Option<(Tensor, Tensor)> = None;
    let prefixed = match convolution {
        Some(scratch) if constants.taps.len() > 1 => try_project_with_prefix(
            math,
            x,
            pre_quant,
            &projection,
            scratch,
            &mut quantized_input,
        )?,
        _ => None,
    };
    #[cfg(feature = "ascend-910b-bf16-int8")]
    if let (Some(history), Some((_, padded))) = (extras.seed_history, prefixed.as_ref()) {
        copy_seed_history(math, padded, history)?;
    }
    #[cfg(not(feature = "ascend-910b-bf16-int8"))]
    let _ = extras;
    let tnd = (rows, heads, width);
    let weight = math.weights.get(&format!("{name}.norm.weight"))?;
    let mut output = math.output(tnd, DType::BF16)?;
    // The 384-row DeltaNet path hides in_proj_z and in_proj_ab on the cube
    // half of the fused convolution kernel. Its outputs match the standalone
    // projection kernels, so the fallback below stays numerically identical.
    let fused_delta: Option<(Tensor, Tensor, Tensor, Tensor, Tensor)> = {
        #[cfg(feature = "ascend-910b-bf16-native")]
        {
            if rows == 384
                && channels == 2048
                && x.dtype() == DType::BF16
                && recurrence.supports_cann_qkv()
                && recurrence.supports_projected_gates()
            {
                match (
                    prefixed.as_ref(),
                    math.weights.nz_weight(&format!("{name}.in_proj_z.weight")),
                    math.weights.nz_weight(&format!("{name}.in_proj_ab.weight")),
                ) {
                    (Some((_, padded)), Some(z_weight), Some(ab_weight))
                        if z_weight.logical_shape().dims() == [2048, 2048]
                            && ab_weight.logical_shape().dims() == [2048, 32] =>
                    {
                        let mut gate_flat = math.output((rows, channels), DType::BF16)?;
                        let mut ab_flat = math.output((rows, 32), DType::BF16)?;
                        let mut q = math.output(tnd, DType::BF16)?;
                        let mut k = math.output(tnd, DType::BF16)?;
                        let mut v = math.output(tnd, DType::BF16)?;
                        let z_dims = z_weight.logical_shape().dims();
                        let ab_dims = ab_weight.logical_shape().dims();
                        if ops::linear_attention::try_delta_proj_conv_bf16(
                            math.ctx,
                            &x,
                            padded,
                            &constants.taps,
                            z_weight.storage_ptr(),
                            [z_dims[0], z_dims[1]],
                            ab_weight.storage_ptr(),
                            [ab_dims[0], ab_dims[1]],
                            &mut gate_flat,
                            &mut ab_flat,
                            &mut q,
                            &mut k,
                            &mut v,
                            QK_L2_EPS,
                        )? {
                            Some((gate_flat, ab_flat, q, k, v))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            }
        }
        #[cfg(not(feature = "ascend-910b-bf16-native"))]
        {
            None
        }
    };
    #[cfg(feature = "ascend-910b-bf16-native")]
    let mut fused_conv_qkv: Option<(Tensor, Tensor, Tensor)> = None;
    #[cfg(feature = "ascend-910b-bf16-native")]
    let ab = if let Some((_, ab_flat, _, _, _)) = &fused_delta {
        Some(ab_flat.clone())
    } else if recurrence.supports_projected_gates() && x.dtype() == DType::BF16 {
        let weight_name = format!("{name}.in_proj_ab.weight");
        if let Some(weight) = math.weights.nz_weight(&weight_name) {
            let mut out = math.output((rows, 32), DType::BF16)?;
            // The W8A8 path hides this BF16 projection under the causal
            // convolution + SiLU + L2 kernel on the vector half.
            #[cfg(feature = "ascend-910b-bf16-int8")]
            let fused = {
                let z_int8 = math
                    .weights
                    .optional(&format!("{name}.in_proj_z.weight"))
                    .is_some_and(|weight| weight.dtype() == DType::I8);
                let mut done = false;
                if matches!(rows, 320 | 384)
                    && channels == 2048
                    && prefixed.is_some()
                    && quantized_input.is_some()
                    && recurrence.supports_cann_qkv()
                    && z_int8
                {
                    if let Some((_, padded)) = prefixed.as_ref() {
                        let mut q = math.output(tnd, DType::BF16)?;
                        let mut k = math.output(tnd, DType::BF16)?;
                        let mut v = math.output(tnd, DType::BF16)?;
                        let dims = weight.logical_shape().dims();
                        if ops::linear_attention::try_delta_ab_conv_bf16(
                            math.ctx,
                            x,
                            padded,
                            &constants.taps,
                            weight.storage_ptr(),
                            [dims[0], dims[1]],
                            &mut out,
                            &mut q,
                            &mut k,
                            &mut v,
                            QK_L2_EPS,
                        )? {
                            fused_conv_qkv = Some((q, k, v));
                            done = true;
                        }
                    }
                }
                done
            };
            #[cfg(not(feature = "ascend-910b-bf16-int8"))]
            let fused = false;
            if !fused {
                ops::gemm::gemm_weight_nz(math.ctx, x, weight, &mut out)?;
            }
            Some(out)
        } else {
            math.weights
                .optional(&weight_name)
                .map(|weight| math.matmul(&x, weight))
                .transpose()?
        }
    } else {
        None
    };
    #[cfg(feature = "ascend-910b-bf16-native")]
    let projected_gates = || {
        ab.as_ref()
            .map(|ab| ops::linear_attention::GatedDeltaGateProjection {
                ab,
                dt_bias: &constants.dt_bias,
                negative_decay: &constants.negative_decay,
            })
    };
    #[cfg(feature = "ascend-910b-bf16-native")]
    {
        let gate_weight_name = format!("{name}.in_proj_z.weight");
        let deferred_weight = if rows == 528
            && channels == 2048
            && x.dtype() == DType::BF16
            && x.shape().dims() == [528, 2048]
            && prefixed.is_some()
            && recurrence.supports_projected_gates()
        {
            math.weights
                .nz_weight(&gate_weight_name)
                .filter(|weight| weight.logical_shape().dims() == [2048, 2048])
        } else {
            None
        };
        if let (Some(gate_weight), Some(gates), Some((_, padded))) =
            (deferred_weight, projected_gates(), &prefixed)
        {
            let gate_tensor = math.output((rows, channels), DType::BF16)?.reshape(tnd)?;
            let gate_dims = gate_weight.logical_shape().dims();
            let deferred = ops::linear_attention::GatedDeltaDeferredGate {
                input: &x,
                weight_ptr: gate_weight.storage_ptr(),
                weight_shape: [gate_dims[0], gate_dims[1]],
                output: &gate_tensor,
            };
            let readout = ops::linear_attention::GatedDeltaReadout {
                gate: &gate_tensor,
                weight,
                eps: cfg.rms_norm_eps,
            };
            if recurrence.try_enqueue_convolved_qkv_with_gate(
                padded,
                &constants.taps,
                gates,
                deferred,
                &mut output,
                QK_L2_EPS,
                readout,
            )? {
                return math.linear(
                    &output.reshape((rows, channels))?,
                    &format!("{name}.out_proj"),
                );
            }
        }
    }
    let gate = match fused_delta.as_ref() {
        Some((gate_flat, _, _, _, _)) => gate_flat.clone().reshape(tnd)?,
        None => {
            let fallback = |math: &Math<'_>| -> Result<Tensor> {
                math.linear(&x, &format!("{name}.in_proj_z"))?.reshape(tnd)
            };
            #[cfg(feature = "ascend-910b-bf16-int8")]
            {
                if let Some((codes, row_scales)) = quantized_input.as_ref() {
                    let inner = x.shape().dims()[1];
                    let z_name = format!("{name}.in_proj_z");
                    if math
                        .weights
                        .optional(&format!("{z_name}.weight"))
                        .is_some_and(|weight| {
                            weight.dtype() == DType::I8
                                && crate::ascend_walloss::weights::weight_dims(weight)
                                    == Some((inner, channels))
                        })
                    {
                        math.linear_w8a8(&z_name, codes, row_scales)?.reshape(tnd)?
                    } else {
                        fallback(math)?
                    }
                } else {
                    fallback(math)?
                }
            }
            #[cfg(not(feature = "ascend-910b-bf16-int8"))]
            {
                fallback(math)?
            }
        }
    };
    #[cfg(feature = "ascend-910b-bf16-native")]
    let readout = || ops::linear_attention::GatedDeltaReadout {
        gate: &gate,
        weight,
        eps: cfg.rms_norm_eps,
    };
    #[cfg(feature = "ascend-910b-bf16-native")]
    if recurrence.supports_cann_qkv()
        && matches!(rows, 320 | 384 | 448)
        && channels == 2048
        && x.dtype() == DType::BF16
    {
        if prefixed.is_some() {
            let fallback_gates = || -> Result<(Tensor, Tensor)> {
                let beta = math.unary(
                    Unary::Sigmoid,
                    &math.linear(&x, &format!("{name}.in_proj_b"))?,
                )?;
                let a = math.cast(&math.linear(&x, &format!("{name}.in_proj_a"))?, DType::F32)?;
                let a = math.add(&a, &constants.dt_bias)?;
                let abs = math.unary(Unary::Abs, &a)?;
                let positive = math.unary(Unary::MultiplyScalar(0.5), &math.add(&a, &abs)?)?;
                let minus_abs = math.unary(Unary::MultiplyScalar(-1.0), &abs)?;
                let exp = math.unary(Unary::Exp, &minus_abs)?;
                let exp_one = math.unary(Unary::AddScalar(1.0), &exp)?;
                let softplus = math.add(&positive, &math.unary(Unary::Log, &exp_one)?)?;
                let log_decay = math.mul(&softplus, &constants.negative_decay)?;
                Ok((beta, log_decay))
            };
            let (q, k, v) = if let Some((_, _, q_fused, k_fused, v_fused)) = fused_delta.as_ref() {
                (q_fused.clone(), k_fused.clone(), v_fused.clone())
            } else if let Some((q_fused, k_fused, v_fused)) = fused_conv_qkv.as_ref() {
                (q_fused.clone(), k_fused.clone(), v_fused.clone())
            } else {
                let mut q = math.output(tnd, DType::BF16)?;
                let mut k = math.output(tnd, DType::BF16)?;
                let mut v = math.output(tnd, DType::BF16)?;
                let fused = match prefixed.as_ref() {
                    Some((_, padded)) => ops::linear_attention::try_conv_l2_qkv_bf16(
                        math.ctx,
                        padded,
                        &constants.taps,
                        &mut q,
                        &mut k,
                        &mut v,
                        QK_L2_EPS,
                    )?,
                    None => false,
                };
                if !fused {
                    let qkv = projected_causal_convolution(
                        math,
                        &x,
                        &projection,
                        &constants.taps,
                        &input.conv_zero,
                        prefixed.clone(),
                    )?;
                    if !ops::linear_attention::try_split_l2_qkv_bf16(
                        math.ctx, &qkv, &mut q, &mut k, &mut v, QK_L2_EPS,
                    )? {
                        let [q_raw, k_raw, v_raw] = math.split_last(&qkv, [channels; 3])?;
                        q = l2(math, &q_raw.reshape((rows, heads, width))?)?;
                        k = l2(math, &k_raw.reshape((rows, heads, width))?)?;
                        v = v_raw.reshape((rows, heads, width))?;
                    }
                }
                (q, k, v)
            };
            let (beta, log_decay) = if let Some(gates) = projected_gates() {
                let mut beta = math.output((rows, heads), DType::BF16)?;
                let mut log_decay = math.output((rows, heads), DType::F32)?;
                if ops::linear_attention::try_cann_gates_bf16(
                    math.ctx,
                    gates.ab,
                    gates.dt_bias,
                    gates.negative_decay,
                    &mut beta,
                    &mut log_decay,
                )? {
                    (beta, log_decay)
                } else {
                    fallback_gates()?
                }
            } else {
                fallback_gates()?
            };
            let mut normalized = math.output(tnd, DType::BF16)?;
            let fused_recurrence = if rows == 384 {
                recurrence.try_enqueue_native_384_with_readout(
                    &q,
                    &k,
                    &v,
                    &beta,
                    &log_decay,
                    readout(),
                    extras.seed_state,
                    &mut normalized,
                )?
            } else if rows == 320 {
                let state = extras
                    .initial_state
                    .ok_or(Error::Contract("missing cached 320-row prefix state"))?;
                recurrence.try_enqueue_native_320_with_readout(
                    &q,
                    &k,
                    &v,
                    &beta,
                    &log_decay,
                    state,
                    readout(),
                    &mut normalized,
                )?
            } else {
                false
            };
            if !fused_recurrence {
                if rows == 320 {
                    return Err(Error::Contract(
                        "native 320-row chunk gated delta is unavailable",
                    ));
                }
                #[cfg(feature = "ascend-910b-bf16-int8")]
                if extras.seed_state.is_some() {
                    return Err(Error::Contract(
                        "native 384-row chunk gated delta must record prefix state",
                    ));
                }
                let mut rec_output = math.output(tnd, DType::BF16)?;
                recurrence.enqueue_cann_qkv(&q, &k, &v, &beta, &log_decay, &mut rec_output)?;
                if !ops::linear_attention::try_delta_readout_rows_bf16(
                    math.ctx,
                    &rec_output,
                    &gate,
                    weight,
                    &mut normalized,
                    cfg.rms_norm_eps,
                )? {
                    let output_flat = rec_output.reshape((rows * heads, width))?;
                    let mut normed = math.output((rows * heads, width), DType::BF16)?;
                    norm::rms_norm(
                        math.ctx,
                        RmsNormArgs::new(
                            &output_flat,
                            math.weights.get("ones.delta_norm")?,
                            &mut normed,
                            cfg.rms_norm_eps,
                        ),
                    )?;
                    let weighted = math.mul(&normed, weight)?;
                    let gate_flat = gate.reshape((rows * heads, width))?;
                    let gate_f32 = math.unary(Unary::Silu, &math.cast(&gate_flat, DType::F32)?)?;
                    let mut y = math.output((rows * heads, width), DType::F32)?;
                    binary(
                        math.ctx,
                        Binary::MultiplyPromoteBf16,
                        &weighted,
                        &gate_f32,
                        &mut y,
                    )?;
                    normalized = math.cast(&y, DType::BF16)?.reshape(tnd)?;
                }
            }
            return math.linear(
                &normalized.reshape((rows, channels))?,
                &format!("{name}.out_proj"),
            );
        }
    }
    #[cfg(feature = "ascend-910b-bf16-native")]
    if let (Some(gates), Some((_, padded))) = (projected_gates(), &prefixed) {
        if recurrence.try_enqueue_convolved_qkv(
            padded,
            &constants.taps,
            gates,
            &mut output,
            QK_L2_EPS,
            readout(),
        )? {
            return math.linear(
                &output.reshape((rows, channels))?,
                &format!("{name}.out_proj"),
            );
        }
    }
    let qkv = projected_causal_convolution(
        math,
        &x,
        &projection,
        &constants.taps,
        &input.conv_zero,
        prefixed,
    )?;
    #[cfg(feature = "ascend-910b-bf16-native")]
    let packed = qkv.reshape((rows, 3, heads, width))?;
    #[cfg(feature = "ascend-910b-bf16-native")]
    if let Some(gates) = projected_gates() {
        if recurrence.try_enqueue_qkv_with_projected_gates(
            &packed,
            gates,
            &mut output,
            QK_L2_EPS,
            readout(),
        )? {
            return math.linear(
                &output.reshape((rows, channels))?,
                &format!("{name}.out_proj"),
            );
        }
    }
    let beta = math.unary(
        Unary::Sigmoid,
        &math.linear(&x, &format!("{name}.in_proj_b"))?,
    )?;
    let a = math.cast(&math.linear(&x, &format!("{name}.in_proj_a"))?, DType::F32)?;
    let a = math.add(&a, &constants.dt_bias)?;
    // Stable softplus, matching the linear branch of the reference up to
    // the F32 rounding error for large positive arguments.
    let abs = math.unary(Unary::Abs, &a)?;
    let positive = math.unary(Unary::MultiplyScalar(0.5), &math.add(&a, &abs)?)?;
    let minus_abs = math.unary(Unary::MultiplyScalar(-1.0), &abs)?;
    let exp = math.unary(Unary::Exp, &minus_abs)?;
    let exp_one = math.unary(Unary::AddScalar(1.0), &exp)?;
    let softplus = math.add(&positive, &math.unary(Unary::Log, &exp_one)?)?;
    let log_decay = math.mul(&softplus, &constants.negative_decay)?;
    #[cfg(feature = "ascend-910b-bf16-native")]
    if recurrence.supports_cann_qkv() {
        // Each Q and K head is normalized independently before the fused BF16
        // recurrence. Splitting Q/K from V yields contiguous TND operands.
        let [qk, v] = math.split_last(&qkv, [2 * channels, channels])?;
        let qk = l2(math, &qk.reshape((rows, 2, heads, width))?)?;
        let [q, k] = math.split_last(&qk.reshape((rows, 2 * channels))?, [channels, channels])?;
        recurrence.enqueue_cann_qkv(
            &q.reshape(tnd)?,
            &k.reshape(tnd)?,
            &v.reshape(tnd)?,
            &beta,
            &log_decay,
            &mut output,
        )?;
        return delta_readout(
            math,
            &output,
            &gate,
            weight,
            &name,
            rows,
            heads,
            width,
            cfg.rms_norm_eps,
        );
    }
    #[cfg(feature = "ascend-910b-bf16-native")]
    let submitted = {
        if recurrence.try_enqueue_qkv_with_readout(
            &packed,
            &beta,
            &log_decay,
            &mut output,
            QK_L2_EPS,
            readout(),
        )? {
            return math.linear(
                &output.reshape((rows, channels))?,
                &format!("{name}.out_proj"),
            );
        }
        recurrence.try_enqueue_qkv(&packed, &beta, &log_decay, &mut output, QK_L2_EPS)?
    };
    #[cfg(not(feature = "ascend-910b-bf16-native"))]
    let submitted = false;
    if !submitted {
        // Each Q and K head is normalized independently within the combined batch.
        let [qk, v] = math.split_last(&qkv, [2 * channels, channels])?;
        let qk = l2(math, &qk.reshape((rows, 2 * heads, width))?)?;
        recurrence.enqueue_packed_qk(
            &qk.reshape((rows, 2, heads, width))?,
            &v.reshape(tnd)?,
            &beta,
            &log_decay,
            &mut output,
        )?;
    }
    delta_readout(
        math,
        &output,
        &gate,
        weight,
        &name,
        rows,
        heads,
        width,
        cfg.rms_norm_eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn delta_readout(
    math: &Math<'_>,
    output: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    name: &str,
    rows: usize,
    heads: usize,
    width: usize,
    eps: f32,
) -> Result<Tensor> {
    let channels = heads * width;
    let output = output.reshape((rows * heads, width))?;
    let mut normalized = math.output(output.shape().clone(), DType::BF16)?;
    // The unweighted normalization rounds to BF16 before the learned weight multiply.
    norm::rms_norm(
        math.ctx,
        RmsNormArgs::new(
            &output,
            math.weights.get("ones.delta_norm")?,
            &mut normalized,
            eps,
        ),
    )?;
    let normalized = math.mul(&normalized, weight)?;
    let gate = gate.reshape((rows * heads, width))?;
    let gate = math.unary(Unary::Silu, &math.cast(&gate, DType::F32)?)?;
    // The norm weight product has already rounded to BF16. Widen it in the
    // FP32 gate multiply without materializing a separate FP32 tensor.
    let mut y = math.output((rows * heads, width), DType::F32)?;
    binary(
        math.ctx,
        Binary::MultiplyPromoteBf16,
        &normalized,
        &gate,
        &mut y,
    )?;
    math.linear(
        &math.cast(&y, DType::BF16)?.reshape((rows, channels))?,
        &format!("{name}.out_proj"),
    )
}

fn add_and_normalize(
    math: &Math<'_>,
    residual: &Tensor,
    update: &Tensor,
    weight: &Tensor,
    eps: f32,
    keep_normalized: bool,
) -> Result<(Tensor, Normed)> {
    #[cfg(feature = "ascend-910b-bf16-int8")]
    if let Some(outputs) =
        norm::try_add_rms_quant_bf16(math.ctx, residual, update, weight, eps, keep_normalized)?
    {
        return Ok((
            outputs.hidden,
            Normed {
                bf16: outputs.normalized,
                quant: Some((outputs.codes, outputs.scales)),
            },
        ));
    }
    let _ = keep_normalized;
    #[cfg(feature = "ascend-910b-bf16-native")]
    if let Some((hidden, normalized)) =
        norm::try_add_rms_bf16(math.ctx, residual, update, weight, eps)?
    {
        return Ok((
            hidden,
            Normed {
                bf16: Some(normalized),
                quant: None,
            },
        ));
    }
    let hidden = math.add(residual, update)?;
    let normalized = math.cast(&math.rms(&hidden, weight, eps)?, DType::BF16)?;
    Ok((
        hidden,
        Normed {
            bf16: Some(normalized),
            quant: None,
        },
    ))
}

/// Whether a full-attention layer consumes only quantized activations in the
/// native 384-row INT8 path, so its input need not be written as BF16.
fn full_attention_quant_only(
    math: &Math<'_>,
    cfg: &CheckpointGeometry,
    index: usize,
    last: usize,
    rows: usize,
) -> bool {
    #[cfg(feature = "ascend-910b-bf16-int8")]
    {
        let _ = cfg;
        if !matches!(rows, 320 | 384) {
            return false;
        }
        let name = format!("{LANGUAGE}.layers.{index}.self_attn");
        if index == last {
            ["k_proj", "v_proj"].iter().all(|projection| {
                math.weights
                    .optional(&format!("{name}.{projection}.weight"))
                    .is_some_and(|weight| weight.dtype() == DType::I8)
            })
        } else {
            math.weights
                .int8_qkv_weight(&format!("{name}.qkv_proj.weight"))
                .is_some()
        }
    }
    #[cfg(not(feature = "ascend-910b-bf16-int8"))]
    {
        let _ = (math, cfg, index, last, rows);
        false
    }
}

/// Which prefill variant runs: full/short rows, a prefix seed over the short
/// rows with cache capture hooks, or the 320-row cached-prefix suffix.
pub(super) enum PrefillMode<'a> {
    Normal(&'a PrefillRows),
    #[cfg(feature = "ascend-910b-bf16-int8")]
    Seed {
        rows: &'a PrefillRows,
        suffix: &'a SuffixRows,
    },
    #[cfg(feature = "ascend-910b-bf16-int8")]
    Suffix(&'a SuffixRows),
}

pub(super) fn prefill(
    math: &Math<'_>,
    cfg: &CheckpointGeometry,
    input: &Inputs,
    vision: &Tensor,
    recurrence: &mut GatedDeltaRule<'_>,
    cache: &mut [Option<Kv>],
    mode: PrefillMode<'_>,
    last: usize,
) -> Result<()> {
    let table = math
        .weights
        .get("model.language_model.embed_tokens.weight")?;
    let width = cfg.text().hidden_size;
    #[cfg(feature = "ascend-910b-bf16-int8")]
    let (rows, token_ids, image_spans, cos, sin, cache_start, prompt_mask) = match &mode {
        PrefillMode::Normal(constants) => (
            constants.rows,
            &constants.token_ids,
            &input.image_spans,
            &constants.cos,
            &constants.sin,
            0usize,
            if constants.rows == input.token_ids.numel() {
                &input.prompt_mask
            } else {
                input
                    .prompt_mask_short
                    .as_ref()
                    .ok_or(Error::Contract("missing short Nano prompt mask"))?
            },
        ),
        PrefillMode::Seed {
            rows: constants, ..
        } => (
            constants.rows,
            &constants.token_ids,
            &input.image_spans,
            &constants.cos,
            &constants.sin,
            0usize,
            input
                .prompt_mask_short
                .as_ref()
                .ok_or(Error::Contract("missing short Nano prompt mask"))?,
        ),
        PrefillMode::Suffix(suffix) => (
            suffix.rows,
            &suffix.token_ids,
            &suffix.image_spans,
            &suffix.cos,
            &suffix.sin,
            64usize,
            &suffix.mask,
        ),
    };
    #[cfg(not(feature = "ascend-910b-bf16-int8"))]
    let (rows, token_ids, image_spans, cos, sin, cache_start, prompt_mask) = {
        let PrefillMode::Normal(constants) = &mode;
        (
            constants.rows,
            &constants.token_ids,
            &input.image_spans,
            &constants.cos,
            &constants.sin,
            0usize,
            if constants.rows == input.token_ids.numel() {
                &input.prompt_mask
            } else {
                input
                    .prompt_mask_short
                    .as_ref()
                    .ok_or(Error::Contract("missing short Nano prompt mask"))?
            },
        )
    };
    let mut text = math.output((rows, width), DType::BF16)?;
    ops::gather::lookup(math.ctx, table, token_ids, &mut text)?;
    let mut cursor = 0;
    let mut visual_cursor = 0;
    let mut pieces = Vec::with_capacity(image_spans.len() * 2 + 1);
    for &(start, count) in image_spans {
        if start > cursor {
            pieces.push(math.row_view_or_slice(&text, cursor, start - cursor)?);
        }
        pieces.push(math.row_view_or_slice(vision, visual_cursor, count)?);
        cursor = start + count;
        visual_cursor += count;
    }
    if cursor < rows {
        pieces.push(math.row_view_or_slice(&text, cursor, rows - cursor)?);
    }
    let mut x = math.cat(&pieces.iter().collect::<Vec<_>>(), 0)?;
    let eps = cfg.text().rms_norm_eps;
    let first_weight = math
        .weights
        .get(&format!("{LANGUAGE}.layers.0.input_layernorm.weight"))?;
    let mut n = Normed {
        bf16: Some(math.cast(&math.rms(&x, first_weight, eps)?, DType::BF16)?),
        quant: None,
    };
    for (index, kind) in cfg.text().layer_types.iter().take(last + 1).enumerate() {
        let head = format!("{LANGUAGE}.layers.{index}");
        let mixed = match kind {
            LayerKind::LinearAttention => {
                #[cfg(feature = "ascend-910b-bf16-int8")]
                let (delta_constants, convolution, initial_state, seed_state, seed_history) =
                    match &mode {
                        PrefillMode::Normal(rows) => (
                            rows.delta[index].as_ref(),
                            rows.convolution.as_ref(),
                            None,
                            None,
                            None,
                        ),
                        PrefillMode::Seed { rows, suffix } => {
                            let conv = suffix.convolutions[index].as_ref();
                            let state = suffix.states[index].as_ref();
                            (
                                rows.delta[index].as_ref(),
                                rows.convolution.as_ref(),
                                None,
                                state,
                                conv.map(|scratch| &scratch.padded),
                            )
                        }
                        PrefillMode::Suffix(suffix) => (
                            suffix.delta[index].as_ref(),
                            suffix.convolutions[index].as_ref(),
                            suffix.states[index].as_ref(),
                            None,
                            None,
                        ),
                    };
                #[cfg(not(feature = "ascend-910b-bf16-int8"))]
                let PrefillMode::Normal(rows) = &mode;
                #[cfg(not(feature = "ascend-910b-bf16-int8"))]
                let (delta_constants, convolution, initial_state, seed_state, seed_history) = (
                    rows.delta[index].as_ref(),
                    rows.convolution.as_ref(),
                    None::<&Tensor>,
                    None::<&Tensor>,
                    None::<&Tensor>,
                );
                let extras = DeltaExtras {
                    initial_state,
                    seed_state,
                    seed_history,
                };
                delta(
                    math,
                    &n,
                    &format!("{head}.linear_attn"),
                    input,
                    cfg,
                    recurrence,
                    delta_constants
                        .ok_or(Error::Contract("missing Nano linear-attention constants"))?,
                    convolution,
                    &extras,
                )?
            }
            LayerKind::FullAttention => {
                let name = format!("{head}.self_attn");
                let layer = cache[index]
                    .as_mut()
                    .ok_or(Error::Contract("missing Nano full-attention KV buffer"))?;
                // Prefill ends at this cache write. Only K and V feed the action loop.
                if index == last {
                    let Kv { key, .. } = project_kv(
                        math,
                        n.bf16.as_ref(),
                        n.quant.as_ref(),
                        &name,
                        "",
                        cfg,
                        (layer, cache_start),
                    )?;
                    let normed = norm_head_f32(math, &key, &format!("{name}.k_norm.weight"), eps)?;
                    let key = math
                        .cast(&normed, DType::BF16)?
                        .reshape(key.shape().clone())?;
                    let key = math.rotate(&key, cos, sin)?;
                    layer.write_key(math, cache_start, &key)?;
                    break;
                }
                let binding = qkv(
                    math,
                    n.bf16.as_ref(),
                    n.quant.as_ref(),
                    &name,
                    "",
                    cfg,
                    cos,
                    sin,
                    (layer, cache_start),
                )?;
                #[cfg(feature = "ascend-910b-bf16-int8")]
                let y = match &mode {
                    PrefillMode::Suffix(suffix) => {
                        let k_cols = cfg.text().num_key_value_heads * cfg.text().head_dim;
                        let shape = (
                            384usize,
                            cfg.text().num_key_value_heads,
                            cfg.text().head_dim,
                        );
                        let key_matrix =
                            layer.key.reshape((layer.key.shape().dims()[0], k_cols))?;
                        let value_matrix = layer
                            .value
                            .reshape((layer.value.shape().dims()[0], k_cols))?;
                        let key = ops::shape_ops::try_row_view(math.ctx, &key_matrix, 0, 384)?
                            .ok_or(Error::Contract("unaligned suffix KV key view"))?
                            .reshape(shape.clone())?;
                        let value = ops::shape_ops::try_row_view(math.ctx, &value_matrix, 0, 384)?
                            .ok_or(Error::Contract("unaligned suffix KV value view"))?
                            .reshape(shape)?;
                        math.attention(&binding.query, &key, &value, &suffix.mask)?
                    }
                    _ => math.attention(
                        &binding.query,
                        &binding.kv.key,
                        &binding.kv.value,
                        prompt_mask,
                    )?,
                };
                #[cfg(not(feature = "ascend-910b-bf16-int8"))]
                let y = math.attention(
                    &binding.query,
                    &binding.kv.key,
                    &binding.kv.value,
                    prompt_mask,
                )?;
                math.linear(
                    &math.sigmoid_mul(&y, &binding.gate)?,
                    &format!("{name}.o_proj"),
                )?
            }
        };
        let post_weight = math
            .weights
            .get(&format!("{head}.post_attention_layernorm.weight"))?;
        let mlp = format!("{head}.mlp");
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let mlp_ready = matches!(rows, 320 | 384)
            && math.int8_mlp_ready(&mlp, cfg.text().hidden_size, cfg.text().intermediate_size);
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        let mlp_ready = false;
        let (hidden, mlp_input) =
            add_and_normalize(math, &x, &mixed, post_weight, eps, !mlp_ready)?;
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let mlp_scratch = match &mode {
            PrefillMode::Normal(rows) => rows.mlp.as_ref(),
            PrefillMode::Seed { rows, .. } => rows.mlp.as_ref(),
            PrefillMode::Suffix(suffix) => suffix.mlp.as_ref(),
        };
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        let PrefillMode::Normal(normal_rows) = &mode;
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        let mlp_scratch = normal_rows.mlp.as_ref();
        let update = match mlp_scratch {
            Some(scratch) => scratch.project(math, &mlp_input, &mlp)?,
            None => math.mlp_with_quant(
                mlp_input.bf16.as_ref(),
                &mlp,
                cfg.text().intermediate_size,
                mlp_input.quant.as_ref(),
            )?,
        };
        let next_weight = math.weights.get(&format!(
            "{LANGUAGE}.layers.{}.input_layernorm.weight",
            index + 1
        ))?;
        let next_quant_only = cfg
            .text()
            .layer_types
            .get(index + 1)
            .is_some_and(|kind| *kind == LayerKind::FullAttention)
            && full_attention_quant_only(math, cfg, index + 1, last, rows);
        // Consume the down projection before the next FFN reuses its scratch.
        (x, n) = add_and_normalize(math, &hidden, &update, next_weight, eps, !next_quant_only)?;
    }
    Ok(())
}
