//! CUDA-resident weight layout for Qwen3.5-35B-A3B.
//!
//! The checkpoint loader deliberately preserves checkpoint-native tensors:
//! dense weights are `[N, K]`, and every routed expert is a separate tensor.
//! cuda-new's GEMM contract consumes dense weights as `[K, N]`, while its
//! routed-NVFP4 operator consumes one expert-major allocation per projection.
//! This module performs those fixed transformations once, during model load.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{
    fused_routed_moe_available, ops, prepare_expert_fc1, prepare_expert_scales,
    rescale_expert_weights, transfers, CudaBuffer, CudaContext,
};

use super::architecture::{MixerKind, Qwen35MoeArchitecture};
use super::config::Qwen35MoeConfig;
use super::execution::{Qwen35ExecutionOptions, Qwen35MoeActivation};

use super::runtime_weights::{
    AttentionWeights, DenseLinearWeights, GdnWeights, MixerWeights, Nvfp4LinearWeights,
    Qwen35LayerWeights, RoutedMoeWeights, StaticFp8LinearWeights,
};

const NVFP4_BLOCK_SIZE: usize = 16;

/// A BF16 linear operand in cuda-new GEMM's canonical `[K, N]` layout.
#[derive(Debug)]
pub struct DeviceDenseLinear {
    pub weight: Tensor,
    pub input_features: usize,
    pub output_features: usize,
}

/// Static ModelOpt E4M3 linear. Decode consumes checkpoint `[N,K]`; prefill
/// consumes the retained `[K,N]` transpose required by cuda-new GEMM.
#[derive(Debug)]
pub struct DeviceStaticFp8Linear {
    pub weight: Tensor,
    pub transposed: Tensor,
    pub input_scale: f32,
    pub alpha: f32,
    pub input_features: usize,
    pub output_features: usize,
}
/// Canonical output-major NVFP4 linear for BF16-input GEMM.
/// Codes are `[N,K/2]`, E4M3 scales `[N,K/16]`, global scale F32 `[1]`.
/// Activations and outputs remain BF16; only the resident weight is W4.
#[derive(Debug)]
pub struct DeviceNvfp4A16Linear {
    /// Shared compressed GEMM representation, prepared once at weight load.
    /// Canonical tensors below remain available for mutable shortlist staging.
    pub prepared: Option<ops::PreparedBlockScaledWeight>,
    pub qweight: Tensor,
    pub block_scales: Tensor,
    pub global_scale: Tensor,
    pub input_features: usize,
    pub output_features: usize,
}

/// One checkpoint-native ModelOpt NVFP4 projection on CUDA.
#[derive(Debug)]
pub struct DeviceNvfp4Linear {
    /// Packed E2M1 pairs, `[N, K / 2]`.
    pub packed_weight: Tensor,
    /// Unsigned-E4M3 block scales, `[N, K / 16]`, row-major.
    pub block_scales: Tensor,
    /// tcgen05 atom layout used by the SM110 shared-expert GEMM.
    pub gemm_block_scales: Option<Tensor>,
    /// Static activation scale retained for a future quantized GEMM candidate.
    pub input_scale: f32,
    /// Per-tensor weight scale consumed by the current BF16-input correctness
    /// candidate.
    pub weight_scale_2: Tensor,
    /// Host scalar mirror used to configure quantized GEMM without a D2H copy.
    pub weight_scale_2_value: f32,
    /// W4A16 view sharing the canonical checkpoint allocations with this linear.
    pub a16: Option<DeviceNvfp4A16Linear>,
    pub input_features: usize,
    pub output_features: usize,
}

/// TensorRT-Edge-LLM's SM110 CuTeDSL routed-expert layout.
#[derive(Debug)]
pub struct DeviceEdgeNvfp4Experts {
    pub uniform_input_scale: bool,
    pub fc1_weight: Tensor,
    pub fc1_scales: Tensor,
    pub fc1_alpha: Tensor,
    pub input_global_scale: Tensor,
    pub fc2_weight: Tensor,
    pub fc2_scales: Tensor,
    pub fc2_alpha: Tensor,
    pub down_input_scale: Tensor,
    pub experts: usize,
    pub hidden: usize,
    pub intermediate: usize,
}

#[derive(Debug)]
pub enum DeviceNvfp4RoutedExperts {
    Reference {
        gate: DeviceNvfp4ExpertProjection,
        up: DeviceNvfp4ExpertProjection,
        down: DeviceNvfp4ExpertProjection,
    },
    Edge(DeviceEdgeNvfp4Experts),
}

/// One projection from all routed experts, packed into expert-major storage.
#[derive(Debug)]
pub struct DeviceNvfp4ExpertProjection {
    /// `[experts, N, K / 2]`.
    pub packed_weight: Tensor,
    /// `[experts, N, K / 16]`, row-major.
    pub block_scales: Tensor,
    /// `[experts]`; kept because an optimized quantized-input candidate needs
    /// the exact per-expert activation scale rather than one guessed value.
    pub input_scales: Tensor,
    /// `[experts]`; this is `Nvfp4ExpertProjection::alpha` for the current
    /// BF16-input routed-MoE CUDA semantic.
    pub weight_scales_2: Tensor,
    pub experts: usize,
    pub input_features: usize,
    pub output_features: usize,
}

#[derive(Debug)]
pub struct DeviceNvfp4Moe {
    pub activation: Qwen35MoeActivation,
    pub router: DeviceDenseLinear,
    pub routed_experts: DeviceNvfp4RoutedExperts,
    pub shared_gate: DeviceNvfp4Linear,
    pub shared_up: DeviceNvfp4Linear,
    pub shared_down: DeviceNvfp4Linear,
    pub shared_expert_gate: DeviceDenseLinear,
}

#[derive(Debug)]
pub struct DeviceAttentionWeights<L = DeviceDenseLinear> {
    pub q_proj: L,
    pub k_proj: L,
    pub v_proj: L,
    pub o_proj: L,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub kv_cache_scales: Option<super::runtime_weights::KvCacheScales>,
}

#[derive(Debug)]
pub struct DeviceGdnWeights {
    pub a_log: Tensor,
    pub conv1d: Tensor,
    pub dt_bias: Tensor,
    pub in_proj_a: DeviceDenseLinear,
    pub in_proj_b: DeviceDenseLinear,
    pub in_proj_qkv: DeviceStaticFp8Linear,
    pub in_proj_z: DeviceStaticFp8Linear,
    pub norm: Tensor,
    pub out_proj: DeviceStaticFp8Linear,
}

#[derive(Debug)]
pub enum DeviceMixerWeights {
    Gdn(DeviceGdnWeights),
    FullAttention(DeviceAttentionWeights<DeviceStaticFp8Linear>),
}

#[derive(Debug)]
pub struct DeviceLayerWeights {
    pub input_layernorm: Tensor,
    pub post_attention_layernorm: Tensor,
    pub mixer: DeviceMixerWeights,
    pub moe: DeviceNvfp4Moe,
}

/// Complete resident weight tree. No CPU tensor is retained by this object.
#[derive(Debug)]
pub struct Qwen35DeviceWeights {
    pub embedding: Tensor,
    pub layers: Vec<DeviceLayerWeights>,
    pub final_norm: Tensor,
    /// Checkpoint-order NVFP4 `[vocab, hidden/2]` and its GEMM scale bindings.
    pub lm_head: DeviceNvfp4Linear,
}

use super::loader::{load_qwen35_layer, ManifestAccess, Qwen35SafetensorsLoader};
use std::path::Path;

pub fn load_qwen35_device_weights_from_path_with_options(
    ctx: &CudaContext,
    config: &Qwen35MoeConfig,
    path: &Path,
    execution: Qwen35ExecutionOptions,
) -> Result<Qwen35DeviceWeights> {
    let architecture = Qwen35MoeArchitecture::from_config(config)?;
    if execution.activation_storage == super::execution::Qwen35ActivationStorage::Fp16
        && (!matches!(ctx.caps().sm, 101 | 110) || !fused_routed_moe_available())
    {
        return Err(invalid(
            "35B fp16 requires Thor SM101/SM110 with Edge NVFP4 MoE",
        ));
    }
    let mut loader = Qwen35SafetensorsLoader::open(config, path)?;

    let embedding = upload_unchanged(
        ctx,
        loader.take("model.language_model.embed_tokens.weight")?,
    )?;
    let final_norm = upload_unchanged(ctx, loader.take("model.language_model.norm.weight")?)?;
    let lm_head = upload_nvfp4(
        ctx,
        super::loader::load_nvfp4_linear_for_device(
            &mut loader,
            "lm_head",
            architecture.hidden_size,
            architecture.vocab_size,
        )?,
        "lm_head",
    )?;

    let mut layers = Vec::with_capacity(architecture.layers.len());
    for layer in &architecture.layers {
        let host_layer = load_qwen35_layer(&mut loader, layer, architecture.hidden_size)?;
        layers.push(upload_layer(
            ctx,
            host_layer,
            layer.mixer,
            execution.moe_activation,
        )?);
    }
    loader.finish()?;
    Qwen35DeviceWeights {
        embedding,
        layers,
        final_norm,
        lm_head,
    }
    .with_activation_storage(ctx, execution.activation_storage)
}

impl Qwen35DeviceWeights {
    /// Convert resident dense operands once, before any prepared reader exists.
    /// FP8/FP4 payloads and every quantization scale are retained byte-for-byte.
    pub(super) fn with_activation_storage(
        mut self,
        ctx: &CudaContext,
        storage: super::execution::Qwen35ActivationStorage,
    ) -> Result<Self> {
        if storage == super::execution::Qwen35ActivationStorage::Bf16 {
            return Ok(self);
        }
        fn convert(ctx: &CudaContext, t: &mut Tensor, dtype: DType) -> Result<()> {
            if t.dtype() == dtype {
                return Ok(());
            }
            if t.dtype() != DType::BF16 {
                return Err(invalid("FP16 dense conversion requires checkpoint BF16"));
            }
            let next =
                CudaBuffer::alloc(t.shape().numel() * dtype.size_in_bytes(), ctx.device_id())
                    .map_err(Error::Cuda)?
                    .as_tensor(t.shape().clone(), dtype)
                    .map_err(Error::Cuda)?;
            ops::cast(ctx, t, &next)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            *t = next;
            Ok(())
        }
        fn half(ctx: &CudaContext, t: &mut Tensor) -> Result<()> {
            convert(ctx, t, DType::F16)
        }
        fn dense(ctx: &CudaContext, l: &mut DeviceDenseLinear) -> Result<()> {
            half(ctx, &mut l.weight)
        }
        half(ctx, &mut self.embedding)?;
        half(ctx, &mut self.final_norm)?;
        for layer in &mut self.layers {
            half(ctx, &mut layer.input_layernorm)?;
            half(ctx, &mut layer.post_attention_layernorm)?;
            match &mut layer.mixer {
                DeviceMixerWeights::Gdn(g) => {
                    convert(ctx, &mut g.a_log, DType::F32)?;
                    half(ctx, &mut g.conv1d)?;
                    half(ctx, &mut g.dt_bias)?;
                    half(ctx, &mut g.norm)?;
                    dense(ctx, &mut g.in_proj_a)?;
                    dense(ctx, &mut g.in_proj_b)?;
                }
                DeviceMixerWeights::FullAttention(a) => {
                    half(ctx, &mut a.q_norm)?;
                    half(ctx, &mut a.k_norm)?;
                }
            }
            dense(ctx, &mut layer.moe.router)?;
            dense(ctx, &mut layer.moe.shared_expert_gate)?;
        }
        Ok(self)
    }
}

fn upload_layer(
    ctx: &CudaContext,
    weights: Qwen35LayerWeights<Tensor>,
    expected_mixer: MixerKind,
    moe_activation: Qwen35MoeActivation,
) -> Result<DeviceLayerWeights> {
    let Qwen35LayerWeights {
        input_layernorm,
        post_attention_layernorm,
        mixer,
        moe,
    } = weights;
    let mixer = match (mixer, expected_mixer) {
        (MixerWeights::Gdn(weights), MixerKind::Gdn(_)) => {
            DeviceMixerWeights::Gdn(upload_gdn(ctx, weights)?)
        }
        (MixerWeights::FullAttention(weights), MixerKind::FullAttention(_)) => {
            DeviceMixerWeights::FullAttention(upload_fp8_attention(ctx, weights)?)
        }
        _ => {
            return Err(invalid(
                "Qwen3.5 device upload mixer does not match architecture",
            ));
        }
    };
    Ok(DeviceLayerWeights {
        input_layernorm: upload_unchanged(ctx, input_layernorm)?,
        post_attention_layernorm: upload_unchanged(ctx, post_attention_layernorm)?,
        mixer,
        moe: upload_nvfp4_moe(ctx, moe, moe_activation)?,
    })
}

fn upload_fp8_attention(
    ctx: &CudaContext,
    weights: AttentionWeights<Tensor, StaticFp8LinearWeights<Tensor>>,
) -> Result<DeviceAttentionWeights<DeviceStaticFp8Linear>> {
    Ok(DeviceAttentionWeights {
        q_proj: upload_static_fp8(ctx, weights.q_proj, "attention q_proj")?,
        k_proj: upload_static_fp8(ctx, weights.k_proj, "attention k_proj")?,
        v_proj: upload_static_fp8(ctx, weights.v_proj, "attention v_proj")?,
        o_proj: upload_static_fp8(ctx, weights.o_proj, "attention o_proj")?,
        q_norm: upload_unchanged(ctx, weights.q_norm)?,
        k_norm: upload_unchanged(ctx, weights.k_norm)?,
        kv_cache_scales: weights.kv_cache_scales,
    })
}

fn upload_gdn(ctx: &CudaContext, weights: GdnWeights<Tensor>) -> Result<DeviceGdnWeights> {
    let qkv_width = weights.in_proj_qkv.output_features;
    let conv_kernel = *weights
        .conv1d
        .shape()
        .dims()
        .get(2)
        .ok_or_else(|| invalid("GDN conv1d checkpoint tensor must be rank 3"))?;
    Ok(DeviceGdnWeights {
        a_log: upload_unchanged(ctx, weights.a_log)?,
        // Keep the public cuda-new contract `[channels, 1, kernel]`. The GDN
        // adapter creates a byte-identical `[channels, kernel]` view only at
        // the native causal-convolution boundary.
        conv1d: {
            validate_cpu_tensor(
                &weights.conv1d,
                DType::BF16,
                &[qkv_width, 1, conv_kernel],
                "GDN conv1d",
            )?;
            upload_unchanged(ctx, weights.conv1d)?
        },
        dt_bias: upload_unchanged(ctx, weights.dt_bias)?,
        in_proj_a: upload_dense(ctx, weights.in_proj_a, "GDN in_proj_a")?,
        in_proj_b: upload_dense(ctx, weights.in_proj_b, "GDN in_proj_b")?,
        in_proj_qkv: upload_static_fp8(ctx, weights.in_proj_qkv, "GDN in_proj_qkv")?,
        in_proj_z: upload_static_fp8(ctx, weights.in_proj_z, "GDN in_proj_z")?,
        norm: upload_unchanged(ctx, weights.norm)?,
        out_proj: upload_static_fp8(ctx, weights.out_proj, "GDN out_proj")?,
    })
}

fn upload_nvfp4_moe(
    ctx: &CudaContext,
    weights: RoutedMoeWeights<Tensor, Nvfp4LinearWeights<Tensor>>,
    activation: Qwen35MoeActivation,
) -> Result<DeviceNvfp4Moe> {
    if activation == Qwen35MoeActivation::Nvfp4 && !fused_routed_moe_available() {
        return Err(invalid("NVFP4 activation requires the validated Thor fused MoE provider; use BF16 activation (W4A16) on other targets"));
    }
    let RoutedMoeWeights {
        router,
        experts,
        shared_expert,
        shared_expert_gate,
    } = weights;
    if experts.is_empty() {
        return Err(invalid("Qwen3.5 routed expert set is empty"));
    }
    let mut gate = Vec::with_capacity(experts.len());
    let mut up = Vec::with_capacity(experts.len());
    let mut down = Vec::with_capacity(experts.len());
    for expert in experts {
        gate.push(expert.gate_proj);
        up.push(expert.up_proj);
        down.push(expert.down_proj);
    }
    let routed_experts = if activation == Qwen35MoeActivation::Nvfp4 && fused_routed_moe_available()
    {
        DeviceNvfp4RoutedExperts::Edge(pack_and_upload_edge_nvfp4_experts(ctx, gate, up, down)?)
    } else {
        DeviceNvfp4RoutedExperts::Reference {
            gate: upload_nvfp4_expert_projection(ctx, gate, "expert gate")?,
            up: upload_nvfp4_expert_projection(ctx, up, "expert up")?,
            down: upload_nvfp4_expert_projection(ctx, down, "expert down")?,
        }
    };
    Ok(DeviceNvfp4Moe {
        activation,
        router: upload_dense(ctx, router, "MoE router")?,
        routed_experts,
        shared_gate: upload_nvfp4(ctx, shared_expert.gate_proj, "shared expert gate")?,
        shared_up: upload_nvfp4(ctx, shared_expert.up_proj, "shared expert up")?,
        shared_down: upload_nvfp4(ctx, shared_expert.down_proj, "shared expert down")?,
        shared_expert_gate: upload_dense(ctx, shared_expert_gate, "shared expert gate scalar")?,
    })
}

fn upload_dense(
    ctx: &CudaContext,
    weights: DenseLinearWeights<Tensor>,
    label: &str,
) -> Result<DeviceDenseLinear> {
    let weight = transpose_and_upload_bf16(
        ctx,
        weights.weight,
        weights.output_features,
        weights.input_features,
        label,
    )?;
    Ok(DeviceDenseLinear {
        weight,
        input_features: weights.input_features,
        output_features: weights.output_features,
    })
}

fn upload_static_fp8(
    ctx: &CudaContext,
    weights: StaticFp8LinearWeights<Tensor>,
    label: &str,
) -> Result<DeviceStaticFp8Linear> {
    weights.validate()?;
    validate_cpu_tensor(
        &weights.weight,
        DType::F8E4M3,
        &[weights.output_features, weights.input_features],
        label,
    )?;
    let transposed_bytes = transpose_u8_bytes(
        &weights.weight,
        weights.output_features,
        weights.input_features,
        label,
    )?;
    let transposed_host = Tensor::from_raw(
        Shape::new(vec![weights.input_features, weights.output_features]),
        DType::F8E4M3,
        Device::Cpu,
        transposed_bytes,
    )?;
    Ok(DeviceStaticFp8Linear {
        weight: upload_unchanged(ctx, weights.weight)?,
        transposed: transfers::to_cuda_on_stream(ctx, transposed_host)?,
        input_scale: weights.input_scale,
        alpha: weights.input_scale * weights.weight_scale,
        input_features: weights.input_features,
        output_features: weights.output_features,
    })
}

fn upload_nvfp4(
    ctx: &CudaContext,
    weights: Nvfp4LinearWeights<Tensor>,
    label: &str,
) -> Result<DeviceNvfp4Linear> {
    weights.validate()?;
    validate_cpu_tensor(
        &weights.packed_weight,
        DType::E2M1Pair,
        &[weights.output_features, weights.input_features / 2],
        &format!("{label} packed weight"),
    )?;
    validate_cpu_tensor(
        &weights.block_scales,
        DType::F8E4M3,
        &[
            weights.output_features,
            weights.input_features / NVFP4_BLOCK_SIZE,
        ],
        &format!("{label} block scales"),
    )?;
    let prepared_head = if label == "lm_head" {
        Some(ops::PreparedBlockScaledWeight::from_checkpoint(
            ctx,
            &weights.packed_weight,
            &weights.block_scales,
            512 * 1024 * 1024,
        )?)
    } else {
        None
    };
    let weight_scale_2_value = weights.weight_scale_2;
    let packed_weight = upload_unchanged(ctx, weights.packed_weight)?;
    let block_scales = upload_unchanged(ctx, weights.block_scales)?;
    let gemm_block_scales = if label != "lm_head" && fused_routed_moe_available() {
        let bytes = ops::block_scale_buffer_bytes(
            weights.output_features,
            weights.input_features,
            NVFP4_BLOCK_SIZE as u32,
        )?;
        let tensor = CudaBuffer::alloc(bytes, ctx.device_id())
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![bytes]), DType::F8E4M3)
            .map_err(Error::Cuda)?;
        ops::pack_block_scales(
            ctx,
            ops::PackBlockScalesArgs {
                source: &block_scales,
                output: &tensor,
                rows: weights.output_features,
                k: weights.input_features,
                block_size: NVFP4_BLOCK_SIZE as u32,
            },
        )?;
        Some(tensor)
    } else {
        None
    };
    let weight_scale_2 = upload_f32(ctx, &[weight_scale_2_value])?;
    let a16 = (label == "lm_head").then(|| DeviceNvfp4A16Linear {
        prepared: prepared_head,
        qweight: packed_weight.clone(),
        block_scales: block_scales.clone(),
        global_scale: weight_scale_2.clone(),
        input_features: weights.input_features,
        output_features: weights.output_features,
    });
    Ok(DeviceNvfp4Linear {
        packed_weight,
        block_scales,
        gemm_block_scales,
        input_scale: weights.input_scale,
        weight_scale_2,
        weight_scale_2_value,
        a16,
        input_features: weights.input_features,
        output_features: weights.output_features,
    })
}

fn pack_and_upload_edge_nvfp4_experts(
    ctx: &CudaContext,
    gate: Vec<Nvfp4LinearWeights<Tensor>>,
    up: Vec<Nvfp4LinearWeights<Tensor>>,
    down: Vec<Nvfp4LinearWeights<Tensor>>,
) -> Result<DeviceEdgeNvfp4Experts> {
    let experts = gate.len();
    if experts != 256 || up.len() != experts || down.len() != experts {
        return Err(invalid(
            "Edge NVFP4 routed experts require 256 gate/up/down projections",
        ));
    }
    let first = gate
        .first()
        .ok_or_else(|| invalid("Edge NVFP4 routed expert set is empty"))?;
    let hidden = first.input_features;
    let intermediate = first.output_features;
    if hidden % 128 != 0 || intermediate % 64 != 0 {
        return Err(invalid(
            "Edge NVFP4 routed expert geometry is not SM110-kernel compatible",
        ));
    }

    let mut fc1_weight = Vec::new();
    let mut fc1_scales = Vec::new();
    let mut fc1_alpha = Vec::with_capacity(experts);
    let mut input_global_scale = Vec::with_capacity(experts);
    let mut fc2_weight = Vec::new();
    let mut fc2_scales = Vec::new();
    let mut fc2_alpha = Vec::with_capacity(experts);
    let mut down_input_scale = Vec::with_capacity(experts);
    let fc1_scale_columns = hidden / NVFP4_BLOCK_SIZE;
    let fc2_scale_columns = intermediate / NVFP4_BLOCK_SIZE;

    for (expert, ((gate, up), down)) in gate.into_iter().zip(up).zip(down).enumerate() {
        gate.validate()?;
        up.validate()?;
        down.validate()?;
        if gate.input_features != hidden
            || gate.output_features != intermediate
            || up.input_features != hidden
            || up.output_features != intermediate
            || down.input_features != intermediate
            || down.output_features != hidden
        {
            return Err(invalid(format!(
                "Edge NVFP4 expert {expert} projection geometry mismatch"
            )));
        }
        if gate.input_scale.to_bits() != up.input_scale.to_bits() {
            return Err(invalid(format!(
                "Edge NVFP4 expert {expert} gate/up input scales differ"
            )));
        }
        if !gate.weight_scale_2.is_finite()
            || !(gate.weight_scale_2 > 0.0)
            || !up.weight_scale_2.is_finite()
            || !(up.weight_scale_2 > 0.0)
            || !down.weight_scale_2.is_finite()
            || !(down.weight_scale_2 > 0.0)
            || !gate.input_scale.is_finite()
            || !(gate.input_scale > 0.0)
            || !down.input_scale.is_finite()
            || !(down.input_scale > 0.0)
        {
            return Err(invalid(format!(
                "Edge NVFP4 expert {expert} scales must be finite and positive"
            )));
        }

        let shared_alpha = gate.weight_scale_2.max(up.weight_scale_2);
        let gate_scales = rescale_expert_weights(
            cpu_bytes(&gate.block_scales, "Edge expert gate scales")?,
            gate.weight_scale_2 / shared_alpha,
        )?;
        let up_scales = rescale_expert_weights(
            cpu_bytes(&up.block_scales, "Edge expert up scales")?,
            up.weight_scale_2 / shared_alpha,
        )?;
        let interleaved_weight = prepare_expert_fc1(
            cpu_bytes(&gate.packed_weight, "Edge expert gate weight")?,
            cpu_bytes(&up.packed_weight, "Edge expert up weight")?,
            intermediate,
            hidden / 2,
        )?;
        let interleaved_scales =
            prepare_expert_fc1(&gate_scales, &up_scales, intermediate, fc1_scale_columns)?;
        let (swizzled_fc1, _) =
            prepare_expert_scales(&interleaved_scales, 2 * intermediate, fc1_scale_columns)?;
        let (swizzled_fc2, _) = prepare_expert_scales(
            cpu_bytes(&down.block_scales, "Edge expert down scales")?,
            hidden,
            fc2_scale_columns,
        )?;

        fc1_weight.extend_from_slice(&interleaved_weight);
        fc1_scales.extend_from_slice(&swizzled_fc1);
        fc1_alpha.push(shared_alpha);
        input_global_scale.push(gate.input_scale);
        fc2_weight.extend_from_slice(cpu_bytes(&down.packed_weight, "Edge expert down weight")?);
        fc2_scales.extend_from_slice(&swizzled_fc2);
        fc2_alpha.push(down.weight_scale_2);
        down_input_scale.push(down.input_scale);
    }

    let upload_raw = |shape: Vec<usize>, dtype: DType, bytes: Vec<u8>| -> Result<Tensor> {
        let host = Tensor::from_raw(Shape::new(shape), dtype, Device::Cpu, bytes)?;
        transfers::to_cuda_on_stream(ctx, host)
    };
    let fc1_scale_shape = vec![
        experts,
        (2 * intermediate).div_ceil(128),
        fc1_scale_columns.div_ceil(4),
        32,
        4,
        4,
    ];
    let fc2_scale_shape = vec![
        experts,
        hidden.div_ceil(128),
        fc2_scale_columns.div_ceil(4),
        32,
        4,
        4,
    ];
    let uniform_input_scale = input_global_scale.iter().all(|v| v.to_bits() == input_global_scale[0].to_bits());
    Ok(DeviceEdgeNvfp4Experts {
        uniform_input_scale,
        fc1_weight: upload_raw(
            vec![experts, 2 * intermediate, hidden / 2],
            DType::E2M1Pair,
            fc1_weight,
        )?,
        fc1_scales: upload_raw(fc1_scale_shape, DType::F8E4M3, fc1_scales)?,
        fc1_alpha: upload_f32(ctx, &fc1_alpha)?,
        input_global_scale: upload_f32(ctx, &input_global_scale)?,
        fc2_weight: upload_raw(
            vec![experts, hidden, intermediate / 2],
            DType::E2M1Pair,
            fc2_weight,
        )?,
        fc2_scales: upload_raw(fc2_scale_shape, DType::F8E4M3, fc2_scales)?,
        fc2_alpha: upload_f32(ctx, &fc2_alpha)?,
        down_input_scale: upload_f32(ctx, &down_input_scale)?,
        experts,
        hidden,
        intermediate,
    })
}

fn upload_nvfp4_expert_projection(
    ctx: &CudaContext,
    weights: Vec<Nvfp4LinearWeights<Tensor>>,
    label: &str,
) -> Result<DeviceNvfp4ExpertProjection> {
    let experts = weights.len();
    let first = weights
        .first()
        .ok_or_else(|| invalid(format!("{label} has no experts")))?;
    let input_features = first.input_features;
    let output_features = first.output_features;
    let mut packed = Vec::with_capacity(experts);
    let mut scales = Vec::with_capacity(experts);
    let mut input_scales = Vec::with_capacity(experts);
    let mut weight_scales_2 = Vec::with_capacity(experts);
    for weight in weights {
        weight.validate()?;
        if weight.input_features != input_features || weight.output_features != output_features {
            return Err(invalid(format!(
                "{label} expert projection geometries differ"
            )));
        }
        packed.push(weight.packed_weight);
        scales.push(weight.block_scales);
        input_scales.push(weight.input_scale);
        weight_scales_2.push(weight.weight_scale_2);
    }
    let packed_weight = stack_and_upload(
        ctx,
        packed,
        DType::E2M1Pair,
        &[output_features, input_features / 2],
        &[experts, output_features, input_features / 2],
        &format!("{label} packed weights"),
    )?;
    let block_scales = stack_and_upload(
        ctx,
        scales,
        DType::F8E4M3,
        &[output_features, input_features / NVFP4_BLOCK_SIZE],
        &[experts, output_features, input_features / NVFP4_BLOCK_SIZE],
        &format!("{label} block scales"),
    )?;
    Ok(DeviceNvfp4ExpertProjection {
        packed_weight,
        block_scales,
        input_scales: upload_f32(ctx, &input_scales)?,
        weight_scales_2: upload_f32(ctx, &weight_scales_2)?,
        experts,
        input_features,
        output_features,
    })
}

fn transpose_and_upload_bf16(
    ctx: &CudaContext,
    tensor: Tensor,
    rows: usize,
    columns: usize,
    label: &str,
) -> Result<Tensor> {
    let bytes = transpose_bf16_bytes(tensor, rows, columns, label)?;
    let host = Tensor::from_raw(
        Shape::new(vec![columns, rows]),
        DType::BF16,
        Device::Cpu,
        bytes,
    )?;
    transfers::to_cuda_on_stream(ctx, host)
}

/// Quantize a checkpoint-native BF16 matrix into canonical `[N,K/2]` codes
/// and `[N,K/16]` scales using the existing Edge-LLM quantization rule.
fn quantize_and_upload_nvfp4_a16(
    ctx: &CudaContext,
    tensor: &Tensor,
    label: &str,
) -> Result<DeviceNvfp4A16Linear> {
    if tensor.device() != Device::Cpu || tensor.dtype() != DType::BF16 {
        return Err(invalid(format!(
            "{label} NVFP4-A16 source must be CPU BF16"
        )));
    }
    let dims = tensor.shape().dims();
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 || dims[0] % 128 != 0 || dims[1] % 64 != 0 {
        return Err(invalid(format!(
            "{label} NVFP4-A16 source must be [N,K] with N%128=0 and K%64=0, got {dims:?}"
        )));
    }
    let (n, k) = (dims[0], dims[1]);
    let source = tensor.as_bf16()?;
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(16)
        .min(n / 128);
    let chunk = source.len().div_ceil(workers);
    let amax = std::thread::scope(|scope| {
        source
            .chunks(chunk)
            .map(|values| {
                scope.spawn(move || {
                    values
                        .iter()
                        .map(|value| value.to_f32().abs())
                        .fold(0.0f32, f32::max)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().expect("NVFP4-A16 amax worker panicked"))
            .fold(0.0f32, f32::max)
    });
    let global_scale = if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    };
    let n_tiles = n / 128;
    let k_tiles = k / 64;
    let q_bytes_per_n_tile = k_tiles * 128 * 32;
    let scale_bytes_per_n_tile = k_tiles * 128 * 4;
    let mut qweight = vec![0u8; n_tiles * q_bytes_per_n_tile];
    let mut block_scales = vec![0u8; n_tiles * scale_bytes_per_n_tile];
    let tiles_per_worker = n_tiles.div_ceil(workers);
    std::thread::scope(|scope| {
        for (worker, (q_chunk, scale_chunk)) in qweight
            .chunks_mut(tiles_per_worker * q_bytes_per_n_tile)
            .zip(block_scales.chunks_mut(tiles_per_worker * scale_bytes_per_n_tile))
            .enumerate()
        {
            let first_n_tile = worker * tiles_per_worker;
            scope.spawn(move || {
                let local_n_tiles = q_chunk.len() / q_bytes_per_n_tile;
                for local_n_tile in 0..local_n_tiles {
                    let n_tile = first_n_tile + local_n_tile;
                    for k_tile in 0..k_tiles {
                        for row_in_tile in 0..128 {
                            let row = n_tile * 128 + row_in_tile;
                            let source_tile =
                                &source[row * k + k_tile * 64..row * k + (k_tile + 1) * 64];
                            let physical_row =
                                (local_n_tile * 128 + row_in_tile) * k_tiles + k_tile;
                            let q_row = &mut q_chunk[physical_row * 32..(physical_row + 1) * 32];
                            let scale_row =
                                &mut scale_chunk[physical_row * 4..(physical_row + 1) * 4];
                            for group in 0..4 {
                                let values = &source_tile[group * 16..(group + 1) * 16];
                                let block_amax = values
                                    .iter()
                                    .map(|value| value.to_f32().abs())
                                    .fold(0.0f32, f32::max);
                                let scale_code =
                                    encode_e4m3_fast(block_amax / (6.0 * global_scale));
                                scale_row[group] = scale_code;
                                let step = ops::decode_cache_element(scale_code) * global_scale;
                                for pair in 0..8 {
                                    let low = quantize_e2m1(values[pair * 2].to_f32(), step);
                                    let high = quantize_e2m1(values[pair * 2 + 1].to_f32(), step);
                                    q_row[group * 8 + pair] = low | (high << 4);
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    let q_host = Tensor::from_raw(
        Shape::new(vec![n, k / 2]),
        DType::E2M1Pair,
        Device::Cpu,
        qweight,
    )?;
    let scale_host = Tensor::from_raw(
        Shape::new(vec![n, k / NVFP4_BLOCK_SIZE]),
        DType::F8E4M3,
        Device::Cpu,
        block_scales,
    )?;
    let global_host = Tensor::from_f32(vec![1], &[global_scale])?;
    let prepared = Some(ops::PreparedBlockScaledWeight::from_checkpoint(
        ctx,
        &q_host,
        &scale_host,
        512 * 1024 * 1024,
    )?);
    Ok(DeviceNvfp4A16Linear {
        prepared,
        qweight: transfers::to_cuda_on_stream(ctx, q_host)?,
        block_scales: transfers::to_cuda_on_stream(ctx, scale_host)?,
        global_scale: transfers::to_cuda_on_stream(ctx, global_host)?,
        input_features: k,
        output_features: n,
    })
}

fn quantize_e2m1(value: f32, step: f32) -> u8 {
    if step == 0.0 {
        return 0;
    }
    const BOUNDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    let scaled = (value / step).clamp(-6.0, 6.0);
    let magnitude = scaled.abs();
    let code = BOUNDS
        .iter()
        .position(|bound| magnitude <= *bound)
        .unwrap_or(7) as u8;
    code | if scaled < 0.0 { 0x08 } else { 0 }
}

/// Fast finite E4M3 RNE encoder equivalent to Edge-LLM/Torch's raw bytes.
fn encode_e4m3_fast(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let value = value.abs();
    if value == 0.0 {
        return sign;
    }
    if !value.is_finite() || value >= 448.0 {
        return sign | 0x7e;
    }
    if value < 2.0f32.powi(-6) {
        // RNE can carry the largest subnormal into the smallest normal (0x08).
        return sign | ((value * 512.0).round_ties_even().min(8.0) as u8);
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    let normalized = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) - 1.0;
    let mut exponent_bits = exponent + 7;
    let mut mantissa = (normalized * 8.0).round_ties_even() as i32;
    if mantissa == 8 {
        exponent_bits += 1;
        mantissa = 0;
    }
    if exponent_bits > 15 || (exponent_bits == 15 && mantissa >= 7) {
        return sign | 0x7e;
    }
    sign | ((exponent_bits as u8) << 3) | mantissa as u8
}

fn transpose_bf16_bytes(
    tensor: Tensor,
    rows: usize,
    columns: usize,
    label: &str,
) -> Result<Vec<u8>> {
    validate_cpu_tensor(&tensor, DType::BF16, &[rows, columns], label)?;
    let source = cpu_bytes(&tensor, label)?;
    let element = DType::BF16.size_in_bytes();
    let mut transposed = vec![0u8; source.len()];
    for row in 0..rows {
        for column in 0..columns {
            let from = (row * columns + column) * element;
            let to = (column * rows + row) * element;
            transposed[to..to + element].copy_from_slice(&source[from..from + element]);
        }
    }
    Ok(transposed)
}

fn transpose_u8_bytes(
    tensor: &Tensor,
    rows: usize,
    columns: usize,
    label: &str,
) -> Result<Vec<u8>> {
    validate_cpu_tensor(tensor, DType::F8E4M3, &[rows, columns], label)?;
    let source = cpu_bytes(tensor, label)?;
    let mut transposed = vec![0u8; source.len()];
    for row in 0..rows {
        for column in 0..columns {
            transposed[column * rows + row] = source[row * columns + column];
        }
    }
    Ok(transposed)
}

fn stack_and_upload(
    ctx: &CudaContext,
    tensors: Vec<Tensor>,
    dtype: DType,
    each_shape: &[usize],
    stacked_shape: &[usize],
    label: &str,
) -> Result<Tensor> {
    let expected = stacked_shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |bytes, dimension| {
            bytes.checked_mul(*dimension)
        })
        .ok_or_else(|| invalid(format!("{label} byte size overflow")))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(expected)
        .map_err(|error| invalid(format!("allocate {label} staging: {error}")))?;
    for tensor in tensors {
        validate_cpu_tensor(&tensor, dtype, each_shape, label)?;
        bytes.extend_from_slice(cpu_bytes(&tensor, label)?);
    }
    if bytes.len() != expected {
        return Err(invalid(format!(
            "{label} stacked byte size mismatch: expected {expected}, got {}",
            bytes.len()
        )));
    }
    let host = Tensor::from_raw(
        Shape::new(stacked_shape.to_vec()),
        dtype,
        Device::Cpu,
        bytes,
    )?;
    transfers::to_cuda_on_stream(ctx, host)
}

fn upload_f32(ctx: &CudaContext, values: &[f32]) -> Result<Tensor> {
    let host = Tensor::from_f32(vec![values.len()], values)?;
    transfers::to_cuda_on_stream(ctx, host)
}

fn upload_unchanged(ctx: &CudaContext, tensor: Tensor) -> Result<Tensor> {
    if tensor.device() != Device::Cpu {
        return Err(invalid("Qwen3.5 device upload expects CPU source tensors"));
    }
    transfers::to_cuda_on_stream(ctx, tensor)
}

fn validate_cpu_tensor(tensor: &Tensor, dtype: DType, shape: &[usize], label: &str) -> Result<()> {
    if tensor.device() != Device::Cpu || tensor.dtype() != dtype || tensor.shape().dims() != shape {
        return Err(invalid(format!(
            "{label} expected CPU {dtype} {shape:?}, got {:?} {} {:?}",
            tensor.device(),
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(())
}

fn cpu_bytes<'a>(tensor: &'a Tensor, label: &str) -> Result<&'a [u8]> {
    tensor
        .storage()
        .as_cpu()
        .ok_or_else(|| invalid(format!("{label} is not backed by CPU storage")))
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}
