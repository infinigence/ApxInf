//! One BF16 Blocks implementation: vision, hybrid backbone and planning expert.
//! Layer mathematics and physical state descriptions; no graph capture policy.
use super::DirectExecution;
use crate::qwen_drive::backend::{
    nvtx, ops, transfers, Context, CublasTranspose, DeviceBuffer, RuntimeBackend,
};
use crate::qwen_drive::config::QwenDriveConfig;
use crate::qwen_drive::inputs::ExpertConditioning;
use crate::qwen_drive::weights::bf16::{
    BackboneDeviceWeights, ExpertDeviceWeights, GdnInputSplitWeights, MixerWeights,
};
use crate::qwen_drive::FIXED_SCENE_TOKENS;
use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use ops::{attention, elementwise, gemm, norm, quantization};
use std::sync::Arc;

pub(crate) struct BackboneBf16 {
    pub config: QwenDriveConfig,
    pub cuda: Arc<RuntimeBackend>,
    pub weights: BackboneDeviceWeights,
}
/// Planning expert computation; independent of backbone weights and request state.
pub(crate) struct PlannerBf16 {
    pub config: QwenDriveConfig,
    pub cuda: Arc<RuntimeBackend>,
    pub weights: ExpertDeviceWeights,
}

fn add_bias(ctx: &Context, input: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    let mut args =
        ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, input, &mut output);
    args.bias = Some(bias);
    ops::pointwise(ctx, args)?;
    Ok(output)
}

fn activation(
    ctx: &Context,
    input: &Tensor,
    activation: ops::ElementwiseActivation,
) -> Result<Tensor> {
    let output = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    ops::elementwise_activation(ctx, input, &output, activation)?;
    Ok(output)
}

fn embedding_lookup(
    ctx: &Context,
    table: &Tensor,
    ids: &DeviceBuffer,
    tokens: usize,
) -> Result<Tensor> {
    let dims = table.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(
            "Qwen-Drive embedding table must be rank 2".into(),
        ));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![tokens, dims[1]]), table.dtype())?;
    let mut args = ops::GatherArgs::new(ops::GatherSemantic::EmbeddingLookup, table, &mut output);
    args.ids = Some(ids);
    args.vocab_size = dims[0];
    args.embedding_scale = ops::EmbeddingScale::None;
    ops::gather(ctx, args)?;
    Ok(output)
}
impl PlannerBf16 {
    pub fn prepare(&self, input: &expert::ExpertPlan<'_>) -> Result<expert::ExpertState> {
        expert::prepare(&self.config, &self.weights, self.cuda.context(), input)
    }
    pub fn step(
        &self,
        input: &expert::ExpertPlan<'_>,
        state: &expert::ExpertState,
        index: usize,
    ) -> Result<()> {
        expert::step(
            &self.config,
            &self.weights,
            self.cuda.context(),
            input,
            state,
            index,
        )
    }
    pub fn output(&self, state: expert::ExpertState) -> Tensor {
        expert::output(state)
    }
}

pub(crate) enum LayerCache {
    FullAttention {
        k: Tensor,
        v: Tensor,
    },
    Gdn {
        conv_state_a: Tensor,
        conv_state_b: Tensor,
        /// false -> a is current, b is scratch; true -> b is current.
        flip: bool,
        recurrent: Tensor,
    },
}

#[derive(Default)]
pub(crate) struct VisionState {
    pos_table_host: std::sync::OnceLock<Vec<f32>>,
    pos_embed_cache: std::sync::Mutex<Vec<(Vec<[u32; 3]>, Tensor)>>,
}

pub(crate) struct BackboneState {
    vision: std::rc::Rc<VisionState>,
    pub caches: Vec<LayerCache>,
    pub cache_len: usize,
    pub rope_delta: i64,
    pub max_seq_len: usize,
    pub last_position: i64,
}

fn bf16_round(value: f32) -> f32 {
    half::bf16::from_f32(value).to_f32()
}

fn device_tensor(ctx: &Context, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let elements: usize = shape.iter().product();
    let bytes = elements
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| Error::Other("qwen_drive: tensor size overflow".into()))?;
    let buffer = ops::scratch_buffer(ctx, bytes.max(1))?;
    buffer
        .as_tensor(Shape::new(shape.to_vec()), dtype)
        .map_err(Error::Cuda)
}

fn plain_gemm(ctx: &Context, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if a.len() != 2 || b.len() != 2 || a[1] != b[0] {
        return Err(Error::Other(format!(
            "Qwen-Drive GEMM shape mismatch: {a:?} @ {b:?}"
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    gemm::gemm(ctx, gemm::GemmArgs::new(input, weight, &mut output))?;
    Ok(output)
}

fn biased_gemm(ctx: &Context, input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if a.len() != 2 || b.len() != 2 || a[1] != b[0] {
        return Err(Error::Other(format!(
            "Qwen-Drive biased GEMM shape mismatch: {a:?} @ {b:?}"
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let gemm = gemm::GemmArgs::new(input, weight, &mut output);
    gemm::gemm_bias(ctx, gemm::GemmBiasArgs { gemm, bias })?;
    Ok(output)
}

fn biased_gelu_gemm(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if a.len() != 2 || b.len() != 2 || a[1] != b[0] {
        return Err(Error::Other(format!(
            "Qwen-Drive biased GELU GEMM shape mismatch: {a:?} @ {b:?}"
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let gemm = gemm::GemmArgs::new(input, weight, &mut output);
    gemm::gemm_bias_gelu(ctx, gemm::GemmBiasGeluArgs { gemm, bias })?;
    Ok(output)
}

fn dump_attention_probe(ctx: &Context, layer: usize, tensors: &[(&str, &Tensor)]) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static DUMP_COUNT: AtomicUsize = AtomicUsize::new(0);

    let Some(directory) = std::env::var_os("APXINF_QWEN_DRIVE_DUMP_ATTN_DIR") else {
        return Ok(());
    };
    // A D2H copy on the host's default stream is not ordered with this model's
    // non-default CUDA stream. Restrict probes to the explicit eager diagnostic
    // mode, where the caller synchronizes before reading each tensor; never
    // inspect data while a graph is being captured.
    if std::env::var_os("APXINF_QWEN_DRIVE_FORCE_EAGER").is_none() {
        return Ok(());
    }
    ctx.synchronize().map_err(Error::Cuda)?;
    let selected = std::env::var("APXINF_QWEN_DRIVE_DUMP_ATTN_LAYER").unwrap_or_default();
    if !selected
        .split(',')
        .filter_map(|value| value.trim().parse::<usize>().ok())
        .any(|value| value == layer)
    {
        return Ok(());
    }
    let call_index = DUMP_COUNT.fetch_add(1, Ordering::AcqRel);

    let directory = std::path::PathBuf::from(directory);
    std::fs::create_dir_all(&directory).map_err(|error| {
        Error::Other(format!(
            "qwen_drive: create attention probe directory: {error}"
        ))
    })?;
    let mut manifest = String::from("{\n  \"dtype\": \"bf16\",\n  \"tensors\": {\n");
    for (index, (name, tensor)) in tensors.iter().enumerate() {
        let bytes = tensor.size_in_bytes();
        let mut host = vec![0u8; bytes];
        DeviceBuffer::from_tensor(tensor)
            .map_err(Error::Cuda)?
            .copy_to_host(&mut host)
            .map_err(Error::Other)?;
        let filename = format!("layer{layer}_call{call_index}_{name}.bf16");
        std::fs::write(directory.join(&filename), &host).map_err(|error| {
            Error::Other(format!("qwen_drive: write attention probe tensor: {error}"))
        })?;
        if index != 0 {
            manifest.push_str(",\n");
        }
        manifest.push_str(&format!(
            "    \"{name}\": {{\"file\": \"{filename}\", \"shape\": {:?}, \"bytes\": {bytes}}}",
            tensor.shape().dims()
        ));
    }
    manifest.push_str("\n  }\n}\n");
    std::fs::write(
        directory.join(format!("layer{layer}_call{call_index}_manifest.json")),
        manifest,
    )
    .map_err(|error| {
        Error::Other(format!(
            "qwen_drive: write attention probe manifest: {error}"
        ))
    })?;
    Ok(())
}

fn causal_gqa_l3(ctx: &Context, query: &Tensor, key: &Tensor, value: &Tensor) -> Result<Tensor> {
    let q = query.shape().dims();
    let k = key.shape().dims();
    if q.len() != 3 || k.len() != 3 || value.shape().dims() != k {
        return Err(Error::Other(
            "qwen_drive: invalid causal GQA tensors".into(),
        ));
    }
    let query = query.reshape(vec![1, q[0], q[1], q[2]])?;
    let key = key.reshape(vec![1, k[0], k[1], k[2]])?;
    let value = value.reshape(vec![1, k[0], k[1], k[2]])?;
    let mut output = device_tensor(ctx, &[1, q[0], q[1], q[2]], query.dtype())?;
    ops::attention(
        ctx,
        ops::AttentionArgs::new(&query, &key, &value, &mut output).causal(),
    )?;
    output.reshape(q.to_vec())
}

fn noncausal_kv_gqa_l3(
    ctx: &Context,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    valid_key_tokens: usize,
) -> Result<Tensor> {
    let q = query.shape().dims();
    let k = key.shape().dims();
    if q.len() != 3 || k.len() != 3 || value.shape().dims() != k {
        return Err(Error::Other(
            "qwen_drive: invalid non-causal GQA tensors".into(),
        ));
    }
    let query = query.reshape(vec![1, q[0], q[1], q[2]])?;
    let key = key.reshape(vec![1, k[0], k[1], k[2]])?;
    let value = value.reshape(vec![1, k[0], k[1], k[2]])?;
    let mut output = device_tensor(ctx, &[1, q[0], q[1], q[2]], query.dtype())?;
    let mut args = ops::KvCacheAttentionArgs::new(&query, &key, &value, &mut output).non_causal();
    args.valid_key_tokens = valid_key_tokens;
    ops::kv_cache_attention(ctx, args)?;
    output.reshape(q.to_vec())
}

/// Fixed tuned GDN input projection into the original packed row stride.
/// The safe GEMM API validates devices, extents and row strides for both calls.
fn gdn_input_split(
    ctx: &Context,
    input: &Tensor,
    weights: &GdnInputSplitWeights,
) -> Result<Tensor> {
    const M: usize = FIXED_SCENE_TOKENS;
    const K: usize = 2560;
    const N: usize = 12352;
    const MAIN: usize = 12288;
    const AB: usize = 64;
    if input.shape().dims() != [M, K]
        || weights.main.shape().dims() != [K, MAIN]
        || weights.ab.shape().dims() != [K, AB]
        || [input, &weights.main, &weights.ab]
            .iter()
            .any(|tensor| tensor.dtype() != DType::BF16)
    {
        return Err(Error::Other(
            "qwen_drive: GDN split weight/input contract mismatch".into(),
        ));
    }
    let output = device_tensor(ctx, &[M, N], DType::BF16)?;
    let x = DeviceBuffer::from_tensor(input).map_err(Error::Cuda)?;
    let main = DeviceBuffer::from_tensor(&weights.main).map_err(Error::Cuda)?;
    let ab = DeviceBuffer::from_tensor(&weights.ab).map_err(Error::Cuda)?;
    let destination = DeviceBuffer::from_tensor(&output).map_err(Error::Cuda)?;
    // This is a strided buffer view, not a dense [M,AB] Tensor. Its final row
    // ends exactly at M*N BF16 words. view() retains the parent allocation.
    let ab_bytes = ((M - 1) * N + AB) * 2;
    let ab_destination = destination.view(MAIN * 2, ab_bytes).map_err(Error::Cuda)?;
    gemm::write_ex(
        ctx,
        DType::BF16,
        CublasTranspose::None,
        CublasTranspose::None,
        M,
        MAIN,
        K,
        1.0,
        &x,
        K as i32,
        &main,
        MAIN as i32,
        0.0,
        &destination,
        N as i32,
    )?;
    gemm::write_ex(
        ctx,
        DType::BF16,
        CublasTranspose::None,
        CublasTranspose::None,
        M,
        AB,
        K,
        1.0,
        &x,
        K as i32,
        &ab,
        AB as i32,
        0.0,
        &ab_destination,
        N as i32,
    )?;
    Ok(output)
}

pub(crate) fn upload_u32(ctx: &Context, values: &[u32]) -> Result<DeviceBuffer> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let buffer = DeviceBuffer::alloc(bytes.len().max(1), ctx.device_id()).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(&bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    Ok(buffer)
}

fn cache_view(cache: &Tensor, kv_len: usize) -> Result<Tensor> {
    let dims = cache.shape().dims().to_vec();
    if dims.len() != 3 || kv_len == 0 || kv_len > dims[0] {
        return Err(Error::Other("qwen_drive: cache view shape mismatch".into()));
    }
    let buffer = DeviceBuffer::from_tensor(cache).map_err(Error::Cuda)?;
    let bytes = kv_len * dims[1] * dims[2] * DType::BF16.size_in_bytes();
    let view = buffer.view(0, bytes).map_err(Error::Cuda)?;
    view.as_tensor(Shape::new(vec![kv_len, dims[1], dims[2]]), DType::BF16)
        .map_err(Error::Cuda)
}
impl BackboneBf16 {
    pub(crate) fn fresh_caches(
        config: &QwenDriveConfig,
        cuda: &RuntimeBackend,
        max_seq_len: usize,
    ) -> Result<Vec<LayerCache>> {
        let text = &config.text;
        let device = cuda.device_id();
        let mut caches = Vec::with_capacity(text.n_layers);
        let capacity = max_seq_len
            .checked_add(config.num_future_points)
            .ok_or_else(|| Error::Other("qwen_drive joint KV capacity overflow".into()))?;
        for index in 0..text.n_layers {
            if text.is_full_attention(index) {
                let bytes = capacity
                    .checked_mul(text.n_kv_heads)
                    .and_then(|n| n.checked_mul(text.head_dim))
                    .and_then(|n| n.checked_mul(DType::BF16.size_in_bytes()))
                    .ok_or_else(|| Error::Other("qwen_drive joint KV size overflow".into()))?;
                let k = DeviceBuffer::alloc_zeros(bytes, device).map_err(Error::Cuda)?;
                let v = DeviceBuffer::alloc_zeros(bytes, device).map_err(Error::Cuda)?;
                let shape = Shape::new(vec![capacity, text.n_kv_heads, text.head_dim]);
                caches.push(LayerCache::FullAttention {
                    k: k.as_tensor(shape.clone(), DType::BF16)
                        .map_err(Error::Cuda)?,
                    v: v.as_tensor(shape, DType::BF16).map_err(Error::Cuda)?,
                });
            } else {
                let conv_dim = 2 * text.linear_num_key_heads * text.linear_key_head_dim
                    + text.linear_num_value_heads * text.linear_value_head_dim;
                let conv_bytes =
                    conv_dim * text.linear_conv_kernel_dim * DType::BF16.size_in_bytes();
                let conv_shape = Shape::new(vec![conv_dim, text.linear_conv_kernel_dim]);
                let conv_a = DeviceBuffer::alloc_zeros(conv_bytes, device).map_err(Error::Cuda)?;
                let conv_b = DeviceBuffer::alloc_zeros(conv_bytes, device).map_err(Error::Cuda)?;
                let rec_bytes = text.linear_num_value_heads
                    * text.linear_key_head_dim
                    * text.linear_value_head_dim
                    * DType::F32.size_in_bytes();
                let recurrent =
                    DeviceBuffer::alloc_zeros(rec_bytes, device).map_err(Error::Cuda)?;
                caches.push(LayerCache::Gdn {
                    conv_state_a: conv_a
                        .as_tensor(conv_shape.clone(), DType::BF16)
                        .map_err(Error::Cuda)?,
                    conv_state_b: conv_b
                        .as_tensor(conv_shape, DType::BF16)
                        .map_err(Error::Cuda)?,
                    flip: false,
                    recurrent: recurrent
                        .as_tensor(
                            Shape::new(vec![
                                text.linear_num_value_heads,
                                text.linear_key_head_dim,
                                text.linear_value_head_dim,
                            ]),
                            DType::F32,
                        )
                        .map_err(Error::Cuda)?,
                });
            }
        }
        Ok(caches)
    }
    pub(crate) fn ctx(&self) -> &Context {
        self.cuda.context()
    }
    pub(crate) fn rope_index(
        &self,
        token_ids: &[u32],
        grid_thw: &[[u32; 3]],
    ) -> Result<Vec<[u32; 3]>> {
        let merge = self.config.vision.spatial_merge_size as u32;
        let image_tok = self.config.image_token_id;
        let mut out: Vec<[u32; 3]> = Vec::with_capacity(token_ids.len());
        let mut grids = grid_thw.iter();
        let mut current_pos: u32 = 0;
        let mut index = 0usize;
        while index < token_ids.len() {
            if token_ids[index] == image_tok {
                let start = index;
                while index < token_ids.len() && token_ids[index] == image_tok {
                    index += 1;
                }
                let run = index - start;
                let grid = grids.next().ok_or_else(|| {
                    Error::Other("qwen_drive: more image-token runs than image grids".into())
                })?;
                let (t, h, w) = (grid[0], grid[1] / merge, grid[2] / merge);
                if run != (t * h * w) as usize {
                    return Err(Error::Other(format!(
                        "qwen_drive: image-token run of {run} != grid tokens {}",
                        t * h * w
                    )));
                }
                for ti in 0..t {
                    for hi in 0..h {
                        for wi in 0..w {
                            out.push([current_pos + ti, current_pos + hi, current_pos + wi]);
                        }
                    }
                }
                current_pos += grid[1].max(grid[2]) / merge;
            } else {
                out.push([current_pos, current_pos, current_pos]);
                current_pos += 1;
                index += 1;
            }
        }
        if grids.next().is_some() {
            return Err(Error::Other(
                "qwen_drive: more image grids than image-token runs".into(),
            ));
        }
        Ok(out)
    }
    pub(crate) fn mrope_tables(&self, positions: &[[u32; 3]]) -> Result<(Tensor, Tensor)> {
        let rotary = self.config.text.rotary_dim();
        let pairs = rotary / 2;
        let theta = self.config.text.rope_theta;
        let section = self.config.text.mrope_section;
        let mut inv_freq = vec![0.0f32; pairs];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / theta.powf(2.0 * i as f32 / rotary as f32);
        }
        let mut cos = Vec::with_capacity(positions.len() * rotary);
        let mut sin = Vec::with_capacity(positions.len() * rotary);
        for token in positions {
            let mut merged = vec![0.0f32; pairs];
            for p in 0..pairs {
                let axis = if p % 3 == 1 && p < section[1] * 3 {
                    1
                } else if p % 3 == 2 && p < section[2] * 3 {
                    2
                } else {
                    0
                };
                merged[p] = token[axis] as f32 * inv_freq[p];
            }
            let mut cos_row = vec![0.0f32; rotary];
            let mut sin_row = vec![0.0f32; rotary];
            for p in 0..pairs {
                cos_row[p] = bf16_round(merged[p].cos());
                cos_row[pairs + p] = cos_row[p];
                sin_row[p] = bf16_round(merged[p].sin());
                sin_row[pairs + p] = sin_row[p];
            }
            cos.extend_from_slice(&cos_row);
            sin.extend_from_slice(&sin_row);
        }
        let ctx = self.ctx();
        let cos_t = {
            let rounded: Vec<half::bf16> = cos.iter().map(|&v| half::bf16::from_f32(v)).collect();
            transfers::to_cuda(
                &Tensor::from_bf16(vec![positions.len(), rotary], &rounded)?,
                ctx.device_id(),
            )?
        };
        let sin_t = {
            let rounded: Vec<half::bf16> = sin.iter().map(|&v| half::bf16::from_f32(v)).collect();
            transfers::to_cuda(
                &Tensor::from_bf16(vec![positions.len(), rotary], &rounded)?,
                ctx.device_id(),
            )?
        };
        Ok((cos_t, sin_t))
    }
    pub(crate) fn lm_head(&self, x: &Tensor) -> Result<Tensor> {
        let ctx = self.ctx();
        let (m, k) = {
            let dims = x.shape().dims();
            if dims.len() != 2 {
                return Err(Error::Other("qwen_drive: lm_head input must be 2D".into()));
            }
            (dims[0], dims[1])
        };
        let vocab = self.config.text.vocab_size;

        let out = device_tensor(ctx, &[m, vocab], DType::BF16)?;
        let a = DeviceBuffer::from_tensor(x).map_err(Error::Cuda)?;
        let b = DeviceBuffer::from_tensor(&self.weights.embed_tokens).map_err(Error::Cuda)?;
        let c = DeviceBuffer::from_tensor(&out).map_err(Error::Cuda)?;
        gemm::write_ex(
            ctx,
            DType::BF16,
            CublasTranspose::None,
            CublasTranspose::Transpose,
            m,
            vocab,
            k,
            1.0,
            &a,
            k as i32,
            &b,
            k as i32,
            0.0,
            &c,
            vocab as i32,
        )?;
        Ok(out)
    }
    pub(crate) fn forward_mlp(
        &self,
        x: &Tensor,
        delta: &Tensor,
        post_norm: &Tensor,
        gate_up_w: &Tensor,
        down_w: &Tensor,
        next_norm: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let ctx = self.ctx();
        let eps = self.config.text.rms_norm_eps;
        let hidden = ctx.allocate_output(x.shape().clone(), x.dtype())?;
        let normed = ctx.allocate_output(x.shape().clone(), x.dtype())?;
        norm::fused_add_norm(
            ctx,
            norm::FusedAddNormArgs {
                input: x,
                bias: None,
                residual: delta,
                gate: None,
                hidden: &hidden,
                normalized: Some(&normed),
                kind: norm::NormKind::Rms,
                affine: norm::Affine::Weight {
                    weight: post_norm,
                    bias: None,
                    offset: true,
                },
                quantized: None,
                numerics: norm::NormNumerics::StablePlanning,
                bias_order: norm::BiasOrder::SingleRound,
                eps,
            },
        )?;
        let x = hidden;

        let rows = normed.shape().dims()[0];
        let inner = gate_up_w.shape().dims()[1] / 2;
        let mut act = device_tensor(ctx, &[rows, inner], DType::BF16)?;
        let mut gemm = ops::GemmArgs::new(&normed, gate_up_w, &mut act);
        gemm.weight_layout = ops::GemmWeightLayout::GateUpPairs { pair_width: 256 };
        ops::gemm_swiglu(ctx, ops::GemmSwiGluArgs::new(gemm))?;
        let down = plain_gemm(ctx, &act, down_w)?;

        if let Some(weight) = next_norm {
            let hidden = ctx.allocate_output(x.shape().clone(), x.dtype())?;
            let normalized = ctx.allocate_output(x.shape().clone(), x.dtype())?;
            norm::fused_add_norm(
                ctx,
                norm::FusedAddNormArgs {
                    input: &x,
                    bias: None,
                    residual: &down,
                    gate: None,
                    hidden: &hidden,
                    normalized: Some(&normalized),
                    kind: norm::NormKind::Rms,
                    affine: norm::Affine::Weight {
                        weight,
                        bias: None,
                        offset: true,
                    },
                    quantized: None,
                    numerics: norm::NormNumerics::StablePlanning,
                    bias_order: norm::BiasOrder::SingleRound,
                    eps,
                },
            )?;
            Ok((hidden, Some(normalized)))
        } else {
            let hidden = ctx.allocate_output(x.shape().clone(), x.dtype())?;
            elementwise::add(ctx, &x, &down, &hidden)?;
            Ok((hidden, None))
        }
    }
    pub(crate) fn forward_full_attention(
        &self,
        state: &mut BackboneState,
        x: Tensor,
        layer_idx: usize,
        cos: &Tensor,
        sin: &Tensor,
        seq: usize,
        normalized: Option<&Tensor>,
        next_norm: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let cuda = Arc::clone(&self.cuda);
        let ctx = cuda.context();
        let text = &self.config.text;
        let w = match &self.weights.layers[layer_idx] {
            MixerWeights::FullAttention(w) => w,
            _ => return Err(Error::Other("qwen_drive: layer kind mismatch".into())),
        };
        let eps = text.rms_norm_eps;
        let heads = text.n_heads;
        let head_dim = text.head_dim;
        let normed = match normalized {
            Some(value) => value.clone(),
            None => {
                let output = ctx.allocate_output(x.shape().clone(), x.dtype())?;
                let mut args =
                    norm::NormArgs::rms(&x, &w.input_norm, &output, eps).with_weight_offset();
                args.numerics = norm::NormNumerics::StablePlanning;
                norm::norm(ctx, args)?;
                output
            }
        };
        let fused = plain_gemm(ctx, &normed, &w.qkv_w)?;

        let q_out = device_tensor(ctx, &[seq, heads, head_dim], DType::BF16)?;
        let (k_cache, v_cache) = match &state.caches[layer_idx] {
            LayerCache::FullAttention { k, v } => (k.clone(), v.clone()),
            _ => return Err(Error::Other("qwen_drive: cache kind mismatch".into())),
        };
        apxinf_cuda_new::ops::rope::split_qkv_cache(
            ctx,
            apxinf_cuda_new::ops::rope::QkvCacheRopeArgs {
                projection: &fused,
                query_norm: &w.q_norm,
                key_norm: &w.k_norm,
                cos,
                sin,
                query: &q_out,
                key_cache: &k_cache,
                value_cache: &v_cache,
                cache_offset: state.cache_len,
                eps,
            },
        )?;
        let kv_len = state.cache_len + seq;
        let k_view = cache_view(&k_cache, kv_len)?;
        let v_view = cache_view(&v_cache, kv_len)?;
        dump_attention_probe(
            ctx,
            layer_idx,
            &[
                ("normed", &normed),
                ("fused_qkv", &fused),
                ("q_post_rope", &q_out),
                ("k_post_rope", &k_view),
                ("v", &v_view),
                ("rope_cos", cos),
                ("rope_sin", sin),
            ],
        )?;
        let attn = causal_gqa_l3(ctx, &q_out, &k_view, &v_view)?;

        let attn = attn.reshape(vec![seq, heads * head_dim])?;
        attention::apply_output_gate(
            ctx,
            attention::OutputGateArgs::from_projection(&attn, &fused, heads, head_dim),
        )?;
        let proj = plain_gemm(ctx, &attn, &w.o_w)?;

        self.forward_mlp(&x, &proj, &w.post_norm, &w.gate_up_w, &w.down_w, next_norm)
    }
    pub(crate) fn forward_gdn_eager(
        &self,
        state: &mut BackboneState,
        x: Tensor,
        layer_idx: usize,
        seq: usize,
        normalized: Option<&Tensor>,
        next_norm: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let cuda = Arc::clone(&self.cuda);
        let ctx = cuda.context();
        let text = &self.config.text;
        let w = match &self.weights.layers[layer_idx] {
            MixerWeights::Gdn(w) => w,
            _ => return Err(Error::Other("qwen_drive: layer kind mismatch".into())),
        };
        let eps = text.rms_norm_eps;
        let num_k_heads = text.linear_num_key_heads;
        let num_v_heads = text.linear_num_value_heads;
        let head_k = text.linear_key_head_dim;
        let head_v = text.linear_value_head_dim;
        let key_dim = num_k_heads * head_k;
        let value_dim = num_v_heads * head_v;
        let conv_dim = 2 * key_dim + value_dim;
        let z_col = conv_dim;
        let kernel = text.linear_conv_kernel_dim;
        let has_state = state.cache_len > 0;

        let normed = match normalized {
            Some(value) => value.clone(),
            None => {
                let output = ctx.allocate_output(x.shape().clone(), x.dtype())?;
                let mut args =
                    norm::NormArgs::rms(&x, &w.input_norm, &output, eps).with_weight_offset();
                args.numerics = norm::NormNumerics::StablePlanning;
                norm::norm(ctx, args)?;
                output
            }
        };

        // One GEMM over the packed projection. Four separate ones read the same
        // weight bytes, but two were only [32, hidden] and dragged the group to
        // about 70GB/s where the MLP projections reach 172GB/s; the packed
        // weight also arrives in the layout the on-device pack used to build.
        let zba = if let Some(split) = w
            .input_split
            .as_ref()
            .filter(|_| normed.shape().dims() == [FIXED_SCENE_TOKENS, 2560])
        {
            gdn_input_split(ctx, &normed, split)?
        } else {
            plain_gemm(ctx, &normed, &w.zba_w)?
        }
        .reshape(vec![seq, conv_dim + value_dim + 2 * num_v_heads])?;

        let (state_current, state_next) = match &state.caches[layer_idx] {
            LayerCache::Gdn {
                conv_state_a,
                conv_state_b,
                flip,
                ..
            } => {
                if *flip {
                    (conv_state_b.clone(), conv_state_a.clone())
                } else {
                    (conv_state_a.clone(), conv_state_b.clone())
                }
            }
            _ => return Err(Error::Other("qwen_drive: cache kind mismatch".into())),
        };
        let recurrent = match &state.caches[layer_idx] {
            LayerCache::Gdn { recurrent, .. } => recurrent.clone(),
            _ => return Err(Error::Other("qwen_drive: cache kind mismatch".into())),
        };
        let gdn_out = if !has_state {
            let output = device_tensor(ctx, &[seq, value_dim], DType::BF16)?;
            ops::gdn_first_prefill(
                ctx,
                ops::GdnFirstPrefillArgs {
                    zba: &zba,
                    conv_weight: &w.conv_w,
                    new_conv_state: &state_next,
                    a_log: &w.a_log,
                    dt_bias: &w.dt_bias,
                    rounded_dt_bias: Some(&w.dt_bias_bf16),
                    final_state: &recurrent,
                    output: &output,
                    geometry: [num_k_heads, num_v_heads, head_k, head_v],
                },
            )?;
            output
        } else {
            let output = device_tensor(ctx, &[seq, value_dim], DType::BF16)?;
            ops::gdn_continue(
                ctx,
                ops::GdnContinuationArgs {
                    zba: &zba,
                    conv_weight: &w.conv_w,
                    current_conv_state: &state_current,
                    new_conv_state: &state_next,
                    a_log: &w.a_log,
                    dt_bias: &w.dt_bias,
                    recurrent_state: &recurrent,
                    output: &output,
                    kernel_width: kernel,
                    geometry: [num_k_heads, num_v_heads, head_k, head_v],
                },
            )?;
            output
        };

        dump_attention_probe(
            ctx,
            layer_idx,
            &[
                ("gdn_normed", &normed),
                ("gdn_zba", &zba),
                ("gdn_out", &gdn_out),
                ("gdn_conv_state", &state_next),
                ("gdn_recurrent_state", &recurrent),
            ],
        )?;
        if let LayerCache::Gdn { flip, .. } = &mut state.caches[layer_idx] {
            *flip = !*flip;
        }
        let gated_rows = gdn_out.reshape(vec![seq * num_v_heads, head_v])?;
        let gated = device_tensor(ctx, &[seq * num_v_heads, head_v], DType::BF16)?;
        ops::gdn_gated_norm(
            ctx,
            ops::GdnGatedNormArgs {
                input: &gated_rows,
                gate: ops::GdnGate::Strided {
                    tensor: &zba,
                    column_offset: z_col,
                    heads: num_v_heads,
                },
                weight: &w.gated_norm,
                output: &gated,
                quantized: None,
                epsilon: 1e-6,
            },
        )?;
        let gated = gated.reshape(vec![seq, value_dim])?;
        let proj = plain_gemm(ctx, &gated, &w.out_w)?;

        self.forward_mlp(&x, &proj, &w.post_norm, &w.gate_up_w, &w.down_w, next_norm)
    }
    pub(crate) fn embed_tokens(&self, token_ids: &[u32]) -> Result<Tensor> {
        let ids = upload_u32(self.ctx(), token_ids)?;
        // Qwen uses the raw embedding table; lookup_bf16 applies Gemma scaling.
        let output = embedding_lookup(
            self.ctx(),
            &self.weights.embed_tokens,
            &ids,
            token_ids.len(),
        )?;

        Ok(output)
    }
    pub(crate) fn upload_pixels(&self, pixels: &Tensor) -> Result<Tensor> {
        let ctx = self.ctx();
        let on_device = if pixels.device() != Device::Cuda(ctx.device_id()) {
            transfers::to_cuda(pixels, ctx.device_id())?
        } else {
            pixels.clone()
        };
        match on_device.dtype() {
            DType::BF16 => Ok(on_device),
            DType::F32 => {
                let dims = on_device.shape().dims().to_vec();
                let out = device_tensor(ctx, &dims, DType::BF16)?;
                quantization::cast(ctx, &on_device, &out)?;
                Ok(out)
            }
            dtype => Err(Error::Other(format!(
                "qwen_drive: pixel_values must be f32 or bf16, got {dtype}"
            ))),
        }
    }
    pub(crate) fn scene_caches(&self, state: &mut BackboneState) -> Result<Vec<(Tensor, Tensor)>> {
        let mut out = Vec::new();
        for layer_idx in self.config.text.full_attention_layers() {
            match &state.caches[layer_idx] {
                LayerCache::FullAttention { k, v } => {
                    out.push((k.clone(), v.clone()));
                }
                _ => return Err(Error::Other("qwen_drive: cache kind mismatch".into())),
            }
        }
        Ok(out)
    }
    pub(crate) fn new_state(&self, vision: std::rc::Rc<VisionState>) -> Result<BackboneState> {
        // Native provider initialization and warm-up precede the first
        // direct-model CUDA Graph capture.
        let max_seq_len = self.config.text.max_position_embeddings.min(16384);
        Ok(BackboneState {
            vision,
            caches: Self::fresh_caches(&self.config, &self.cuda, max_seq_len)?,
            cache_len: 0,
            rope_delta: 0,
            max_seq_len,
            last_position: 0,
        })
    }
    pub(crate) fn reset_state(&self, state: &mut BackboneState) -> Result<()> {
        for cache in &mut state.caches {
            if let LayerCache::Gdn {
                conv_state_a,
                conv_state_b,
                flip,
                recurrent,
            } = cache
            {
                for tensor in [conv_state_a, conv_state_b, recurrent] {
                    let buffer = DeviceBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
                    buffer
                        .memset_async(0, buffer.len(), self.ctx().stream())
                        .map_err(Error::Cuda)?;
                }
                *flip = false;
            }
        }
        // Full-attention prefill overwrites the valid prefix. Attention only
        // reads cache_len rows, so the unused capacity need not be cleared.
        state.cache_len = 0;
        state.rope_delta = 0;
        state.last_position = 0;
        Ok(())
    }
    pub(crate) fn run_text(
        &self,
        state: &mut BackboneState,
        x: Tensor,
        positions: &[[u32; 3]],
    ) -> Result<Tensor> {
        let seq = positions.len();
        if seq == 0 {
            return Err(Error::Other("qwen_drive: empty forward span".into()));
        }
        let last = positions[seq - 1];
        state.last_position = last[0].max(last[1]).max(last[2]) as i64;
        let (cos, sin) = self.mrope_tables(positions)?;
        self.run_text_device(state, x, seq, &cos, &sin)
    }
    pub(crate) fn run_text_device(
        &self,
        state: &mut BackboneState,
        x: Tensor,
        seq: usize,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let _language = nvtx::range("qwen_drive/language/blocks");
        let mut hidden = x;
        let mut normalized = None;
        for layer in 0..self.config.text.n_layers {
            let _block = nvtx::range(&format!("qwen_drive/language/block/{layer}"));
            // Prefill (including the whole direct graph) carries the fused norm.
            // Decode computes its norm inside the eager GDN block.
            let next_norm = if seq > 1 {
                self.weights.layers.get(layer + 1).map(|next| match next {
                    MixerWeights::FullAttention(w) => &w.input_norm,
                    MixerWeights::Gdn(w) => &w.input_norm,
                })
            } else {
                None
            };
            let (output, next_normalized) = match &self.weights.layers[layer] {
                MixerWeights::FullAttention(_) => self.forward_full_attention(
                    state,
                    hidden,
                    layer,
                    &cos,
                    &sin,
                    seq,
                    normalized.as_ref(),
                    next_norm,
                )?,
                MixerWeights::Gdn(_) if seq > 1 => self.forward_gdn_eager(
                    state,
                    hidden,
                    layer,
                    seq,
                    normalized.as_ref(),
                    next_norm,
                )?,
                MixerWeights::Gdn(_) => {
                    self.forward_gdn_eager(state, hidden, layer, seq, None, None)?
                }
            };
            hidden = output;
            normalized = next_normalized;
        }
        state.cache_len += seq;
        Ok(hidden)
    }
    pub(crate) fn next_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let normed = self
            .ctx()
            .allocate_output(hidden.shape().clone(), hidden.dtype())?;
        let mut args = norm::NormArgs::rms(
            hidden,
            &self.weights.final_norm,
            &normed,
            self.config.text.rms_norm_eps,
        )
        .with_weight_offset();
        args.numerics = norm::NormNumerics::StablePlanning;
        norm::norm(self.ctx(), args)?;
        let dims = normed.shape().dims();
        let row_bytes = dims[1] * DType::BF16.size_in_bytes();
        let buffer = DeviceBuffer::from_tensor(&normed).map_err(Error::Cuda)?;
        let last = buffer
            .view((dims[0] - 1) * row_bytes, row_bytes)
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![1, dims[1]]), DType::BF16)
            .map_err(Error::Cuda)?;
        self.lm_head(&last)
    }
    pub(crate) fn prefill(
        &self,
        state: &mut BackboneState,
        token_ids: &[u32],
        pixels: &Tensor,
        grids: &[[u32; 3]],
    ) -> Result<Tensor> {
        if token_ids.is_empty() || token_ids.len() > state.max_seq_len || state.cache_len != 0 {
            return Err(Error::Other(
                "qwen_drive: prefill requires a nonempty prompt within capacity and a fresh cache"
                    .into(),
            ));
        }
        let x = self.embed_tokens(token_ids)?;
        let pixels = self.upload_pixels(pixels)?;
        let vis = vision::forward(
            &self.config,
            &self.weights.vision,
            &state.vision,
            self.ctx(),
            &pixels,
            grids,
        )?;
        dump_attention_probe(self.ctx(), 0, &[("text_embed", &x), ("vision", &vis)])?;
        let image_token = self.config.image_token_id;
        let count = token_ids.iter().filter(|&&t| t == image_token).count();
        if count != vis.shape().dims()[0] {
            return Err(Error::Other(
                "qwen_drive: image token / vision row mismatch".into(),
            ));
        }
        let mut ordinal = 0;
        let rows: Vec<u32> = token_ids
            .iter()
            .map(|&t| {
                if t == image_token {
                    let r = ordinal;
                    ordinal += 1;
                    r
                } else {
                    u32::MAX
                }
            })
            .collect();
        let rows = upload_u32(self.ctx(), &rows)?;
        let x = elementwise::replace_rows(self.ctx(), &x, &vis, &rows)?;
        let positions = self.rope_index(token_ids, grids)?;
        let max_pos = positions
            .iter()
            .map(|p| p[0].max(p[1]).max(p[2]))
            .max()
            .unwrap_or(0) as i64;
        state.rope_delta = max_pos + 1 - token_ids.len() as i64;
        self.run_text(state, x, &positions)
    }
    pub(crate) fn forward_tokens(
        &self,
        state: &mut BackboneState,
        token_ids: &[u32],
    ) -> Result<Tensor> {
        if token_ids.is_empty() || token_ids.len() > state.max_seq_len - state.cache_len {
            return Err(Error::Other(
                "qwen_drive: continuation is empty or exceeds cache capacity".into(),
            ));
        }
        let positions: Vec<[u32; 3]> = (0..token_ids.len())
            .map(|i| {
                let p = (state.cache_len + i) as i64 + state.rope_delta;
                [p.max(0) as u32; 3]
            })
            .collect();
        let x = self.embed_tokens(token_ids)?;
        self.run_text(state, x, &positions)
    }
}
pub(super) mod vision {
    use super::{activation, add_bias, biased_gelu_gemm, biased_gemm, plain_gemm};
    use apxinf_core::{DType, Error, Result, Shape, Tensor};

    use crate::qwen_drive::backend::{nvtx, ops, transfers, Context, DeviceBuffer};
    use ops::{elementwise, norm, pointwise};

    use crate::qwen_drive::config::QwenDriveConfig;
    use crate::qwen_drive::weights::bf16::VisionDeviceWeights;

    fn upload_u32(ctx: &Context, values: &[u32]) -> Result<DeviceBuffer> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let buffer =
            DeviceBuffer::alloc(bytes.len().max(1), ctx.device_id()).map_err(Error::Cuda)?;
        buffer
            .copy_from_host_on(&bytes, ctx.stream())
            .map_err(Error::Cuda)?;
        Ok(buffer)
    }

    pub(crate) struct PreparedVision {
        offsets: Vec<u32>,
        offsets_dev: DeviceBuffer,
        pos_embeds: Tensor,
        pos_ids_dev: Tensor,
        total_patches: usize,
    }
    pub fn forward(
        config: &QwenDriveConfig,
        weights: &VisionDeviceWeights,
        state: &super::VisionState,
        ctx: &Context,
        pixel_values: &Tensor,
        grid_thw: &[[u32; 3]],
    ) -> Result<Tensor> {
        let prepared = prepare(config, weights, state, ctx, pixel_values, grid_thw)?;
        forward_device(config, weights, ctx, pixel_values, &prepared)
    }
    /// Run the vision tower over the concatenated per-image patch stream.
    /// `pixel_values` is `[patches, 3 * temporal * patch * patch]` BF16 on device;
    /// `grid_thw` holds one `[T, H, W]` entry per image.
    pub(crate) fn prepare(
        config: &QwenDriveConfig,
        weights: &VisionDeviceWeights,
        state: &super::VisionState,
        ctx: &Context,
        pixel_values: &Tensor,
        grid_thw: &[[u32; 3]],
    ) -> Result<PreparedVision> {
        let vc = &config.vision;
        let merge = vc.spatial_merge_size;

        let dims = pixel_values.shape().dims();
        let patch_vec = vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size;
        if grid_thw.is_empty() || dims.len() != 2 || dims[1] != patch_vec {
            return Err(Error::Other(format!(
                "qwen_drive vision: pixel_values must be [patches, {patch_vec}], got {dims:?}"
            )));
        }
        let total_patches = dims[0];
        let mut offsets = vec![0u32];
        for grid in grid_thw {
            let (t, h, w) = (grid[0] as usize, grid[1] as usize, grid[2] as usize);
            if t == 0 || h == 0 || w == 0 || h % merge != 0 || w % merge != 0 {
                return Err(Error::Other(format!(
                    "qwen_drive vision: invalid grid [{t}, {h}, {w}] for merge {merge}"
                )));
            }
            let patches = t * h * w;
            offsets.push(offsets[offsets.len() - 1] + patches as u32);
        }
        if offsets[offsets.len() - 1] as usize != total_patches {
            return Err(Error::Other(format!(
                "qwen_drive vision: grids cover {} patches but pixel_values has {total_patches}",
                offsets[offsets.len() - 1]
            )));
        }
        let offsets_dev = upload_u32(ctx, &offsets)?;
        let pos_embeds = compute_pos_embeds(config, weights, state, ctx, grid_thw)?;
        let pos_ids = compute_vision_pos_ids(grid_thw, merge);
        let pos_ids_dev = upload_u32(ctx, &pos_ids)?
            .as_tensor(Shape::new(vec![total_patches, 2]), DType::I32)
            .map_err(Error::Cuda)?;
        Ok(PreparedVision {
            offsets,
            offsets_dev,
            pos_embeds,
            pos_ids_dev,
            total_patches,
        })
    }
    pub(crate) fn forward_device(
        config: &QwenDriveConfig,
        weights: &VisionDeviceWeights,
        ctx: &Context,
        pixel_values: &Tensor,
        prepared: &PreparedVision,
    ) -> Result<Tensor> {
        let vc = &config.vision;
        let hidden = vc.hidden_size;
        let heads = vc.num_heads;
        let head_dim = vc.head_dim();
        let merge = vc.spatial_merge_size;
        let eps = 1e-6f32;
        let total_patches = prepared.total_patches;
        let offsets = &prepared.offsets;
        let offsets_dev = &prepared.offsets_dev;
        let pos_ids_dev = &prepared.pos_ids_dev;
        let _vision = nvtx::range("qwen_drive/vision/blocks");
        // Patch embedding: [N, patch_vec] @ [patch_vec, hidden] + bias.
        let mut x = plain_gemm(ctx, pixel_values, &weights.patch_w)?;
        x = add_bias(ctx, &x, &weights.patch_b)?;
        super::dump_attention_probe(ctx, 100, &[("patch_embed", &x)])?;

        // Bilinear-interpolated learned position embeddings (host canonicalization).
        let positioned = ctx.allocate_output(x.shape().clone(), x.dtype())?;
        elementwise::add(ctx, &x, &prepared.pos_embeds, &positioned)?;
        x = positioned;
        super::dump_attention_probe(ctx, 101, &[("positioned", &x)])?;

        let mut normalized = None;
        // 2D rope position ids in the merge-block-major patch order.
        for (block_idx, block) in weights.blocks.iter().enumerate() {
            let _block = nvtx::range(&format!("qwen_drive/vision/block/{block_idx}"));

            let normed = match normalized.take() {
                Some(value) => value,
                None => {
                    let output = ctx.allocate_output(x.shape().clone(), x.dtype())?;
                    norm::norm(
                        ctx,
                        norm::NormArgs::layer(&x, &block.norm1_w, &block.norm1_b, &output, eps),
                    )?;
                    output
                }
            };
            if block_idx == 0 {
                super::dump_attention_probe(ctx, 102, &[("block0_norm1", &normed)])?;
            }

            // nn.Linear adds bias before its final BF16 rounding.
            let qkv = biased_gemm(ctx, &normed, &block.qkv_w, &block.qkv_b)?;
            if block_idx == 0 {
                super::dump_attention_probe(ctx, 103, &[("block0_qkv", &qkv)])?;
            }

            let shape = Shape::new(vec![total_patches, heads, head_dim]);
            let mut query = ctx.allocate_output(shape.clone(), DType::BF16)?;
            let mut key = ctx.allocate_output(shape.clone(), DType::BF16)?;
            let mut value = ctx.allocate_output(shape.clone(), DType::BF16)?;
            ops::split_qkv_axial_rope(
                ctx,
                ops::AxialRopeArgs {
                    qkv: &qkv,
                    bias: None,
                    positions: pos_ids_dev,
                    query: &mut query,
                    key: &mut key,
                    value: &mut value,
                    theta: 10000.0,
                    numerics: ops::AxialRopeNumerics::Flexible,
                },
            )?;
            if block_idx == 0 {
                super::dump_attention_probe(
                    ctx,
                    104,
                    &[
                        ("block0_query", &query),
                        ("block0_key", &key),
                        ("block0_value", &value),
                    ],
                )?;
            }
            let mut attn = ctx.allocate_output(shape, DType::BF16)?;
            ops::segmented_attention(
                ctx,
                ops::SegmentedAttentionArgs::new(
                    &query,
                    &key,
                    &value,
                    &mut attn,
                    offsets_dev,
                    offsets,
                ),
            )?;
            if block_idx == 0 {
                super::dump_attention_probe(ctx, 105, &[("block0_attention", &attn)])?;
            }
            let attn = attn.reshape(vec![total_patches, hidden])?;
            let proj = biased_gemm(ctx, &attn, &block.proj_w, &block.proj_b)?;
            if block_idx == 0 {
                super::dump_attention_probe(ctx, 106, &[("block0_proj", &proj)])?;
            }

            let residual = ctx.allocate_output(proj.shape().clone(), DType::BF16)?;
            let normalized_output = ctx.allocate_output(proj.shape().clone(), DType::BF16)?;
            norm::fused_add_norm(
                ctx,
                norm::FusedAddNormArgs {
                    input: &proj,
                    bias: None,
                    residual: &x,
                    gate: None,
                    hidden: &residual,
                    normalized: Some(&normalized_output),
                    kind: norm::NormKind::Layer,
                    affine: norm::Affine::Weight {
                        weight: &block.norm2_w,
                        bias: Some(&block.norm2_b),
                        offset: false,
                    },
                    quantized: None,
                    numerics: norm::NormNumerics::Flexible,
                    bias_order: norm::BiasOrder::SingleRound,
                    eps,
                },
            )?;
            if block_idx == 0 {
                super::dump_attention_probe(
                    ctx,
                    107,
                    &[
                        ("block0_attn_residual", &residual),
                        ("block0_norm2", &normalized_output),
                    ],
                )?;
            }
            x = residual;
            let normed = normalized_output;

            let h = if ctx.caps().sm == 110 {
                let h = biased_gelu_gemm(ctx, &normed, &block.fc1_w, &block.fc1_b)?;

                h
            } else {
                let h = biased_gemm(ctx, &normed, &block.fc1_w, &block.fc1_b)?;

                activation(ctx, &h, ops::ElementwiseActivation::GeluTanh)?
            };
            if block_idx == 0 {
                super::dump_attention_probe(ctx, 108, &[("block0_fc1_gelu", &h)])?;
            }
            let h2 = biased_gemm(ctx, &h, &block.fc2_w, &block.fc2_b)?;
            if block_idx == 0 {
                super::dump_attention_probe(ctx, 109, &[("block0_fc2", &h2)])?;
            }

            let (next_w, next_b) = weights
                .blocks
                .get(block_idx + 1)
                .map(|next| (&next.norm1_w, &next.norm1_b))
                .unwrap_or((&weights.merger_norm_w, &weights.merger_norm_b));
            let residual = ctx.allocate_output(h2.shape().clone(), DType::BF16)?;
            let normalized_output = ctx.allocate_output(h2.shape().clone(), DType::BF16)?;
            norm::fused_add_norm(
                ctx,
                norm::FusedAddNormArgs {
                    input: &h2,
                    bias: None,
                    residual: &x,
                    gate: None,
                    hidden: &residual,
                    normalized: Some(&normalized_output),
                    kind: norm::NormKind::Layer,
                    affine: norm::Affine::Weight {
                        weight: next_w,
                        bias: Some(next_b),
                        offset: false,
                    },
                    quantized: None,
                    numerics: norm::NormNumerics::Flexible,
                    bias_order: norm::BiasOrder::SingleRound,
                    eps,
                },
            )?;
            if block_idx == 0 {
                super::dump_attention_probe(
                    ctx,
                    110,
                    &[
                        ("block0_output", &residual),
                        ("block0_next_norm", &normalized_output),
                    ],
                )?;
            }
            x = residual;
            normalized = Some(normalized_output);
        }

        // Merger: LayerNorm(1024) -> merge 4 rows -> fc1 -> exact erf GELU -> fc2.
        let normed = match normalized {
            Some(value) => value,
            None => {
                let output = ctx.allocate_output(x.shape().clone(), x.dtype())?;
                norm::norm(
                    ctx,
                    norm::NormArgs::layer(
                        &x,
                        &weights.merger_norm_w,
                        &weights.merger_norm_b,
                        &output,
                        eps,
                    ),
                )?;
                output
            }
        };
        super::dump_attention_probe(ctx, 111, &[("merger_normed", &normed)])?;
        // Merging rows is a reshape and nothing else: the merger takes `merge*merge`
        // consecutive rows as one row of `cols * merge * merge`, which is the same
        // contiguous elements in the same order. On a GPU tensor `reshape` only
        // rewrites the metadata, so this replaces a kernel launch and a full copy
        // of the tower's output with no work at all.
        let (rows, cols) = {
            let dims = normed.shape().dims();
            (dims[0], dims[1])
        };
        let factor = merge * merge;
        if rows % factor != 0 {
            return Err(Error::Other(format!(
                "qwen_drive vision merger: {rows} rows do not divide by {factor}"
            )));
        }
        let merged = normed.reshape(vec![rows / factor, cols * factor])?;
        let h = biased_gemm(ctx, &merged, &weights.merger_fc1_w, &weights.merger_fc1_b)?;
        super::dump_attention_probe(ctx, 112, &[("merger_fc1", &h)])?;
        let h = pointwise::gelu_exact(ctx, &h)?;
        super::dump_attention_probe(ctx, 113, &[("merger_gelu", &h)])?;
        let primary = biased_gemm(ctx, &h, &weights.merger_fc2_w, &weights.merger_fc2_b)?;
        super::dump_attention_probe(ctx, 114, &[("vision_output", &primary)])?;
        Ok(primary)
    }

    /// Bilinear-interpolate the learned 48x48 position table to each image's
    /// patch grid and permute to the merge-block-major layout. Copied with
    /// provenance from qwen3vl's vision tower (HF `fast_pos_embed_interpolate` +
    /// the spatial-merge shuffle). The runner retains a bounded grid cache.
    fn compute_pos_embeds(
        config: &QwenDriveConfig,
        weights: &VisionDeviceWeights,
        state: &super::VisionState,
        ctx: &Context,
        grid_thw: &[[u32; 3]],
    ) -> Result<Tensor> {
        {
            if let Ok(cache) = state.pos_embed_cache.lock() {
                if let Some((_, tensor)) = cache.iter().find(|(key, _)| key.as_slice() == grid_thw)
                {
                    let hit = tensor.clone();

                    return Ok(hit);
                }
            }
        }
        let vc = &config.vision;
        let hidden = vc.hidden_size;
        let merge = vc.spatial_merge_size;
        let grid_side = (vc.num_position_embeddings as f64).sqrt().round() as usize;
        // The table is a checkpoint constant, so it is read back once per model
        // rather than once per request.
        if state.pos_table_host.get().is_none() {
            let values = transfers::to_cpu(&weights.pos_embed)?
                .to_f32_vec()
                .map_err(|e| Error::Other(format!("qwen_drive vision pos_embed table: {e}")))?;
            let _ = state.pos_table_host.set(values);
        }
        let table = state
            .pos_table_host
            .get()
            .expect("pos_embed table is installed")
            .as_slice();
        if table.len() != grid_side * grid_side * hidden {
            return Err(Error::Other(
                "qwen_drive vision: pos_embed table shape mismatch".into(),
            ));
        }
        let total: usize = grid_thw
            .iter()
            .map(|grid| grid[0] as usize * grid[1] as usize * grid[2] as usize)
            .sum();
        let mut out = vec![0.0f32; total * hidden];
        let mut dst_token = 0usize;
        for grid in grid_thw {
            let (t, h, w) = (grid[0] as usize, grid[1] as usize, grid[2] as usize);
            let merged_h = h / merge;
            let merged_w = w / merge;
            for _ti in 0..t {
                for mh in 0..merged_h {
                    for mw in 0..merged_w {
                        for ih in 0..merge {
                            for iw in 0..merge {
                                let hi = mh * merge + ih;
                                let wi = mw * merge + iw;
                                let hf = hi as f32 * (grid_side - 1) as f32 / (h - 1).max(1) as f32;
                                let h0 = hf.floor() as usize;
                                let h1 = (h0 + 1).min(grid_side - 1);
                                let dh = hf - h0 as f32;
                                let wf = wi as f32 * (grid_side - 1) as f32 / (w - 1).max(1) as f32;
                                let w0 = wf.floor() as usize;
                                let w1 = (w0 + 1).min(grid_side - 1);
                                let dw = wf - w0 as f32;
                                let dst = dst_token * hidden;
                                for c in 0..hidden {
                                    let v00 = table[(h0 * grid_side + w0) * hidden + c];
                                    let v01 = table[(h0 * grid_side + w1) * hidden + c];
                                    let v10 = table[(h1 * grid_side + w0) * hidden + c];
                                    let v11 = table[(h1 * grid_side + w1) * hidden + c];
                                    out[dst + c] = (1.0 - dh) * (1.0 - dw) * v00
                                        + (1.0 - dh) * dw * v01
                                        + dh * (1.0 - dw) * v10
                                        + dh * dw * v11;
                                }
                                dst_token += 1;
                            }
                        }
                    }
                }
            }
        }
        let rounded: Vec<half::bf16> = out.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let tensor = Tensor::from_bf16(vec![total, hidden], &rounded)?;
        let uploaded = transfers::to_cuda(&tensor, ctx.device_id());
        {
            if let (Ok(value), Ok(mut cache)) = (uploaded.as_ref(), state.pos_embed_cache.lock()) {
                // A rig presents a handful of grids; keep the cache small rather
                // than letting an unexpected stream of shapes grow it without end.
                const MAX_GRIDS: usize = 4;
                if cache.len() >= MAX_GRIDS {
                    cache.remove(0);
                }
                cache.push((grid_thw.to_vec(), value.clone()));
            }
        }

        uploaded
    }

    /// Vision 2D-RoPE position ids `(h, w)` per patch in the merge-block-major
    /// layout (copied with provenance from qwen3vl's `compute_vision_pos_ids`).
    fn compute_vision_pos_ids(grid_thw: &[[u32; 3]], merge: usize) -> Vec<u32> {
        let mut ids = Vec::new();
        for grid in grid_thw {
            let (t, h, w) = (grid[0] as usize, grid[1] as usize, grid[2] as usize);
            let merged_h = h / merge;
            let merged_w = w / merge;
            for _ti in 0..t {
                for mh in 0..merged_h {
                    for mw in 0..merged_w {
                        for ih in 0..merge {
                            for iw in 0..merge {
                                ids.push((mh * merge + ih) as u32);
                                ids.push((mw * merge + iw) as u32);
                            }
                        }
                    }
                }
            }
        }
        ids
    }
}
pub(crate) mod expert {
    use super::{activation, biased_gemm, embedding_lookup, plain_gemm, FIXED_SCENE_TOKENS};
    use apxinf_core::{DType, Error, Result, Shape, Tensor};

    use crate::qwen_drive::backend::{nvtx, ops, transfers, Context, DeviceBuffer};
    use ops::{attention, elementwise, embedding, gemm, norm, pointwise, preprocess, quantization};

    use crate::qwen_drive::config::{PlanningExpertConfig, QwenDriveConfig};
    use crate::qwen_drive::inputs::ExpertConditioning;
    use crate::qwen_drive::weights::bf16::{DeviceMlp, ExpertDeviceWeights};

    // The expert has only one token per waypoint, so bounded opt-in diagnostics
    // can retain every row instead of sampling the much larger VLM sequence.

    /// bf16 rounding of one f32 value, returned as f32 (the value a bf16 tensor
    /// would hold). Mirrors the scaffold's semantic-rounding helper.
    fn bf16_round(value: f32) -> f32 {
        half::bf16::from_f32(value).to_f32()
    }

    fn upload_u32(ctx: &Context, values: &[u32]) -> Result<DeviceBuffer> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let buffer =
            DeviceBuffer::alloc(bytes.len().max(1), ctx.device_id()).map_err(Error::Cuda)?;
        buffer
            .copy_from_host_on(&bytes, ctx.stream())
            .map_err(Error::Cuda)?;
        Ok(buffer)
    }

    fn device_tensor(ctx: &Context, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let elements: usize = shape.iter().product();
        let bytes = elements
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| Error::Other("qwen_drive expert: tensor size overflow".into()))?;
        let buffer = ops::scratch_buffer(ctx, bytes.max(1))?;
        buffer
            .as_tensor(Shape::new(shape.to_vec()), dtype)
            .map_err(Error::Cuda)
    }

    fn bf16_tensor(ctx: &Context, values: &[f32], shape: Vec<usize>) -> Result<Tensor> {
        let rounded: Vec<half::bf16> = values.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let tensor = Tensor::from_bf16(shape, &rounded)?;
        transfers::to_cuda(&tensor, ctx.device_id())
    }

    /// One `[cols]` column view of a `[1, N * cols]` row tensor.
    fn row_col_slice(tensor: &Tensor, col: usize, cols: usize) -> Result<Tensor> {
        let buffer = DeviceBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
        let view = buffer
            .view(
                col * DType::BF16.size_in_bytes(),
                cols * DType::BF16.size_in_bytes(),
            )
            .map_err(Error::Cuda)?;
        view.as_tensor(Shape::new(vec![cols]), DType::BF16)
            .map_err(Error::Cuda)
    }

    fn mlp(ctx: &Context, mlp: &DeviceMlp, x: &Tensor) -> Result<Tensor> {
        let rows = x.shape().dims()[0];
        let h = if mlp.checkpoint_layout {
            if rows != 1 {
                return Err(Error::Other("checkpoint-layout MLP expects one row".into()));
            }
            let activation = x.reshape(vec![x.shape().dims()[1]])?;
            let output = device_tensor(ctx, &[mlp.fc1_w.shape().dims()[0]], DType::BF16)?;
            gemm::gemv_bias(
                ctx,
                gemm::GemvBiasArgs {
                    weight: &mlp.fc1_w,
                    activation: &activation,
                    bias: &mlp.fc1_b,
                    output: &output,
                },
            )?;
            output.reshape(vec![1, mlp.fc1_w.shape().dims()[0]])?
        } else {
            biased_gemm(ctx, x, &mlp.fc1_w, &mlp.fc1_b)?
        };
        let h = activation(ctx, &h, ops::ElementwiseActivation::Silu)?;
        if mlp.checkpoint_layout {
            let activation = h.reshape(vec![h.shape().dims()[1]])?;
            let output = device_tensor(ctx, &[mlp.fc2_w.shape().dims()[0]], DType::BF16)?;
            gemm::gemv_bias(
                ctx,
                gemm::GemvBiasArgs {
                    weight: &mlp.fc2_w,
                    activation: &activation,
                    bias: &mlp.fc2_b,
                    output: &output,
                },
            )?;
            output.reshape(vec![1, mlp.fc2_w.shape().dims()[0]])
        } else {
            biased_gemm(ctx, &h, &mlp.fc2_w, &mlp.fc2_b)
        }
    }

    fn one_hot(classes: usize, index: i64) -> Vec<f32> {
        let mut out = vec![0.0f32; classes];
        if index >= 0 && (index as usize) < classes {
            out[index as usize] = 1.0;
        }
        out
    }

    /// Waypoint rope tables (scaffold semantics): positions `anchor + 1 ..= anchor
    /// + length` cast to bf16, multiplied with the bf16-rounded inverse-frequency
    /// table, merged section-wise, cos/sin rounded to bf16. Returns `(cos, sin)`,
    /// each `[length, rotary_dim]` in f32 (bf16-rounded values).
    fn waypoint_rope_tables(
        config: &PlanningExpertConfig,
        anchor: i64,
        length: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let rotary_dim = config.rotary_dim();
        let pairs = rotary_dim / 2;
        let theta = config.rope_theta;
        let mut inv_freq = Vec::with_capacity(pairs);
        for i in 0..pairs {
            let exponent = (2 * i) as f32 / rotary_dim as f32;
            inv_freq.push(bf16_round(1.0 / theta.powf(exponent)));
        }
        let mut angles = vec![[0.0f32; 3].map(|_| vec![0.0f32; pairs]); length];
        let mut cos = vec![0.0f32; length * rotary_dim];
        let mut sin = vec![0.0f32; length * rotary_dim];
        for l in 0..length {
            let position = bf16_round((anchor + 1 + l as i64) as f32);
            for p in 0..pairs {
                let angle = bf16_round(position * inv_freq[p]);
                for section in &mut angles[l] {
                    section[p] = angle;
                }
            }
            let mut merged = angles[l][0].clone();
            let mut offset = 1usize;
            for (section_index, section_length) in config.mrope_section.iter().enumerate().skip(1) {
                let mut p = offset;
                let mut taken = 0usize;
                while p < pairs && taken < *section_length {
                    merged[p] = angles[l][section_index][p];
                    taken += 1;
                    p += 3;
                }
                offset += 1;
            }
            for p in 0..pairs {
                cos[l * rotary_dim + p] = bf16_round(merged[p].cos());
                cos[l * rotary_dim + pairs + p] = cos[l * rotary_dim + p];
                sin[l * rotary_dim + p] = bf16_round(merged[p].sin());
                sin[l * rotary_dim + pairs + p] = sin[l * rotary_dim + p];
            }
        }
        Ok((cos, sin))
    }

    /// Inputs for one expert planning call. `scene` holds one `(K, V)` pair per
    /// expert KV source (VLM full-attention layers, post-rotary, bf16
    /// `[capacity + planner_len, kv_heads, head_dim]` on device).
    pub struct ExpertPlan<'a> {
        pub scene: &'a [(Tensor, Tensor)],
        pub scene_len: usize,
        pub anchor: i64,
        pub cond: &'a ExpertConditioning,
        pub noise: &'a Tensor,
        pub num_steps: usize,
    }

    struct JointKv {
        key: Tensor,
        value: Tensor,
        split_key: Option<Tensor>,
        split_value: Option<Tensor>,
        key_suffix: Tensor,
        value_suffix: Tensor,
    }

    // Request-local values, regenerated inside prepare_device on every graph
    // replay. They depend on time/nav/ego, never on the evolving waypoints.
    struct BatchedModulation {
        time_conditions: Vec<Tensor>,
        layers: Vec<Tensor>, // Each is [steps, 6 * hidden_size].
    }

    fn bf16_row(tensor: &Tensor, index: usize) -> Result<Tensor> {
        let dims = tensor.shape().dims();
        if tensor.dtype() != DType::BF16 || dims.len() != 2 || dims[1] == 0 || index >= dims[0] {
            return Err(Error::Other(
                "qwen_drive expert: invalid BF16 row view".into(),
            ));
        }
        let bytes = dims[1]
            .checked_mul(DType::BF16.size_in_bytes())
            .ok_or_else(|| Error::Other("qwen_drive expert: row size overflow".into()))?;
        let offset = index
            .checked_mul(bytes)
            .ok_or_else(|| Error::Other("qwen_drive expert: row offset overflow".into()))?;
        DeviceBuffer::from_tensor(tensor)
            .map_err(Error::Cuda)?
            .view(offset, bytes)
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![1, dims[1]]), DType::BF16)
            .map_err(Error::Cuda)
    }

    fn prepare_batched_modulation(
        ctx: &Context,
        weights: &ExpertDeviceWeights,
        time_embeddings: &Tensor,
        nav_out: &Tensor,
        ego_out: &Tensor,
        hidden_size: usize,
        steps: usize,
    ) -> Result<BatchedModulation> {
        i32::try_from(steps)
            .map_err(|_| Error::Other("qwen_drive expert: step count overflow".into()))?;
        let row_bytes = hidden_size
            .checked_mul(DType::BF16.size_in_bytes())
            .ok_or_else(|| Error::Other("qwen_drive expert: condition size overflow".into()))?;
        let bytes = steps
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::Other("qwen_drive expert: condition batch overflow".into()))?;
        let time_shape = time_embeddings.shape().dims();
        if steps == 0 || hidden_size == 0 || time_shape.len() != 2 || time_shape[0] != steps {
            return Err(Error::Other(
                "qwen_drive expert: invalid condition batch shape".into(),
            ));
        }
        let conditions_buffer = ops::scratch_buffer(ctx, bytes)?;
        let conditions = conditions_buffer
            .as_tensor(Shape::new(vec![steps, hidden_size]), DType::BF16)
            .map_err(Error::Cuda)?;
        let mut time_conditions = Vec::with_capacity(steps);
        for index in 0..steps {
            let time_embedding = bf16_row(time_embeddings, index)?;
            // Preserve every existing MLP, add and SiLU BF16 boundary. Only
            // the following modulation projections are batched over steps.
            let time_condition = mlp(ctx, &weights.time_mlp, &time_embedding)?;
            let condition = ctx.allocate_output(time_condition.shape().clone(), DType::BF16)?;
            elementwise::add(ctx, &time_condition, nav_out, &condition)?;
            let combined = ctx.allocate_output(condition.shape().clone(), DType::BF16)?;
            elementwise::add(ctx, &condition, ego_out, &combined)?;
            let condition = combined;
            let condition_silu = activation(ctx, &condition, ops::ElementwiseActivation::Silu)?;
            if condition_silu.dtype() != DType::BF16
                || condition_silu.shape().dims() != [1, hidden_size]
            {
                return Err(Error::Other(
                    "qwen_drive expert: condition row shape mismatch".into(),
                ));
            }
            let source = DeviceBuffer::from_tensor(&condition_silu).map_err(Error::Cuda)?;
            conditions_buffer
                .view(index * row_bytes, row_bytes)
                .map_err(Error::Cuda)?
                .copy_from_device_async(&source, row_bytes, ctx.stream())
                .map_err(Error::Cuda)?;
            time_conditions.push(time_condition);
        }
        let modulation_width = hidden_size
            .checked_mul(6)
            .ok_or_else(|| Error::Other("qwen_drive expert: modulation width overflow".into()))?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            if layer.modulation_w.shape().dims() != [modulation_width, hidden_size]
                || layer.modulation_b.shape().dims() != [modulation_width]
            {
                return Err(Error::Other(
                    "qwen_drive expert: modulation weight shape mismatch".into(),
                ));
            }
            let mut projected = device_tensor(ctx, &[steps, modulation_width], DType::BF16)?;
            let mut projection =
                gemm::GemmArgs::new(&conditions, &layer.modulation_w, &mut projected);
            projection.weight_layout = gemm::GemmWeightLayout::OutputMajor;
            gemm::gemm_bias(
                ctx,
                gemm::GemmBiasArgs {
                    gemm: projection,
                    bias: &layer.modulation_b,
                },
            )?;
            layers.push(projected);
        }
        Ok(BatchedModulation {
            time_conditions,
            layers,
        })
    }

    pub(crate) struct ExpertState {
        // One joint cache per scene source. Layers sharing a source execute on
        // the same stream and overwrite only the trajectory suffix.
        joint_kv: Vec<JointKv>,
        pose_q: Tensor,
        velocity_q: Tensor,
        acceleration_q: Tensor,
        wp_idx: Tensor,
        cos_t: Tensor,
        sin_t: Tensor,
        waypoints: Tensor,
        batched_modulation: BatchedModulation,
        step_f64: f64,
    }
    pub(crate) struct PreparedInputs {
        history_t: Tensor,
        velocity_t: Tensor,
        acceleration_t: Tensor,
        ego_t: Tensor,
        nav_t: Tensor,
        ids_dev: DeviceBuffer,
        cos_t: Tensor,
        sin_t: Tensor,
        times: Tensor,
    }
    pub(crate) fn prepare_inputs(
        config: &QwenDriveConfig,
        ctx: &Context,
        input: &ExpertPlan<'_>,
    ) -> Result<PreparedInputs> {
        let ec = &config.expert;
        let length = config.num_future_points;
        let rotary_dim = ec.rotary_dim();
        let steps = input.num_steps.max(1);
        // Conditioning (request lifetime).
        let nav = one_hot(ec.nav_command_classes, input.cond.nav_command);
        let mut history_in = input.cond.history.clone();
        history_in.extend_from_slice(&nav);
        let history_t = bf16_tensor(ctx, &history_in, vec![1, history_in.len()])?;
        let velocity_t = bf16_tensor(
            ctx,
            &input.cond.history_velocity,
            vec![1, input.cond.history_velocity.len()],
        )?;
        let acceleration_t = bf16_tensor(
            ctx,
            &input.cond.history_acceleration,
            vec![1, input.cond.history_acceleration.len()],
        )?;
        let ego_t = bf16_tensor(
            ctx,
            &input.cond.ego_status,
            vec![1, input.cond.ego_status.len()],
        )?;
        let nav_t = bf16_tensor(ctx, &nav, vec![1, nav.len()])?;
        let ids: Vec<u32> = (0..length as u32).collect();
        let ids_dev = upload_u32(ctx, &ids)?;

        let (cos, sin) = waypoint_rope_tables(ec, input.anchor, length)?;
        let cos_t = bf16_tensor(ctx, &cos, vec![length, rotary_dim])?;
        let sin_t = bf16_tensor(ctx, &sin, vec![length, rotary_dim])?;

        let step_f64 = 1.0f64 / steps as f64;
        let times: Vec<f32> = (0..steps).map(|i| (i as f64 * step_f64) as f32).collect();
        let times = transfers::to_cuda(&Tensor::from_f32(vec![steps], &times)?, ctx.device_id())?;
        Ok(PreparedInputs {
            history_t,
            velocity_t,
            acceleration_t,
            ego_t,
            nav_t,
            ids_dev,
            cos_t,
            sin_t,
            times,
        })
    }
    impl PreparedInputs {
        pub(crate) fn update_conditioning(
            &self,
            config: &QwenDriveConfig,
            cond: &ExpertConditioning,
        ) -> Result<()> {
            cond.validate(config)?;
            let nav = one_hot(config.expert.nav_command_classes, cond.nav_command);
            let mut history = cond.history.clone();
            history.extend_from_slice(&nav);
            for (values, destination) in [
                (&history, &self.history_t),
                (&cond.history_velocity, &self.velocity_t),
                (&cond.history_acceleration, &self.acceleration_t),
                (&cond.ego_status, &self.ego_t),
                (&nav, &self.nav_t),
            ] {
                let values: Vec<half::bf16> =
                    values.iter().map(|&x| half::bf16::from_f32(x)).collect();
                transfers::copy_cpu_to_cuda(
                    &Tensor::from_bf16(destination.shape().dims().to_vec(), &values)?,
                    destination,
                )?;
            }
            Ok(())
        }
    }
    pub(crate) fn prepare(
        config: &QwenDriveConfig,
        weights: &ExpertDeviceWeights,
        ctx: &Context,
        input: &ExpertPlan<'_>,
    ) -> Result<ExpertState> {
        let prepared = prepare_inputs(config, ctx, input)?;
        prepare_device(config, weights, ctx, input, &prepared)
    }
    pub(crate) fn prepare_device(
        config: &QwenDriveConfig,
        weights: &ExpertDeviceWeights,
        ctx: &Context,
        input: &ExpertPlan,
        prepared: &PreparedInputs,
    ) -> Result<ExpertState> {
        let ec = &config.expert;
        let length = config.num_future_points;
        let point_dim = config.trajectory_point_dim;
        let steps = input.num_steps.max(1);
        if input.scene.len() != ec.num_kv_sources() {
            return Err(Error::Other(format!(
                "qwen_drive expert: {} scene caches, expected {}",
                input.scene.len(),
                ec.num_kv_sources()
            )));
        }
        if input.noise.numel() != length * point_dim {
            return Err(Error::Other(format!(
                "qwen_drive expert: noise has {} values, expected {}",
                input.noise.numel(),
                length * point_dim
            )));
        }
        input.cond.validate(config)?;

        // Backbone and planner share one allocation. The prefix was written by
        // language prefill; expert QKV writes only its reserved suffix.
        let mut joint_kv = Vec::with_capacity(input.scene.len());
        let row_bytes = ec.n_kv_heads * ec.head_dim * DType::BF16.size_in_bytes();
        let split_geometry = (3383..=FIXED_SCENE_TOKENS).contains(&input.scene_len)
            && length == 50
            && ec.n_kv_heads == 4
            && ec.head_dim == 256;
        for (scene_k, scene_v) in input.scene {
            let views = |scene: &Tensor| -> Result<(Tensor, Tensor)> {
                let buffer = DeviceBuffer::from_tensor(scene).map_err(Error::Cuda)?;
                let key = buffer
                    .view(0, (input.scene_len + length) * row_bytes)
                    .map_err(Error::Cuda)?
                    .as_tensor(
                        Shape::new(vec![input.scene_len + length, ec.n_kv_heads, ec.head_dim]),
                        DType::BF16,
                    )
                    .map_err(Error::Cuda)?;
                let suffix = buffer
                    .view(input.scene_len * row_bytes, length * row_bytes)
                    .map_err(Error::Cuda)?
                    .as_tensor(
                        Shape::new(vec![length, ec.n_kv_heads, ec.head_dim]),
                        DType::BF16,
                    )
                    .map_err(Error::Cuda)?;
                Ok((key, suffix))
            };
            let (key, key_suffix) = views(scene_k)?;
            let (value, value_suffix) = views(scene_v)?;
            // Split attention sees a fixed 3438-row allocation. Its masks
            // exclude rows beyond the real prompt and action suffix.
            let split_views = if split_geometry {
                let k = DeviceBuffer::from_tensor(scene_k).map_err(Error::Cuda)?;
                let v = DeviceBuffer::from_tensor(scene_v).map_err(Error::Cuda)?;
                let physical_rows = (FIXED_SCENE_TOKENS + length + 1) / 2 * 2;
                let physical_bytes = physical_rows * row_bytes;
                let used_bytes = (input.scene_len + length) * row_bytes;
                let tail_bytes = physical_bytes - used_bytes;
                if k.len() >= physical_bytes && v.len() >= physical_bytes {
                    // This write belongs to every request's captured graph. A
                    // prior request may have dirtied the reserved tail row.
                    k.view(used_bytes, tail_bytes)
                        .map_err(Error::Cuda)?
                        .memset_async(0, tail_bytes, ctx.stream())
                        .map_err(Error::Cuda)?;
                    v.view(used_bytes, tail_bytes)
                        .map_err(Error::Cuda)?
                        .memset_async(0, tail_bytes, ctx.stream())
                        .map_err(Error::Cuda)?;
                    let shape = Shape::new(vec![physical_rows, ec.n_kv_heads, ec.head_dim]);
                    (
                        Some(
                            k.view(0, physical_bytes)
                                .map_err(Error::Cuda)?
                                .as_tensor(shape.clone(), DType::BF16)
                                .map_err(Error::Cuda)?,
                        ),
                        Some(
                            v.view(0, physical_bytes)
                                .map_err(Error::Cuda)?
                                .as_tensor(shape, DType::BF16)
                                .map_err(Error::Cuda)?,
                        ),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            joint_kv.push(JointKv {
                key,
                value,
                split_key: split_views.0,
                split_value: split_views.1,
                key_suffix,
                value_suffix,
            });
        }

        let history_t = &prepared.history_t;
        let velocity_t = &prepared.velocity_t;
        let acceleration_t = &prepared.acceleration_t;
        let ego_t = &prepared.ego_t;
        let nav_t = &prepared.nav_t;
        let pose_q = mlp(ctx, &weights.history_encoder, &history_t)?;
        let velocity_q = mlp(ctx, &weights.history_velocity_encoder, &velocity_t)?;
        let acceleration_q = mlp(ctx, &weights.history_acceleration_encoder, &acceleration_t)?;
        let nav_out = mlp(ctx, &weights.nav_mlp, &nav_t)?;
        let ego_out = mlp(ctx, &weights.ego_mlp, &ego_t)?;

        let wp_idx = embedding_lookup(ctx, &weights.waypoint_embed, &prepared.ids_dev, length)?;
        let cos_t = prepared.cos_t.clone();
        let sin_t = prepared.sin_t.clone();

        // fp32 solver state on device.
        let waypoints = device_tensor(ctx, &[length, point_dim], DType::F32)?;
        let src = DeviceBuffer::from_tensor(input.noise).map_err(Error::Cuda)?;
        DeviceBuffer::from_tensor(&waypoints)
            .map_err(Error::Cuda)?
            .copy_from_device_async(&src, length * point_dim * 4, ctx.stream())
            .map_err(Error::Cuda)?;

        let step_f64 = 1.0f64 / steps as f64;
        let times = &prepared.times;
        let decay = ((10000.0f64).ln() / ((ec.time_embed_dim / 2).max(2) - 1) as f64) as f32;
        let time_embeddings =
            embedding::sinusoidal(ctx, &times, ec.time_embed_dim, ec.time_embed_scale, decay)?;
        let batched_modulation = prepare_batched_modulation(
            ctx,
            weights,
            &time_embeddings,
            &nav_out,
            &ego_out,
            ec.hidden_size,
            steps,
        )?;
        Ok(ExpertState {
            joint_kv,
            pose_q,
            velocity_q,
            acceleration_q,
            wp_idx,
            cos_t,
            sin_t,
            waypoints,
            batched_modulation,
            step_f64,
        })
    }
    pub(crate) fn step(
        config: &QwenDriveConfig,
        weights: &ExpertDeviceWeights,
        ctx: &Context,
        input: &ExpertPlan,
        state: &ExpertState,
        index: usize,
    ) -> Result<()> {
        let _step = nvtx::range(&format!("qwen_drive/planner/step/{index}"));
        let ec = &config.expert;
        let hidden_size = ec.hidden_size;
        let length = config.num_future_points;
        let point_dim = config.trajectory_point_dim;
        let heads = ec.n_heads;
        let head_dim = ec.head_dim;
        let eps = ec.rms_norm_eps;
        let pose_q = &state.pose_q;
        let velocity_q = &state.velocity_q;
        let acceleration_q = &state.acceleration_q;
        let wp_idx = &state.wp_idx;
        let cos_t = &state.cos_t;
        let sin_t = &state.sin_t;
        let waypoints = &state.waypoints;
        let step_f64 = state.step_f64;

        let t_f64 = index as f64 * step_f64;
        let time_condition = state
            .batched_modulation
            .time_conditions
            .get(index)
            .ok_or_else(|| {
                Error::Other("qwen_drive expert: modulation step index out of range".into())
            })?;

        let wp_bf16 = device_tensor(ctx, &[length, point_dim], DType::BF16)?;
        quantization::cast(ctx, &waypoints, &wp_bf16)?;
        let traj = biased_gemm(
            ctx,
            &wp_bf16,
            &weights.trajectory_proj_w,
            &weights.trajectory_proj_b,
        )?;
        let fourier_feat = preprocess::fourier_features(
            ctx,
            &wp_bf16,
            &weights.fourier_freqs,
            point_dim,
            ec.fourier_num_features,
        )?;
        let fourier = mlp(ctx, &weights.fourier, &fourier_feat)?;

        // broadcast bits: time(2), pose(3), velocity(5), acceleration(6).
        let fused = preprocess::concat7_cols(
            ctx,
            [
                &traj,
                &fourier,
                &time_condition,
                &pose_q,
                &wp_idx,
                &velocity_q,
                &acceleration_q,
            ],
            (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6),
        )?;
        let mut hidden = mlp(ctx, &weights.query_fusion, &fused)?;

        let modulations = state
            .batched_modulation
            .layers
            .iter()
            .map(|layer| bf16_row(layer, index))
            .collect::<Result<Vec<_>>>()?;
        let mut normalized = None;
        for (layer_index, layer) in weights.layers.iter().enumerate() {
            let _block = nvtx::range(&format!("qwen_drive/planner/block/{layer_index}"));
            let joint = &state.joint_kv[layer_index / ec.layers_per_kv];
            let modulation = &modulations[layer_index];
            let shift_attn = row_col_slice(&modulation, 0, hidden_size)?;
            let scale_attn = row_col_slice(&modulation, hidden_size, hidden_size)?;
            let gate_attn = row_col_slice(&modulation, 2 * hidden_size, hidden_size)?;
            let shift_ffn = row_col_slice(&modulation, 3 * hidden_size, hidden_size)?;
            let scale_ffn = row_col_slice(&modulation, 4 * hidden_size, hidden_size)?;
            let gate_ffn = row_col_slice(&modulation, 5 * hidden_size, hidden_size)?;

            let x = match normalized.take() {
                Some(value) => value,
                None => {
                    let output = ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
                    norm::norm(
                        ctx,
                        norm::NormArgs {
                            input: &hidden,
                            output: Some(&output),
                            kind: norm::NormKind::Rms,
                            affine: norm::Affine::WeightedAdaptive {
                                weight: &layer.input_norm,
                                scale: &scale_attn,
                                shift: &shift_attn,
                            },
                            quantized: None,
                            numerics: norm::NormNumerics::Flexible,
                            eps,
                        },
                    )?;
                    output
                }
            };
            let qkv = plain_gemm(ctx, &x, &layer.qkv_w)?;

            let q_out = device_tensor(ctx, &[length, heads, head_dim], DType::BF16)?;
            let gate_out = device_tensor(ctx, &[length, heads, head_dim], DType::BF16)?;
            apxinf_cuda_new::ops::rope::split_grouped_qkv(
                ctx,
                apxinf_cuda_new::ops::rope::GroupedQkvRopeArgs {
                    projection: &qkv,
                    query_norm: &layer.q_norm,
                    key_norm: &layer.k_norm,
                    cos: &cos_t,
                    sin: &sin_t,
                    query: &q_out,
                    gate: &gate_out,
                    key: &joint.key_suffix,
                    value: &joint.value_suffix,
                    eps,
                },
            )?;
            let attn = match (&joint.split_key, &joint.split_value) {
                (Some(k), Some(v)) => {
                    super::noncausal_kv_gqa_l3(ctx, &q_out, k, v, input.scene_len + length)?
                }
                _ => super::noncausal_kv_gqa_l3(
                    ctx,
                    &q_out,
                    &joint.key,
                    &joint.value,
                    input.scene_len + length,
                )?,
            };

            attention::apply_output_gate(
                ctx,
                attention::OutputGateArgs::new(&attn, &gate_out)
                    .with_numerics(attention::OutputGateNumerics::RoundedSigmoid),
            )?;
            let attn = attn.reshape(vec![length, heads * head_dim])?;
            let proj = plain_gemm(ctx, &attn, &layer.o_w)?;

            let next_hidden = ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
            let x2 = ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
            norm::fused_add_norm(
                ctx,
                norm::FusedAddNormArgs {
                    input: &proj,
                    bias: None,
                    residual: &hidden,
                    gate: Some(norm::ResidualGate::UnitOffset(&gate_attn)),
                    hidden: &next_hidden,
                    normalized: Some(&x2),
                    kind: norm::NormKind::Rms,
                    affine: norm::Affine::WeightedAdaptive {
                        weight: &layer.post_norm,
                        scale: &scale_ffn,
                        shift: &shift_ffn,
                    },
                    quantized: None,
                    numerics: norm::NormNumerics::Flexible,
                    bias_order: norm::BiasOrder::SingleRound,
                    eps,
                },
            )?;
            hidden = next_hidden;
            let gu = plain_gemm(ctx, &x2, &layer.gate_up_w)?;
            let act = pointwise::swiglu(ctx, &gu, pointwise::SwiGluRounding::RoundedToInput)?;
            let down = plain_gemm(ctx, &act, &layer.down_w)?;

            if let Some(next) = weights.layers.get(layer_index + 1) {
                let next_shift = row_col_slice(&modulations[layer_index + 1], 0, hidden_size)?;
                let next_scale =
                    row_col_slice(&modulations[layer_index + 1], hidden_size, hidden_size)?;
                let next_hidden = ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
                let next_normalized =
                    ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
                norm::fused_add_norm(
                    ctx,
                    norm::FusedAddNormArgs {
                        input: &down,
                        bias: None,
                        residual: &hidden,
                        gate: Some(norm::ResidualGate::UnitOffset(&gate_ffn)),
                        hidden: &next_hidden,
                        normalized: Some(&next_normalized),
                        kind: norm::NormKind::Rms,
                        affine: norm::Affine::WeightedAdaptive {
                            weight: &next.input_norm,
                            scale: &next_scale,
                            shift: &next_shift,
                        },
                        quantized: None,
                        numerics: norm::NormNumerics::Flexible,
                        bias_order: norm::BiasOrder::SingleRound,
                        eps,
                    },
                )?;
                hidden = next_hidden;
                normalized = Some(next_normalized);
            } else {
                let next_hidden = ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
                norm::residual_add(
                    ctx,
                    norm::ResidualAddArgs {
                        input: &down,
                        bias: None,
                        residual: &hidden,
                        gate: Some(norm::ResidualGate::UnitOffset(&gate_ffn)),
                        hidden: &next_hidden,
                        bias_order: norm::BiasOrder::SingleRound,
                    },
                )?;
                hidden = next_hidden;
            }
        }

        let final_normed = ctx.allocate_output(hidden.shape().clone(), hidden.dtype())?;
        norm::norm(
            ctx,
            norm::NormArgs::rms(&hidden, &weights.final_norm, &final_normed, eps),
        )?;

        let endpoint = biased_gemm(ctx, &final_normed, &weights.out_proj_w, &weights.out_proj_b)?;
        let endpoint_f32 = device_tensor(ctx, &[length, point_dim], DType::F32)?;

        quantization::cast(ctx, &endpoint, &endpoint_f32)?;
        let remaining = (1.0f64 - t_f64).max(config.min_one_minus_t as f64) as f32;
        preprocess::flow_update(ctx, &waypoints, &endpoint_f32, remaining, step_f64 as f32)?;

        Ok(())
    }
    pub(crate) fn output(state: ExpertState) -> Tensor {
        state.waypoints
    }
}

pub(crate) struct DirectInputs {
    pub pixels: Tensor,
    pub rgb: Option<RawRgbInput>,
    pub tokens: DeviceBuffer,
    pub noise: Tensor,
    rows: DeviceBuffer,
    cos: Tensor,
    sin: Tensor,
    vision: vision::PreparedVision,
    visual_output: Tensor,
    expert: expert::PreparedInputs,
    conditioning_shape: ExpertConditioning,
    scene: Vec<(Tensor, Tensor)>,
    token_count: usize,
    prompt_len: usize,
    anchor: i64,
    steps: usize,
}

/// Stable captured input addresses and frame geometry for resized RGB mode.
pub(crate) struct RawRgbInput {
    pub bytes: DeviceBuffer,
    pub lut: DeviceBuffer,
    pub frames: Vec<ops::preprocess::RgbRectFrame>,
    pub resize: Option<ops::pillow_bicubic::PillowBicubicRgbPlan>,
}

fn tensor(ctx: &Context, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::Other("qwen_drive direct input size overflow".into()))?;
    DeviceBuffer::alloc(bytes, ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape.to_vec()), dtype)
        .map_err(Error::Cuda)
}
fn copy(ctx: &Context, dst: &Tensor, src: &Tensor) -> Result<()> {
    DeviceBuffer::from_tensor(dst)
        .map_err(Error::Cuda)?
        .copy_from_device_async(
            &DeviceBuffer::from_tensor(src).map_err(Error::Cuda)?,
            src.numel() * src.dtype().size_in_bytes(),
            ctx.stream(),
        )
        .map_err(Error::Cuda)
}
impl DirectInputs {
    pub(crate) fn new(
        b: &BackboneBf16,
        p: &PlannerBf16,
        state: &mut BackboneState,
        vision_state: &VisionState,
        token_ids: &[u32],
        prompt_len: usize,
        pixels: &Tensor,
        grids: &[[u32; 3]],
        cond: ExpertConditioning,
        steps: usize,
    ) -> Result<Self> {
        let ctx = b.ctx();
        let positions = b.rope_index(token_ids, grids)?;
        let last = positions
            .get(prompt_len - 1)
            .ok_or_else(|| Error::Other("qwen_drive empty prompt".into()))?;
        let anchor = *last.iter().max().unwrap() as i64;
        let (cos, sin) = b.mrope_tables(&positions)?;
        let mut ordinal = 0;
        let rows: Vec<u32> = token_ids
            .iter()
            .map(|&id| {
                if id == b.config.image_token_id {
                    let row = ordinal;
                    ordinal += 1;
                    row
                } else {
                    u32::MAX
                }
            })
            .collect();
        let merged_rows: usize = grids
            .iter()
            .map(|g| g.iter().map(|&x| x as usize).product::<usize>())
            .sum::<usize>()
            / b.config.vision.spatial_merge_size.pow(2);
        if ordinal as usize != merged_rows {
            return Err(Error::Other(
                "qwen_drive image token / vision row mismatch".into(),
            ));
        }
        let scene = b.scene_caches(state)?;
        let noise = tensor(
            ctx,
            &[b.config.num_future_points, b.config.trajectory_point_dim],
            DType::F32,
        )?;
        let plan = expert::ExpertPlan {
            scene: &scene,
            scene_len: prompt_len,
            anchor,
            cond: &cond,
            noise: &noise,
            num_steps: steps,
        };
        let expert = expert::prepare_inputs(&p.config, ctx, &plan)?;
        let vision = vision::prepare(
            &b.config,
            &b.weights.vision,
            vision_state,
            ctx,
            pixels,
            grids,
        )?;
        Ok(Self {
            pixels: tensor(ctx, pixels.shape().dims(), pixels.dtype())?,
            rgb: None,
            tokens: upload_u32(ctx, token_ids)?,
            noise,
            rows: upload_u32(ctx, &rows)?,
            cos,
            sin,
            vision,
            visual_output: tensor(ctx, &[merged_rows, b.config.text.hidden_size], DType::BF16)?,
            expert,
            conditioning_shape: cond,
            scene,
            token_count: token_ids.len(),
            prompt_len,
            anchor,
            steps,
        })
    }
    pub(crate) fn update_conditioning(
        &self,
        config: &crate::qwen_drive::config::QwenDriveConfig,
        cond: &ExpertConditioning,
    ) -> Result<()> {
        self.expert.update_conditioning(config, cond)
    }
    pub(crate) fn forward(
        &self,
        b: &BackboneBf16,
        p: &PlannerBf16,
        state: &mut BackboneState,
        execution: &mut dyn DirectExecution,
    ) -> Result<Tensor> {
        let ctx = b.ctx();
        // Reset is part of the captured graph, so every replay starts a new request.
        b.reset_state(state)?;
        execution.run(&mut || {
            let _stage = nvtx::range("qwen_drive/vision");
            let pixels = if let Some(rgb) = &self.rgb {
                if let Some(resize) = &rgb.resize {
                    resize.run(ctx)?;
                }
                let rgb_buffer = rgb
                    .resize
                    .as_ref()
                    .map(|resize| resize.final_rgb())
                    .unwrap_or(&rgb.bytes);
                ops::preprocess::preprocess(
                    ctx,
                    ops::preprocess::PreprocessArgs {
                        images: rgb_buffer,
                        patches: &self.pixels,
                        lookup_table: Some(&rgb.lut),
                        spec: ops::preprocess::PreprocessSpec {
                            layout: ops::preprocess::ImageLayout::Nhwc,
                            geometry: ops::preprocess::PatchGeometry::RectangularFrames {
                                frames: &rgb.frames,
                                patch_size: 16,
                                temporal_patch_size: 2,
                                merge_size: 2,
                            },
                            normalization: ops::preprocess::PatchNormalization::LookupTable,
                        },
                    },
                )?;
                self.pixels.clone()
            } else {
                b.upload_pixels(&self.pixels)?
            };
            let features =
                vision::forward_device(&b.config, &b.weights.vision, ctx, &pixels, &self.vision)?;
            copy(ctx, &self.visual_output, &features)?;
            Ok(self.visual_output.clone())
        })?;
        execution.run(&mut || {
            let _stage = nvtx::range("qwen_drive/language");
            let text_embed =
                embedding_lookup(ctx, &b.weights.embed_tokens, &self.tokens, self.token_count)?;
            let embedded =
                ops::elementwise::replace_rows(ctx, &text_embed, &self.visual_output, &self.rows)?;
            dump_attention_probe(
                ctx,
                0,
                &[
                    ("text_embed", &text_embed),
                    ("vision", &self.visual_output),
                    ("joined_hidden", &embedded),
                ],
            )?;
            b.run_text_device(state, embedded, self.token_count, &self.cos, &self.sin)?;
            // Language-to-planner handoff is the persistent shared KV prefix.
            Ok(self.visual_output.clone())
        })?;
        execution.run(&mut || {
            let _stage = nvtx::range("qwen_drive/planner");
            let plan = expert::ExpertPlan {
                scene: &self.scene,
                scene_len: self.prompt_len,
                anchor: self.anchor,
                cond: &self.conditioning_shape,
                noise: &self.noise,
                num_steps: self.steps,
            };
            let flow = expert::prepare_device(&p.config, &p.weights, ctx, &plan, &self.expert)?;
            for step in 0..self.steps {
                p.step(&plan, &flow, step)?;
            }
            Ok(p.output(flow))
        })
    }
}
