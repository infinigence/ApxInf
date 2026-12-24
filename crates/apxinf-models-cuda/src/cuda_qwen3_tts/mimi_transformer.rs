use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::{CudaContext, ops, transfers};
use half::bf16;

use super::mimi_conv::weight_bf16;

const HIDDEN: usize = 512;
const INNER: usize = 2048;
const HEADS: usize = 8;
const HEAD_DIM: usize = HIDDEN / HEADS;
const LAYERS: usize = 8;
const MAX_POSITIONS: usize = 8000;

pub(super) struct MimiTransformer(Vec<Layer>);

pub(super) struct MimiRotaryGeometry {
    cos: Tensor,
    signed_sin: Tensor,
    swapped_halves: Tensor,
}

impl MimiRotaryGeometry {
    pub(super) fn new(ctx: &CudaContext, rows: usize) -> Result<Self> {
        if rows == 0 || rows > MAX_POSITIONS {
            return Err(Error::Other(
                "invalid Mimi Transformer sequence length".into(),
            ));
        }
        let half = HEAD_DIM / 2;
        let mut cos = Vec::with_capacity(rows * HIDDEN);
        let mut signed_sin = Vec::with_capacity(rows * HIDDEN);
        let frequencies: Vec<_> = (0..half)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / HEAD_DIM as f32))
            .collect();
        for row in 0..rows {
            let (s, c): (Vec<_>, Vec<_>) = frequencies
                .iter()
                .map(|&f| (row as f32 * f).sin_cos())
                .unzip();
            for _ in 0..HEADS {
                for &v in c.iter().chain(&c) {
                    cos.push(bf16::from_f32(v));
                }
                signed_sin.extend(s.iter().map(|&v| bf16::from_f32(-v)));
                signed_sin.extend(s.iter().map(|&v| bf16::from_f32(v)));
            }
        }
        let swaps: Vec<_> = (0..(2 * rows * HEADS) as i32).map(|i| i ^ 1).collect();
        Ok(Self {
            cos: transfers::to_cuda_on(ctx, &Tensor::from_bf16(vec![rows, HIDDEN], &cos)?)?,
            signed_sin: transfers::to_cuda_on(
                ctx,
                &Tensor::from_bf16(vec![rows, HIDDEN], &signed_sin)?,
            )?,
            swapped_halves: transfers::to_cuda_on(
                ctx,
                &Tensor::from_i32(vec![swaps.len()], &swaps)?,
            )?,
        })
    }

    fn apply(&self, ctx: &CudaContext, input: Tensor, rows: usize) -> Result<Tensor> {
        let half_shape = [rows * HEADS * 2, HEAD_DIM / 2];
        let swapped = ctx.allocate_output(half_shape.to_vec().into(), DType::BF16)?;
        ops::embedding_gather(
            ctx,
            &input.reshape(half_shape.to_vec())?,
            &self.swapped_halves,
            &swapped,
        )?;
        let alloc = || ctx.allocate_output(vec![rows, HIDDEN].into(), DType::BF16);
        let direct = alloc()?;
        let cross = alloc()?;
        let output = alloc()?;
        ops::elementwise_mul(ctx, &input, &self.cos, &direct)?;
        ops::elementwise_mul(
            ctx,
            &swapped.reshape(vec![rows, HIDDEN])?,
            &self.signed_sin,
            &cross,
        )?;
        ops::elementwise_add(ctx, &direct, &cross, &output)?;
        output.reshape(vec![rows, HEADS, HEAD_DIM])
    }
}

struct Layer {
    norm_attention: [Tensor; 2],
    norm_mlp: [Tensor; 2],
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    up: Tensor,
    down: Tensor,
    scale_attention: Tensor,
    scale_mlp: Tensor,
}

impl MimiTransformer {
    pub(super) fn load(ctx: &CudaContext, raw: &HashMap<String, Tensor>) -> Result<Self> {
        let layers = (0..LAYERS)
            .map(|i| {
                let prefix = format!("encoder.encoder_transformer.layers.{i}");
                let vec =
                    |suffix: &str| weight_bf16(ctx, raw, &format!("{prefix}.{suffix}"), &[HIDDEN]);
                let mat = |suffix: &str, input, output| {
                    linear_weight(
                        ctx,
                        raw,
                        &format!("{prefix}.{suffix}.weight"),
                        input,
                        output,
                    )
                };
                Ok(Layer {
                    norm_attention: [vec("input_layernorm.weight")?, vec("input_layernorm.bias")?],
                    norm_mlp: [
                        vec("post_attention_layernorm.weight")?,
                        vec("post_attention_layernorm.bias")?,
                    ],
                    q: mat("self_attn.q_proj", HIDDEN, HIDDEN)?,
                    k: mat("self_attn.k_proj", HIDDEN, HIDDEN)?,
                    v: mat("self_attn.v_proj", HIDDEN, HIDDEN)?,
                    out: mat("self_attn.o_proj", HIDDEN, HIDDEN)?,
                    up: mat("mlp.fc1", HIDDEN, INNER)?,
                    down: mat("mlp.fc2", INNER, HIDDEN)?,
                    scale_attention: vec("self_attn_layer_scale.scale")?,
                    scale_mlp: vec("mlp_layer_scale.scale")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self(layers))
    }

    pub(super) fn run(
        &self,
        ctx: &CudaContext,
        mut state: Tensor,
        rotation: &MimiRotaryGeometry,
    ) -> Result<Tensor> {
        let &[rows, HIDDEN] = state.shape().dims() else {
            return Err(Error::Other("invalid Mimi Transformer input shape".into()));
        };
        if rotation.cos.shape().dims() != [rows, HIDDEN] {
            return Err(Error::Other(
                "Mimi position geometry does not match waveform".into(),
            ));
        }
        let head_shape = || vec![rows, HEADS, HEAD_DIM];
        for layer in &self.0 {
            let normed = norm(ctx, &state, &layer.norm_attention)?;
            let q = rotation.apply(ctx, linear(ctx, &normed, &layer.q)?, rows)?;
            let k = rotation.apply(ctx, linear(ctx, &normed, &layer.k)?, rows)?;
            let v = linear(ctx, &normed, &layer.v)?.reshape(head_shape())?;
            let attended = ctx.allocate_output(head_shape().into(), DType::BF16)?;
            // The official SDPA encoder uses the full causal mask, not the Flash-only window.
            ops::window_attention(ctx, &q, &k, &v, &attended, rows, 0.125)?;
            let attention = linear(ctx, &attended.reshape(vec![rows, HIDDEN])?, &layer.out)?;
            let state1 = residual(ctx, &state, &attention, &layer.scale_attention)?;
            let mlp = linear(ctx, &norm(ctx, &state1, &layer.norm_mlp)?, &layer.up)?;
            let mlp = linear(ctx, &ops::pointwise::gelu_exact(ctx, &mlp)?, &layer.down)?;
            state = residual(ctx, &state1, &mlp, &layer.scale_mlp)?;
        }
        Ok(state)
    }

    #[cfg(test)]
    pub(super) fn diagnose_layer0(
        &self,
        ctx: &CudaContext,
        rotation: &MimiRotaryGeometry,
        raw: &HashMap<String, Tensor>,
        report: impl Fn(&str, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let load = |name: &str| {
            let tensor = raw
                .get(name)
                .ok_or_else(|| Error::Other(format!("missing Mimi stage {name}")))?;
            transfers::to_cuda_on(ctx, tensor)
        };
        let layer = &self.0[0];
        for (name, weights) in [
            ("input_norm", &layer.norm_attention),
            ("post_norm", &layer.norm_mlp),
        ] {
            let input = load(&format!("layer0.{name}.input"))?;
            let output = norm(ctx, &input, weights)?;
            report(&format!("layer0.{name}.output"), &output)?;
        }
        for (name, weight) in [
            ("q", &layer.q),
            ("k", &layer.k),
            ("v", &layer.v),
            ("o", &layer.out),
            ("fc1", &layer.up),
            ("fc2", &layer.down),
        ] {
            let input = load(&format!("layer0.{name}.input"))?;
            let output = linear(ctx, &input, weight)?;
            report(&format!("layer0.{name}.output"), &output)?;
        }
        let q = load("layer0.q.output")?;
        let rows = q.shape().dims()[0];
        let q = rotation.apply(ctx, q, rows)?;
        let k = rotation.apply(ctx, load("layer0.k.output")?, rows)?;
        let shape = vec![rows, HEADS, HEAD_DIM];
        let v = load("layer0.v.output")?.reshape(shape.clone())?;
        let output = ctx.allocate_output(shape.into(), DType::BF16)?;
        ops::window_attention(ctx, &q, &k, &v, &output, rows, 0.125)?;
        report("layer0.o.input", &output.reshape(vec![rows, HIDDEN])?)?;
        if raw.contains_key("layer0.sdpa.q") {
            report("layer0.sdpa.q@native-rope", &q)?;
            report("layer0.sdpa.k@native-rope", &k)?;
            report("layer0.sdpa.v@projection", &v)?;
            let q = load("layer0.sdpa.q")?;
            let k = load("layer0.sdpa.k")?;
            let v = load("layer0.sdpa.v")?;
            ops::window_attention(ctx, &q, &k, &v, &output, rows, 0.125)?;
            report(
                "layer0.sdpa.output@window",
                &output.reshape(vec![rows, HIDDEN])?,
            )?;
            let shape = vec![1, rows, HEADS, HEAD_DIM];
            let q = q.reshape(shape.clone())?;
            let k = k.reshape(shape.clone())?;
            let v = v.reshape(shape.clone())?;
            let mut output = output.reshape(shape)?;
            let mut args = ops::AttentionArgs::new(&q, &k, &v, &mut output).causal();
            args.policy.online_tune = false;
            args.policy.cache_dir = Some(String::new());
            ops::attention(ctx, args)?;
            report(
                "layer0.sdpa.output@dense",
                &output.reshape(vec![rows, HIDDEN])?,
            )?;
        }
        let input = load("layer0.fc1.output")?;
        report(
            "layer0.fc2.input",
            &ops::pointwise::gelu_exact(ctx, &input)?,
        )
    }
}

fn norm(ctx: &CudaContext, input: &Tensor, [weight, bias]: &[Tensor; 2]) -> Result<Tensor> {
    let output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    ops::norm(
        ctx,
        ops::NormArgs::layer(input, weight, bias, &output, 1e-5),
    )?;
    Ok(output)
}

fn residual(ctx: &CudaContext, old: &Tensor, update: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let scaled = ctx.allocate_output(old.shape().clone(), DType::BF16)?;
    let output = ctx.allocate_output(old.shape().clone(), DType::BF16)?;
    ops::channel_scale(ctx, update, scale, &scaled)?;
    ops::elementwise_add(ctx, old, &scaled, &output)?;
    Ok(output)
}

pub(super) fn linear(ctx: &CudaContext, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let rows = input.shape().dims()[0];
    let cols = weight.shape().dims()[1];
    let mut output = ctx.allocate_output(vec![rows, cols].into(), DType::BF16)?;
    ops::gemm(ctx, ops::GemmArgs::new(input, weight, &mut output))?;
    Ok(output)
}

pub(super) fn linear_weight(
    ctx: &CudaContext,
    raw: &HashMap<String, Tensor>,
    key: &str,
    input: usize,
    output: usize,
) -> Result<Tensor> {
    let tensor = raw
        .get(key)
        .ok_or_else(|| Error::Other(format!("missing Mimi weight {key}")))?;
    if tensor.dtype() != DType::F32
        || (tensor.shape().dims() != [output, input] && tensor.shape().dims() != [output, input, 1])
    {
        return Err(Error::Other(format!("invalid Mimi linear weight {key}")));
    }
    let source = tensor.as_f32()?;
    let data: Vec<_> = (0..input)
        .flat_map(|i| (0..output).map(move |o| bf16::from_f32(source[o * input + i])))
        .collect();
    transfers::to_cuda_on(ctx, &Tensor::from_bf16(vec![input, output], &data)?)
}
