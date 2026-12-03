use std::collections::HashMap;

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::{CudaBuffer, CudaContext, ops, transfers};
use half::bf16;

use super::decoder::view_rows;

pub(super) struct MimiConv {
    stem: CausalConv,
    blocks: Vec<ConvBlock>,
    output: CausalConv,
    downsample: CausalConv,
}

struct ConvBlock {
    narrow: CausalConv,
    expand: CausalConv,
    downsample: CausalConv,
}

struct CausalConv {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    replicate: bool,
}

impl MimiConv {
    pub(super) fn load(ctx: &CudaContext, checkpoint: &HashMap<String, Tensor>) -> Result<Self> {
        let conv = |key: &str, channels: [usize; 2], width, stride, replicate| {
            let [input, output] = channels;
            let weight = weight_bf16(
                ctx,
                checkpoint,
                &format!("{key}.weight"),
                &[output, input, width],
            )?;
            let bias = if replicate {
                None
            } else {
                Some(weight_bf16(
                    ctx,
                    checkpoint,
                    &format!("{key}.bias"),
                    &[output],
                )?)
            };
            Ok::<_, Error>(CausalConv {
                weight,
                bias,
                stride,
                replicate,
            })
        };
        let prefix = "encoder.encoder.layers";
        let mut blocks = Vec::with_capacity(4);
        for (i, stride) in [4, 5, 6, 8].into_iter().enumerate() {
            let width = 64 << i;
            let block = 1 + 3 * i;
            blocks.push(ConvBlock {
                narrow: conv(
                    &format!("{prefix}.{block}.block.1.conv"),
                    [width, width / 2],
                    3,
                    1,
                    false,
                )?,
                expand: conv(
                    &format!("{prefix}.{block}.block.3.conv"),
                    [width / 2, width],
                    1,
                    1,
                    false,
                )?,
                downsample: conv(
                    &format!("{prefix}.{}.conv", block + 2),
                    [width, width * 2],
                    2 * stride,
                    stride,
                    false,
                )?,
            });
        }
        Ok(Self {
            stem: conv(&format!("{prefix}.0.conv"), [1, 64], 7, 1, false)?,
            blocks,
            output: conv(&format!("{prefix}.14.conv"), [1024, 512], 3, 1, false)?,
            downsample: conv("encoder.downsample.conv", [512, 512], 4, 2, true)?,
        })
    }

    pub(super) fn encode(&self, ctx: &CudaContext, waveform: &Tensor) -> Result<Tensor> {
        let &[samples] = waveform.shape().dims() else {
            return Err(Error::Other("Mimi waveform must be a mono vector".into()));
        };
        if samples == 0
            || waveform.dtype() != DType::F32
            || waveform.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(
                "Mimi waveform must be nonempty F32 on the context device".into(),
            ));
        }
        let input = ctx.allocate_output(vec![samples, 1].into(), DType::BF16)?;
        ops::quantization::cast(ctx, &waveform.reshape(vec![samples, 1])?, &input)?;
        let elu = |x: &Tensor| ops::pointwise::elu(ctx, x);
        let mut state = self.stem.run(ctx, &input)?;
        for block in &self.blocks {
            let narrow = block.narrow.run(ctx, &elu(&state)?)?;
            let branch = block.expand.run(ctx, &elu(&narrow)?)?;
            let added = ctx.allocate_output(state.shape().clone(), DType::BF16)?;
            ops::elementwise_add(ctx, &state, &branch, &added)?;
            state = block.downsample.run(ctx, &elu(&added)?)?;
        }
        self.output.run(ctx, &elu(&state)?)
    }

    #[cfg(test)]
    pub(super) fn diagnose_encoder_convs(
        &self,
        ctx: &CudaContext,
        raw: &HashMap<String, Tensor>,
        report: impl Fn(&str, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let load = |key: &str| {
            let tensor = raw
                .get(key)
                .ok_or_else(|| Error::Other(format!("missing Mimi stage {key}")))?;
            transfers::to_cuda_on(ctx, tensor)
        };
        let run = |name: &str, conv: &CausalConv| {
            let input = load(&format!("conv.{name}.input"))?;
            report(&format!("conv.{name}.output"), &conv.run(ctx, &input)?)
        };
        let elu = |x: &Tensor| ops::pointwise::elu(ctx, x);
        run("stem", &self.stem)?;
        let mut state = load("conv.stem.output")?;
        for (i, block) in self.blocks.iter().enumerate() {
            let narrow = format!("conv.{i}.narrow");
            let expand = format!("conv.{i}.expand");
            let downsample = format!("conv.{i}.downsample");
            run(&format!("{i}.narrow"), &block.narrow)?;
            run(&format!("{i}.expand"), &block.expand)?;
            run(&format!("{i}.downsample"), &block.downsample)?;
            report(&format!("{narrow}.input@elu"), &elu(&state)?)?;
            let reduced = load(&format!("{narrow}.output"))?;
            report(&format!("{expand}.input@elu"), &elu(&reduced)?)?;
            let expanded = load(&format!("{expand}.output"))?;
            let added = ctx.allocate_output(state.shape().clone(), DType::BF16)?;
            ops::elementwise_add(ctx, &state, &expanded, &added)?;
            report(&format!("{downsample}.input@add_elu"), &elu(&added)?)?;
            let input = load(&format!("{expand}.input"))?;
            report(
                &format!("{expand}.output@gemm_bias"),
                &block.expand.diagnose_pointwise_gemm(ctx, &input)?,
            )?;
            state = load(&format!("{downsample}.output"))?;
        }
        report("conv.out.input@elu", &elu(&state)?)?;
        run("out", &self.output)
    }

    pub(super) fn downsample(&self, ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
        self.downsample.run(ctx, input)
    }
}

impl CausalConv {
    #[cfg(test)]
    fn diagnose_pointwise_gemm(&self, ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
        let &[n, k, 1] = self.weight.shape().dims() else {
            return Err(Error::Other("expected a pointwise convolution".into()));
        };
        let bias = self
            .bias
            .as_ref()
            .ok_or_else(|| Error::Other("expected a pointwise bias".into()))?;
        let weight = self.weight.reshape(vec![n, k])?;
        let mut output =
            ctx.allocate_output(vec![input.shape().dims()[0], n].into(), DType::BF16)?;
        let mut gemm = ops::GemmArgs::new(input, &weight, &mut output);
        gemm.weight_layout = ops::GemmWeightLayout::OutputMajor;
        ops::gemm_bias(ctx, ops::GemmBiasArgs { gemm, bias })?;
        Ok(output)
    }

    fn run(&self, ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
        let &[rows, columns] = input.shape().dims() else {
            return Err(Error::Other("Mimi convolution expects a matrix".into()));
        };
        let &[out_columns, _, width] = self.weight.shape().dims() else {
            return Err(Error::Other(
                "Mimi convolution expects rank-three weights".into(),
            ));
        };
        if rows == 0 {
            return Err(Error::Other(
                "Mimi convolution expects at least one row".into(),
            ));
        }
        let out_rows = rows.div_ceil(self.stride);
        let left = width - self.stride;
        let right = (self.stride - rows % self.stride) % self.stride;
        let padded_rows = rows
            .checked_add(left + right)
            .ok_or_else(|| Error::Other("Mimi convolution length overflow".into()))?;
        let padded = if left + right == 0 {
            input.clone()
        } else {
            let padded = ctx.allocate_output(vec![padded_rows, columns].into(), DType::BF16)?;
            if self.replicate {
                for i in 0..left {
                    copy_row(ctx, input, 0, &padded, i, columns)?;
                }
                for i in 0..right {
                    copy_row(ctx, input, rows - 1, &padded, left + rows + i, columns)?;
                }
            } else {
                let zero = |start, count| -> Result<()> {
                    if count == 0 {
                        return Ok(());
                    }
                    let slice = view_rows(&padded, start, count, columns)?;
                    CudaBuffer::from_tensor(&slice)
                        .map_err(Error::Cuda)?
                        .zero_async(ctx.stream())
                        .map_err(Error::Cuda)
                };
                zero(0, left)?;
                zero(left + rows, right)?;
            }
            transfers::copy_cuda_to_cuda(ctx, input, &view_rows(&padded, left, rows, columns)?)?;
            padded
        };
        let padded = padded.reshape(vec![1, padded_rows, columns])?;
        let mut out = ctx.allocate_output(vec![1, out_rows, out_columns].into(), DType::BF16)?;
        let mut args =
            ops::Conv1dArgs::new(ops::Conv1dSemantic::Conv1d, &padded, &self.weight, &mut out);
        args.bias = self.bias.as_ref();
        args.stride = self.stride;
        ops::conv1d(ctx, args)?;
        out.reshape(vec![out_rows, out_columns])
    }
}

fn copy_row(
    ctx: &CudaContext,
    source: &Tensor,
    source_row: usize,
    dest: &Tensor,
    dest_row: usize,
    columns: usize,
) -> Result<()> {
    transfers::copy_cuda_to_cuda(
        ctx,
        &view_rows(source, source_row, 1, columns)?,
        &view_rows(dest, dest_row, 1, columns)?,
    )
}

pub(super) fn weight_bf16(
    ctx: &CudaContext,
    checkpoint: &HashMap<String, Tensor>,
    key: &str,
    dims: &[usize],
) -> Result<Tensor> {
    let tensor = checkpoint
        .get(key)
        .ok_or_else(|| Error::Other(format!("missing Mimi weight {key}")))?;
    if tensor.shape().dims() != dims || tensor.dtype() != DType::F32 {
        return Err(Error::Other(format!(
            "invalid Mimi weight {key}: expected F32 {dims:?}"
        )));
    }
    let data: Vec<_> = tensor
        .as_f32()?
        .iter()
        .copied()
        .map(bf16::from_f32)
        .collect();
    transfers::to_cuda_on(ctx, &Tensor::from_bf16(tensor.shape().clone(), &data)?)
}
