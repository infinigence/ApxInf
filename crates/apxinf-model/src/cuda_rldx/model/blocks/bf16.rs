use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::bf16;
use ops::elementwise::{
    concat_columns, contiguous_rows, gather_rows_prepared, prepare_row_indices,
    scatter_rows_prepared, PreparedRowIndices,
};
use std::collections::HashMap;

pub struct Bf16Blocks<'a> {
    pub context: &'a CudaContext,
    pub weights: &'a HashMap<String, Tensor>,
}

impl Bf16Blocks<'_> {
    pub fn qwen_rms(&self, input: &Tensor, ones: &Tensor) -> Result<Tensor> {
        let weight = if input.dtype() == DType::F32 {
            self.cast(ones, DType::F32)?
        } else {
            ones.clone()
        };
        let output = self.output(input.shape().dims().to_vec(), input.dtype())?;
        let mut args = ops::NormArgs::rms(input, &weight, &output, 1e-6);
        if input.dtype() == DType::BF16 {
            args.numerics = ops::NormNumerics::StagedBf16;
        }
        ops::norm::norm(self.context, args)?;
        Ok(output)
    }
    pub fn projection(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let dims = weight.shape().dims();
        let rows = input.numel() / dims[1];
        let input = input.reshape(vec![rows, dims[1]])?;
        let mut output = self.output(vec![rows, dims[0]], DType::BF16)?;
        let mut args = ops::GemmArgs::new(&input, weight, &mut output);
        args.weight_layout = ops::GemmWeightLayout::OutputMajor;
        args.policy.online_tune = false;
        ops::gemm(self.context, args)?;
        Ok(output)
    }
    pub fn weight(&self, name: &str) -> Result<&Tensor> {
        self.weights
            .get(name)
            .ok_or_else(|| Error::Other(format!("RLDX missing weight {name}")))
    }

    pub fn output(&self, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
        self.context.allocate_output(Shape::new(shape), dtype)
    }

    pub fn linear(&self, input: &Tensor, prefix: &str) -> Result<Tensor> {
        let weight = self.weight(&format!("{prefix}.weight"))?;
        let dims = weight.shape().dims();
        let rows = input.numel() / dims[1];
        let input = input.reshape(vec![rows, dims[1]])?;
        let input = if input.dtype() == DType::F32 {
            self.cast(&input, DType::BF16)?
        } else {
            input
        };
        let mut output = self.output(vec![rows, dims[0]], DType::BF16)?;
        let mut args = ops::gemm::GemmArgs::new(&input, weight, &mut output);
        args.weight_layout = ops::gemm::GemmWeightLayout::OutputMajor;
        args.policy.online_tune = false;
        match self.weights.get(&format!("{prefix}.bias")) {
            Some(bias) => {
                ops::gemm::gemm_bias(self.context, ops::gemm::GemmBiasArgs { gemm: args, bias })?
            }
            None => ops::gemm::gemm(self.context, args)?,
        };
        Ok(output)
    }

    pub fn category_linear(&self, input: &Tensor, prefix: &str) -> Result<Tensor> {
        let weight = self.weight(&format!("{prefix}.W"))?;
        let dims = weight.shape().dims();
        let rows = input.numel() / dims[0];
        let input = input.reshape(vec![rows, dims[0]])?;
        let input = if input.dtype() == DType::F32 {
            self.cast(&input, DType::BF16)?
        } else {
            input
        };
        let mut output = self.output(vec![rows, dims[1]], DType::BF16)?;
        let mut args = ops::gemm::GemmArgs::new(&input, weight, &mut output);
        args.policy.online_tune = false;
        ops::gemm::gemm(self.context, args)?;
        self.bias(&output, self.weight(&format!("{prefix}.b"))?)
    }

    pub fn bias(&self, input: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let mut output = self.output(input.shape().dims().to_vec(), input.dtype())?;
        let mut args =
            ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, input, &mut output);
        args.bias = Some(bias);
        ops::pointwise(self.context, args)?;
        Ok(output)
    }

    pub fn activation(
        &self,
        input: &Tensor,
        activation: ops::PointwiseActivation,
    ) -> Result<Tensor> {
        let mut output = self.output(input.shape().dims().to_vec(), input.dtype())?;
        let mut args =
            ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, input, &mut output);
        args.activation = activation;
        ops::pointwise(self.context, args)?;
        Ok(output)
    }

    pub fn add(&self, first: &Tensor, second: &Tensor) -> Result<Tensor> {
        let first_cast;
        let second_cast;
        let (first, second) = if first.dtype() != second.dtype() {
            first_cast = if first.dtype() != DType::F32 {
                self.cast(first, DType::F32)?
            } else {
                first.clone()
            };
            second_cast = if second.dtype() != DType::F32 {
                self.cast(second, DType::F32)?
            } else {
                second.clone()
            };
            (&first_cast, &second_cast)
        } else {
            (first, second)
        };
        let output = self.output(first.shape().dims().to_vec(), first.dtype())?;
        ops::elementwise::add(self.context, first, second, &output)?;
        Ok(output)
    }

    pub fn mul(&self, first: &Tensor, second: &Tensor) -> Result<Tensor> {
        let output = self.output(first.shape().dims().to_vec(), first.dtype())?;
        ops::elementwise::mul(self.context, first, second, &output)?;
        Ok(output)
    }

    pub fn scale(&self, input: &Tensor, factor: f32) -> Result<Tensor> {
        let output = self.output(input.shape().dims().to_vec(), input.dtype())?;
        ops::elementwise::scale(self.context, input, &output, factor)?;
        Ok(output)
    }

    pub fn cast(&self, input: &Tensor, dtype: DType) -> Result<Tensor> {
        let output = self.output(input.shape().dims().to_vec(), dtype)?;
        ops::quantization::cast(self.context, input, &output)?;
        Ok(output)
    }

    pub fn norm(&self, input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let input_cast;
        let input = if bias.is_some() && input.dtype() != DType::F32 {
            input_cast = self.cast(input, DType::F32)?;
            &input_cast
        } else {
            input
        };
        let converted_weight;
        let converted_bias;
        let (weight, bias) = if input.dtype() == DType::F32 {
            converted_weight = self.cast(weight, DType::F32)?;
            converted_bias = bias.map(|value| self.cast(value, DType::F32)).transpose()?;
            (&converted_weight, converted_bias.as_ref())
        } else {
            (weight, bias)
        };
        let output = self.output(input.shape().dims().to_vec(), input.dtype())?;
        let mut args = match bias {
            Some(bias) => ops::NormArgs::layer(input, weight, bias, &output, 1e-6),
            None => ops::NormArgs::rms(input, weight, &output, 1e-6),
        };
        if input.dtype() == DType::F32 && bias.is_none() {
            args.numerics = ops::NormNumerics::StableDecode;
        }
        if bias.is_some()
            && input
                .shape()
                .dims()
                .last()
                .is_some_and(|columns| columns % 4 == 0)
        {
            args.numerics = ops::NormNumerics::StableLayer;
        }
        ops::norm::norm(self.context, args)?;
        Ok(output)
    }

    pub fn rope_pairs(&self, input: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let input = self.cast(input, DType::F32)?;
        let output = self.output(input.shape().dims().to_vec(), DType::F32)?;
        ops::rope::apply_pair_table(self.context, &input, cos, sin, &output)?;
        self.cast(&output, DType::BF16)
    }

    pub fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        self.mul(&self.activation(gate, ops::PointwiseActivation::Silu)?, up)
    }

    pub fn swish(&self, input: &Tensor) -> Result<Tensor> {
        let output = self.output(input.shape().dims().to_vec(), input.dtype())?;
        apxinf_cuda_new::transfers::copy_cuda_to_cuda(self.context, input, &output)?;
        let rows = input.numel() / 64;
        let gate = input.reshape(vec![rows, 1, 64])?;
        let data = output.reshape(vec![rows, 1, 64])?;
        ops::apply_output_gate(
            self.context,
            ops::OutputGateArgs::new(&data, &gate)
                .with_numerics(ops::OutputGateNumerics::RoundedSigmoid),
        )?;
        Ok(output)
    }

    pub fn euler(&self, action: &Tensor, velocity: &Tensor) -> Result<Tensor> {
        self.add(action, &self.scale(velocity, 0.25)?)
    }
}

pub struct ColumnMaps {
    indices: HashMap<(usize, usize, usize, usize), PreparedRowIndices>,
}

impl ColumnMaps {
    pub fn new(
        context: &CudaContext,
        specifications: &[(usize, usize, usize, usize)],
    ) -> Result<Self> {
        let mut indices = HashMap::new();
        for &(rows, columns, start, width) in specifications {
            if start + width > columns {
                return Err(Error::Other("RLDX invalid column map".into()));
            }
            let values = (0..rows)
                .flat_map(|row| (start..start + width).map(move |column| row * columns + column))
                .collect::<Vec<_>>();
            indices.insert(
                (rows, columns, start, width),
                prepare_row_indices(context, &values, rows * columns)?,
            );
        }
        Ok(Self { indices })
    }

    pub fn columns(
        &self,
        context: &CudaContext,
        input: &Tensor,
        start: usize,
        width: usize,
    ) -> Result<Tensor> {
        let shape = input.shape().dims();
        let key = (shape[0], shape[1], start, width);
        let indices = self
            .indices
            .get(&key)
            .ok_or_else(|| Error::Other(format!("RLDX unprepared column map {key:?}")))?;
        gather_rows_prepared(context, &input.reshape(vec![input.numel(), 1])?, indices)?
            .reshape(vec![shape[0], width])
    }
}

pub struct VisionProfile {
    patch_indices: ops::elementwise::PreparedRowIndices,
    positions: Tensor,
    zero_qkv_bias: Tensor,
    identity_rotation: CudaBuffer,
    permutation: ops::elementwise::PreparedRowIndices,
    inverse_permutation: ops::elementwise::PreparedRowIndices,
    pair_cos: Tensor,
    pair_sin: Tensor,
}

impl VisionProfile {
    pub fn patch_embed(&self, blocks: &Bf16Blocks<'_>, patches: &Tensor) -> Result<Tensor> {
        let input = ops::elementwise::gather_rows_prepared(
            blocks.context,
            &patches.reshape(vec![patches.numel(), 1])?,
            &self.patch_indices,
        )?
        .reshape(vec![6144, 16, 16, 3])?;
        let mut output = blocks.output(vec![3072, 1, 1, 1152], DType::BF16)?;
        let prepared = ops::PreparedConv3d::stable_implicit(
            blocks.context,
            ops::Conv3dArgs {
                input: &input,
                history: None,
                weight: blocks.weight("rldx.patch_projection.weight")?,
                geometry: ops::Unfold3dGeometry {
                    kernel: [2, 16, 16],
                    stride: [2, 16, 16],
                    padding_before: [0; 3],
                    padding_after: [0; 3],
                },
                out: &mut output,
                workspace_limit: 256 * 1024 * 1024,
            },
        )?;
        prepared.enqueue()?;
        let projected = output.reshape(vec![3072, 1152])?;
        blocks.bias(
            &projected,
            blocks.weight("backbone.qwen_model.model.visual.patch_embed.proj.bias")?,
        )
    }

    pub fn add_positions(&self, blocks: &Bf16Blocks<'_>, patches: &Tensor) -> Result<Tensor> {
        blocks.add(patches, &self.positions)
    }
    pub fn new(context: &CudaContext, host_position_weight: &Tensor) -> Result<Self> {
        if host_position_weight.shape().dims() != [2304, 1152] {
            return Err(Error::Other("RLDX vision position table mismatch".into()));
        }
        let source = host_position_weight.as_bf16()?;
        let mut positions = Vec::with_capacity(3072 * 1152);
        let mut rotation_ids = Vec::<u32>::with_capacity(3072 * 2);
        let round = |value: f32| bf16::from_f32(value).to_f32();
        for _image in 0..12 {
            for block_row in 0..8 {
                for block_col in 0..8 {
                    for within_row in 0..2 {
                        for within_col in 0..2 {
                            let row = block_row * 2 + within_row;
                            let col = block_col * 2 + within_col;
                            rotation_ids.extend([row as u32, col as u32]);
                            let sample = |index: usize| {
                                if index < 8 {
                                    47.0_f32 / 15.0 * index as f32
                                } else {
                                    47.0_f32 - 47.0_f32 / 15.0 * (15 - index) as f32
                                }
                            };
                            let row_value = sample(row);
                            let col_value = sample(col);
                            let row_low = row_value as usize;
                            let col_low = col_value as usize;
                            let row_high = (row_low + 1).min(47);
                            let col_high = (col_low + 1).min(47);
                            let row_fraction = row_value - row_low as f32;
                            let col_fraction = col_value - col_low as f32;
                            let weights = [
                                round((1.0 - row_fraction) * (1.0 - col_fraction)),
                                round((1.0 - row_fraction) * col_fraction),
                                round(row_fraction * (1.0 - col_fraction)),
                                round(row_fraction * col_fraction),
                            ];
                            let indices = [
                                row_low * 48 + col_low,
                                row_low * 48 + col_high,
                                row_high * 48 + col_low,
                                row_high * 48 + col_high,
                            ];
                            for channel in 0..1152 {
                                let terms = std::array::from_fn::<_, 4, _>(|corner| {
                                    round(
                                        source[indices[corner] * 1152 + channel].to_f32()
                                            * weights[corner],
                                    )
                                });
                                positions.push(bf16::from_f32(
                                    round(round(terms[0] + terms[1]) + terms[2]) + terms[3],
                                ));
                            }
                        }
                    }
                }
            }
        }
        let mut coefficients = Vec::with_capacity(3072 * 72);
        for position in rotation_ids.chunks_exact(2) {
            for frequency in 0..36 {
                let inverse_frequency =
                    round(1.0 / 10000.0_f32.powf((frequency % 18 * 2) as f32 / 36.0));
                let argument = round(position[frequency / 18] as f32 * inverse_frequency);
                coefficients.extend([round(argument.cos()), round(argument.sin())]);
            }
        }
        let identity_bytes = [1.0_f32, 0.0_f32]
            .repeat(3072 * 36)
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>();
        let identity_rotation =
            CudaBuffer::alloc(identity_bytes.len(), context.device_id()).map_err(Error::Cuda)?;
        identity_rotation
            .copy_from_host(&identity_bytes)
            .map_err(Error::Cuda)?;
        let permutation = (0..3072 * 16)
            .flat_map(|row| (0..72).map(move |channel| row * 72 + channel / 2 + channel % 2 * 36))
            .collect::<Vec<_>>();
        let inverse_permutation = (0..3072 * 16)
            .flat_map(|row| (0..72).map(move |channel| row * 72 + channel % 36 * 2 + channel / 36))
            .collect::<Vec<_>>();
        let cos = coefficients
            .chunks_exact(2)
            .flat_map(|pair| [pair[0]; 2])
            .collect::<Vec<_>>();
        let sin = coefficients
            .chunks_exact(2)
            .flat_map(|pair| [pair[1]; 2])
            .collect::<Vec<_>>();
        Ok(Self {
            patch_indices: ops::elementwise::prepare_row_indices(
                context,
                &(0..3072)
                    .flat_map(|patch| {
                        (0..512).flat_map(move |position| {
                            (0..3).map(move |channel| patch * 1536 + channel * 512 + position)
                        })
                    })
                    .collect::<Vec<_>>(),
                3072 * 1536,
            )?,
            positions: transfers::to_cuda(
                &Tensor::from_bf16(vec![3072, 1152], &positions)?,
                context.device_id(),
            )?,
            zero_qkv_bias: transfers::to_cuda(
                &Tensor::from_bf16(vec![3456], &vec![bf16::ZERO; 3456])?,
                context.device_id(),
            )?,
            identity_rotation,
            permutation: ops::elementwise::prepare_row_indices(
                context,
                &permutation,
                3072 * 16 * 72,
            )?,
            inverse_permutation: ops::elementwise::prepare_row_indices(
                context,
                &inverse_permutation,
                3072 * 16 * 72,
            )?,
            pair_cos: transfers::to_cuda(
                &Tensor::from_f32(vec![3072, 72], &cos)?,
                context.device_id(),
            )?,
            pair_sin: transfers::to_cuda(
                &Tensor::from_f32(vec![3072, 72], &sin)?,
                context.device_id(),
            )?,
        })
    }

    fn norm(&self, blocks: &Bf16Blocks<'_>, input: &Tensor, prefix: &str) -> Result<Tensor> {
        blocks.norm(
            input,
            blocks.weight(&format!("{prefix}.weight"))?,
            Some(blocks.weight(&format!("{prefix}.bias"))?),
        )
    }

    pub fn block(&self, blocks: &Bf16Blocks<'_>, input: &Tensor, index: usize) -> Result<Tensor> {
        let prefix = format!("backbone.qwen_model.model.visual.blocks.{index}");
        let normalized = self.norm(blocks, input, &format!("{prefix}.norm1"))?;
        let qkv = blocks.linear(&normalized, &format!("{prefix}.attn.qkv"))?;
        let shape = vec![3072, 16, 72];
        let mut query = blocks.output(shape.clone(), DType::BF16)?;
        let mut key = blocks.output(shape.clone(), DType::BF16)?;
        let mut value = blocks.output(shape, DType::BF16)?;
        ops::rope::split_qkv_vision(
            blocks.context,
            ops::rope::VisionQkvRopeArgs {
                qkv: &qkv,
                bias: &self.zero_qkv_bias,
                q: &mut query,
                k: &mut key,
                v: &mut value,
                heads: 16,
                head_dim: 72,
                rotation: ops::rope::VisionRotation::Table(&self.identity_rotation),
            },
        )?;
        let rotate = |input: &Tensor| -> Result<Tensor> {
            let input = ops::elementwise::gather_rows_prepared(
                blocks.context,
                &input.reshape(vec![input.numel(), 1])?,
                &self.permutation,
            )?
            .reshape(vec![1, 3072, 16, 72])?;
            let rotated = blocks.rope_pairs(&input, &self.pair_cos, &self.pair_sin)?;
            ops::elementwise::gather_rows_prepared(
                blocks.context,
                &rotated.reshape(vec![rotated.numel(), 1])?,
                &self.inverse_permutation,
            )?
            .reshape(vec![3072, 16, 72])
        };
        let query = rotate(&query)?;
        let key = rotate(&key)?;
        let shape = vec![12, 256, 16, 72];
        let query = query.reshape(shape.clone())?;
        let key = key.reshape(shape.clone())?;
        let value = value.reshape(shape.clone())?;
        let mut attention = blocks.output(shape, DType::BF16)?;
        let mut args = ops::AttentionArgs::new(&query, &key, &value, &mut attention);
        args.scale = 72.0_f64.powf(-0.5) as f32;
        args.numerics = ops::AttentionNumerics::UnfusedSoftmax;
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        ops::attention(blocks.context, args)?;
        let projected = blocks.linear(
            &attention.reshape(vec![3072, 1152])?,
            &format!("{prefix}.attn.proj"),
        )?;
        let hidden = blocks.add(input, &projected)?;
        let normalized = self.norm(blocks, &hidden, &format!("{prefix}.norm2"))?;
        let expanded = blocks.linear(&normalized, &format!("{prefix}.mlp.linear_fc1"))?;
        let expanded = blocks.activation(&expanded, ops::PointwiseActivation::Gelu)?;
        let projected = blocks.linear(&expanded, &format!("{prefix}.mlp.linear_fc2"))?;
        let output = blocks.add(&hidden, &projected)?;
        Ok(output)
    }

    pub fn merger(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        deepstack: Option<usize>,
    ) -> Result<Tensor> {
        let prefix = match deepstack {
            Some(index) => {
                format!("backbone.qwen_model.model.visual.deepstack_merger_list.{index}")
            }
            None => "backbone.qwen_model.model.visual.merger".into(),
        };
        let input = match deepstack {
            Some(_) => self.norm(
                blocks,
                &input.reshape(vec![768, 4608])?,
                &format!("{prefix}.norm"),
            )?,
            None => self
                .norm(blocks, input, &format!("{prefix}.norm"))?
                .reshape(vec![768, 4608])?,
        };
        let hidden = blocks.linear(&input, &format!("{prefix}.linear_fc1"))?;
        let hidden = blocks.activation(&hidden, ops::PointwiseActivation::GeluExact)?;
        blocks.linear(&hidden, &format!("{prefix}.linear_fc2"))
    }

    pub fn forward(
        &self,
        blocks: &Bf16Blocks<'_>,
        patches: &Tensor,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let patched = self.patch_embed(blocks, patches)?;
        let mut hidden = self.add_positions(blocks, &patched)?;
        let mut deepstack = Vec::new();
        for index in 0..27 {
            hidden = self.block(blocks, &hidden, index)?;
            if [8, 16, 24].contains(&index) {
                deepstack.push(self.merger(blocks, &hidden, Some(deepstack.len()))?);
            }
        }
        Ok((self.merger(blocks, &hidden, None)?, deepstack))
    }
}

struct Rotation {
    cos_bf16: Tensor,
    sin_bf16: Tensor,
    cos_f32: Tensor,
    sin_f32: Tensor,
}

pub struct TextProfile {
    token_count: usize,
    compressed_count: usize,
    begin: usize,
    end: usize,
    token_ids: PreparedRowIndices,
    image_rows: PreparedRowIndices,
    permutations: HashMap<usize, PreparedRowIndices>,
    inverse_permutations: HashMap<usize, PreparedRowIndices>,
    repeated_heads: HashMap<usize, PreparedRowIndices>,
    norm_weights: HashMap<String, Tensor>,
    ones_hidden: Tensor,
    ones_head: Tensor,
    full_rotation: Rotation,
    compressed_rotation: Rotation,
}

fn upload_text(values: &[f32], shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let host = if dtype == DType::F32 {
        Tensor::from_f32(shape, values)?
    } else {
        Tensor::from_bf16(
            shape,
            &values
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        )?
    };
    transfers::to_cuda(&host, 0)
}

fn rotation(positions: &[[usize; 3]]) -> Result<Rotation> {
    let mut cos = Vec::with_capacity(positions.len() * 128);
    let mut sin = Vec::with_capacity(positions.len() * 128);
    for position in positions {
        for frequency in 0..64 {
            let axis = if frequency < 60 && frequency % 3 == 1 {
                1
            } else if frequency < 60 && frequency % 3 == 2 {
                2
            } else {
                0
            };
            let inverse_frequency =
                bf16::from_f32(1.0 / 5000000.0_f32.powf((2 * frequency) as f32 / 128.0)).to_f32();
            let argument = position[axis] as f32 * inverse_frequency;
            let cosine = bf16::from_f32(argument.cos()).to_f32();
            let sine = bf16::from_f32(argument.sin()).to_f32();
            cos.extend([cosine, cosine]);
            sin.extend([sine, sine]);
        }
    }
    let shape = vec![positions.len(), 128];
    Ok(Rotation {
        cos_bf16: upload_text(&cos, shape.clone(), DType::BF16)?,
        sin_bf16: upload_text(&sin, shape.clone(), DType::BF16)?,
        cos_f32: upload_text(&cos, shape.clone(), DType::F32)?,
        sin_f32: upload_text(&sin, shape, DType::F32)?,
    })
}

impl TextProfile {
    pub fn new(
        context: &CudaContext,
        host_weights: &HashMap<String, Tensor>,
        input_ids: &[usize],
    ) -> Result<Self> {
        let starts = input_ids
            .iter()
            .enumerate()
            .filter_map(|(index, &token)| (token == 151652).then_some(index))
            .collect::<Vec<_>>();
        if starts.len() != 12 || input_ids.iter().filter(|&&token| token == 151655).count() != 768 {
            return Err(Error::Other(
                "RLDX requires twelve 16x16 image grids and 768 image tokens".into(),
            ));
        }
        let begin = starts[0];
        let end = starts[9];
        let token_count = input_ids.len() + 64;
        let compressed_count = token_count - (end - begin) + 1;
        let token_ids = prepare_row_indices(context, input_ids, 153720)?;
        let image_indices = input_ids
            .iter()
            .enumerate()
            .filter_map(|(index, &token)| (token == 151655).then_some(index))
            .collect::<Vec<_>>();
        let image_rows = prepare_row_indices(context, &image_indices, token_count)?;
        let mut positions = Vec::<[usize; 3]>::with_capacity(token_count);
        let mut cursor = 0;
        let mut next_position = 0;
        for &start in &starts {
            let image_start = start + 1;
            if input_ids
                .get(image_start..image_start + 64)
                .map(|tokens| tokens.iter().all(|&token| token == 151655))
                != Some(true)
            {
                return Err(Error::Other(
                    "RLDX image placeholder geometry mismatch".into(),
                ));
            }
            for offset in 0..image_start - cursor {
                positions.push([next_position + offset; 3]);
            }
            next_position += image_start - cursor;
            for patch in 0..64 {
                positions.push([
                    next_position,
                    next_position + patch / 8,
                    next_position + patch % 8,
                ]);
            }
            next_position += 8;
            cursor = image_start + 64;
        }
        for offset in 0..token_count - cursor {
            positions.push([next_position + offset; 3]);
        }
        let compressed_positions = positions[..begin]
            .iter()
            .chain(positions[begin..begin + 1].iter())
            .chain(positions[end..].iter())
            .copied()
            .collect::<Vec<_>>();
        let mut permutations = HashMap::new();
        let mut inverse_permutations = HashMap::new();
        let mut repeated_heads = HashMap::new();
        for tokens in [token_count, compressed_count] {
            let indices = (0..tokens)
                .flat_map(|token| (0..32).map(move |head| token * 8 + head / 4))
                .collect::<Vec<_>>();
            repeated_heads.insert(tokens, prepare_row_indices(context, &indices, tokens * 32)?);
            for heads in [8, 32] {
                let rows = tokens * heads;
                let indices = (0..rows)
                    .flat_map(|row| {
                        (0..128).map(move |channel| row * 128 + channel / 2 + (channel % 2) * 64)
                    })
                    .collect::<Vec<_>>();
                permutations.insert(rows, prepare_row_indices(context, &indices, rows * 128)?);
                let inverse = (0..rows)
                    .flat_map(|row| {
                        (0..128).map(move |channel| row * 128 + channel % 64 * 2 + channel / 64)
                    })
                    .collect::<Vec<_>>();
                inverse_permutations
                    .insert(rows, prepare_row_indices(context, &inverse, rows * 128)?);
            }
        }
        let mut norm_weights = HashMap::new();
        for layer in 0..18 {
            let tokens = if layer < 4 {
                token_count
            } else {
                compressed_count
            };
            let prefix = format!("backbone.qwen_model.model.language_model.layers.{layer}.layer");
            for suffix in [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            ] {
                let name = format!("{prefix}.{suffix}.weight");
                let source = host_weights
                    .get(&name)
                    .ok_or_else(|| Error::Other(format!("RLDX missing {name}")))?
                    .to_f32_vec()?;
                let (values, rows, dtype) = if suffix.contains("self_attn") {
                    let values = (0..128)
                        .map(|channel| source[channel / 2 + channel % 2 * 64])
                        .collect::<Vec<_>>();
                    let heads = if suffix.contains("q_norm") { 32 } else { 8 };
                    (
                        values,
                        tokens * heads,
                        if layer < 14 { DType::BF16 } else { DType::F32 },
                    )
                } else {
                    (
                        source,
                        tokens,
                        if layer < 4 { DType::BF16 } else { DType::F32 },
                    )
                };
                norm_weights.insert(
                    name,
                    upload_text(&values.repeat(rows), vec![rows, values.len()], dtype)?,
                );
            }
        }
        let final_name = "backbone.qwen_model.model.language_model.norm.weight";
        let final_values = host_weights[final_name].to_f32_vec()?;
        norm_weights.insert(
            final_name.into(),
            upload_text(
                &final_values.repeat(compressed_count),
                vec![compressed_count, 4096],
                DType::F32,
            )?,
        );
        Ok(Self {
            token_count,
            compressed_count,
            begin,
            end,
            token_ids,
            image_rows,
            permutations,
            inverse_permutations,
            repeated_heads,
            norm_weights,
            ones_hidden: upload_text(&vec![1.0; 4096], vec![4096], DType::BF16)?,
            ones_head: upload_text(&vec![1.0; 128], vec![128], DType::BF16)?,
            full_rotation: rotation(&positions)?,
            compressed_rotation: rotation(&compressed_positions)?,
        })
    }

    pub fn norm(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        name: &str,
        permute: bool,
    ) -> Result<Tensor> {
        let width = input.shape().dims()[1];
        let ones = if width == 128 {
            &self.ones_head
        } else {
            &self.ones_hidden
        };
        let normalized = blocks.qwen_rms(input, ones)?;
        let normalized = if permute {
            let indices = &self.permutations[&input.shape().dims()[0]];
            gather_rows_prepared(
                blocks.context,
                &normalized.reshape(vec![normalized.numel(), 1])?,
                indices,
            )?
            .reshape(input.shape().dims().to_vec())?
        } else {
            normalized
        };
        let weight = &self.norm_weights[name];
        let normalized = if normalized.dtype() != weight.dtype() {
            blocks.cast(&normalized, weight.dtype())?
        } else {
            normalized
        };
        blocks.mul(&normalized, weight)
    }

    fn rotary(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        tokens: usize,
        heads: usize,
    ) -> Result<Tensor> {
        let rotation = if tokens == self.token_count {
            &self.full_rotation
        } else {
            &self.compressed_rotation
        };
        let shape = vec![1, tokens, heads, 128];
        let input = input.reshape(shape.clone())?;
        let output = blocks.output(shape, input.dtype())?;
        let (cos, sin) = if input.dtype() == DType::BF16 {
            (&rotation.cos_bf16, &rotation.sin_bf16)
        } else {
            (&rotation.cos_f32, &rotation.sin_f32)
        };
        ops::rope::apply_pair_table(blocks.context, &input, cos, sin, &output)?;
        let output = if output.dtype() == DType::BF16 {
            output
        } else {
            blocks.cast(&output, DType::BF16)?
        };
        let restored = gather_rows_prepared(
            blocks.context,
            &output.reshape(vec![output.numel(), 1])?,
            &self.inverse_permutations[&(tokens * heads)],
        )?;
        restored.reshape(vec![1, tokens, heads, 128])
    }

    pub fn attention_inputs(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        index: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let tokens = input.shape().dims()[0];
        let prefix = format!("backbone.qwen_model.model.language_model.layers.{index}.layer");
        let normalized = self.norm(
            blocks,
            input,
            &format!("{prefix}.input_layernorm.weight"),
            false,
        )?;
        let query = blocks
            .linear(&normalized, &format!("{prefix}.self_attn.q_proj"))?
            .reshape(vec![tokens * 32, 128])?;
        let key = blocks
            .linear(&normalized, &format!("{prefix}.self_attn.k_proj"))?
            .reshape(vec![tokens * 8, 128])?;
        let value = blocks
            .linear(&normalized, &format!("{prefix}.self_attn.v_proj"))?
            .reshape(vec![1, tokens, 8, 128])?;
        let query = self.norm(
            blocks,
            &query,
            &format!("{prefix}.self_attn.q_norm.weight"),
            true,
        )?;
        let key = self.norm(
            blocks,
            &key,
            &format!("{prefix}.self_attn.k_norm.weight"),
            true,
        )?;
        let query = self.rotary(blocks, &query, tokens, 32)?;
        let key = self.rotary(blocks, &key, tokens, 8)?;
        Ok((query, key, value))
    }

    pub fn repeat_heads(&self, blocks: &Bf16Blocks<'_>, tensor: &Tensor) -> Result<Tensor> {
        let tokens = tensor.shape().dims()[1];
        let source = tensor.reshape(vec![tokens * 8, 128])?;
        let twice = ops::concat_rows(blocks.context, &source, &source)?;
        let source = ops::concat_rows(blocks.context, &twice, &twice)?;
        gather_rows_prepared(blocks.context, &source, &self.repeated_heads[&tokens])?
            .reshape(vec![1, tokens, 32, 128])
    }

    pub fn block(&self, blocks: &Bf16Blocks<'_>, input: &Tensor, index: usize) -> Result<Tensor> {
        let tokens = input.shape().dims()[0];
        let prefix = format!("backbone.qwen_model.model.language_model.layers.{index}.layer");
        let (query, key, value) = self.attention_inputs(blocks, input, index)?;
        let key = self.repeat_heads(blocks, &key)?;
        let value = self.repeat_heads(blocks, &value)?;
        let mut attended = blocks.output(vec![1, tokens, 32, 128], DType::BF16)?;
        let mut args = ops::AttentionArgs::new(&query, &key, &value, &mut attended).causal();
        args.scale = 128.0_f64.powf(-0.5) as f32;
        args.numerics = ops::AttentionNumerics::UnfusedSoftmax;
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        ops::attention(blocks.context, args)?;
        let projected = blocks.linear(
            &attended.reshape(vec![tokens, 4096])?,
            &format!("{prefix}.self_attn.o_proj"),
        )?;
        let hidden = blocks.add(input, &projected)?;
        let normalized = self.norm(
            blocks,
            &hidden,
            &format!("{prefix}.post_attention_layernorm.weight"),
            false,
        )?;
        let gate = blocks.linear(&normalized, &format!("{prefix}.mlp.gate_proj"))?;
        let up = blocks.linear(&normalized, &format!("{prefix}.mlp.up_proj"))?;
        let hidden_mlp = blocks.swiglu(&gate, &up)?;
        blocks.add(
            &hidden,
            &blocks.linear(&hidden_mlp, &format!("{prefix}.mlp.down_proj"))?,
        )
    }

    pub fn forward(
        &self,
        blocks: &Bf16Blocks<'_>,
        images: &Tensor,
        deepstack: &[Tensor],
    ) -> Result<Tensor> {
        let embedded = gather_rows_prepared(
            blocks.context,
            blocks.weight("backbone.qwen_model.model.language_model.embed_tokens.weight")?,
            &self.token_ids,
        )?;
        let hidden = ops::concat_rows(
            blocks.context,
            &embedded,
            blocks.weight("backbone.cog_emb")?,
        )?;
        let mut hidden =
            scatter_rows_prepared(blocks.context, &hidden, &self.image_rows, images, false)?;
        for index in 0..18 {
            if index == 4 {
                let old = blocks.cast(
                    &contiguous_rows(blocks.context, &hidden, self.begin, self.end - self.begin)?,
                    DType::F32,
                )?;
                let mean = blocks.output(vec![1, 4096], DType::F32)?;
                ops::mean_rows(blocks.context, &old, &mean)?;
                let front = blocks.cast(
                    &contiguous_rows(blocks.context, &hidden, 0, self.begin)?,
                    DType::F32,
                )?;
                let back = blocks.cast(
                    &contiguous_rows(
                        blocks.context,
                        &hidden,
                        self.end,
                        self.token_count - self.end,
                    )?,
                    DType::F32,
                )?;
                hidden = ops::concat_rows(
                    blocks.context,
                    &ops::concat_rows(blocks.context, &front, &mean)?,
                    &back,
                )?;
            }
            hidden = self.block(blocks, &hidden, index)?;
            if index < 3 {
                hidden = scatter_rows_prepared(
                    blocks.context,
                    &hidden,
                    &self.image_rows,
                    &deepstack[index],
                    true,
                )?;
            }
        }
        let hidden = self.norm(
            blocks,
            &hidden,
            "backbone.qwen_model.model.language_model.norm.weight",
            false,
        )?;
        contiguous_rows(blocks.context, &hidden, self.compressed_count - 64, 64)
    }
}

pub struct ActionProfile {
    columns: ColumnMaps,
    double_cos: Tensor,
    double_sin: Tensor,
    single_cos: Tensor,
    single_sin: Tensor,
    timestep_inputs: Vec<Tensor>,
    action_times: Vec<Tensor>,
    ones_sa: Tensor,
    zeros_sa: Tensor,
    ones_vl: Tensor,
    zeros_vl: Tensor,
}

fn upload_action(values: &[f32], shape: Vec<usize>, bf16_output: bool) -> Result<Tensor> {
    let tensor = if bf16_output {
        Tensor::from_bf16(
            shape,
            &values
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        )?
    } else {
        Tensor::from_f32(shape, values)?
    };
    transfers::to_cuda(&tensor, 0)
}

impl ActionProfile {
    pub fn new(context: &CudaContext) -> Result<Self> {
        let mut specifications = Vec::new();
        for rows in [18, 64] {
            for start in [0, 1536, 3072] {
                specifications.push((rows, 4608, start, 1536));
            }
        }
        for (rows, width) in [(18, 8192), (64, 21844)] {
            specifications.extend([
                (rows, width, 0, width / 2),
                (rows, width, width / 2, width / 2),
            ]);
        }
        for start in [0, 1536, 3072] {
            specifications.push((82, 16896, start, 1536));
        }
        specifications.extend([(82, 16896, 4608, 6144), (82, 16896, 10752, 6144)]);
        specifications.extend([(1, 3072, 0, 1536), (1, 3072, 1536, 1536)]);
        let mut double_cos = Vec::new();
        let mut double_sin = Vec::new();
        let mut single_cos = Vec::new();
        let mut single_sin = Vec::new();
        for token in 0_usize..82 {
            let double_position = token.saturating_sub(64) as f32;
            let single_position = if token > 64 { (token - 63) as f32 } else { 0.0 };
            for channel in 0..64 {
                let frequency = if channel < 16 {
                    0.0
                } else {
                    10000.0_f32.powf(-((channel - 16) / 2 * 2) as f32 / 48.0)
                };
                double_cos.push((double_position * frequency).cos());
                double_sin.push((double_position * frequency).sin());
                single_cos.push((single_position * frequency).cos());
                single_sin.push((single_position * frequency).sin());
            }
        }
        let mut timestep_inputs = Vec::new();
        let mut action_times = Vec::new();
        for step in 0..4 {
            let time = step as f32 * 0.25;
            let arguments = (0..128)
                .map(|index| time * (-10000.0_f32.ln() * index as f32 / 127.0).exp())
                .collect::<Vec<_>>();
            let time_values = arguments
                .iter()
                .map(|value| value.cos())
                .chain(arguments.iter().map(|value| value.sin()))
                .collect::<Vec<_>>();
            timestep_inputs.push(upload_action(&time_values, vec![1, 256], true)?);
            let arguments = (0..768)
                .map(|index| time * (-10000.0_f32.ln() * index as f32 / 768.0).exp())
                .collect::<Vec<_>>();
            let time_values = arguments
                .iter()
                .map(|value| value.sin())
                .chain(arguments.iter().map(|value| value.cos()))
                .collect::<Vec<_>>();
            action_times.push(upload_action(
                &time_values.repeat(16),
                vec![16, 1536],
                true,
            )?);
        }
        Ok(Self {
            columns: ColumnMaps::new(context, &specifications)?,
            double_cos: upload_action(&double_cos, vec![82, 64], false)?,
            double_sin: upload_action(&double_sin, vec![82, 64], false)?,
            single_cos: upload_action(&single_cos, vec![82, 64], false)?,
            single_sin: upload_action(&single_sin, vec![82, 64], false)?,
            timestep_inputs,
            action_times,
            ones_sa: upload_action(&vec![1.0; 1536], vec![1536], true)?,
            zeros_sa: upload_action(&vec![0.0; 1536], vec![1536], true)?,
            ones_vl: upload_action(&vec![1.0; 4096], vec![4096], true)?,
            zeros_vl: upload_action(&vec![0.0; 4096], vec![4096], true)?,
        })
    }

    fn norm(&self, blocks: &Bf16Blocks<'_>, input: &Tensor) -> Result<Tensor> {
        if input.shape().dims()[1] == 4096 {
            blocks.norm(input, &self.ones_vl, Some(&self.zeros_vl))
        } else {
            blocks.norm(input, &self.ones_sa, Some(&self.zeros_sa))
        }
    }

    fn slice(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        start: usize,
        width: usize,
    ) -> Result<Tensor> {
        self.columns.columns(blocks.context, input, start, width)
    }

    fn qkv(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        prefix: &str,
        stream: Option<&str>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let rows = input.shape().dims()[0];
        let qkv = match stream {
            Some(stream) => blocks.linear(
                &self.norm(blocks, input)?,
                &format!("{prefix}.{stream}_qkv"),
            )?,
            None => input.clone(),
        };
        let query = self
            .slice(blocks, &qkv, 0, 1536)?
            .reshape(vec![rows * 24, 64])?;
        let key = self
            .slice(blocks, &qkv, 1536, 1536)?
            .reshape(vec![rows * 24, 64])?;
        let value = self.slice(blocks, &qkv, 3072, 1536)?;
        let suffix = stream
            .map(|stream| format!("_{stream}"))
            .unwrap_or_default();
        let query = blocks
            .norm(
                &query,
                blocks.weight(&format!("{prefix}.q_norm{suffix}.weight"))?,
                None,
            )?
            .reshape(vec![rows, 1536])?;
        let key = blocks
            .norm(
                &key,
                blocks.weight(&format!("{prefix}.k_norm{suffix}.weight"))?,
                None,
            )?
            .reshape(vec![rows, 1536])?;
        Ok((query, key, value))
    }

    fn attention(
        &self,
        blocks: &Bf16Blocks<'_>,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        single: bool,
    ) -> Result<Tensor> {
        let (cos, sin) = if single {
            (&self.single_cos, &self.single_sin)
        } else {
            (&self.double_cos, &self.double_sin)
        };
        let shape = vec![1, 82, 24, 64];
        let query = blocks.rope_pairs(&query.reshape(shape.clone())?, cos, sin)?;
        let key = blocks.rope_pairs(&key.reshape(shape.clone())?, cos, sin)?;
        let value = value.reshape(shape.clone())?;
        let mut output = blocks.output(shape, DType::BF16)?;
        let mut args = ops::AttentionArgs::new(&query, &key, &value, &mut output);
        args.policy.online_tune = false;
        ops::attention(blocks.context, args)?;
        output.reshape(vec![82, 1536])
    }

    fn mlp(&self, blocks: &Bf16Blocks<'_>, input: &Tensor, prefix: &str) -> Result<Tensor> {
        let packed = blocks.linear(&self.norm(blocks, input)?, &format!("{prefix}.w12"))?;
        let half = packed.shape().dims()[1] / 2;
        let hidden = blocks.swiglu(
            &self.slice(blocks, &packed, 0, half)?,
            &self.slice(blocks, &packed, half, half)?,
        )?;
        blocks.linear(&hidden, &format!("{prefix}.w3"))
    }

    pub fn double_block(
        &self,
        blocks: &Bf16Blocks<'_>,
        state_action: &Tensor,
        cognition: &Tensor,
        index: usize,
    ) -> Result<(Tensor, Tensor)> {
        let prefix = format!("action_model.model.double_blocks.{index}");
        let (sa_query, sa_key, sa_value) = self.qkv(blocks, state_action, &prefix, Some("sa"))?;
        let (vl_query, vl_key, vl_value) = self.qkv(blocks, cognition, &prefix, Some("vl"))?;
        let query = ops::concat_rows(blocks.context, &vl_query, &sa_query)?;
        let key = ops::concat_rows(blocks.context, &vl_key, &sa_key)?;
        let value = ops::concat_rows(blocks.context, &vl_value, &sa_value)?;
        let attended = self.attention(blocks, &query, &key, &value, false)?;
        let sa_attention = contiguous_rows(blocks.context, &attended, 64, 18)?;
        let vl_attention = contiguous_rows(blocks.context, &attended, 0, 64)?;
        let state_action = blocks.add(
            state_action,
            &blocks.linear(&sa_attention, &format!("{prefix}.sa_proj"))?,
        )?;
        let cognition = blocks.add(
            cognition,
            &blocks.linear(&vl_attention, &format!("{prefix}.vl_proj"))?,
        )?;
        Ok((
            blocks.add(
                &state_action,
                &self.mlp(blocks, &state_action, &format!("{prefix}.sa_mlp"))?,
            )?,
            blocks.add(
                &cognition,
                &self.mlp(blocks, &cognition, &format!("{prefix}.vl_mlp"))?,
            )?,
        ))
    }

    pub fn single_block(
        &self,
        blocks: &Bf16Blocks<'_>,
        input: &Tensor,
        index: usize,
    ) -> Result<Tensor> {
        let prefix = format!("action_model.model.single_blocks.{index}");
        let packed = blocks.linear(&self.norm(blocks, input)?, &format!("{prefix}.linear1"))?;
        let (query, key, value) = self.qkv(blocks, &packed, &prefix, None)?;
        let attention = self.attention(blocks, &query, &key, &value, true)?;
        let hidden = blocks.swiglu(
            &self.slice(blocks, &packed, 4608, 6144)?,
            &self.slice(blocks, &packed, 10752, 6144)?,
        )?;
        let hidden = blocks.linear(&hidden, &format!("{prefix}.mlp_proj"))?;
        let combined = concat_columns(blocks.context, &[&attention, &hidden])?;
        blocks.add(
            input,
            &blocks.linear(&combined, &format!("{prefix}.linear2"))?,
        )
    }

    pub fn encode_state(&self, blocks: &Bf16Blocks<'_>, state: &Tensor) -> Result<Tensor> {
        let hidden = blocks.category_linear(state, "action_model.state_encoder.layer1")?;
        blocks.category_linear(
            &blocks.activation(&hidden, ops::PointwiseActivation::Relu)?,
            "action_model.state_encoder.layer2",
        )
    }

    pub fn forward(
        &self,
        blocks: &Bf16Blocks<'_>,
        cognition: &Tensor,
        state: &Tensor,
        noise: &Tensor,
    ) -> Result<Tensor> {
        let state = self.encode_state(blocks, state)?;
        let positions = contiguous_rows(
            blocks.context,
            blocks.weight("action_model.position_embedding.weight")?,
            0,
            16,
        )?;
        let mut actions = noise.clone();
        for step in 0..4 {
            let encoded = blocks.category_linear(&actions, "action_model.action_encoder.W1")?;
            let encoded = concat_columns(blocks.context, &[&encoded, &self.action_times[step]])?;
            let encoded = blocks
                .swish(&blocks.category_linear(&encoded, "action_model.action_encoder.W2")?)?;
            let encoded = blocks.category_linear(&encoded, "action_model.action_encoder.W3")?;
            let encoded = blocks.add(&encoded, &positions)?;
            let timestep = blocks.linear(
                &self.timestep_inputs[step],
                "action_model.model.timestep_encoder.timestep_embedder.linear_1",
            )?;
            let timestep = blocks.linear(
                &blocks.activation(&timestep, ops::PointwiseActivation::Silu)?,
                "action_model.model.timestep_encoder.timestep_embedder.linear_2",
            )?;
            let mut state_action = ops::concat_rows(blocks.context, &state, &encoded)?;
            state_action = ops::concat_rows(blocks.context, &timestep, &state_action)?;
            let mut vl = cognition.clone();
            for index in 0..4 {
                (state_action, vl) = self.double_block(blocks, &state_action, &vl, index)?;
            }
            let vl = blocks.linear(&vl, "action_model.model.vl_proj_to_sa")?;
            let mut combined = ops::concat_rows(blocks.context, &vl, &state_action)?;
            for index in 0..8 {
                combined = self.single_block(blocks, &combined, index)?;
            }
            let last = contiguous_rows(blocks.context, &combined, 65, 17)?;
            let modulation = blocks.linear(
                &blocks.activation(&timestep, ops::PointwiseActivation::Silu)?,
                "action_model.model.proj_out_1",
            )?;
            let shift = self.slice(blocks, &modulation, 0, 1536)?;
            let scale =
                blocks.bias(&self.slice(blocks, &modulation, 1536, 1536)?, &self.ones_sa)?;
            let repeat = |input: &Tensor| -> Result<Tensor> {
                let mut output = input.clone();
                for _ in 1..17 {
                    output = ops::concat_rows(blocks.context, &output, input)?;
                }
                blocks.cast(&output, DType::F32)
            };
            let shift = repeat(&shift)?;
            let scale = repeat(&scale)?;
            let output = blocks.add(&blocks.mul(&self.norm(blocks, &last)?, &scale)?, &shift)?;
            let output = blocks.linear(&output, "action_model.model.proj_out_2")?;
            let output = blocks.category_linear(&output, "action_model.action_decoder.layer1")?;
            let output = blocks.activation(&output, ops::PointwiseActivation::Relu)?;
            let output = blocks.category_linear(&output, "action_model.action_decoder.layer2")?;
            let velocity = contiguous_rows(blocks.context, &output, 1, 16)?;
            actions = blocks.euler(&actions, &velocity)?;
        }
        Ok(actions)
    }
}
