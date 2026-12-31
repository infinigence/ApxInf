//! Batched FP32 chunk preparation and a causal scan over chunk boundaries.

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::runtime::{acl_tensor::AclTensor, execution::AscendNewContext, ffi::aclnn::aclFormat};

use super::{address, describe, query_scale, to_npu, StreamOps, HEADS, WIDTH};

const DEFAULT_CHUNK_SIZE: usize = 16;
pub(super) const LARGE_CHUNK_SIZE: usize = 48;

pub(super) enum Vectors {
    Normalized {
        qk: usize,
        value: usize,
    },
    #[cfg(feature = "910b-bf16-native")]
    Qkv {
        qkv: usize,
        taps: Option<[usize; 4]>,
        eps: f32,
        gate: Option<super::qkv_pack::GateProjection>,
    },
}

pub(super) enum Gates {
    Prepared {
        beta: usize,
        log_decay: usize,
    },
    #[cfg(feature = "910b-bf16-native")]
    Projected(super::gates::Inputs),
}

pub(super) enum Readout {
    Plain(usize),
    #[cfg(feature = "910b-bf16-native")]
    Gated {
        output: usize,
        gate: usize,
        weight: usize,
        eps: f32,
    },
}

pub(super) fn supports(tokens: usize) -> bool {
    // Keep short prompts on the sequential path and bound the batched scratch.
    (64..=1024).contains(&tokens) && tokens.is_multiple_of(DEFAULT_CHUNK_SIZE)
}

pub(super) fn transpose(ptr: usize, groups: usize, rows: usize, cols: usize) -> Result<AclTensor> {
    let dims = [groups as i64, rows as i64, cols as i64];
    let transposed = AclTensor::from_device_strided(
        ptr,
        &[dims[0], dims[2], dims[1]],
        &[dims[1] * dims[2], 1, dims[2]],
        DType::F32,
        &dims,
        aclFormat::ACL_FORMAT_ND,
    );
    if transposed.raw().is_null() {
        return Err(Error::Contract("could not describe transposed delta chunk"));
    }
    Ok(transposed)
}

pub(super) struct Chunked {
    chunk_size: usize,
    chunks: usize,
    batch_prior_outputs: bool,
    qk_bf16: Tensor,
    qk: Tensor,
    value_bf16: Tensor,
    beta_bf16: Tensor,
    value: Tensor,
    beta: Tensor,
    log_decay: Tensor,
    cumulative: Tensor,
    exp_cumulative: Tensor,
    exp_last: Tensor,
    prefix_sum: Tensor,
    causal: Tensor,
    negative_strict_lower: Tensor,
    identity: Tensor,
    #[cfg(feature = "910b-bf16-native")]
    transpose_offsets: Option<Tensor>,
    #[cfg(feature = "910b-bf16-native")]
    gate_transpose_offsets: Option<Tensor>,
    #[cfg(feature = "910b-bf16-native")]
    outgoing_decay: Option<Tensor>,
    decay: Tensor,
    matrices: [Tensor; 4],
    weighted_key: Tensor,
    weighted_value: Tensor,
    scaled_query: Tensor,
    incoming_query: Tensor,
    outgoing_key: Tensor,
    intra_scores: Tensor,
    transformed_key: Tensor,
    transformed_value: Tensor,
    states: Tensor,
    state_delta: Tensor,
    #[cfg(feature = "910b-bf16-native")]
    scan_products: Option<Tensor>,
    prior_prediction: Tensor,
    output: Tensor,
    output_bf16: Tensor,
}

impl Chunked {
    pub(super) fn prepare(ctx: &AscendNewContext, tokens: usize) -> Result<Self> {
        // A 528-row prompt fits eleven 48-row tiles without padding.
        let chunk_size = if tokens == 528 {
            LARGE_CHUNK_SIZE
        } else {
            DEFAULT_CHUNK_SIZE
        };
        let chunks = tokens / chunk_size;
        // Retain each nonzero incoming state at the measured geometry so
        // the readouts can use one batched matmul. Other sizes use two slots.
        let batch_prior_outputs = tokens == 528;
        let state_slots = if batch_prior_outputs { chunks - 1 } else { 2 };
        let groups = chunks * HEADS;
        let vector = (groups, chunk_size, WIDTH);
        let gate = (groups, chunk_size, 1);
        let matrix = (groups, chunk_size, chunk_size);
        let tile = (HEADS, chunk_size, WIDTH);
        let allocate = |shape, dtype| ctx.allocate_output(Shape::from(shape), dtype);
        let f32 = |shape| allocate(shape, DType::F32);
        let bf16 = |shape| allocate(shape, DType::BF16);
        let upload_mask = |element: fn(usize, usize) -> f32| {
            let values: Vec<_> = (0..chunk_size)
                .flat_map(|row| (0..chunk_size).map(move |col| element(row, col)))
                .collect();
            let mask = Tensor::from_f32((1, chunk_size, chunk_size), &values)?;
            ctx.retain_output(&to_npu(&mask, ctx.device_id())?)
        };
        Ok(Self {
            chunk_size,
            chunks,
            batch_prior_outputs,
            qk_bf16: bf16((2 * groups, chunk_size, WIDTH))?,
            qk: f32((2 * groups, chunk_size, WIDTH))?,
            value_bf16: bf16(vector)?,
            beta_bf16: bf16(gate)?,
            value: f32(vector)?,
            beta: f32(gate)?,
            log_decay: f32(gate)?,
            cumulative: f32(gate)?,
            exp_cumulative: f32(gate)?,
            exp_last: f32((groups, 1, 1))?,
            prefix_sum: upload_mask(|row, col| u8::from(row <= col) as f32)?,
            causal: upload_mask(|row, col| u8::from(row >= col) as f32)?,
            negative_strict_lower: upload_mask(|row, col| -(u8::from(row > col) as f32))?,
            identity: upload_mask(|row, col| u8::from(row == col) as f32)?,
            #[cfg(feature = "910b-bf16-native")]
            transpose_offsets: if chunk_size == LARGE_CHUNK_SIZE {
                Some(super::decay::prepare_transpose_offsets(ctx)?)
            } else {
                None
            },
            #[cfg(feature = "910b-bf16-native")]
            gate_transpose_offsets: if chunk_size == LARGE_CHUNK_SIZE {
                Some(super::gates::prepare_transpose_offsets(ctx)?)
            } else {
                None
            },
            #[cfg(feature = "910b-bf16-native")]
            outgoing_decay: if chunk_size == LARGE_CHUNK_SIZE {
                Some(f32(gate)?)
            } else {
                None
            },
            decay: f32(matrix)?,
            matrices: [f32(matrix)?, f32(matrix)?, f32(matrix)?, f32(matrix)?],
            weighted_key: f32(vector)?,
            weighted_value: f32(vector)?,
            scaled_query: f32(vector)?,
            incoming_query: f32(vector)?,
            outgoing_key: f32(vector)?,
            intra_scores: f32(matrix)?,
            transformed_key: f32(vector)?,
            transformed_value: f32(vector)?,
            states: f32((state_slots * HEADS, WIDTH, WIDTH))?,
            state_delta: f32((HEADS, WIDTH, WIDTH))?,
            #[cfg(feature = "910b-bf16-native")]
            scan_products: if batch_prior_outputs && super::super::supports_910b4_1_kernels() {
                Some(f32(((chunks - 2) * HEADS, WIDTH, WIDTH))?)
            } else {
                None
            },
            prior_prediction: f32(tile)?,
            output: f32(vector)?,
            output_bf16: bf16(vector)?,
        })
    }

    pub(super) fn enqueue(
        &self,
        ctx: &AscendNewContext,
        stream: &StreamOps,
        vectors: Vectors,
        gates: Gates,
        readout: Readout,
    ) -> Result<()> {
        let chunk_size = self.chunk_size;
        let chunks = self.chunks;
        let groups = chunks * HEADS;
        let vector = (groups, chunk_size, WIDTH);
        let tile = (HEADS, chunk_size, WIDTH);
        let gate_shape = (chunks, chunk_size, HEADS);
        let activations = (chunks, chunk_size, HEADS, WIDTH);
        let ptr = |tensor: &Tensor| {
            address(ctx, tensor, tensor.shape().dims(), tensor.dtype()).map(|range| range.start)
        };
        let desc = |tensor: &Tensor| describe(ptr(tensor)?, tensor.shape(), tensor.dtype());
        let view = |tensor: &Tensor, shape: Shape| {
            debug_assert_eq!(shape.numel(), tensor.numel());
            describe(ptr(tensor)?, &shape, tensor.dtype())
        };
        let slot_ptr = |tensor: &Tensor, index: usize, shape: &Shape| {
            let bytes = shape.numel() * tensor.dtype().size_in_bytes();
            debug_assert!((index + 1) * bytes <= tensor.size_in_bytes());
            Ok::<_, Error>(ptr(tensor)? + index * bytes)
        };
        let slot = |tensor: &Tensor, index: usize, shape: (usize, usize, usize)| {
            let shape = Shape::from(shape);
            describe(slot_ptr(tensor, index, &shape)?, &shape, tensor.dtype())
        };
        // Global layout [chunk, head, token, width] keeps every scan tile dense.
        let scaled_query = desc(&self.scaled_query)?;
        #[cfg(feature = "910b-bf16-native")]
        let native_decay = matches!(&vectors, Vectors::Qkv { .. });
        #[cfg(not(feature = "910b-bf16-native"))]
        let native_decay = false;
        let key_ptr = if native_decay {
            // The native pack puts scaled query in the paired Gram input.
            ptr(&self.scaled_query)?
        } else {
            slot_ptr(&self.qk, 1, &vector.into())?
        };
        match vectors {
            Vectors::Normalized { qk, value } => {
                stream.permute(
                    &describe(
                        qk,
                        &Shape::new(vec![chunks, chunk_size, 2, HEADS, WIDTH]),
                        DType::BF16,
                    )?,
                    &[2, 0, 3, 1, 4],
                    &view(
                        &self.qk_bf16,
                        Shape::new(vec![2, chunks, HEADS, chunk_size, WIDTH]),
                    )?,
                )?;
                stream.permute(
                    &describe(value, &activations.into(), DType::BF16)?,
                    &[0, 2, 1, 3],
                    &view(&self.value_bf16, (chunks, HEADS, chunk_size, WIDTH).into())?,
                )?;
                stream.cast(&desc(&self.qk_bf16)?, &desc(&self.qk)?, DType::F32)?;
                stream.cast(&desc(&self.value_bf16)?, &desc(&self.value)?, DType::F32)?;
                stream.scale(&slot(&self.qk, 0, vector)?, query_scale(), &scaled_query)?;
            }
            #[cfg(feature = "910b-bf16-native")]
            Vectors::Qkv { .. } => {}
        }
        let cumulative = desc(&self.cumulative)?;
        let exp_cumulative = desc(&self.exp_cumulative)?;
        #[cfg(feature = "910b-bf16-native")]
        let outgoing_decay;
        match gates {
            Gates::Prepared { beta, log_decay } => {
                #[cfg(feature = "910b-bf16-native")]
                {
                    outgoing_decay = 0;
                }
                stream.permute(
                    &describe(beta, &gate_shape.into(), DType::BF16)?,
                    &[0, 2, 1],
                    &view(&self.beta_bf16, (chunks, HEADS, chunk_size).into())?,
                )?;
                stream.permute(
                    &describe(log_decay, &gate_shape.into(), DType::F32)?,
                    &[0, 2, 1],
                    &view(&self.log_decay, (chunks, HEADS, chunk_size).into())?,
                )?;
                stream.cast(&desc(&self.beta_bf16)?, &desc(&self.beta)?, DType::F32)?;
                // Each row is one head and chunk. The upper triangle sums
                // the log decay through each column inclusively.
                stream.matmul(
                    &view(&self.log_decay, (groups, chunk_size).into())?,
                    &view(&self.prefix_sum, (chunk_size, chunk_size).into())?,
                    &view(&self.cumulative, (groups, chunk_size).into())?,
                )?;
                stream.exp(&cumulative, &exp_cumulative)?;
            }
            #[cfg(feature = "910b-bf16-native")]
            Gates::Projected(inputs) => {
                let offsets = self
                    .gate_transpose_offsets
                    .as_ref()
                    .ok_or(Error::Contract("missing delta gate transpose offsets"))?;
                outgoing_decay = ptr(self
                    .outgoing_decay
                    .as_ref()
                    .ok_or(Error::Contract("missing delta outgoing decay buffer"))?)?;
                super::gates::enqueue(
                    ctx,
                    inputs,
                    ptr(offsets)?,
                    ptr(&self.beta)?,
                    ptr(&self.cumulative)?,
                    ptr(&self.exp_cumulative)?,
                    outgoing_decay,
                )?;
            }
        }

        let key = describe(key_ptr, &vector.into(), DType::F32)?;
        let key_transposed = transpose(key_ptr, groups, chunk_size, WIDTH)?;
        let beta = desc(&self.beta)?;
        let cumulative_row = view(&self.cumulative, (groups, 1, chunk_size).into())?;
        let causal = desc(&self.causal)?;
        let decay = desc(&self.decay)?;
        let [first, second, third, fourth] = self.matrices.each_ref().map(desc);
        let (first, second, third, fourth) = (first?, second?, third?, fourth?);
        if !native_decay {
            stream.subtract(&cumulative, &cumulative_row, &first)?;
            // Mask before exp so strong decays cannot overflow in the upper triangle.
            stream.multiply(&first, &causal, &second)?;
            stream.exp(&second, &first)?;
            stream.multiply(&first, &causal, &decay)?;
        }

        let weighted_key = desc(&self.weighted_key)?;
        let weighted_value = desc(&self.weighted_value)?;
        if !native_decay {
            stream.multiply(&key, &beta, &weighted_key)?;
            stream.multiply(&desc(&self.value)?, &beta, &weighted_value)?;
            stream.matmul(&weighted_key, &key_transposed, &first)?;
            stream.multiply(&decay, &desc(&self.negative_strict_lower)?, &second)?;
            stream.multiply(&first, &second, &third)?;
            stream.add(&desc(&self.identity)?, &third, &fourth)?;
        }
        #[cfg(feature = "910b-bf16-native")]
        if let Vectors::Qkv {
            qkv,
            taps,
            eps,
            gate,
        } = vectors
        {
            debug_assert_eq!(chunks * chunk_size, super::qkv_pack::TOKENS);
            super::qkv_pack::enqueue(
                ctx,
                super::qkv_pack::Buffers {
                    qkv,
                    beta: ptr(&self.beta)?,
                    cumulative: ptr(&self.cumulative)?,
                    exp_cumulative: ptr(&self.exp_cumulative)?,
                    outgoing_decay,
                    gram_input: ptr(&self.qk)?,
                    key: key_ptr,
                    weighted_value: ptr(&self.weighted_value)?,
                    exp_weighted_key: ptr(&self.value)?,
                    incoming_query: ptr(&self.incoming_query)?,
                    outgoing_key: ptr(&self.outgoing_key)?,
                },
                taps,
                eps,
                gate,
            )?;
            // Weighted key and scaled query share the right-hand key operand.
            // The final readout buffer is idle until after the Gram pair is consumed.
            let gram_input = view(&self.qk, (groups, 2 * chunk_size, WIDTH).into())?;
            let gram_shape = (groups, 2 * chunk_size, chunk_size);
            let gram_products = slot(&self.output, 0, gram_shape)?;
            stream.matmul(&gram_input, &key_transposed, &gram_products)?;
            super::decay::enqueue(
                ctx,
                super::decay::Buffers {
                    cumulative: ptr(&self.cumulative)?,
                    causal: ptr(&self.causal)?,
                    negative_strict_lower: ptr(&self.negative_strict_lower)?,
                    identity: ptr(&self.identity)?,
                    transpose_offsets: ptr(self
                        .transpose_offsets
                        .as_ref()
                        .ok_or(Error::Contract("missing delta transpose offsets"))?)?,
                    gram_products: ptr(&self.output)?,
                    scores: ptr(&self.decay)?,
                    inverse: ptr(&self.matrices[3])?,
                },
            )?;
        }

        let series_product = desc(&self.intra_scores)?;
        let (inverse, score_scratch) = if native_decay {
            (&fourth, &third)
        } else {
            // A = -tril(beta*K*K^T * decay, -1), so A^chunk_size = 0.
            // Starting with I+A, double the series until it includes A^(chunk_size-1).
            let inverse_steps = chunk_size.next_power_of_two().ilog2() - 1;
            let reuse_last_product = chunk_size == LARGE_CHUNK_SIZE;
            let (mut power, mut inverse, mut next_power, mut next_inverse) =
                (&third, &fourth, &first, &second);
            for _ in 0..(inverse_steps - u32::from(reuse_last_product)) {
                stream.matmul(power, power, next_power)?;
                stream.matmul(next_power, inverse, &series_product)?;
                stream.add(inverse, &series_product, next_inverse)?;
                std::mem::swap(&mut power, &mut next_power);
                std::mem::swap(&mut inverse, &mut next_inverse);
            }
            if reuse_last_product {
                // A^48 = 0. The previous step left A^16 * (I + ... + A^15)
                // in series_product. Multiplying it by A^16 adds powers 32 through 47
                // without forming A^32 or multiplying it by the full 32-term series.
                stream.matmul(power, &series_product, next_power)?;
                stream.add(inverse, next_power, next_inverse)?;
                inverse = next_inverse;
            }
            (inverse, next_power)
        };

        // The native pack writes beta*K*exp(cumulative) into the value scratch.
        // The CANN path uses the outgoing-key buffer until its final contents are ready.
        let exp_weighted_key = if native_decay {
            desc(&self.value)?
        } else {
            let scratch = desc(&self.outgoing_key)?;
            stream.multiply(&weighted_key, &exp_cumulative, &scratch)?;
            scratch
        };
        stream.matmul(inverse, &exp_weighted_key, &desc(&self.transformed_key)?)?;
        stream.matmul(inverse, &weighted_value, &desc(&self.transformed_value)?)?;
        if !native_decay {
            stream.multiply(&scaled_query, &exp_cumulative, &desc(&self.incoming_query)?)?;
        }
        // The last prefix factor decays the incoming state.
        let last_row = (chunk_size - 1) as i64;
        let end = chunk_size as i64;
        let scores = if native_decay {
            &decay
        } else {
            stream.matmul(&scaled_query, &key_transposed, score_scratch)?;
            stream.multiply(score_scratch, &decay, &series_product)?;
            &series_product
        };
        if !native_decay {
            stream.slice(&exp_cumulative, 1, last_row, end, &desc(&self.exp_last)?)?;
            // Pack each token's decay to the chunk boundary in the dead log-decay buffer.
            stream.slice(
                &decay,
                1,
                last_row,
                end,
                &view(&self.log_decay, (groups, 1, chunk_size).into())?,
            )?;
            stream.multiply(&key, &desc(&self.log_decay)?, &desc(&self.outgoing_key)?)?;
        }

        let tile_shape = Shape::from(tile);
        // The batched transform overwrites every residual tile each invocation.
        // Subtract each incoming-state prediction in place during the scan.
        let residuals = &self.transformed_value;
        let prior_outputs = &self.weighted_key;
        #[cfg(feature = "910b-bf16-native")]
        if native_decay {
            debug_assert!(self.batch_prior_outputs && chunk_size == LARGE_CHUNK_SIZE);
            super::scan::enqueue(
                ctx,
                stream,
                super::scan::Buffers {
                    outgoing_key: ptr(&self.outgoing_key)?,
                    transformed_key: ptr(&self.transformed_key)?,
                    residuals: ptr(residuals)?,
                    exp_cumulative: ptr(&self.exp_cumulative)?,
                    states: ptr(&self.states)?,
                    products: ptr(self
                        .scan_products
                        .as_ref()
                        .ok_or(Error::Contract("missing delta scan products"))?)?,
                    state_projection: ptr(&self.state_delta)?,
                    predictions: ptr(&self.value)?,
                },
            )?;
        }
        if !native_decay {
            let prediction = desc(&self.prior_prediction)?;
            let state_delta = desc(&self.state_delta)?;
            let outgoing_tile = |chunk| {
                transpose(
                    slot_ptr(&self.outgoing_key, chunk, &tile_shape)?,
                    HEADS,
                    chunk_size,
                    WIDTH,
                )
            };
            // The first residual sees zero incoming state.
            let state_shape = (HEADS, WIDTH, WIDTH);
            let mut state = slot(&self.states, 0, state_shape)?;
            stream.matmul(&outgoing_tile(0)?, &slot(residuals, 0, tile)?, &state)?;
            for chunk in 1..chunks {
                let residual = slot(residuals, chunk, tile)?;
                stream.matmul(
                    &slot(&self.transformed_key, chunk, tile)?,
                    &state,
                    &prediction,
                )?;
                stream.add_scaled_inplace(&residual, &prediction, -1.0)?;
                if !self.batch_prior_outputs {
                    stream.matmul(
                        &slot(&self.incoming_query, chunk, tile)?,
                        &state,
                        &slot(prior_outputs, chunk, tile)?,
                    )?;
                }
                if chunk + 1 < chunks {
                    stream.matmul(&outgoing_tile(chunk)?, &residual, &state_delta)?;
                    let next_slot = if self.batch_prior_outputs {
                        chunk
                    } else {
                        chunk % 2
                    };
                    let next_state = slot(&self.states, next_slot, state_shape)?;
                    stream.add_product(
                        &state_delta,
                        &state,
                        &slot(&self.exp_last, chunk, (HEADS, 1, 1))?,
                        &next_state,
                    )?;
                    state = next_state;
                }
            }
        }

        // The first readout has no incoming-state contribution.
        let suffix = Shape::from(((chunks - 1) * HEADS, chunk_size, WIDTH));
        let prior_ptr = slot_ptr(prior_outputs, 1, &tile_shape)?;
        if self.batch_prior_outputs {
            // State slot i is the state entering query tile i + 1.
            let query_ptr = slot_ptr(&self.incoming_query, 1, &tile_shape)?;
            stream.matmul(
                &describe(query_ptr, &suffix, DType::F32)?,
                &desc(&self.states)?,
                &describe(prior_ptr, &suffix, DType::F32)?,
            )?;
        }
        stream.matmul(scores, &desc(residuals)?, &desc(&self.output)?)?;
        let output = match readout {
            Readout::Plain(output) => output,
            #[cfg(feature = "910b-bf16-native")]
            Readout::Gated {
                output,
                gate,
                weight,
                eps,
            } => {
                debug_assert!(self.batch_prior_outputs && chunk_size == LARGE_CHUNK_SIZE);
                return super::readout::enqueue(
                    ctx,
                    ptr(&self.output)?,
                    prior_ptr,
                    gate,
                    weight,
                    output,
                    eps,
                );
            }
        };
        stream.add_scaled_inplace(
            &describe(slot_ptr(&self.output, 1, &tile_shape)?, &suffix, DType::F32)?,
            &describe(prior_ptr, &suffix, DType::F32)?,
            1.0,
        )?;
        stream.cast(&desc(&self.output)?, &desc(&self.output_bf16)?, DType::BF16)?;
        stream.permute(
            &view(&self.output_bf16, (chunks, HEADS, chunk_size, WIDTH).into())?,
            &[0, 2, 1, 3],
            &describe(output, &activations.into(), DType::BF16)?,
        )
    }
}
