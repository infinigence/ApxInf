use super::{
    attention_backend::Qwen35Fp8AttentionBackend,
    config::Qwen35MoeConfig,
    decoder::Qwen35Decoder,
    device_weights::{upload_qwen35_device_weights_with_options, Qwen35DeviceWeights},
    execution::{Qwen35ExecutionOptions, Qwen35KvCacheDType},
    loader::load_qwen35_runtime_weights,
    session::Qwen35Session,
};
use crate::{LlmInput, LlmTrait, LoadOptions, LoadedModel};
use apxinf_core::{Backend, DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{transfers, CudaBuffer, CudaContext};
use apxinf_loader::ModelConfig;
use std::{cell::RefCell, collections::HashMap, path::Path, sync::Arc};

struct Scalar {
    session: Qwen35Session<Qwen35Fp8AttentionBackend>,
    decoder: Qwen35Decoder,
    weights: Qwen35DeviceWeights,
    backend: Arc<dyn Backend>,
    vocab_size: usize,
    reset_error: Option<String>,
    decode_logits_cache: RefCell<Option<(usize, Tensor)>>,
    ctx: CudaContext,
}

pub(crate) fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    Ok(LoadedModel::text(Box::new(Scalar::open(
        path, device, backend, options,
    )?)))
}

impl Scalar {
    fn open(
        path: &Path,
        device: Device,
        backend: Arc<dyn Backend>,
        options: &LoadOptions,
    ) -> Result<Self> {
        let Device::Cuda(ordinal) = device else {
            return Err(Error::Contract("35B requires CUDA".into()));
        };
        let root = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new("."))
        };
        let config = Qwen35MoeConfig::from_json_file(&root.join("config.json"))?;
        let limit = config.text_config.max_position_embeddings;
        let capacity = options.max_kv_cache_capacity.unwrap_or(4096.min(limit));
        if capacity == 0 || capacity > limit {
            return Err(Error::Other(format!("KV capacity must be in 1..={limit}")));
        }
        let kv_cache = match options.model_variant.as_deref() {
            None | Some("auto" | "bf16") => Qwen35KvCacheDType::Bf16,
            Some("fp8_dynamic") => Qwen35KvCacheDType::Fp8Dynamic,
            Some(other) => return Err(Error::Other(format!("unsupported 35B KV variant {other}"))),
        };
        let execution = Qwen35ExecutionOptions {
            kv_cache,
            ..Default::default()
        };
        execution.validate().map_err(Error::Other)?;
        let recipe = crate::auto::cuda_recipe_options(options)?;
        let ctx =
            CudaContext::new_with_recipe_options(ordinal, recipe.online_tune, recipe.cache_dir)
                .map_err(Error::Cuda)?;
        let (tensors, _) =
            apxinf_loader::safetensors::load_native_path(path).map_err(Error::Other)?;
        let host = load_qwen35_runtime_weights(&config, tensors)?;
        let weights = upload_qwen35_device_weights_with_options(&ctx, &config, host, execution)?;
        let dynamic = execution.uses_thor_dynamic_fp8_decode(ordinal, capacity);
        let decoder = Qwen35Decoder::with_execution(&config, dynamic)?.with_bf16_decode_graphs(
            execution.uses_thor_bf16_decode_graphs(ordinal, ctx.caps().sm, capacity),
        );
        let attention = Qwen35Fp8AttentionBackend::with_kv_cache(&config, kv_cache, None)?;
        let session = Qwen35Session::new(&ctx, &decoder, &weights, attention, capacity)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(Scalar {
            session,
            decoder,
            weights,
            backend,
            ctx,
            vocab_size: config.text_config.vocab_size,
            reset_error: None,
            decode_logits_cache: RefCell::new(None),
        })
    }
    fn allocate_decode_logits(&self, rows: usize) -> Result<Tensor> {
        // Every row is fully overwritten by copy_decode_logits_row before any
        // reader sees it, so the reused buffer does not need re-zeroing.
        if let Some((cached_rows, tensor)) = self.decode_logits_cache.borrow().as_ref() {
            if *cached_rows == rows {
                return Ok(tensor.clone());
            }
        }
        let (_, total_bytes) = decode_logits_layout(rows, self.vocab_size)?;
        let output =
            CudaBuffer::alloc_zeros_async(total_bytes, self.ctx.device_id(), self.ctx.stream())
                .map_err(Error::Cuda)?
                .as_tensor(
                    Shape::new(vec![rows, self.vocab_size]),
                    self.weights.embedding.dtype(),
                )
                .map_err(Error::Cuda)?;
        *self.decode_logits_cache.borrow_mut() = Some((rows, output.clone()));
        Ok(output)
    }

    fn copy_decode_logits_row(&self, output: &Tensor, row: usize, logits: &Tensor) -> Result<()> {
        let rows = output
            .shape()
            .dims()
            .first()
            .copied()
            .ok_or_else(|| Error::Other("Qwen3.5 logits output must be rank-2".into()))?;
        let (row_bytes, _) = decode_logits_layout(rows, self.vocab_size)?;
        if output.dtype() != self.weights.embedding.dtype()
            || output.shape().dims() != [rows, self.vocab_size]
            || logits.dtype() != self.weights.embedding.dtype()
            || logits.shape().dims() != [1, self.vocab_size]
            || row >= rows
        {
            return Err(Error::Other(
                "Qwen3.5 scalar decode returned malformed logits".into(),
            ));
        }
        let destination = CudaBuffer::from_tensor(output)
            .map_err(Error::Cuda)?
            .view(row * row_bytes, row_bytes)
            .map_err(Error::Cuda)?
            .as_tensor(
                Shape::new(vec![1, self.vocab_size]),
                self.weights.embedding.dtype(),
            )
            .map_err(Error::Cuda)?;
        transfers::copy_cuda_to_cuda(&self.ctx, logits, &destination)
    }
}
fn decode_logits_layout(rows: usize, vocab_size: usize) -> Result<(usize, usize)> {
    if rows == 0 || vocab_size == 0 {
        return Err(Error::Other(
            "Qwen3.5 decode logits dimensions must be non-zero".into(),
        ));
    }
    let row_bytes = vocab_size
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| Error::Other("Qwen3.5 logits row size overflow".into()))?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Other("Qwen3.5 logits allocation overflow".into()))?;
    Ok((row_bytes, total_bytes))
}

impl LlmTrait for Scalar {
    fn load(
        _config: ModelConfig,
        _weights: HashMap<String, Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(Error::Contract(
            "Qwen3.5 MoE requires its exact nested config; load it through AutoModel",
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        if let Some(error) = self.reset_error.take() {
            return Err(Error::Other(format!(
                "Qwen3.5 session reset failed before inference: {error}"
            )));
        }
        if token_ids.is_empty() {
            return Err(Error::Other("Qwen3.5 forward requires token IDs".into()));
        }
        let start = usize::try_from(start_pos)
            .map_err(|_| Error::Other("Qwen3.5 start position does not fit usize".into()))?;
        if start > self.session.capacity()
            || token_ids.len() > self.session.capacity() - start
            || token_ids.iter().any(|&id| id as usize >= self.vocab_size)
        {
            return Err(Error::Contract(
                "invalid token IDs or KV capacity exceeded".into(),
            ));
        }
        if start != 0 && self.session.position() != start {
            return Err(Error::Other(format!(
                "Qwen3.5 forward start position {start} does not match committed position {}",
                self.session.position()
            )));
        }

        if start == 0 {
            return Ok(self
                .session
                .prefill(
                    &self.ctx,
                    &self.decoder,
                    &self.weights,
                    token_ids,
                    false,
                    true,
                )?
                .logits);
        }

        // Decode uses one persistent scratch row. Copy each row to the stable
        // result immediately, on the same CUDA stream, before the next decode
        // overwrites that scratch.
        let logits = self.allocate_decode_logits(token_ids.len())?;
        for (row, &token_id) in token_ids.iter().enumerate() {
            let output = self
                .session
                .decode(&self.ctx, &self.decoder, &self.weights, token_id)?;
            self.copy_decode_logits_row(&logits, row, &output.logits)?;
        }
        self.ctx.synchronize().map_err(Error::Cuda)?;
        Ok(logits)
    }

    fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(self.session.capacity())
    }
    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if let Some(message) = self.reset_error.take() {
            return Err(Error::Other(message));
        }
        if input.image.is_some() || input.token_ids.is_empty() {
            return Err(Error::Contract("expected non-empty text tokens".into()));
        }
        let out = self.session.prefill(
            &self.ctx,
            &self.decoder,
            &self.weights,
            input.token_ids,
            false,
            false,
        )?;
        self.ctx.synchronize().map_err(Error::Cuda)?;
        Ok(out.logits)
    }
    fn reset(&mut self) {
        self.reset_error = self.session.reset(&self.ctx).err().map(|e| e.to_string());
    }
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{env, time::Instant};

    #[test]
    #[ignore = "requires QWEN36_CHECKPOINT and a dedicated Thor GPU"]
    fn scalar_context() -> Result<()> {
        let path = env::var("QWEN36_CHECKPOINT").unwrap();
        let value = |name: &str| env::var(name).unwrap().parse::<usize>().unwrap();
        let prefix = value("PREFIX");
        let input = value("INPUT");
        let output = value("OUTPUT");
        let warm = value("WARM");
        let count = value("COUNT");
        let capacity = prefix + input + output + 3;
        let options = LoadOptions {
            max_kv_cache_capacity: Some(capacity),
            model_variant: Some(env::var("KV").unwrap()),
            autotune: env::var_os("TUNE").is_some(),
            tuning_path: Some(env::var("RECIPES").unwrap().into()),
            ..Default::default()
        };
        let mut model = Scalar::open(
            Path::new(&path),
            Device::Cuda(0),
            Arc::new(apxinf_cpu::CpuBackend),
            &options,
        )?;
        assert_eq!(model.sequence_capacity(), Some(capacity));
        assert!(model.forward(&vec![0; capacity + 1], 0).is_err());
        let mut state = 0x35A3_BF04_4096_0001u64;
        let ids: Vec<u32> = (0..prefix + input)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 17) % 247_320) as u32
            })
            .collect();
        let (before, chunk) = ids.split_at(prefix);
        let mut canonical = None;
        let ctx = &model.ctx;
        for i in 0..warm + count {
            model.session.reset(ctx)?;
            if prefix > 0 {
                model
                    .session
                    .prefill(ctx, &model.decoder, &model.weights, before, false, false)?;
            }
            assert_eq!(model.session.position(), prefix);
            let start = Instant::now();
            let first = model
                .session
                .prefill(
                    ctx,
                    &model.decoder,
                    &model.weights,
                    chunk,
                    prefix > 0,
                    false,
                )?
                .greedy_token_ids(ctx)?[0];
            let prefill = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(model.session.position(), prefix + input);
            let start = Instant::now();
            let mut tokens = Vec::with_capacity(output);
            tokens.push(first);
            if output > 1 {
                let next = CudaBuffer::alloc_zeros_async(4, ctx.device_id(), ctx.stream())
                    .map_err(Error::Cuda)?
                    .as_tensor(Shape::new(vec![1]), DType::I32)
                    .map_err(Error::Cuda)?;
                while tokens.len() < output {
                    let step = model.session.decode(
                        ctx,
                        &model.decoder,
                        &model.weights,
                        *tokens.last().unwrap(),
                    )?;
                    step.enqueue_greedy_token_ids(ctx, &next, 0)?;
                    ctx.synchronize().map_err(Error::Cuda)?;
                    tokens.push(u32::try_from(transfers::to_cpu(&next)?.as_i32()?[0]).unwrap());
                }
            }
            let decode = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(model.session.position(), prefix + input + output - 1);
            assert_eq!(&tokens, canonical.get_or_insert_with(|| tokens.clone()));
            println!(
                "{}",
                json!({"warmup":i<warm,"prefill_ms":prefill,"decode_ms":decode,"tokens":tokens})
            );
        }
        Ok(())
    }
}
