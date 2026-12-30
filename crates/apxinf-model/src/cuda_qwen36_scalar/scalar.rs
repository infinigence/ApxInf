use super::{
    attention_backend::Qwen35Fp8AttentionBackend,
    config::Qwen35MoeConfig,
    decoder::Qwen35Decoder,
    device_weights::{load_qwen35_device_weights, Qwen35DeviceWeights},
    execution::{Qwen35ActivationStorage, Qwen35ExecutionOptions},
    loader::Qwen35SafetensorsLoader,
    session::Qwen35Session,
    vision::{self, Qwen35VisionEncoder},
};
use crate::{vision_preprocess::VisionContract, LlmInput, LlmTrait, LoadOptions, LoadedModel};
use apxinf_core::{Backend, DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{transfers, CudaBuffer, CudaContext};
use apxinf_loader::ModelConfig;
use std::{collections::HashMap, path::Path, sync::Arc};

struct ScalarVision {
    config: vision::VisionConfig,
    contract: VisionContract,
}

impl ScalarVision {
    fn from_checkpoint(
        root: &Path,
        config: &Qwen35MoeConfig,
        activation: Qwen35ActivationStorage,
    ) -> Result<Self> {
        let tower = config
            .vision_config
            .as_ref()
            .ok_or(Error::Contract("35B visual weights require vision_config"))?;
        tower.validate()?;
        // The shared processor emits BF16 or F32. Cast F32 directly to FP16
        // on upload to avoid rounding FP16 inputs through BF16.
        let pixels = match activation {
            Qwen35ActivationStorage::Fp16 => DType::F32,
            Qwen35ActivationStorage::Bf16 => DType::BF16,
        };
        let contract =
            VisionContract::from_dir(root, "qwen36-35b-a3b", vision::MAX_IMAGES, pixels)?;
        if contract.image_token_id != vision::IMAGE_TOKEN_ID
            || config.vision_start_token_id != Some(248053)
            || config.vision_end_token_id != Some(248054)
        {
            return Err(Error::Contract(
                "35B image token IDs do not match the vision position layout",
            ));
        }
        Ok(Self {
            config: tower.clone(),
            contract,
        })
    }
}

struct Scalar {
    session: Qwen35Session<Qwen35Fp8AttentionBackend>,
    decoder: Qwen35Decoder,
    weights: Qwen35DeviceWeights,
    backend: Arc<dyn Backend>,
    vocab_size: usize,
    reset_error: Option<String>,
    decode_logits_cache: Option<CudaBuffer>,
    checkpoint: std::path::PathBuf,
    vision: Option<ScalarVision>,
    encoder: Option<Qwen35VisionEncoder>,
    encoder_budget: usize,
    ctx: Arc<CudaContext>,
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
        let execution = Qwen35ExecutionOptions::scalar_variant(options.model_variant.as_deref())
            .map_err(Error::Other)?;
        let storage = execution.activation_storage.tensor_dtype();
        execution.validate().map_err(Error::Other)?;
        let recipe = crate::auto::cuda_recipe_options(options)?;
        let loader = Qwen35SafetensorsLoader::open(&config, path)?;
        let vision = if loader.has_vision_weights()? {
            Some(ScalarVision::from_checkpoint(
                root,
                &config,
                execution.activation_storage,
            )?)
        } else {
            None
        };
        let ctx =
            CudaContext::new_with_recipe_options(ordinal, recipe.online_tune, recipe.cache_dir)
                .map_err(Error::Cuda)?;
        let weights = load_qwen35_device_weights(&ctx, &config, loader, execution)?;
        let dynamic = execution.uses_thor_dynamic_fp8_decode(ordinal, capacity);
        let decoder = Qwen35Decoder::with_execution(&config, dynamic)?
            .with_bf16_decode_graphs(execution.uses_thor_bf16_decode_graphs(
                ordinal,
                ctx.caps().sm,
                capacity,
            ))
            .with_storage(storage);
        let attention =
            Qwen35Fp8AttentionBackend::with_kv_cache(&config, execution.kv_cache, None)?
                .with_storage(storage);
        let session = Qwen35Session::new(&ctx, &decoder, &weights, attention, capacity)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(Scalar {
            checkpoint: path.to_owned(),
            vision,
            encoder: None,
            encoder_budget: options.encoder_cache_budget_bytes.unwrap_or(0),
            session,
            decoder,
            weights,
            backend,
            ctx: Arc::new(ctx),
            vocab_size: config.text_config.vocab_size,
            reset_error: None,
            decode_logits_cache: None,
        })
    }
    // Keep the vision tower off the device for text-only requests.
    fn ensure_encoder(&mut self) -> Result<&mut Qwen35VisionEncoder> {
        if self.encoder.is_none() {
            let vision = self
                .vision
                .as_ref()
                .ok_or(Error::Contract("checkpoint has no vision tower"))?;
            let mut reader =
                apxinf_loader::safetensors::NativeSafetensorsReader::open_path(&self.checkpoint)
                    .map_err(Error::Other)?;
            let names: Vec<_> = reader
                .tensor_names()
                .filter(|n| n.starts_with("model.visual."))
                .map(str::to_owned)
                .collect();
            let mut tensors = HashMap::new();
            for name in names {
                let tensor = reader.load_tensor(&name).map_err(Error::Other)?;
                tensors.insert(name, tensor);
            }
            self.encoder = Some(Qwen35VisionEncoder::with_storage(
                self.ctx.clone(),
                &vision.config,
                &tensors,
                self.weights.embedding.dtype(),
                crate::bounded_cache::CacheLimits {
                    max_bytes: self.encoder_budget,
                    ..vision::DEFAULT_ENCODER_CACHE_LIMITS
                },
            )?);
        }
        Ok(self.encoder.as_mut().expect("encoder initialized"))
    }
    fn allocate_decode_logits(&mut self, rows: usize) -> Result<Tensor> {
        let (_, total_bytes) = decode_logits_layout(rows, self.vocab_size)?;
        // The synchronous sampler drops each row before requesting another.
        // A caller retaining a forward result (or any view) needs fresh storage.
        let buffer = match self.decode_logits_cache.take() {
            Some(buffer) if buffer.len() == total_bytes && buffer.is_uniquely_owned() => buffer,
            _ => CudaBuffer::alloc(total_bytes, self.ctx.device_id()).map_err(Error::Cuda)?,
        };
        // copy_decode_logits_row fills every row before the result is published.
        let output = buffer
            .as_tensor(
                Shape::new(vec![rows, self.vocab_size]),
                self.weights.embedding.dtype(),
            )
            .map_err(Error::Cuda)?;
        self.decode_logits_cache = Some(buffer);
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
            self.session.clear_image_positions();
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
        let ids = input.token_ids;
        if ids.is_empty()
            || ids.len() > self.session.capacity()
            || ids.iter().any(|&id| id as usize >= self.vocab_size)
        {
            return Err(Error::Contract(
                "invalid token IDs or KV capacity exceeded".into(),
            ));
        }
        if let Some(image) = input.image {
            let positions = super::vision_input::ImagePositions::new(ids, image.grid_thw)?;
            // Reject invalid input before paying for the first weight upload.
            // A loaded encoder already checks the pixels on every encode.
            if self.encoder.is_none() {
                vision::validate_input(image.pixel_values, image.grid_thw)?;
            }
            let features = self
                .ensure_encoder()?
                .encode(image.pixel_values, image.grid_thw)?
                .clone();
            let embeddings =
                vision::embed_and_replace(&self.ctx, &self.weights.embedding, ids, &features)?;
            return Ok(self
                .session
                .prefill_image(
                    &self.ctx,
                    &self.decoder,
                    &self.weights,
                    ids,
                    &embeddings,
                    positions,
                )?
                .logits);
        }
        self.session.clear_image_positions();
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
    fn capabilities(&self) -> crate::LlmCapabilities {
        if self.vision_contract().is_some() {
            crate::LlmCapabilities::VISION
        } else {
            crate::LlmCapabilities::TEXT_ONLY
        }
    }
    fn vision_contract(&self) -> Option<&VisionContract> {
        self.vision.as_ref().map(|vision| &vision.contract)
    }
    fn reset(&mut self) {
        self.session.clear_image_positions();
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
    fn checkpoint_vision_prepares_ordered_images_for_both_activations() -> Result<()> {
        use crate::vision_preprocess::DecodedImage;
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut raw = super::super::config::tests::valid_value();
        raw["vision_start_token_id"] = json!(248053);
        raw["vision_end_token_id"] = json!(248054);
        raw["image_token_id"] = json!(248056);
        raw["vision_config"] = json!({
            "depth":27, "hidden_size":1152, "intermediate_size":4304, "num_heads":16,
            "in_channels":3, "out_hidden_size":2048, "patch_size":16, "spatial_merge_size":2,
            "temporal_patch_size":2, "num_position_embeddings":2304,
            "hidden_act":"gelu_pytorch_tanh", "dtype":"bfloat16", "model_type":"qwen3_5_moe_vision"
        });
        let path = root.join("config.json");
        fs::write(&path, raw.to_string()).unwrap();
        let config = Qwen35MoeConfig::from_json_file(&path)?;
        let load = |activation| ScalarVision::from_checkpoint(root, &config, activation);
        assert!(load(Qwen35ActivationStorage::Fp16).is_err());
        fs::write(
            root.join("preprocessor_config.json"),
            json!({
                "size":{"shortest_edge":65536,"longest_edge":16777216},
                "patch_size":16, "temporal_patch_size":2, "merge_size":2,
                "image_mean":[0.5,0.5,0.5], "image_std":[0.5,0.5,0.5],
                "image_processor_type":"Qwen2VLImageProcessorFast"
            })
            .to_string(),
        )
        .unwrap();
        let image = |width| DecodedImage {
            rgb: vec![128; width * 256 * 3],
            width,
            height: 256,
        };
        let images = [image(256), image(512)];
        let prompt = [248053, 248056, 248054, 10, 248053, 248056, 248054, 11];
        for (activation, pixels) in [
            (Qwen35ActivationStorage::Fp16, DType::F32),
            (Qwen35ActivationStorage::Bf16, DType::BF16),
        ] {
            let contract = load(activation)?.contract;
            assert!(contract.prepare(&prompt, &images, 197).is_err());
            let prepared = contract.prepare(&prompt, &images, 198)?;
            assert_eq!(prepared.tokens.len(), 198);
            assert_eq!(prepared.grid, [[1, 16, 16], [1, 16, 32]]);
            assert_eq!(prepared.pixels.dtype(), pixels);
            vision::validate_input(&prepared.pixels, &prepared.grid)?;
            super::super::vision_input::ImagePositions::new(&prepared.tokens, &prepared.grid)?;
        }
        raw["image_token_id"] = json!(42);
        fs::write(path, raw.to_string()).unwrap();
        assert!(load(Qwen35ActivationStorage::Fp16).is_err());
        Ok(())
    }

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
            let resets = model.session.reset_count;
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
            assert_eq!(model.session.reset_count, resets);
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

    // CASE.json contains [input_ids, image_grid_thw]. CASE.bin contains
    // the matching flattened HF pixel_values in little-endian float32.
    // Keep tuning in a separate process. Each timed run forces fresh vision
    // computation while retaining its prepared graph and decoder storage.
    #[test]
    #[ignore = "requires Thor, QWEN36_CHECKPOINT, KV, CASE, OUTPUT and RECIPES"]
    fn multimodal_acceptance() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::ImageInput;

        use std::fs;
        let path = env::var("QWEN36_CHECKPOINT")?;
        let kv = env::var("KV")?;
        let tune = env::var_os("TUNE").is_some();
        let dir = env::var("RECIPES")?;
        let base = env::var("CASE")?;
        let (ids, grids): (Vec<u32>, Vec<[u32; 3]>) =
            serde_json::from_slice(&fs::read(format!("{base}.json"))?)?;
        let data = fs::read(format!("{base}.bin"))?;
        assert_eq!(data.len() % (1536 * 4), 0);
        let values: Vec<_> = data
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        let pixels = apxinf_core::Tensor::from_f32(vec![values.len() / 1536, 1536], &values)?;
        let n: usize = env::var("OUTPUT")?.parse()?;
        assert!(n >= 2);
        let mut model = Scalar::open(
            Path::new(&path),
            Device::Cuda(0),
            Arc::new(apxinf_cpu::CpuBackend),
            &LoadOptions {
                max_kv_cache_capacity: Some(4096),
                model_variant: Some(kv),
                autotune: tune,
                tuning_path: Some(dir.into()),
                ..Default::default()
            },
        )?;
        assert!(model.capabilities().image);
        let mut canonical = None;
        for i in 0..if tune { 1 } else { 12 } {
            model.reset();
            let resets = model.session.reset_count;
            let t = Instant::now();
            let logits =
                model.prefill(LlmInput::with_image(&ids, ImageInput::new(&pixels, &grids)))?;
            let host = apxinf_cuda_new::transfers::to_cpu(&logits)?.to_f32_vec()?;
            let tt = t.elapsed().as_secs_f64() * 1000.;
            assert_eq!(model.session.reset_count, resets);
            assert!(host.iter().all(|x| x.is_finite()));
            let first = host
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            let start = Instant::now();
            let ctx = &model.ctx;
            let next = CudaBuffer::alloc_zeros_async(4, ctx.device_id(), ctx.stream())
                .map_err(Error::Cuda)?
                .as_tensor(Shape::new(vec![1]), DType::I32)
                .map_err(Error::Cuda)?;
            let mut tokens = Vec::with_capacity(n);
            tokens.push(first);
            while tokens.len() < n {
                let step = model.session.decode(
                    ctx,
                    &model.decoder,
                    &model.weights,
                    *tokens.last().unwrap(),
                )?;
                step.enqueue_greedy_token_ids(ctx, &next, 0)?;
                ctx.synchronize().map_err(Error::Cuda)?;
                tokens.push(transfers::to_cpu(&next)?.as_i32()?[0] as u32);
            }
            let ms = start.elapsed().as_secs_f64() * 1000. / (n - 1) as f64;
            let hash = host
                .iter()
                .fold(0u64, |a, b| a.wrapping_mul(16777619) ^ b.to_bits() as u64);
            assert_eq!(&tokens, canonical.get_or_insert_with(|| tokens.clone()));
            println!(
                "ROW {}",
                serde_json::json!({"i":i,"tt":tt,"ms":ms,"hash":hash,"tokens":tokens})
            );
            assert_eq!(
                model.encoder.as_ref().unwrap().cache_info().encoded_images,
                (i + 1) * grids.len() as u64
            );
            if i == 11 {
                // Check opt-in reuse outside the timed, uncached comparison.
                model
                    .encoder
                    .as_mut()
                    .unwrap()
                    .set_cache_limits(vision::DEFAULT_ENCODER_CACHE_LIMITS)?;
                model.reset();
                let cold =
                    model.prefill(LlmInput::with_image(&ids, ImageInput::new(&pixels, &grids)))?;
                assert_eq!(host, transfers::to_cpu(&cold)?.to_f32_vec()?);
                model.reset();
                let again =
                    model.prefill(LlmInput::with_image(&ids, ImageInput::new(&pixels, &grids)))?;
                assert_eq!(host, transfers::to_cpu(&again)?.to_f32_vec()?);
                assert_eq!(
                    model.encoder.as_ref().unwrap().cache_info().cache.hits,
                    grids.len() as u64
                );
            }
        }
        Ok(())
    }
}
