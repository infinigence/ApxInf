use super::{
    image_encoder::Qwen35VisionEncoder, vision, VisionConfig, DEFAULT_ENCODER_CACHE_LIMITS,
};
use crate::bounded_cache::CacheLimits;
use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{transfers, CudaContext};
use std::{collections::HashMap, path::Path, sync::Arc};

fn upload(ctx: &CudaContext, host: &Tensor) -> Result<Tensor> {
    let buffer = apxinf_cuda_new::CudaBuffer::alloc(host.size_in_bytes(), ctx.device_id())
        .map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(host.storage().as_cpu().unwrap(), ctx.stream())
        .map_err(Error::Cuda)?;
    buffer
        .as_tensor(host.shape().clone(), host.dtype())
        .map_err(Error::Cuda)
}

fn read(x: &Tensor) -> Result<Vec<u8>> {
    Ok(transfers::to_cpu(x)?.storage().as_cpu().unwrap().to_vec())
}

/// Read only visual payloads from the existing checkpoint, not language weights.
fn visual_tensors(checkpoint: &Path) -> Result<HashMap<String, Tensor>> {
    use apxinf_loader::{safetensors, MappedFile};
    let mut tensors = HashMap::new();
    for path in safetensors::safetensors_files(checkpoint).map_err(Error::Other)? {
        let mapped = MappedFile::open(&path).map_err(Error::Other)?;
        let bytes = mapped.as_ref();
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        for (name, entry) in header.as_object().unwrap() {
            if !name.starts_with("model.visual.") {
                continue;
            }
            assert_eq!(entry["dtype"], "BF16");
            let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone()).unwrap();
            let start = 8 + n + entry["data_offsets"][0].as_u64().unwrap() as usize;
            let end = 8 + n + entry["data_offsets"][1].as_u64().unwrap() as usize;
            tensors.insert(
                name.clone(),
                Tensor::from_raw(
                    Shape::new(shape),
                    DType::BF16,
                    Device::Cpu,
                    bytes[start..end].to_vec(),
                )?,
            );
        }
    }
    assert_eq!(tensors.len(), 333);
    Ok(tensors)
}

#[test]
#[ignore = "requires real Qwen3.6-35B-A3B visual weights and CUDA"]
fn real_visual_encoder_cache_graph_and_output_ownership() -> Result<()> {
    check_encoder(DType::BF16)
}

#[test]
#[ignore = "requires real Qwen3.6-35B-A3B visual weights and CUDA"]
fn real_fp16_visual_encoder_cache_graph_and_output_ownership() -> Result<()> {
    check_encoder(DType::F16)
}

fn check_encoder(dtype: DType) -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var("APXINF_QWEN35_MODEL").expect("existing checkpoint path"),
    );
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let config: VisionConfig = serde_json::from_value(json["vision_config"].clone()).unwrap();
    let recipe = std::env::var("APXINF_VISION_TEST_RECIPES").unwrap_or_default();
    let ctx =
        Arc::new(CudaContext::new_with_recipe_options(0, true, Some(recipe)).map_err(Error::Cuda)?);
    let tensors = visual_tensors(&path)?;
    let mut encoder = Qwen35VisionEncoder::with_storage(
        ctx.clone(),
        &config,
        &tensors,
        dtype,
        DEFAULT_ENCODER_CACHE_LIMITS,
    )?;
    drop(tensors);
    let grids = [[1, 2, 2], [1, 2, 4], [1, 4, 4]];
    let pixels =
        |order: &[usize]| -> Result<Tensor> {
            let mut values = Vec::new();
            for &image in order {
                let count = grids[image][1] as usize * grids[image][2] as usize * 1536;
                values.extend((0..count).map(|i| {
                    half::bf16::from_f32(((i * 17 + image * 31) % 251) as f32 / 127. - 1.)
                }));
            }
            Tensor::from_bf16(vec![values.len() / 1536, 1536], &values)
        };
    let ab = pixels(&[0, 1])?;
    let initial = ab.storage().as_cpu().unwrap().to_vec();
    let first = encoder.encode(&ab, &grids[..2])?;
    let output_ptr = first.storage().as_gpu().unwrap().ptr();
    assert_eq!(first.dtype(), dtype);
    assert_eq!(first.shape().dims(), [3, 2048]);
    let first_bytes = read(first)?;
    assert!(transfers::to_cpu(first)?
        .to_f32_vec()?
        .iter()
        .all(|x| x.is_finite()));
    assert!(first_bytes.iter().any(|&x| x != 0));
    assert_eq!(encoder.cache_info().encoded_images, 2);
    let gpu_ab = upload(&ctx, &ab)?;
    assert_eq!(read(encoder.encode(&gpu_ab, &grids[..2])?)?, first_bytes);
    assert_eq!(encoder.cache_info().encoded_images, 2);
    assert_eq!(read(&gpu_ab)?, initial);
    assert_eq!(ab.storage().as_cpu().unwrap(), initial);
    // Public output mutation must not poison immutable retained features.
    let zeros = upload(
        &ctx,
        &Tensor::from_raw(
            Shape::new(vec![3, 2048]),
            dtype,
            Device::Cpu,
            vec![0; 3 * 2048 * 2],
        )?,
    )?;
    let hit = encoder.encode(&ab, &grids[..2])?;
    transfers::copy_cuda_to_cuda(&ctx, &zeros, hit)?;
    ctx.synchronize().map_err(Error::Cuda)?;
    assert_eq!(read(encoder.encode(&ab, &grids[..2])?)?, first_bytes);
    let retained = encoder.encode(&pixels(&[0])?, &grids[..1])?;
    assert_eq!(retained.storage().as_gpu().unwrap().ptr(), output_ptr);
    let snapshot = apxinf_cuda_new::CudaBuffer::alloc(retained.size_in_bytes(), ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(retained.shape().clone(), dtype)
        .map_err(Error::Cuda)?;
    transfers::copy_cuda_to_cuda(&ctx, retained, &snapshot)?;
    ctx.synchronize().map_err(Error::Cuda)?;
    let retained = snapshot;
    let retained_bytes = read(&retained)?;
    let abc = pixels(&[0, 1, 2])?;
    let gpu_abc = upload(&ctx, &abc)?;
    let actual = read(encoder.encode(&gpu_abc, &grids)?)?;
    assert_eq!(read(&gpu_abc)?, abc.storage().as_cpu().unwrap());
    assert_eq!(
        encoder.cache_info().encoded_images,
        3,
        "only C is newly encoded"
    );
    assert_eq!(
        encoder.cache_info().cache.bytes,
        (4 + 8 + 16) / 4 * 2048 * 2
    );
    assert_eq!(read(&retained)?, retained_bytes);
    encoder.set_cache_limits(CacheLimits {
        max_entries: 0,
        max_bytes: 0,
    })?;
    assert_eq!(encoder.cache_info().cache.bytes, 0);
    assert_eq!(read(encoder.encode(&abc, &grids)?)?, actual);
    // Exact eager/captured parity with identical prepared resources.
    let staged = vision::upload_pixels(&ctx, &abc, dtype)?;
    let (scratch, phase) = encoder.session_for_test();
    vision::stage(&ctx, scratch, &staged)?;
    phase.run(|| vision::traverse(encoder.weights_for_test(), &ctx, scratch, &grids))?;
    ctx.synchronize().map_err(Error::Cuda)?;
    assert_eq!(read(&vision::output(scratch))?, actual);
    phase.replay()?;
    ctx.synchronize().map_err(Error::Cuda)?;
    assert_eq!(read(&vision::output(scratch))?, actual);
    // A changed input at the same grids must reach the existing graph.
    let mut changed_values = abc.as_bf16()?.to_vec();
    for value in &mut changed_values[..4 * 1536] {
        *value = half::bf16::from_f32(-value.to_f32());
    }
    let changed = Tensor::from_bf16(abc.shape().clone(), &changed_values)?;
    let before = encoder.cache_info();
    let changed_output = read(encoder.encode(&changed, &grids)?)?;
    assert_ne!(changed_output, actual);
    assert_eq!(
        encoder.cache_info().prepared_profiles,
        before.prepared_profiles
    );
    assert_eq!(encoder.cache_info().graph_replays, before.graph_replays + 1);
    assert_eq!(read(&retained)?, retained_bytes);
    // A larger rejected input must leave the direct output and graph reusable.
    let output_ptr = encoder
        .encode(&abc, &grids)?
        .storage()
        .as_gpu()
        .unwrap()
        .ptr();
    let mut bad_values = pixels(&[2, 2])?.as_bf16()?.to_vec();
    bad_values[0] = half::bf16::NAN;
    let bad = Tensor::from_bf16(vec![32, 1536], &bad_values)?;
    let bad_gpu = upload(&ctx, &bad)?;
    for limits in [
        DEFAULT_ENCODER_CACHE_LIMITS,
        CacheLimits {
            max_entries: 0,
            max_bytes: 0,
        },
    ] {
        encoder.set_cache_limits(limits)?;
        encoder.clear_cache()?;
        let before = encoder.cache_info();
        for invalid in [&bad, &bad_gpu] {
            assert!(encoder.encode(invalid, &[grids[2], grids[2]]).is_err());
            assert_eq!(encoder.cache_info().encoded_images, before.encoded_images);
        }
        let retry = encoder.encode(&abc, &grids)?;
        assert_eq!(retry.storage().as_gpu().unwrap().ptr(), output_ptr);
        assert_eq!(read(retry)?, actual);
        assert_eq!(
            encoder.cache_info().prepared_profiles,
            before.prepared_profiles
        );
        assert_eq!(encoder.cache_info().graph_replays, before.graph_replays + 1);
    }
    encoder.set_cache_limits(CacheLimits {
        max_entries: 2,
        max_bytes: 128 * 1024 * 1024,
    })?;
    encoder.encode(&ab, &grids[..2])?;
    let before = encoder.cache_info().encoded_images;
    let order = [2, 0, 2, 1];
    let order_grids: Vec<_> = order.iter().map(|&i| grids[i]).collect();
    let repeated = read(encoder.encode(&pixels(&order)?, &order_grids)?)?;
    assert_eq!(encoder.cache_info().encoded_images, before + 1);
    assert!(encoder.cache_info().cache.evictions > 0);
    encoder.set_cache_limits(CacheLimits {
        max_entries: 0,
        max_bytes: 0,
    })?;
    assert_eq!(
        read(encoder.encode(&pixels(&order)?, &order_grids)?)?,
        repeated
    );
    encoder.set_cache_limits(CacheLimits {
        max_entries: 64,
        max_bytes: 1,
    })?;
    encoder.encode(&ab, &grids[..2])?;
    assert_eq!(encoder.cache_info().cache.entries, 0);
    encoder.clear_cache()?;
    // Byte pressure independently evicts LRU A; B and new C exactly fill24KiB.
    encoder.set_cache_limits(CacheLimits {
        max_entries: 64,
        max_bytes: 24 * 1024,
    })?;
    encoder.encode(&ab, &grids[..2])?;
    let before = encoder.cache_info().encoded_images;
    assert_eq!(read(encoder.encode(&abc, &grids)?)?, actual);
    assert_eq!(encoder.cache_info().encoded_images, before + 1);
    assert_eq!(encoder.cache_info().cache.bytes, 24 * 1024);
    assert_eq!(encoder.cache_info().cache.entries, 2);
    encoder.encode(&pixels(&[1])?, &grids[1..2])?;
    assert_eq!(
        encoder.cache_info().encoded_images,
        before + 1,
        "B remains recent"
    );
    encoder.encode(&pixels(&[0])?, &grids[..1])?;
    assert_eq!(
        encoder.cache_info().encoded_images,
        before + 2,
        "A was evicted"
    );
    assert_eq!(read(&retained)?, retained_bytes);
    encoder.clear_cache()?;
    if let Ok(directory) = std::env::var("APXINF_QWEN35_VISION_EVIDENCE") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        encoder.set_cache_limits(CacheLimits {
            max_entries: 0,
            max_bytes: 0,
        })?;
        for (name, grids) in [
            ("small", vec![[1, 2, 2], [1, 2, 4]]),
            ("large", vec![[1, 16, 16], [1, 16, 24]]),
        ] {
            let rows: usize = grids.iter().map(|g| g[1] as usize * g[2] as usize).sum();
            let values: Vec<_> = (0..rows * 1536)
                .map(|i| half::bf16::from_f32((i * 17 % 251) as f32 / 127. - 1.))
                .collect();
            let input = Tensor::from_bf16(vec![rows, 1536], &values)?;
            let output = encoder.encode(&input, &grids)?;
            std::fs::write(
                directory.join(format!("{name}-pixels.bf16")),
                input.storage().as_cpu().unwrap(),
            )
            .unwrap();
            std::fs::write(
                directory.join(format!(
                    "{name}-features.{}",
                    if dtype == DType::F16 { "f16" } else { "bf16" }
                )),
                read(output)?,
            )
            .unwrap();
            std::fs::write(directory.join(format!("{name}.json")),serde_json::to_vec(&serde_json::json!({"grids":grids,"input_shape":[rows,1536],"output_shape":[rows/4,2048]})).unwrap()).unwrap();
        }
    }
    encoder.clear_cache()?;
    encoder.set_cache_limits(DEFAULT_ENCODER_CACHE_LIMITS)?;
    encoder.simulate_cache_copy_oom = true;
    assert_eq!(read(encoder.encode(&ab, &grids[..2])?)?, first_bytes);
    assert_eq!(encoder.cache_info().cache.entries, 0);
    encoder.simulate_cache_copy_oom = false;
    encoder.encode(&pixels(&[0])?, &grids[..1])?;
    encoder.simulate_cache_copy_oom = true;
    let before = encoder.cache_info().encoded_images;
    assert_eq!(read(encoder.encode(&ab, &grids[..2])?)?, first_bytes);
    assert_eq!(encoder.cache_info().encoded_images, before + 1);
    assert_eq!(encoder.cache_info().cache.entries, 1);
    encoder.simulate_cache_copy_oom = false;
    if dtype == DType::F16 {
        // Same canonical pixels supplied as host F32 or device F16 must yield
        // identical features. This check runs after the LRU assertions.
        let floats = ab.to_f32_vec()?;
        let input = Tensor::from_f32(ab.shape().clone(), &floats)?;
        let halves: Vec<_> = floats.iter().copied().map(half::f16::from_f32).collect();
        let half = Tensor::from_f16(ab.shape().clone(), &halves)?;
        let gpu = upload(&ctx, &half)?;
        let host_features = read(encoder.encode(&input, &grids[..2])?)?;
        assert_eq!(read(encoder.encode(&gpu, &grids[..2])?)?, host_features);
    }
    drop(encoder);
    assert_eq!(
        read(&retained)?,
        retained_bytes,
        "caller copy survives encoder teardown"
    );
    eprintln!(
        "Qwen35 real visual weights: cache, partial hits, graph, eager and output ownership passed"
    );
    Ok(())
}
