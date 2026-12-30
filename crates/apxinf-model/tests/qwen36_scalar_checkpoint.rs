//! Run with QWEN36_CHECKPOINT pointing to the mixed-precision 35B package.
use apxinf_model::cuda_qwen36_scalar::{
    config::Qwen35MoeConfig, loader::load_qwen35_runtime_weights,
};
use std::path::PathBuf;

#[test]
#[ignore = "requires the full Qwen3.6-35B-A3B-NVFP4 checkpoint"]
fn load_native_mixed_precision_checkpoint() {
    let root = PathBuf::from(std::env::var_os("QWEN36_CHECKPOINT").expect("set QWEN36_CHECKPOINT"));
    let config = Qwen35MoeConfig::from_json_file(&root.join("config.json")).unwrap();
    let (tensors, _) = apxinf_loader::safetensors::load_native_path(&root).unwrap();
    let weights = load_qwen35_runtime_weights(&config, tensors).unwrap();
    assert_eq!(weights.layers.len(), 40);
    assert_eq!(weights.embedding.shape().dims(), &[248_320, 2048]);
}

#[cfg(feature = "cuda")]
fn load_scalar() -> apxinf_model::LoadedModel {
    use apxinf_core::Device;
    use apxinf_model::{AutoModel, LoadOptions};
    let path = PathBuf::from(std::env::var_os("QWEN36_CHECKPOINT").unwrap());
    let options = LoadOptions {
        model_variant: Some(std::env::var("KV").unwrap()),
        tuning_path: Some(std::env::var_os("RECIPES").unwrap().into()),
        max_kv_cache_capacity: Some(256),
        autotune: std::env::var_os("TUNE").is_some(),
        ..Default::default()
    };
    AutoModel::load_model(Device::Cuda(0), path, &options).unwrap()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires Thor, QWEN36_CHECKPOINT, KV and RECIPES"]
fn scalar_generate_capacity_cancel_and_retry() {
    use apxinf_model::{GenerationCancellation, GenerationOptions, LlmInput};
    let mut model = load_scalar();
    assert_eq!(
        model.text_capabilities().unwrap().image,
        model.vision_contract().is_some()
    );
    let mut seed = 0x35A3_BF04_4096_0001u64;
    let ids: Vec<_> = (0..128)
        .map(|_| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 17) % 247_320) as u32
        })
        .collect();
    let mut settings = GenerationOptions::apxinf_defaults();
    settings.max_new_tokens = Some(129);
    assert!(model
        .generate_streaming_with_options(LlmInput::text(&ids), &settings, |_| panic!(
            "over-capacity request published a token"
        ))
        .is_err());
    settings.max_new_tokens = Some(128);
    let cancel = GenerationCancellation::default();
    let partial = model
        .generate_streaming_cancellable(LlmInput::text(&ids), &settings, &cancel, |_| {
            cancel.cancel()
        })
        .unwrap();
    assert_eq!(partial.tokens.len(), 1);
    let result = model
        .generate_streaming_with_options(LlmInput::text(&ids), &settings, |_| {})
        .unwrap();
    assert_eq!(result.tokens.len(), 128);
    assert_eq!(result.tokens[0], partial.tokens[0]);
    if let Some(reference) = std::env::var_os("REFERENCE_TOKENS") {
        let expected: Vec<u32> =
            serde_json::from_slice(&std::fs::read(reference).unwrap()).unwrap();
        assert_eq!(result.token_ids(), expected);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires Thor, full multimodal QWEN36_CHECKPOINT, KV and RECIPES"]
fn scalar_serving_images_then_text_preserves_forward_results() -> apxinf_core::Result<()> {
    use apxinf_core::DType;
    use apxinf_cuda_new::transfers::to_cpu;
    use apxinf_model::{vision_preprocess::DecodedImage, GenerationOptions, ImageInput, LlmInput};

    let mut model = load_scalar();
    assert!(model.text_capabilities()?.image);
    let contract = model.vision_contract().expect("missing vision contract");
    let pixels = match std::env::var("KV").unwrap().as_str() {
        "fp16" => DType::F32,
        _ => DType::BF16,
    };
    assert_eq!(contract.pixel_dtype, pixels);
    let image = |value| DecodedImage {
        rgb: vec![value; 256 * 256 * 3],
        width: 256,
        height: 256,
    };
    let prompt = [248053, 248056, 248054, 10, 248053, 248056, 248054, 11];
    let prepared = model.prepare_images(&prompt, &[image(32), image(192)], 254)?;
    assert_eq!(prepared.pixels.dtype(), pixels);
    let mut settings = GenerationOptions::apxinf_defaults();
    settings.max_new_tokens = Some(2);
    let input = LlmInput::with_image(
        &prepared.tokens,
        ImageInput::new(&prepared.pixels, &prepared.grid),
    );
    let generated = model.generate_streaming_with_options(input, &settings, |_| {})?;
    assert_eq!(generated.tokens.len(), 2);

    // Switch to text without an explicit reset, then keep an earlier decode
    // result alive across a subsequent forward of the same shape.
    let ids = [11, 12, 13, 14, 15, 16, 17, 18];
    for rows in [1, 2] {
        let current = &[19, 20][..rows];
        let following = &[21, 22][..rows];
        model.forward(&ids, 0)?;
        let first = model.forward(current, ids.len() as u32)?;
        let saved = to_cpu(&first)?.into_cpu_bytes()?;
        let next = model.forward(following, (ids.len() + rows) as u32)?;
        assert_ne!(
            first.storage().as_gpu().unwrap().ptr(),
            next.storage().as_gpu().unwrap().ptr()
        );
        assert_eq!(saved, to_cpu(&first)?.into_cpu_bytes()?);
        model.reset()?;
        model.forward(&ids, 0)?;
        let replay = model.forward(current, ids.len() as u32)?;
        assert_eq!(saved, to_cpu(&replay)?.into_cpu_bytes()?);
    }
    Ok(())
}
