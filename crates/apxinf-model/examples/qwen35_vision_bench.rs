//! Standalone Qwen35 visual encoder benchmark. No language/HTTP timing.
use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{transfers, CudaBuffer, CudaContext};
use apxinf_model::{
    bounded_cache::CacheLimits,
    cuda_qwen35moe::{Qwen35VisionEncoder, VisionConfig},
};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path, sync::Arc, time::Instant};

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
fn read(ctx: &Tensor) -> Result<Vec<u8>> {
    if ctx.device() == Device::Cpu {
        return Ok(ctx.storage().as_cpu().unwrap().to_vec());
    }
    Ok(transfers::to_cpu(ctx)?.storage().as_cpu().unwrap().to_vec())
}
fn upload(ctx: &CudaContext, host: &Tensor) -> Result<Tensor> {
    let bytes = host.size_in_bytes();
    let buffer = CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(&host.storage().as_cpu().unwrap()[..bytes], ctx.stream())
        .map_err(Error::Cuda)?;
    buffer
        .as_tensor(host.shape().clone(), host.dtype())
        .map_err(Error::Cuda)
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, default: &str| -> String {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
            .unwrap_or_else(|| default.into())
    };
    let model = args.get(1).ok_or("checkpoint path required")?;
    let mode = arg("--mode", "uncached");
    assert!(["uncached", "partial", "hit"].contains(&mode.as_str()));
    let patches: usize = arg("--patches", "640").parse()?;
    let grid = [
        1,
        match patches {
            4 | 12 => 2,
            256 | 384 => 16,
            640 => 20,
            1280 => 32,
            3520 => 44,
            _ => return Err("unsupported representative patch count".into()),
        },
        match patches {
            4 => 2,
            12 => 6,
            256 => 16,
            384 => 24,
            640 => 32,
            1280 => 40,
            3520 => 80,
            _ => unreachable!(),
        },
    ];
    let warmup: usize = arg("--warmup", "2").parse()?;
    let repeat: usize = arg("--repeat", "3").parse()?;
    assert!(repeat > 0);
    let recipes = arg("--recipes", "");
    assert!(
        Path::new(&recipes).is_absolute(),
        "absolute recipe directory required"
    );
    let tune = args.iter().any(|a| a == "--autotune");
    std::env::set_var("APXINF_REQUIRE_RECIPES", if tune { "0" } else { "1" });
    let ctx = Arc::new(
        CudaContext::new_with_recipe_options(0, tune, Some(recipes.clone()))
            .map_err(Error::Cuda)?,
    );
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(Path::new(model).join("config.json"))?)?;
    let mut config: VisionConfig = serde_json::from_value(raw["vision_config"].clone())?;
    let original_type = config.model_type.clone();
    // The caller admits the legacy vision metadata alias only; all geometry,
    // BF16 and weight checks remain in from_visual_tensors. No text is loaded.
    if config.model_type == "qwen3_5_moe" {
        config.model_type = "qwen3_5_moe_vision".into();
    }
    let limits = CacheLimits {
        max_entries: match mode.as_str() {
            "uncached" => 0,
            "partial" => 2,
            _ => 64,
        },
        max_bytes: 128 * 1024 * 1024,
    };
    let tensors = visual_tensors(Path::new(model))?;
    let mut encoder =
        Qwen35VisionEncoder::from_visual_tensors(ctx.clone(), &config, &tensors, limits)?;
    drop(tensors);
    let cpu_pixels = |count: usize| -> Result<Tensor> {
        let values: Vec<_> = (0..count)
            .flat_map(|image| {
                (0..patches * 1536).map(move |i| {
                    half::bf16::from_f32(((i * 17 + image * 31) % 251) as f32 / 127. - 1.)
                })
            })
            .collect();
        Tensor::from_bf16(vec![count * patches, 1536], &values)
    };
    let count = if mode == "uncached" { 1 } else { 3 };
    let cpu = cpu_pixels(count)?;
    let original = read(&cpu)?;
    let sha = Sha256::digest(&original)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<String>();
    let input_device = arg("--input-device", "cuda");
    assert!(["cpu", "cuda"].contains(&input_device.as_str()));
    let input = if input_device == "cuda" {
        upload(&ctx, &cpu)?
    } else {
        cpu
    };
    let grids = vec![grid; count];
    let seed = if mode == "partial" {
        let x = cpu_pixels(2)?;
        Some(if input_device == "cuda" {
            upload(&ctx, &x)?
        } else {
            x
        })
    } else {
        None
    };
    if mode == "hit" {
        encoder.encode(&input, &grids)?;
    }
    println!(
        "{}",
        serde_json::json!({"kind":"config","checkpoint":model,"mode":mode,"patches_per_image":patches,"image_count":count,"input_device":input_device,"input_bf16_sha256":sha,"warmup":warmup,"repeat":repeat,"autotune":tune,"recipes":recipes,"vision_model_type_original":original_type,"baseline":std::env::var_os("APXINF_PAIRWISE_BF16_BASELINE").is_some()})
    );
    let mut last = None;
    for index in 0..warmup + repeat {
        if let Some(seed) = &seed {
            encoder.encode(seed, &grids[..2])?;
        }
        let before = encoder.cache_info();
        let started = Instant::now();
        let output = {
            let _range = apxinf_model::profiling::trace::range("qwen35/encoder");
            encoder.encode(&input, &grids)?
        };
        let ms = started.elapsed().as_secs_f64() * 1000.;
        let after = encoder.cache_info();
        let hits = after.cache.hits - before.cache.hits;
        let encoded = after.encoded_images - before.encoded_images;
        assert_eq!(
            (hits, encoded),
            match mode.as_str() {
                "partial" => (2, 1),
                "hit" => (3, 0),
                _ => (0, 1),
            }
        );
        if index >= warmup && !tune {
            assert_eq!(
                after.prepared_profiles, before.prepared_profiles,
                "timed traversal was not prepared"
            );
            assert_eq!(
                after.graph_replays - before.graph_replays,
                if mode == "hit" { 0 } else { 1 }
            );
        }
        println!(
            "{}",
            serde_json::json!({"kind":"sample","index":index,"warmup":index<warmup,"wall_ms":ms,"hits":hits,"encoded_images":encoded,"new_profiles":after.prepared_profiles-before.prepared_profiles,"graph_replays":after.graph_replays-before.graph_replays})
        );
        last = Some(output);
    }
    assert_eq!(read(&input)?, original, "input modified");
    let output = last.unwrap();
    assert!(transfers::to_cpu(&output)?
        .to_f32_vec()?
        .iter()
        .all(|v| v.is_finite()));
    let bytes = read(&output)?;
    let sha = Sha256::digest(&bytes)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<String>();
    let file = arg("--output", "");
    if !file.is_empty() {
        std::fs::write(&file, &bytes)?;
    }
    println!(
        "{}",
        serde_json::json!({"kind":"output","shape":output.shape().dims(),"bf16_sha256":sha,"bytes":bytes.len(),"finite":true,"input_readonly":true})
    );
    Ok(())
}
