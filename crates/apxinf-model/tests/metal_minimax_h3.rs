use apxinf_core::Error;
use apxinf_model::{AutoModel, VideoRequest};

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires M5 Ultra, the FL2VA checkpoint and reference cases"]
fn repeated_requests_match_reference_media() -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_core::Device;
    use apxinf_model::LoadOptions;
    use sha2::{Digest, Sha256};
    use std::{env, fs, path::PathBuf};

    #[derive(serde::Deserialize)]
    struct Case {
        prompt: String,
        width: usize,
        height: usize,
        frames: usize,
        first_rgb: Option<PathBuf>,
        rgb_sha256: String,
        pcm_sha256: String,
    }

    let model = env::var("APXINF_MINIMAX_H3_MODEL")?;
    let fixtures = PathBuf::from(env::var("APXINF_MINIMAX_H3_FIXTURES")?);
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(fixtures.join("cases.json"))?)?;
    assert!(cases.len() >= 2, "supply at least two reference requests");
    let mut runtime = AutoModel::load_model(Device::Metal(0), model, &LoadOptions::default())?;
    let mut retained = None;
    for case in cases {
        let request = VideoRequest {
            prompt: &case.prompt,
            width: case.width,
            height: case.height,
            frames: case.frames,
            steps: 20,
            seed: 42,
        };
        let output = if let Some(path) = case.first_rgb {
            let first = fs::read(fixtures.join(path))?;
            runtime.generate_conditioned_video(&request.with_first_frame(&first)?)?
        } else {
            runtime.generate_video(&request)?
        };
        assert_eq!(
            (output.width, output.height, output.frames),
            (case.width, case.height, case.frames)
        );
        assert_eq!(
            (
                output.frame_rate,
                output.audio_sample_rate,
                output.audio_channels
            ),
            (24, 32000, 2)
        );
        let verify = move |video: &apxinf_model::GeneratedVideo| {
            let pcm: Vec<_> = video
                .audio
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            assert_eq!(format!("{:x}", Sha256::digest(&video.rgb)), case.rgb_sha256);
            assert_eq!(format!("{:x}", Sha256::digest(&pcm)), case.pcm_sha256);
        };
        verify(&output);
        if retained.is_none() {
            retained = Some((output, verify));
        }
    }
    if let Some((first, verify)) = retained {
        verify(&first);
    }
    Ok(())
}

#[test]
fn frame_conditioning_checks_sizes_before_loading_weights() {
    let request = VideoRequest {
        prompt: "A paper boat on a pond",
        width: 32,
        height: 64,
        frames: 22,
        steps: 20,
        seed: 42,
    };
    let frame = vec![128; request.width * request.height * 3];
    assert!(matches!(
        request.with_first_frame(&frame[1..]),
        Err(Error::Contract(_))
    ));
    let conditioned = request.with_first_frame(&frame).unwrap();
    assert_eq!(conditioned.request(), &request);
    assert_eq!(conditioned.last_rgb(), None);
    assert!(matches!(
        conditioned.with_last_frame(&[]),
        Err(Error::Contract(_))
    ));
    let last = vec![255; frame.len()];
    let pair = conditioned.with_last_frame(&last).unwrap();
    assert_eq!(pair.first_rgb(), frame.as_slice());
    assert_eq!(pair.last_rgb(), Some(last.as_slice()));
}

#[test]
fn cuda_package_keeps_its_registry_name() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("apxinf_h3.json"), "{}").unwrap();
    assert_eq!(
        AutoModel::detect_model_name(root.path()).unwrap(),
        "minimax-h3"
    );
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn fl2va_detection_requires_both_class_and_partition() {
    let root = tempfile::tempdir().unwrap();
    let partition = root.path().join("FL2VA");
    std::fs::create_dir(&partition).unwrap();
    let index = partition.join("model_index.json");
    for (class, variant) in [("Other", "fl2va"), ("MiniMaxH3Pipeline", "ref2va")] {
        let manifest = serde_json::json!({"_class_name":class,"_minimax_h3":{"partition":variant}});
        std::fs::write(&index, manifest.to_string()).unwrap();
        assert_ne!(
            AutoModel::detect_model_name(root.path()).ok().as_deref(),
            Some("metal_minimax_h3")
        );
    }
    std::fs::write(
        &index,
        r#"{"_class_name":"MiniMaxH3Pipeline","_minimax_h3":{"partition":"fl2va"}}"#,
    )
    .unwrap();
    for path in [root.path(), partition.as_path()] {
        assert_eq!(
            AutoModel::detect_model_name(path).unwrap(),
            "metal_minimax_h3"
        );
    }
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires M5 Ultra, FL2VA, both LoRAs and independently merged reference media"]
fn lora_switching_matches_reference_media() -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_core::Device;
    use apxinf_model::{GeneratedVideo, LoadOptions};
    use sha2::{Digest, Sha256};
    use std::{env, fs, path::PathBuf};

    #[derive(serde::Deserialize)]
    struct Media {
        rgb: String,
        pcm: String,
    }

    #[derive(serde::Deserialize)]
    struct Case {
        prompt: String,
        width: usize,
        height: usize,
        frames: usize,
        seed: u64,
        base: Media,
        style: Media,
        turbo: Media,
        mixed: Media,
    }

    let case: Case = serde_json::from_slice(&fs::read(env::var("APXINF_MINIMAX_H3_LORA_CASE")?)?)?;
    let style = PathBuf::from(env::var("APXINF_MINIMAX_H3_LORA")?);
    let turbo = PathBuf::from(env::var("APXINF_MINIMAX_H3_TURBO_LORA")?);
    let options = LoadOptions {
        weight_layout_budget_bytes: Some(18 << 30),
        ..LoadOptions::default()
    };
    let mut model = AutoModel::load_model(
        Device::Metal(0),
        env::var("APXINF_MINIMAX_H3_MODEL")?,
        &options,
    )?;
    let runtime = model.video_mut()?;
    let full = VideoRequest {
        prompt: &case.prompt,
        width: case.width,
        height: case.height,
        frames: case.frames,
        steps: 20,
        seed: case.seed,
    };
    let fast = VideoRequest { steps: 4, ..full };
    let verify = |clip: &GeneratedVideo, reference: &Media| {
        assert_eq!(
            (clip.width, clip.height, clip.frames),
            (case.width, case.height, case.frames)
        );
        assert_eq!(
            (clip.frame_rate, clip.audio_sample_rate, clip.audio_channels),
            (24, 32000, 2)
        );
        assert_eq!(format!("{:x}", Sha256::digest(&clip.rgb)), reference.rgb);
        let mut pcm = Sha256::new();
        for sample in &clip.audio {
            pcm.update(sample.to_le_bytes());
        }
        assert_eq!(format!("{:x}", pcm.finalize()), reference.pcm);
    };

    assert!(runtime.generate(&fast).is_err());
    let first = runtime.generate(&full)?;
    verify(&first, &case.base);
    runtime.set_lora("lora", Some((&style, 1.)))?;
    verify(&runtime.generate(&full)?, &case.style);
    assert!(runtime.set_lora("turbo_lora", Some((&style, 1.))).is_err());
    assert!(runtime.set_lora("lora", Some((&turbo, 1.))).is_err());
    verify(&runtime.generate(&full)?, &case.style);

    runtime.set_lora("lora", Some((&style, 0.5)))?;
    runtime.set_lora("turbo_lora", Some((&turbo, 1.)))?;
    assert!(runtime.generate(&full).is_err());
    verify(&runtime.generate(&fast)?, &case.mixed);
    runtime.set_lora("lora", None)?;
    verify(&runtime.generate(&fast)?, &case.turbo);
    runtime.set_lora("lora", Some((&style, 0.)))?;
    verify(&runtime.generate(&fast)?, &case.turbo);
    runtime.set_lora("turbo_lora", None)?;
    verify(&runtime.generate(&full)?, &case.base);
    verify(&first, &case.base);
    Ok(())
}
