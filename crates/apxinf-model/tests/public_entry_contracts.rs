//! CPU-only L1 public entry and `LoadOptions` contract tests.

use std::path::{Path, PathBuf};

use apxinf_core::{DType, Device, RngKey};
use apxinf_model::pi05::GemmaVariantConfig;
use apxinf_model::{
    register_builtin_models, registry, ActionRequest, AutoModel, ImageLayout, LoadOptions,
    Observation, Pi05Config, VisionObservation,
};

fn tiny_pi05_config() -> Pi05Config {
    let language = GemmaVariantConfig {
        width: 8,
        depth: 2,
        mlp_dim: 12,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
    };
    Pi05Config {
        action_dim: 3,
        action_horizon: 3,
        max_token_len: 4,
        num_flow_steps: 3,
        num_views: 2,
        image_size: 4,
        patch_size: 2,
        vision_width: 8,
        vision_depth: 2,
        vision_mlp_dim: 12,
        vision_heads: 2,
        vision_head_dim: 4,
        vocab_size: 16,
        language,
        action_expert: GemmaVariantConfig {
            width: 6,
            ..language
        },
        ..Pi05Config::default()
    }
}

fn tiny_pi05_fixture_dir() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/pi05_cpu"
    ))
}

fn cpu_fixture_options() -> LoadOptions {
    LoadOptions {
        model_variant: Some("fp32_reference".into()),
        config: Some(tiny_pi05_config()),
        ..LoadOptions::default()
    }
}

#[test]
fn builtin_registry_is_populated_and_resolvable() {
    register_builtin_models();
    let names = registry::list();
    assert!(!names.is_empty(), "builtin model registry must not be empty");
    for expected in ["llama", "qwen3_vl", "qwen3vl", "qwen_drive"] {
        assert!(
            names.contains(&expected),
            "expected builtin registration for `{expected}`, got {names:?}"
        );
    }
    for name in &names {
        assert!(!name.is_empty(), "registry must not contain empty names");
        assert!(
            registry::get(name).is_some(),
            "registry::get({name:?}) unexpectedly returned None"
        );
    }
}

#[test]
fn auto_model_rejects_missing_dir_and_unknown_model_name() {
    let err = AutoModel::load_model(
        Device::Cpu,
        Path::new("/nonexistent/apxinf/checkpoint"),
        &LoadOptions::default(),
    )
    .err()
    .expect("missing checkpoint directory must fail");
    assert!(!err.to_string().is_empty());

    let fixture = tiny_pi05_fixture_dir();
    let opts = LoadOptions {
        model_name: Some("definitely_unknown_model_xyz".into()),
        ..LoadOptions::default()
    };
    let err = AutoModel::load_model(Device::Cpu, &fixture, &opts)
        .err()
        .expect("unknown model_name must fail");
    assert!(
        err.to_string().contains("definitely_unknown_model_xyz"),
        "unexpected error message: {err}"
    );
}

#[test]
fn auto_model_rejects_unsupported_model_variant_across_unported_families() {
    let fixture = tiny_pi05_fixture_dir();
    let opts = LoadOptions {
        model_name: Some("llama".into()),
        model_variant: Some("bf16".into()),
        ..LoadOptions::default()
    };
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &opts).is_err());
}

#[test]
fn cpu_pi05_loads_via_auto_model_and_rejects_unsupported_load_options() {
    let fixture = tiny_pi05_fixture_dir();
    let loaded = AutoModel::load_model(Device::Cpu, &fixture, &cpu_fixture_options())
        .expect("tiny pi05_cpu fixture should load through AutoModel");
    let action = loaded.action().expect("loaded pi05 must expose ActionRuntime");

    let obs = Observation {
        vision: VisionObservation::RgbU8 {
            bytes: (0..96).map(|x| (x * 7 % 256) as u8).collect(),
            layout: ImageLayout::Nhwc,
        },
        token_ids: vec![1, 3, 5],
        state: None,
        action_mask: None,
    };
    let out = action
        .infer_host_f32(&ActionRequest::generated(&obs, RngKey::new(3, 1, 4)))
        .expect("CPU PI0.5 public entry smoke inference should succeed");
    assert_eq!(out.len(), 9);
    assert!(out.iter().all(|v| v.is_finite()));

    // Unknown family_overrides must fail closed.
    let mut bad_override = cpu_fixture_options();
    bad_override
        .family_overrides
        .insert("unknown_key".into(), "1".into());
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_override).is_err());

    // Invalid or unsupported LoadOptions must fail explicitly, never silently fall back.
    let mut bad_variant = cpu_fixture_options();
    bad_variant.model_variant = Some("invalid_variant_xyz".into());
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_variant).is_err());

    let mut bad_asset = cpu_fixture_options();
    bad_asset
        .assets
        .insert("unknown_asset".into(), PathBuf::from("/tmp/does_not_matter"));
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_asset).is_err());

    let mut bad_budget = cpu_fixture_options();
    bad_budget.weight_layout_budget_bytes = Some(1024);
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_budget).is_err());

    let mut bad_dtype = cpu_fixture_options();
    bad_dtype.text_weight_dtype = Some(DType::BF16);
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_dtype).is_err());

    let mut bad_d3 = cpu_fixture_options();
    bad_d3.d3_text_profile_limit = Some(2);
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_d3).is_err());

    let mut bad_calib = cpu_fixture_options();
    bad_calib.calibration_path = Some(PathBuf::from("/tmp/calibration.json"));
    assert!(AutoModel::load_model(Device::Cpu, &fixture, &bad_calib).is_err());
}

#[test]
fn auto_model_rejects_unknown_family_overrides_uniformly_across_devices() {
    let fixture = tiny_pi05_fixture_dir();
    let cases = [
        (Device::Cpu, "pi05"),
        (Device::Cpu, "llama"),
        (Device::Cpu, "qwen3vl"),
        (Device::Cuda(0), "pi05"),
        (Device::Cuda(0), "walloss"),
        (Device::Cuda(0), "molmoact2"),
        (Device::Cuda(0), "d3"),
        (Device::Hip(0), "pi05"),
        (Device::Dcu(0), "pi05"),
        (Device::Maca(0), "pi05"),
        (Device::Metal(0), "metal_qwen3"),
    ];
    for (device, model_name) in cases {
        let mut opts = LoadOptions {
            model_name: Some(model_name.into()),
            ..LoadOptions::default()
        };
        opts.family_overrides
            .insert("unknown_key".into(), "1".into());
        let err = AutoModel::load_model(device, &fixture, &opts)
            .err()
            .unwrap_or_else(|| panic!("{model_name} on {device:?} must reject family_overrides"));
        assert!(
            err.to_string().contains("family_overrides"),
            "{model_name} on {device:?} gave non-uniform error: {err}"
        );
    }
}
