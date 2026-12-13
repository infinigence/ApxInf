//! Run on maca:0 with --features maca --test maca_pi05 -- --ignored --nocapture.
#![cfg(feature = "maca")]

#[path = "../examples/support/pi05_fixtures.rs"]
mod fixtures;

use apxinf_core::{DType, Device, RngKey, Tensor};
use apxinf_model::pi05::GemmaVariantConfig;
use apxinf_model::{
    AutoModel, ExecutionMode, ExecutionPolicy, ImageLayout, LoadOptions, Observation, Pi05Config,
    PreparationStatus, PreparedInference, VisionObservation, VlaRequest,
};

// Same geometry as tests/cpu_pi05.rs. The tracked config only names the family.
fn tiny_config() -> Pi05Config {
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

fn run(plan: &dyn PreparedInference, request: &VlaRequest<'_>) -> Vec<f32> {
    let action = plan.run(request).unwrap();
    let tensor = action.tensor();
    assert_eq!(tensor.device(), Device::Maca(0));
    assert_eq!(tensor.dtype(), DType::BF16);
    assert_eq!(tensor.shape().dims(), &[3, 3]);
    apxinf_maca::to_cpu(tensor).unwrap().to_f32_vec().unwrap()
}

#[test]
#[ignore = "requires a MACA device with graph capture"]
fn tiny_pi05_matches_pytorch_and_replays_with_new_inputs() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pi05_cpu");
    let opts = LoadOptions {
        model_variant: Some("bf16".into()),
        config: Some(tiny_config()),
        ..LoadOptions::default()
    };
    let model = AutoModel::load_model(Device::Maca(0), &dir, &opts).unwrap();
    let cases: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(dir.join("cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let obs = Observation {
            vision: VisionObservation::RgbU8 {
                bytes: serde_json::from_value(case["rgb"].clone()).unwrap(),
                layout: ImageLayout::Nhwc,
            },
            token_ids: serde_json::from_value(case["tokens"].clone()).unwrap(),
            state: None,
            action_mask: None,
        };
        let noise: Vec<f32> = serde_json::from_value(case["noise"].clone()).unwrap();
        let expected: Vec<f32> = serde_json::from_value(case["expected"].clone()).unwrap();
        let latent = Tensor::from_f32(vec![3, 3], &noise).unwrap();
        let request = VlaRequest::provided(&obs, &latent);
        let eager = model.prepare_for(&request, ExecutionPolicy::Eager).unwrap();
        let actual = run(&*eager, &request);
        let metrics = fixtures::metrics(&actual, &expected).unwrap();
        eprintln!("MACA BF16 T={} {metrics}", obs.token_ids.len());
        assert!(fixtures::passes_bf16_gate(&metrics));
        let graph = model
            .prepare_with_policy(&obs.inference_spec(), ExecutionPolicy::RequireGraph)
            .unwrap();
        assert_eq!(
            graph.status(),
            PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                fallback_reason: None,
            },
        );
        assert_eq!(run(&*graph, &request), actual);
        let mut rebound = obs.clone();
        rebound.token_ids.reverse();
        if let VisionObservation::RgbU8 { bytes, .. } = &mut rebound.vision {
            bytes.reverse();
        }
        let changed = VlaRequest::generated(&rebound, RngKey::new(5, 1, 2));
        let second = run(&*graph, &changed);
        assert_ne!(second, actual);
        assert_eq!(second, run(&*eager, &changed));
        let mut invalid = obs.clone();
        invalid.token_ids[0] = 16;
        assert!(graph.run(&VlaRequest::provided(&invalid, &latent)).is_err());
        invalid.token_ids.remove(0);
        assert!(graph.run(&VlaRequest::provided(&invalid, &latent)).is_err());
        assert_eq!(run(&*graph, &request), actual);
        let vla = model.vla().unwrap();
        assert_eq!(vla.infer_host_f32(&request).unwrap(), actual);
        invalid.token_ids[0] = 16;
        assert!(vla.infer(&VlaRequest::provided(&invalid, &latent)).is_err());
        assert_eq!(vla.execution_mode(), "graph");
        model.clear_prepared().unwrap();
        assert_eq!(run(&*graph, &request), actual);
    }
}
