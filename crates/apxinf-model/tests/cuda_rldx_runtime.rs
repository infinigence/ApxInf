#![cfg(feature = "cuda")]

use std::{collections::HashMap, path::PathBuf};

use apxinf_core::{Device, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::vla::{
    ExecutionMode, ExecutionPolicy, Observation, PreparationStatus, VisionObservation, VlaRequest,
};
use apxinf_model::{AutoModel, LoadOptions};

fn find<'a>(values: &'a HashMap<String, Tensor>, suffix: &str) -> &'a Tensor {
    let matches = values
        .iter()
        .filter(|(name, _)| name.ends_with(suffix))
        .collect::<Vec<_>>();
    assert_eq!(matches.len(), 1, "ambiguous fixture {suffix}");
    matches[0].1
}

fn host(value: &Tensor) -> Vec<f32> {
    transfers::to_cpu(value).unwrap().to_f32_vec().unwrap()
}

#[test]
#[ignore = "requires Thor, RLDX_CHECKPOINT and RLDX_FIXTURE (loader-compatible deterministic capture)"]
fn public_runtime_rebinds_inputs_and_retains_prepared_graph() {
    let checkpoint = PathBuf::from(std::env::var_os("RLDX_CHECKPOINT").unwrap());
    let fixture = PathBuf::from(std::env::var_os("RLDX_FIXTURE").unwrap());
    let (values, _) = apxinf_loader::safetensors::load_native(&fixture).unwrap();
    let mut observation = Observation {
        vision: VisionObservation::Patches(find(&values, "input.inputs.pixel_values").clone()),
        token_ids: find(&values, "input.inputs.input_ids")
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(|value| value as u32)
            .collect(),
        state: Some(
            find(&values, "input.inputs.state")
                .reshape(vec![1, 64])
                .unwrap(),
        ),
        action_mask: None,
    };
    let mut latent_names = values
        .keys()
        .filter(|name| name.ends_with("action_encoder.input_latent"))
        .collect::<Vec<_>>();
    latent_names.sort();
    let noise = values[latent_names[0]].reshape(vec![16, 64]).unwrap();
    let options = LoadOptions {
        model_variant: Some("bf16".into()),
        execution_policy: Some(ExecutionPolicy::Eager),
        ..Default::default()
    };
    let loaded = AutoModel::load_model(Device::Cuda(0), checkpoint, &options).unwrap();
    let runtime = loaded.vla().unwrap();
    assert_eq!(runtime.model_variant(), Some("bf16"));
    assert!(!runtime.contract().accepts_rgb_u8);
    let request = VlaRequest::provided(&observation, &noise);
    let eager = runtime
        .prepare_for(&request, ExecutionPolicy::Eager)
        .unwrap();
    let expected = host(eager.run(&request).unwrap().tensor());
    assert!(expected.iter().all(|value| value.is_finite()));
    let graph = runtime
        .prepare_for(&request, ExecutionPolicy::RequireGraph)
        .unwrap();
    assert_eq!(
        graph.status(),
        PreparationStatus::Ready {
            mode: ExecutionMode::Graph,
            fallback_reason: None
        }
    );
    assert_eq!(expected, host(graph.run(&request).unwrap().tensor()));
    assert_eq!(expected, host(graph.run(&request).unwrap().tensor()));
    let changed_noise = Tensor::from_f32(
        vec![16, 64],
        &noise
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(|value| -value)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let changed = VlaRequest::provided(&observation, &changed_noise);
    let expected_changed = host(eager.run(&changed).unwrap().tensor());
    assert_ne!(expected, expected_changed);
    assert_eq!(
        expected_changed,
        host(graph.run(&changed).unwrap().tensor())
    );
    if let VisionObservation::Patches(patches) = &observation.vision {
        let changed = patches
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(|value| value + 0.25)
            .collect::<Vec<_>>();
        observation.vision =
            VisionObservation::Patches(Tensor::from_f32(vec![3072, 1536], &changed).unwrap());
    }
    let state = observation
        .state
        .as_ref()
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|value| value + 0.125)
        .collect::<Vec<_>>();
    observation.state = Some(Tensor::from_f32(vec![1, 64], &state).unwrap());
    let changed = VlaRequest::provided(&observation, &changed_noise);
    let expected_inputs = host(eager.run(&changed).unwrap().tensor());
    assert_ne!(expected_changed, expected_inputs);
    assert_eq!(expected_inputs, host(graph.run(&changed).unwrap().tensor()));
    let generated = VlaRequest::generated(&observation, apxinf_core::RngKey::new(365, 0, 0));
    let random = host(graph.run(&generated).unwrap().tensor());
    assert_eq!(random, host(graph.run(&generated).unwrap().tensor()));
    assert!(random.iter().all(|value| value.is_finite()));
    let mut incompatible = observation.clone();
    incompatible.token_ids[0] = (incompatible.token_ids[0] + 1) % 153720;
    assert!(graph
        .run(&VlaRequest::provided(&incompatible, &noise))
        .is_err());
    runtime.clear_prepared().unwrap();
    drop(loaded);
    assert_eq!(expected_inputs, host(graph.run(&changed).unwrap().tensor()));
}
