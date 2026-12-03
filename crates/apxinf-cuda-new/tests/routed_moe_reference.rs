//! CPU-only semantic checks: hand-computed results, not CUDA implementation reuse.
use apxinf_cuda_new::{
    ops::moe::{combine_reference, route_topk_reference},
    RoutePlan, RoutedMoeConfig, SharedExpertOutput,
};
#[test]
fn ties_renormalization_and_shared_expert_have_explicit_semantics() {
    let tied = route_topk_reference(RoutedMoeConfig::new(4, 2), &[0.0; 4], 1).unwrap();
    assert_eq!(tied.expert_ids(), &[0, 1]);
    assert_eq!(tied.expert_weights(), &[0.5, 0.5]);
    let config = RoutedMoeConfig {
        experts: 4,
        top_k: 2,
        renormalize: false,
    };
    let plan =
        route_topk_reference(config, &[0.0, 2.0f32.ln(), 4.0f32.ln(), 8.0f32.ln()], 1).unwrap();
    assert_eq!(plan.expert_ids(), &[3, 2]);
    for (a, b) in plan.expert_weights().iter().zip([8.0 / 15.0, 4.0 / 15.0]) {
        assert!((a - b).abs() < 1e-6);
    }
    let plan = RoutePlan::from_token_major(
        RoutedMoeConfig::new(3, 2),
        2,
        vec![2, 0, 1, 2],
        vec![0.75, 0.25, 0.4, 0.6],
    )
    .unwrap();
    let out = combine_reference(
        &plan,
        &[10.0, 20.0, 30.0, 40.0],
        1,
        Some(SharedExpertOutput {
            output: &[4.0, 8.0],
            gate_logits: &[0.0, 0.0],
        }),
    )
    .unwrap();
    assert_eq!(out, vec![27.0, 36.0]);
}
#[test]
fn invalid_reference_domains_are_rejected() {
    assert!(RoutedMoeConfig::new(0, 1).validate().is_err());
    assert!(RoutedMoeConfig::new(2, 3).validate().is_err());
    assert!(route_topk_reference(RoutedMoeConfig::new(2, 1), &[f32::NAN, 0.0], 1).is_err());
    assert!(route_topk_reference(RoutedMoeConfig::new(2, 1), &[0.0], 1).is_err());
    assert!(
        RoutePlan::from_token_major(RoutedMoeConfig::new(2, 2), 1, vec![0, 0], vec![0.5, 0.5])
            .is_err()
    );
}
