//! The MolmoAct2 forward on a real HIP device, at a geometry small enough to
//! run in a test.
//!
//! This is a *smoke* test with a seeded synthetic checkpoint: it proves the
//! plumbing (shapes, arena budget, kernel contracts, link between the four
//! sub-networks) on real hardware. It cannot prove numerical agreement with the
//! reference — that needs the reference dumps and belongs to the accuracy gate.

#![cfg(feature = "hip")]

use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{DType, Tensor};
use apxinf_hip::native::{
    act_cross_scratch_elements, HipArena, HipDeviceBytes, PreparedRowIndices,
};
use apxinf_hip::HipContext;
use apxinf_model::hip_molmoact2::config::{
    ActionConfig, AdapterConfig, Config, TextConfig, VitConfig,
};
use apxinf_model::hip_molmoact2::weights::{Checkpoint, HipMolmoAct2Weights};
use apxinf_model::hip_molmoact2::{HipMolmoAct2Model, HipMolmoAct2Runner};
use apxinf_core::RngKey;
use apxinf_model::vla::{Observation, VisionObservation, VlaRequest, VlaRuntime};

/// A miniature MolmoAct2 with the same *relationships* as the real one: a
/// Qwen3-shaped text stack (query width wider than the residual stream), a
/// tower truncated below its configured depth, and a 2×2 pool over a patch
/// grid that does not divide evenly.
fn tiny_config() -> Config {
    Config {
        text: TextConfig {
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            vocab_size: 40,
            additional_vocab_size: 8,
        },
        vit: VitConfig {
            hidden_size: 64,
            num_layers: 3,
            num_heads: 4,
            head_dim: 16,
            intermediate_size: 128,
            // 3 patches a side with 2x2 pooling: the same uneven-grid case as
            // the real model's 27, at a size a test can afford.
            patches_per_side: 3,
            patch_size: 14,
            built_layers: 3,
        },
        adapter: AdapterConfig {
            hidden_size: 64,
            num_heads: 4,
            head_dim: 16,
            intermediate_size: 128,
            text_hidden_size: 64,
            pool_side: 2,
            feature_layers: [1, 2],
        },
        action: ActionConfig {
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            head_dim: 16,
            intermediate_size: 128,
            context_width: 32,
            timestep_embed_dim: 16,
        },
        num_views: 1,
        image_size: 42,
        action_dim: 8,
        action_horizon: 3,
        num_flow_steps: 2,
        text_rms_eps: 1e-6,
        vit_layer_norm_eps: 1e-6,
        action_rms_eps: 1e-6,
        rope_theta: 5_000_000.0,
        time_max_period: 10_000.0,
        image_start_token_id: 40,
        image_end_token_id: 41,
        image_patch_token_id: 42,
    }
}

fn model() -> (Arc<HipContext>, HipMolmoAct2Model, Config) {
    let ctx = Arc::new(HipContext::new(0).expect("hip:0 must be available"));
    let config = tiny_config();
    config.validate().unwrap();
    let checkpoint = Checkpoint::synthetic(&config, 7).unwrap();
    let weights = HipMolmoAct2Weights::from_checkpoint(checkpoint, &ctx, &config).unwrap();
    let model = HipMolmoAct2Model::new(Arc::clone(&ctx), Arc::new(config.clone()), weights).unwrap();
    (ctx, model, config)
}

#[test]
fn the_vision_tower_pools_to_one_row_per_window() {
    let (ctx, model, config) = model();
    let arena = HipArena::new(&ctx, HipMolmoAct2Model::arena_bytes(&config, 8)).unwrap();
    let patches = arena
        .tensor(
            vec![config.total_patches(), config.vit.patch_width()],
            DType::BF16,
        )
        .unwrap();
    let pooled = model.encode_vision(&arena, &patches).unwrap();
    assert_eq!(
        pooled.shape().dims(),
        vec![config.image_tokens(), config.text.hidden_size],
        "the adapter must emit one token per pooled window in the text width"
    );
    assert_eq!(config.tokens_per_view(), 4, "ceil(3/2)^2 = 4 windows");
    assert!(all_finite(&ctx, &pooled));
}

#[test]
fn the_text_prefill_returns_one_kv_pair_per_layer() {
    let (ctx, model, config) = model();
    let tokens = 6usize;
    let arena = HipArena::new(&ctx, HipMolmoAct2Model::arena_bytes(&config, tokens)).unwrap();

    let ids = HipDeviceBytes::new(&ctx, tokens * 4).unwrap();
    let values: Vec<u32> = (0..tokens as u32).map(|i| i % 40).collect();
    ids.upload_u32(&values).unwrap();
    // Two of the six prompt rows hold pooled image tokens, the way the two
    // `<|image|>` spans do in the real prompt.
    let image_rows = PreparedRowIndices::new(&ctx, &[1, 4], tokens).unwrap();
    let mut bitmap = vec![0u8; tokens];
    bitmap[1] = 1;
    bitmap[4] = 1;
    let image_bitmap = HipDeviceBytes::new(&ctx, tokens).unwrap();
    image_bitmap.upload(&bitmap).unwrap();
    let positions = HipDeviceBytes::new(&ctx, tokens * 3 * 4).unwrap();
    let mut position_values = Vec::with_capacity(tokens * 3);
    for i in 0..tokens as u32 {
        position_values.extend_from_slice(&[i, 0, 0]);
    }
    positions.upload_u32(&position_values).unwrap();

    let image_tokens = arena
        .tensor(
            vec![2, config.text.hidden_size],
            DType::BF16,
        )
        .unwrap();
    let prefill = model
        .text_prefill(
            &arena,
            &ids,
            &image_tokens,
            &image_rows,
            &image_bitmap,
            &positions,
            tokens,
        )
        .unwrap();
    assert_eq!(prefill.kv.len(), config.text.num_layers);
    for pair in &prefill.kv {
        assert_eq!(pair.key.shape().dims(), vec![tokens, config.text.kv_width()]);
        assert_eq!(
            pair.value.shape().dims(),
            vec![tokens, config.text.kv_width()]
        );
        assert!(all_finite(&ctx, &pair.key) && all_finite(&ctx, &pair.value));
    }
}

#[test]
fn a_flow_step_produces_a_finite_velocity_at_the_action_width() {
    let (ctx, model, config) = model();
    let tokens = 4usize;
    let arena = HipArena::new(&ctx, HipMolmoAct2Model::arena_bytes(&config, tokens)).unwrap();

    let ids = HipDeviceBytes::new(&ctx, tokens * 4).unwrap();
    ids.upload_u32(&vec![3u32; tokens]).unwrap();
    let image_rows = PreparedRowIndices::new(&ctx, &[0], tokens).unwrap();
    let mut bitmap = vec![0u8; tokens];
    bitmap[0] = 1;
    let image_bitmap = HipDeviceBytes::new(&ctx, tokens).unwrap();
    image_bitmap.upload(&bitmap).unwrap();
    let text_positions = HipDeviceBytes::new(&ctx, tokens * 3 * 4).unwrap();
    let mut text_values = Vec::new();
    for i in 0..tokens as u32 {
        text_values.extend_from_slice(&[i, 0, 0]);
    }
    text_positions.upload_u32(&text_values).unwrap();

    let image_tokens = arena
        .tensor(vec![1, config.text.hidden_size], DType::BF16)
        .unwrap();
    let prefill = model
        .text_prefill(
            &arena,
            &ids,
            &image_tokens,
            &image_rows,
            &image_bitmap,
            &text_positions,
            tokens,
        )
        .unwrap();
    let context = model.prepare_context(&arena, &prefill.kv, tokens).unwrap();
    assert_eq!(context.kv.len(), config.action.num_layers);

    // One modulation row per block, as the plan caches them.
    let block_modulation = arena
        .tensor(
            vec![9 * config.action.hidden_size],
            DType::BF16,
        )
        .unwrap();
    let final_modulation = arena
        .tensor(vec![2 * config.action.hidden_size], DType::BF16)
        .unwrap();
    let modulations = vec![block_modulation; config.action.num_layers];
    let state = arena
        .tensor(
            vec![config.action_horizon, config.action_dim],
            DType::BF16,
        )
        .unwrap();
    let action_positions = HipDeviceBytes::new(&ctx, config.action_horizon * 3 * 4).unwrap();
    let mut action_values = Vec::new();
    for i in 0..config.action_horizon as u32 {
        action_values.extend_from_slice(&[i, 0, 0]);
    }
    action_positions.upload_u32(&action_values).unwrap();

    let cross_scratch = arena
        .tensor(
            vec![act_cross_scratch_elements(
                config.action_horizon,
                config.action.num_heads,
                context.kv[0].key.shape().dims()[0],
            )],
            DType::F32,
        )
        .unwrap();
    let velocity = model
        .flow_step(
            &arena,
            &state,
            &modulations,
            &final_modulation,
            &context,
            &action_positions,
            &cross_scratch,
        )
        .unwrap();
    assert_eq!(
        velocity.shape().dims(),
        vec![config.action_horizon, config.action_dim]
    );
    assert!(all_finite(&ctx, &velocity), "a flow step must stay finite");
}

fn all_finite(ctx: &HipContext, tensor: &Tensor) -> bool {
    ctx.synchronize().unwrap();
    ctx.to_cpu(tensor)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite())
}

/// A prompt with one image span, the shape the reference processor emits:
/// `[start][patch × tokens_per_view][end]` between text tokens.
fn prompt(config: &Config) -> Vec<u32> {
    let mut ids = vec![5u32, 6];
    ids.push(config.image_start_token_id);
    for _ in 0..config.tokens_per_view() {
        ids.push(config.image_patch_token_id);
    }
    ids.push(config.image_end_token_id);
    ids.push(8);
    ids
}

#[test]
fn the_runner_serves_a_request_through_a_prepared_plan() {
    let (ctx, model, config) = model();
    let runner = HipMolmoAct2Runner::new(Rc::new(model));
    // Patch rows arrive on the host, as they do for every other HIP VLA port;
    // the plan uploads them outside its graph.
    let patches = Tensor::zeros(
        vec![config.total_patches(), config.vit.patch_width()],
        DType::BF16,
    );
    let observation = Observation {
        vision: VisionObservation::Patches(patches),
        token_ids: prompt(&config),
        state: None,
        action_mask: None,
    };
    let request = VlaRequest::generated(&observation, RngKey::new(11, 0, 0));
    let action = runner.infer(&request).unwrap();
    assert_eq!(
        action.tensor().shape().dims(),
        vec![config.action_horizon, config.action_dim]
    );
    assert!(all_finite(&ctx, action.tensor()));

    // The plan is expected to have captured: a fixed profile with no host
    // round-trip inside the forward is exactly the shape the contract requires
    // to be device-resident.
    // The port's acceptance contract asks for capture on a fixed profile: the
    // forward is device-resident from the public input upload to the output
    // transfer, with no host round-trip inside it.
    assert_eq!(
        runner.execution_mode(),
        "graph",
        "a fixed profile must capture, not fall back to eager"
    );
    // A second request must reuse the plan instead of rebuilding it.
    let again = runner.infer(&request).unwrap();
    assert!(all_finite(&ctx, again.tensor()));
}

#[test]
fn the_runner_rejects_a_prompt_whose_image_span_is_wrong() {
    let (_ctx, model, config) = model();
    let runner = HipMolmoAct2Runner::new(Rc::new(model));
    let mut ids = prompt(&config);
    // Drop a patch marker: the pooled rows would no longer line up with the
    // features, which is the silent-failure case the check exists for.
    ids.remove(3);
    let observation = Observation {
        vision: VisionObservation::Patches(
            Tensor::zeros(
                vec![config.total_patches(), config.vit.patch_width()],
                DType::BF16,
            ),
        ),
        token_ids: ids,
        state: None,
        action_mask: None,
    };
    let request = VlaRequest::generated(&observation, RngKey::new(12, 0, 0));
    let error = match runner.infer(&request) {
        Ok(_) => panic!("a short image span must be rejected"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("image_patch"), "unexpected message: {error}");
}
