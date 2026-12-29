//! A valid custom language MLP width must still load and run.
//!
//! `Config::validate()` accepts any positive `mlp_dim`, and the public loader
//! takes a caller-supplied config with synthetic weights. The transposed GeGLU
//! the 16384-wide checkpoint uses only exists for whole 128-column tiles, so
//! narrower widths have to take the m-major GeGLU + GEMM path the port had
//! before; without that fallback the first language layer's warmup fails.
//!
//! ```sh
//! cargo test -p apxinf-model --features hip --test hip_pi05_custom_mlp -- --nocapture
//! ```
//!
//! Synthetic weights keep the test checkpoint-free; it needs a HIP device and
//! skips without one.

#![cfg(feature = "hip")]

use std::path::Path;
use std::sync::Arc;

use apxinf_core::Tensor;
use apxinf_hip::HipContext;
use apxinf_model::auto::{LoadOptions, SyntheticWeights};
use apxinf_model::hip_pi05::{load_runner, Config};
use apxinf_model::vla::{Observation, VisionObservation, VlaRequest, VlaRuntime};

const TOKEN_COUNT: usize = 10;

/// The module restructure moved `checkpoint`, `runner` and the time embedding
/// out of their old modules. These are the import paths external callers were
/// written against; they must keep resolving without the callers changing.
#[test]
fn the_pre_restructure_import_paths_still_resolve() {
    use apxinf_model::hip_pi05::checkpoint::{Checkpoint, Linear};
    use apxinf_model::hip_pi05::config::sinusoidal_time_embedding;
    use apxinf_model::hip_pi05::runner::{HipPi05Prepared, HipPi05Runner};
    use apxinf_model::hip_pi05::HipPi05Model;

    let _: fn(&Config, u64) -> apxinf_core::Result<Checkpoint> = Checkpoint::synthetic;
    let _: fn(f32, usize, f32, f32) -> Vec<f32> = sinusoidal_time_embedding;
    let _: fn(std::rc::Rc<HipPi05Model>) -> HipPi05Runner = HipPi05Runner::new;
    let _ = std::any::type_name::<Linear>();
    let _ = std::any::type_name::<HipPi05Prepared>();
}

#[test]
fn a_language_mlp_width_below_the_transposed_tiles_still_runs() {
    let Ok(ctx) = HipContext::new(0) else {
        eprintln!("skipping: no HIP device");
        return;
    };
    let ctx = Arc::new(ctx);
    let mut config = Config::default();
    config.language.depth = 2;
    config.language.mlp_dim = 192;
    config.action_expert.depth = 2;
    config
        .validate()
        .expect("the narrow-MLP configuration is valid");

    let options = LoadOptions {
        synthetic: Some(SyntheticWeights { seed: 7 }),
        ..LoadOptions::default()
    };
    let runner = load_runner(Path::new("."), ctx, &options, Some(config))
        .expect("a valid custom config must load with synthetic weights");

    let config = runner.model().config();
    let patches = vec![config.patch_rows(), config.patch_width()];
    let patch_count = patches[0] * patches[1];
    let noise_shape = vec![config.action_horizon, config.action_dim];
    let noise_count = noise_shape[0] * noise_shape[1];
    let to_bf16 = |value: f32| half::bf16::from_f32(value);
    let observation = Observation {
        vision: VisionObservation::Patches(
            Tensor::from_bf16(patches, &vec![to_bf16(0.5); patch_count]).unwrap(),
        ),
        token_ids: vec![1; TOKEN_COUNT],
        state: None,
        action_mask: None,
    };
    let noise = Tensor::from_bf16(noise_shape, &vec![to_bf16(0.25); noise_count]).unwrap();
    let request = VlaRequest::provided(&observation, &noise);

    // The implicit plan's warmup runs the first language layer: that is
    // where the unconditional transposed path used to be refused.
    let action = runner
        .infer(&request)
        .expect("the forward must complete on the m-major fallback");
    assert!(action.tensor().numel() > 0);
}
