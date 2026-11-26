//! The accuracy gate: ApxInf's MolmoAct2 output against the reference forward.
//!
//! Replays the exact request the reference saw — its token ids, its patch grid,
//! its initial noise — and compares the action chunk. The reference runs F32 and
//! this port runs BF16, so the gate is a tolerance, not equality: cosine on the
//! flattened chunk and a relative L2 that a correct BF16 port clears with room
//! and a structurally wrong one misses by an order of magnitude.
//!
//! ```text
//! cargo run -p apxinf-model --features hip --release --example molmoact2_hip_accuracy -- \
//!     <checkpoint-dir> devlocal/molmoact2-hip/fixtures
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;

use apxinf_core::{DType, Error, Tensor};
use apxinf_hip::HipContext;
use apxinf_model::auto::LoadOptions;
use apxinf_model::hip_molmoact2::load_runner;
use apxinf_model::vla::{
    InferenceSpec, InitialLatent, Observation, VisionObservation, VlaRequest, VlaRuntime,
};

/// Minimum cosine on the flattened chunk. A BF16 port against an F32 reference
/// lands well above this; a port with a wrong layer or a wrong mask lands far
/// below it.
const MIN_COSINE: f64 = 0.999;
/// Maximum relative L2.
const MAX_REL_L2: f64 = 0.05;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let checkpoint: PathBuf = args.next().ok_or("usage: <checkpoint-dir> <fixture-dir>")?.into();
    let fixture: PathBuf = args.next().ok_or("usage: <checkpoint-dir> <fixture-dir>")?.into();

    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture.join("ref_forward_meta.json"))?)?;
    let token_ids: Vec<u32> = meta["token_ids"]
        .as_array()
        .ok_or("fixture has no token_ids")?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as u32)
        .collect();
    let patch_shape: Vec<usize> = meta["patch_shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let action_shape: Vec<usize> = meta["action_shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let expected = read_f32(&fixture.join("ref_actions.f32"))?;
    let reference_checksum = meta["action_checksum"].as_f64().unwrap_or(f64::NAN);
    // The fixture is three files written by different steps of a dump, and
    // they have silently drifted apart before: a run then compares against
    // actions the metadata does not describe and looks like a model bug. Check
    // the metadata against the tensor before trusting either.
    let actual_checksum: f64 = expected.iter().map(|v| *v as f64).sum();
    let tolerance = 1e-3 * reference_checksum.abs().max(1.0);
    if (actual_checksum - reference_checksum).abs() > tolerance {
        return Err(Error::Other(format!(
            "fixture is inconsistent: ref_actions.f32 sums to {actual_checksum:.6} but \
             ref_forward_meta.json records {reference_checksum:.6}; regenerate both from \
             one dump"
        ))
        .into());
    }

    // The reference's own patch grid, converted to the runtime's BF16 dtype.
    let patch_values = read_f32(&fixture.join("ref_patches.f32"))?;
    let patches: Vec<half::bf16> = patch_values.iter().map(|v| half::bf16::from_f32(*v)).collect();
    let patches = Tensor::from_bf16(patch_shape.clone(), &patches)?;
    let noise_values = read_f32(&fixture.join("ref_noise.f32"))?;
    let noise: Vec<half::bf16> = noise_values.iter().map(|v| half::bf16::from_f32(*v)).collect();
    let noise = Tensor::from_bf16(vec![10, 32], &noise)?;

    let ctx = Arc::new(HipContext::new(0)?);
    let runner = load_runner(&checkpoint, Arc::clone(&ctx), &LoadOptions::default())?;
    println!(
        "checkpoint loaded; prompt {} tokens, patches {:?}",
        token_ids.len(),
        patch_shape
    );

    // The reference dump calls `generate_actions_from_inputs` without
    // `action_dim_is_pad`, so its fixture is unmasked; masking here would
    // compare two different computations. `APXINF_MOLMOACT2_ACTION_DIM` turns
    // it on for a path that does mask.
    let action_dim = std::env::var("APXINF_MOLMOACT2_ACTION_DIM")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32);
    let mask_values: Vec<f32> = (0..32)
        .map(|d| if d < action_dim { 1.0 } else { 0.0 })
        .collect();
    let action_mask = Tensor::from_f32(vec![32], &mask_values)?;
    let observation = Observation {
        vision: VisionObservation::Patches(patches.clone()),
        token_ids,
        state: None,
        action_mask: Some(action_mask),
    };
    let request = VlaRequest {
        observation: &observation,
        initial_latent: InitialLatent::Provided(&noise),
        metadata: apxinf_model::vla::VlaMetadata {
            attention_mask: None,
            image_grid_thw: None,
            embodiment_id: None,
            planning: None,
        },
    };
    let _ = InferenceSpec {
        token_count: observation.token_ids.len(),
        image_layout: None,
    };

    // Bisect the pipeline before the end-to-end number: the adapter's output is
    // the seam between the tower and the text stack, and the reference dumped
    // its checksum.
    {
        let model = std::rc::Rc::clone(runner.model());
        let arena = apxinf_hip::native::HipArena::new(
            &ctx,
            apxinf_model::hip_molmoact2::HipMolmoAct2Model::arena_bytes(
                model.config(),
                observation.token_ids.len(),
            ),
        )?;
        let config = model.config();
        let device_patches = ctx.to_device(&Tensor::zeros(
            vec![config.total_patches(), config.vit.patch_width()],
            DType::BF16,
        ))?;
        apxinf_hip::native::upload(&ctx, &patches, &device_patches)?;
        let pooled = model.encode_vision(&arena, &device_patches)?;
        ctx.synchronize()?;
        let values = ctx.to_cpu(&pooled)?.to_f32_vec()?;
        let sum: f64 = values.iter().map(|v| *v as f64).sum();
        let abs: f64 = values.iter().map(|v| (*v as f64).abs()).sum();
        println!("pooled:    sum {sum:.6}  abs_sum {abs:.6}  shape {:?}", pooled.shape().dims());
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(fixture.join("ours_pooled.f32"), &raw)?;
        if let Some(pooled_ref) = meta.get("pooled") {
            println!(
                "reference: sum {:.6}  abs_sum {:.6}  shape {:?}",
                pooled_ref["checksum"].as_f64().unwrap_or(f64::NAN),
                pooled_ref["abs_sum"].as_f64().unwrap_or(f64::NAN),
                pooled_ref["shape"]
            );
        }
    }

    // The text backbone next: the reference dumped each layer's fused qkv
    // projection checksum, and the port splits that projection into q/k/v, so
    // the three together are the comparable quantity.
    {
        let model = std::rc::Rc::clone(runner.model());
        let arena = apxinf_hip::native::HipArena::new(
            &ctx,
            apxinf_model::hip_molmoact2::HipMolmoAct2Model::arena_bytes(
                model.config(),
                observation.token_ids.len(),
            ),
        )?;
        let config = model.config();
        let token_count = observation.token_ids.len();
        let device_patches = ctx.to_device(&Tensor::zeros(
            vec![config.total_patches(), config.vit.patch_width()],
            DType::BF16,
        ))?;
        // `APXINF_MOLMOACT2_ZERO_PATCHES` matches the reference's `REF_ZERO`:
        // a blank image with the real prompt, so the two curves are the same
        // condition rather than merely similar.
        if std::env::var("APXINF_MOLMOACT2_ZERO_PATCHES").is_err() {
            apxinf_hip::native::upload(&ctx, &patches, &device_patches)?;
        }
        let image_tokens = model.encode_vision(&arena, &device_patches)?;

        let ids = apxinf_hip::native::HipDeviceBytes::new(&ctx, token_count * 4)?;
        ids.upload_u32(&observation.token_ids)?;
        let (rows, bitmap) =
            apxinf_model::hip_molmoact2::image_spans(config, &observation.token_ids)?;
        let image_rows =
            apxinf_hip::native::PreparedRowIndices::new(&ctx, &rows, token_count)?;
        let image_bitmap = apxinf_hip::native::HipDeviceBytes::new(&ctx, token_count)?;
        image_bitmap.upload(&bitmap)?;
        let text_positions = apxinf_hip::native::HipDeviceBytes::new(&ctx, token_count * 3 * 4)?;
        let mut values = Vec::with_capacity(token_count * 3);
        for index in 0..token_count as u32 {
            values.extend_from_slice(&[index, 0, 0]);
        }
        text_positions.upload_u32(&values)?;

        let prefill = model.text_prefill(
            &arena,
            &ids,
            &image_tokens,
            &image_rows,
            &image_bitmap,
            &text_positions,
            token_count,
        )?;
        ctx.synchronize()?;
        let values = ctx.to_cpu(&prefill.final_norm)?.to_f32_vec()?;
        let sum: f64 = values.iter().map(|v| *v as f64).sum();
        let abs: f64 = values.iter().map(|v| (*v as f64).abs()).sum();
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let suffix = if std::env::var("APXINF_MOLMOACT2_ZERO_PATCHES").is_ok() {
            "_zero"
        } else {
            ""
        };
        std::fs::write(fixture.join(format!("ours_ln_f{suffix}.f32")), &raw)?;
        if let Some(reference) = meta.get("ln_f") {
            println!(
                "ln_f:      sum {sum:+.3} (ref {:+.3})  abs_sum {abs:.3} (ref {:.3})",
                reference["checksum"].as_f64().unwrap_or(f64::NAN),
                reference["abs_sum"].as_f64().unwrap_or(f64::NAN)
            );
        } else {
            println!("ln_f:      sum {sum:+.3}  abs_sum {abs:.3}");
        }
        let _ = config;
    }

    // The step-0 modulation of block 0: the whole action expert is conditioned
    // on it, so it is checked before the block's own math.
    {
        let spec = InferenceSpec {
            token_count: observation.token_ids.len(),
            image_layout: None,
        };
        let plan = runner.prepare_plan(&spec, apxinf_model::vla::ExecutionPolicy::Eager)?;
        if let Some(final_modulation) = plan.first_final_modulation.as_ref() {
            let values = ctx.to_cpu(final_modulation)?.to_f32_vec()?;
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(fixture.join("ours_final_modulation.f32"), &raw)?;
            println!("final_modulation[0]: first 4 {:?}", &values[..4.min(values.len())]);
        }
        if let Some(modulation) = plan.first_modulation.as_ref() {
            let values = ctx.to_cpu(modulation)?.to_f32_vec()?;
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(fixture.join("ours_modulation.f32"), &raw)?;
            println!(
                "modulation[0][0]: {} values, sum {:+.4}, abs_sum {:.4}",
                values.len(),
                values.iter().map(|v| *v as f64).sum::<f64>(),
                values.iter().map(|v| (*v as f64).abs()).sum::<f64>()
            );
        }
    }

    let action = runner.infer(&request)?;
    let got = ctx.to_cpu(action.tensor())?.to_f32_vec()?;
    if got.len() != expected.len() {
        return Err(Error::Other(format!(
            "action has {} values, the reference has {} (expected {:?})",
            got.len(),
            expected.len(),
            action_shape
        ))
        .into());
    }
    let raw: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(fixture.join("ours_actions.f32"), &raw)?;
    let (cosine, rel_l2) = compare(&got, &expected);
    let got_sum: f64 = got.iter().map(|v| *v as f64).sum();
    let got_abs: f64 = got.iter().map(|v| (*v as f64).abs()).sum();
    let got_max = got.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("ours:      sum {got_sum:+.6}  abs_sum {got_abs:.6}  max_abs {got_max:.6}");
    println!(
        "reference: sum {reference_checksum:+.6}  (abs_sum {:.6})",
        meta["action_abs_sum"].as_f64().unwrap_or(f64::NAN)
    );
    println!("cosine {cosine:.6}  relL2 {rel_l2:.6}");
    let ok = cosine >= MIN_COSINE && rel_l2 <= MAX_REL_L2;
    println!(
        "gate: cosine >= {MIN_COSINE} and relL2 <= {MAX_REL_L2} -> {}",
        if ok { "PASS" } else { "FAIL" }
    );
    if !ok {
        return Err("the action chunk does not match the reference".into());
    }
    Ok(())
}

fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut norm_got = 0.0f64;
    let mut norm_want = 0.0f64;
    let mut diff = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (*g as f64, *w as f64);
        dot += g * w;
        norm_got += g * g;
        norm_want += w * w;
        diff += (g - w) * (g - w);
    }
    let cosine = dot / (norm_got.sqrt() * norm_want.sqrt()).max(1e-12);
    let rel_l2 = diff.sqrt() / norm_want.sqrt().max(1e-12);
    (cosine, rel_l2)
}

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{} is not a whole number of f32 values", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
