// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::auto::{AutoModel, LoadOptions, LoadedModel};
use crate::vla::{Observation, VlaMetadata};
use apxinf_core::{Device, RngKey, Tensor};

fn observation(n: usize) -> Observation {
    let mut token_ids = vec![151644, 872, 198];
    for _ in 0..2 {
        token_ids.push(151652);
        token_ids.extend([151655; 64]);
        token_ids.push(151653);
    }
    token_ids.extend(vec![123; n]);
    token_ids.extend([151645, 198]);
    Observation {
        vision: VisionObservation::RgbU8 {
            bytes: vec![128; RGB_BYTES],
            layout: ImageLayout::Nhwc,
        },
        token_ids,
        state: Some(Tensor::from_f32(vec![8], &[0.; 8]).unwrap()),
        action_mask: None,
    }
}

#[test]
fn validates_template_before_device_access() {
    for n in 1..=23 {
        let mut obs = observation(n);
        let validate =
            |o: &Observation| pack_controls(&VlaRequest::generated(o, RngKey::default()));
        validate(&obs).unwrap();
        for index in [0, 4, 67, 68, 69, 70, 133, 134, 135, obs.token_ids.len() - 1] {
            let old = std::mem::replace(&mut obs.token_ids[index], u32::MAX);
            assert!(validate(&obs).is_err());
            obs.token_ids[index] = old;
        }
        obs.vision = VisionObservation::RgbU8 {
            bytes: vec![0; RGB_BYTES - 1],
            layout: ImageLayout::Nhwc,
        };
        assert!(validate(&obs).is_err());
        obs.vision = VisionObservation::RgbU8 {
            bytes: vec![0; RGB_BYTES],
            layout: ImageLayout::Nchw,
        };
        assert!(validate(&obs).is_err());
    }
    for n in [0, 24, 60] {
        assert!(validate_tokens(&observation(n).token_ids).is_err());
    }
}

#[test]
fn packs_disjoint_state_ids_and_optional_latent() -> Result<()> {
    let state = [-1.0, 2.0, 3.0, -4.0, 0.5, -0.5, 0.0, 1.0];
    // Halfway inputs exercise both directions of ties-to-even.
    let lo = 1.0_f32 + 1.0 / 256.0;
    let hi = 1.0_f32 + 3.0 / 256.0;
    let values = [lo, hi, -lo, -hi];
    let repeats = NOISE[0] * NOISE[1] / values.len();
    let noise = Tensor::from_f32(NOISE.to_vec(), &values.repeat(repeats))?;
    let expected = [0x3f80u16, 0x3f82, 0xbf80, 0xbf82]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(repeats);
    for n in 1..=23 {
        let mut obs = observation(n);
        obs.state = Some(Tensor::from_f32(vec![8], &state)?);
        let prefix = pack_controls(&VlaRequest::generated(&obs, RngKey::default()))?;
        let tokens = obs
            .token_ids
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            &prefix[..32],
            state
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(&prefix[32..], tokens);
        let full = pack_controls(&VlaRequest::provided(&obs, &noise))?;
        let offset = full.len() - expected.len();
        assert_eq!(offset % 16, 0);
        assert!(offset - prefix.len() < 16);
        assert_eq!(&full[..prefix.len()], prefix);
        assert!(full[prefix.len()..offset].iter().all(|&v| v == 0));
        assert_eq!(&full[offset..], expected);
    }
    Ok(())
}

#[test]
fn validates_latent_state_and_metadata() -> Result<()> {
    let mut obs = observation(8);
    let correct = Tensor::from_f32(vec![40, 132], &[0.; 5280])?;
    pack_controls(&VlaRequest::provided(&obs, &correct))?;
    for bad in [
        Tensor::from_f32(vec![16, 7], &[0.; 112])?,
        Tensor::from_f32(vec![40, 132], &[f32::NAN; 5280])?,
        Tensor::from_f32(vec![40, 132], &[f32::MAX; 5280])?,
    ] {
        assert!(pack_controls(&VlaRequest::provided(&obs, &bad)).is_err());
    }
    let meta = VlaMetadata {
        embodiment_id: Some(2),
        attention_mask: Some(&[1; 145]),
        image_grid_thw: Some(&[[1, 16, 16]; 2]),
        planning: None,
    };
    let validate = |m| pack_controls(&VlaRequest::provided_with_metadata(&obs, &correct, m));
    validate(meta)?;
    assert!(validate(VlaMetadata {
        embodiment_id: Some(1),
        ..meta
    })
    .is_err());
    assert!(validate(VlaMetadata {
        attention_mask: Some(&[0; 145]),
        ..meta
    })
    .is_err());
    assert!(validate(VlaMetadata {
        image_grid_thw: Some(&[[1, 16, 16]]),
        ..meta
    })
    .is_err());
    for bad in [
        None,
        Some(Tensor::from_f32(vec![1, 8], &[0.; 8])?),
        Some(Tensor::from_f32(vec![8], &[f32::INFINITY; 8])?),
    ] {
        obs.state = bad;
        assert!(pack_controls(&VlaRequest::provided(&obs, &correct)).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "set APXINF_ULTRAFAST_PACK to a converted LIBERO-10 pack on SM89"]
fn auto_model_preparation_and_replay() -> Result<()> {
    let path = std::env::var_os("APXINF_ULTRAFAST_PACK").unwrap();
    let device = Device::Cuda(0);
    let LoadedModel::Vla(runtime) = AutoModel::load_model(device, &path, &LoadOptions::default())?
    else {
        panic!("expected VLA")
    };
    assert_eq!(runtime.model_variant(), Some("4090_best"));
    assert_eq!(runtime.action_shape(), ACTION);
    assert_eq!(runtime.initial_latent_shape(), NOISE);
    assert_eq!(runtime.execution_mode(), "unprepared");
    let obs = observation(8);
    let latent = Tensor::from_f32(vec![40, 132], &[0.; 5280])?;
    let sample = VlaRequest::provided(&obs, &latent);
    let seeded = VlaRequest::generated(&obs, RngKey::new(80504, 0, 0));
    let next = VlaRequest::generated(&obs, RngKey::new(80504, 1, 0));
    let first = runtime.infer_host_f32(&sample)?;
    assert_eq!(runtime.execution_mode(), "cuda-graph");
    let generated = runtime.infer_host_f32(&seeded)?;
    assert_ne!(generated, runtime.infer_host_f32(&next)?);
    assert_eq!(generated, runtime.infer_host_f32(&seeded)?);
    assert_eq!(first, runtime.infer_host_f32(&sample)?);
    let check = |a: Action, expected: &[f32]| -> Result<()> {
        assert_eq!(a.tensor().shape().dims(), ACTION);
        assert_eq!(a.tensor().device(), device);
        assert_eq!(a.tensor().dtype(), DType::F32);
        let b = CudaBuffer::from_tensor(a.tensor()).map_err(Error::Cuda)?;
        let mut raw = vec![0; expected.len() * 4];
        b.copy_to_host(&mut raw).map_err(Error::Cuda)?;
        assert_eq!(
            raw,
            expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        Ok(())
    };
    check(runtime.infer(&sample)?, &first)?;
    let mut retained = Vec::new();
    for (policy, mode) in [
        (ExecutionPolicy::Eager, ExecutionMode::Eager),
        (ExecutionPolicy::RequireGraph, ExecutionMode::Graph),
        (ExecutionPolicy::PreferGraph, ExecutionMode::Graph),
    ] {
        let plan = runtime.prepare_for(&sample, policy)?;
        assert_eq!(
            plan.status(),
            PreparationStatus::Ready {
                mode,
                fallback_reason: None
            }
        );
        check(plan.run(&seeded)?, &generated)?;
        assert!(plan
            .run(&VlaRequest::provided(&observation(9), &latent))
            .is_err());
        check(plan.run(&sample)?, &first)?;
        retained.push(plan);
    }
    runtime.clear_prepared()?;
    assert_eq!(runtime.execution_mode(), "unprepared");
    drop(runtime);
    for plan in retained {
        check(plan.run(&sample)?, &first)?;
    }
    Ok(())
}

#[test]
#[ignore = "set APXINF_ULTRAFAST_PACK to a converted LIBERO-10 pack on SM89"]
fn shared_projections_reuse_the_backend_recipe_directory() -> Result<()> {
    let path = std::env::var_os("APXINF_ULTRAFAST_PACK").unwrap();
    let directory = tempfile::tempdir().unwrap();
    let noise = Tensor::from_f32(vec![40, 132], &[0.; 5280])?;
    let infer = |autotune, tokens| -> Result<Vec<f32>> {
        let input = observation(tokens);
        let options = LoadOptions {
            autotune,
            tuning_path: Some(directory.path().to_path_buf()),
            ..Default::default()
        };
        let LoadedModel::Vla(model) = AutoModel::load_model(Device::Cuda(0), &path, &options)?
        else {
            panic!("expected VLA");
        };
        let result = model.infer_host_f32(&VlaRequest::provided(&input, &noise))?;
        assert_eq!(model.execution_mode(), "cuda-graph");
        Ok(result)
    };
    let recipes = || {
        std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "recipe"))
            .map(|p| {
                let record = std::fs::read(&p).unwrap();
                assert!(!record.is_empty());
                (p, record)
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    // Supplying a directory alone must not enable tuning. The two state
    // projections are fixed shapes. Only the BF16 text GEMM varies by length.
    let default = infer(false, 8)?;
    assert!(default.iter().all(|x| x.is_finite()));
    assert!(recipes().is_empty());
    let tuned = infer(true, 8)?;
    let first = recipes();
    assert_eq!(first.len(), 3);
    assert_eq!(infer(false, 8)?, tuned);
    assert_eq!(recipes(), first);

    let longer = infer(true, 9)?;
    let both = recipes();
    assert_eq!(both.len(), first.len() + 1);
    for (path, record) in &first {
        assert_eq!(both.get(path), Some(record));
    }
    assert_eq!(infer(false, 9)?, longer);
    assert_eq!(recipes(), both);
    Ok(())
}
