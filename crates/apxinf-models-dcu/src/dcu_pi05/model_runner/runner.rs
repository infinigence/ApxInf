//! π0.5 on DCU as a [`VlaRuntime`]: a prepared plan owns fixed device inputs
//! and one activation arena, and each run refills the inputs and reuses both.
//!
//! A graph records RGB conversion (when applicable), vision, the language
//! prefix and every flow step. Uploads and noise generation stay outside so
//! each replay consumes the current request.

use std::cell::RefCell;
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_dcu::native;
use half::bf16;

use super::{noise_shape, patch_shape, Config, DcuPi05Model, DcuPi05Prepared};
use apxinf_model_api::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent,
    PreparationStatus, PreparedInference, VisionObservation, VlaContract, VlaRequest, VlaRuntime,
};

pub struct DcuPi05Runner {
    model: Rc<DcuPi05Model>,
    /// The implicit plan `infer` keeps, for the most recent shape only: an
    /// arena is large, so a replacement is built after the old one is gone.
    prepared: RefCell<Option<(InferenceSpec, Rc<DcuPi05Prepared>)>>,
}

impl DcuPi05Runner {
    pub fn new(model: Rc<DcuPi05Model>) -> Self {
        Self {
            model,
            prepared: RefCell::new(None),
        }
    }

    pub fn model(&self) -> &Rc<DcuPi05Model> {
        &self.model
    }

    fn config(&self) -> &Config {
        self.model.config()
    }

    fn build(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
        sample: Option<&VlaRequest<'_>>,
    ) -> Result<DcuPi05Prepared> {
        DcuPi05Prepared::new(Rc::clone(&self.model), *spec, policy, sample)
    }
}

impl DcuPi05Prepared {
    pub(super) fn bind_inputs(&self, request: &VlaRequest<'_>) -> Result<()> {
        let observation = request.observation;
        let config = self.model.config();
        let ctx = self.model.context();
        match &observation.vision {
            VisionObservation::Patches(patches) => {
                let patches = host_bf16(patches, patch_shape(config), "patches")?;
                native::upload(ctx, &patches, &self.patches)?;
            }
            VisionObservation::RgbU8 { bytes, .. } => {
                let images = self
                    .images
                    .as_ref()
                    .expect("an RGB plan holds an image buffer");
                if bytes.len() != images.len() {
                    return Err(Error::Other(format!(
                        "π0.5 expected {} raw image bytes, got {}",
                        images.len(),
                        bytes.len()
                    )));
                }
                images.upload(bytes)?;
            }
        }
        self.token_ids.upload_u32(&observation.token_ids)?;
        match request.initial_latent {
            InitialLatent::Provided(latent) => {
                let latent = host_bf16(latent, noise_shape(config), "initial latent")?;
                native::upload(ctx, &latent, &self.noise)?;
            }
            InitialLatent::Generate { rng } => {
                self.normal_generator.borrow_mut().generate(rng)?;
            }
        }
        Ok(())
    }

    pub(super) fn forward(&self) -> Result<Tensor> {
        let config = self.model.config();
        let ctx = self.model.context();
        self.arena.reset();
        if let (Some(images), Some(layout)) = (&self.images, self.spec.image_layout) {
            native::rgb_to_patches(
                ctx,
                images,
                kernel_layout(layout),
                config.num_views,
                config.image_size,
                config.patch_size,
                &self.patches,
            )?;
        }
        self.model.infer(
            &self.arena,
            &self.patches,
            &self.token_ids,
            self.spec.token_count,
            &self.noise,
        )
    }
}

impl PreparedInference for DcuPi05Prepared {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        PreparationStatus::Ready {
            mode: if self.graph.is_some() {
                ExecutionMode::Graph
            } else {
                ExecutionMode::Eager
            },
            fallback_reason: self.fallback_reason.clone(),
        }
    }

    /// The returned action lives in the arena: the next run overwrites it.
    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let observation = request.observation;
        observation.validate()?;
        if !self.spec.matches(observation) {
            return Err(Error::Other(format!(
                "prepared π0.5 spec {:?} does not match observation {:?}",
                self.spec,
                observation.inference_spec()
            )));
        }
        self.bind_inputs(request)?;
        if let Some((graph, output)) = &self.graph {
            graph.launch(self.model.context())?;
            return Ok(Action::new(output.clone()));
        }
        self.forward().map(Action::new)
    }
}

impl VlaRuntime for DcuPi05Runner {
    fn model_variant(&self) -> Option<&'static str> {
        Some("bf16")
    }

    fn contract(&self) -> VlaContract {
        let c = self.config();
        VlaContract {
            action_shape: [c.action_horizon, c.action_dim],
            patch_shape: [
                c.num_views * c.patches_per_view(),
                3 * c.patch_size * c.patch_size,
            ],
            max_token_len: c.max_token_len,
            num_views: c.num_views,
            image_size: c.image_size,
            patch_size: c.patch_size,
            accepts_rgb_u8: true,
        }
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        request.observation.validate()?;
        let spec = request.observation.inference_spec();
        let cached = self
            .prepared
            .borrow()
            .as_ref()
            .filter(|(s, _)| *s == spec)
            .map(|(_, p)| Rc::clone(p));
        let prepared = match cached {
            Some(prepared) => prepared,
            None => {
                self.clear_prepared()?;
                let prepared =
                    Rc::new(self.build(&spec, ExecutionPolicy::PreferGraph, Some(request))?);
                *self.prepared.borrow_mut() = Some((spec, Rc::clone(&prepared)));
                prepared
            }
        };
        prepared.run(request)
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(self.build(spec, policy, None)?))
    }

    fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        sample.observation.validate()?;
        let spec = sample.observation.inference_spec();
        Ok(Box::new(self.build(&spec, policy, Some(sample))?))
    }

    fn execution_mode(&self) -> &'static str {
        match self.prepared.borrow().as_ref() {
            Some((_, plan)) if plan.graph.is_some() => "graph",
            Some(_) => "eager",
            None => "unprepared",
        }
    }

    fn clear_prepared(&self) -> Result<()> {
        // The arena may still be read by queued work; let it finish first.
        self.model.context().synchronize()?;
        drop(self.prepared.borrow_mut().take());
        Ok(())
    }

    fn action_to_host_f32(&self, action: &Action) -> Result<Vec<f32>> {
        self.model.context().to_cpu(action.tensor())?.to_f32_vec()
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let action = self.infer(request)?;
        self.action_to_host_f32(&action)
    }
}

fn kernel_layout(layout: ImageLayout) -> native::ImageLayout {
    match layout {
        ImageLayout::Nhwc => native::ImageLayout::Nhwc,
        ImageLayout::Nchw => native::ImageLayout::Nchw,
    }
}

/// A host tensor of `shape` as BF16, converting from any float dtype.
fn host_bf16(tensor: &Tensor, shape: Vec<usize>, label: &str) -> Result<Tensor> {
    if tensor.device() != Device::Cpu {
        return Err(Error::Other(format!("π0.5 {label} must be a CPU tensor")));
    }
    if tensor.shape().dims() != shape {
        return Err(Error::Other(format!(
            "π0.5 {label} shape {:?} does not match {shape:?}",
            tensor.shape().dims()
        )));
    }
    if tensor.dtype() == DType::BF16 {
        return Ok(tensor.clone());
    }
    let values: Vec<bf16> = tensor
        .to_f32_vec()?
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    Tensor::from_bf16(shape, &values)
}

#[cfg(test)]
mod tests {
    use super::super::image_bytes;
    use super::*;
    use crate::dcu_pi05::{config::GemmaConfig, Checkpoint};
    use apxinf_model_api::vla::Observation;
    use apxinf_core::RngKey;
    use apxinf_dcu::DcuContext;
    use std::sync::Arc;

    #[test]
    #[ignore = "requires dcu:0 with graph support"]
    fn replay_reads_current_inputs_and_matches_eager() -> Result<()> {
        let ctx = Arc::new(DcuContext::new(0)?);
        let gemma = GemmaConfig {
            width: 64,
            depth: 2,
            mlp_dim: 128,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
        };
        let config = Arc::new(Config {
            num_views: 1,
            image_size: 28,
            vision_width: 64,
            vision_mlp_dim: 128,
            vision_depth: 1,
            vision_heads: 1,
            vision_head_dim: 64,
            language: gemma,
            action_expert: gemma,
            vocab_size: 64,
            action_horizon: 4,
            num_flow_steps: 2,
            ..Config::default()
        });
        let checkpoint = Checkpoint::synthetic(&config, 7)?;
        let model = DcuPi05Model::new(ctx.clone(), config.clone(), &checkpoint)?;
        let runner = DcuPi05Runner::new(Rc::new(model));
        let mut obs = Observation {
            vision: VisionObservation::RgbU8 {
                bytes: vec![23; image_bytes(&config)],
                layout: ImageLayout::Nhwc,
            },
            token_ids: vec![1, 2, 3],
            state: None,
            action_mask: None,
        };
        let spec = obs.inference_spec();
        let eager = runner.build(&spec, ExecutionPolicy::Eager, None)?;
        let replay = runner.build(&spec, ExecutionPolicy::RequireGraph, None)?;
        assert!(replay.graph.as_ref().unwrap().0.nodes() > 0);
        let check = |request: VlaRequest<'_>| -> Result<Vec<f32>> {
            let run =
                |plan: &DcuPi05Prepared| ctx.to_cpu(plan.run(&request)?.tensor())?.to_f32_vec();
            let result = run(&replay)?;
            assert_eq!(result, run(&eager)?);
            Ok(result)
        };
        let noise = Tensor::zeros(noise_shape(&config), DType::BF16);
        let first = check(VlaRequest::provided(&obs, &noise))?;
        if let VisionObservation::RgbU8 { bytes, .. } = &mut obs.vision {
            bytes.fill(201);
        }
        let changed = check(VlaRequest::provided(&obs, &noise))?;
        assert_ne!(changed, first);
        obs.token_ids[1] = 9;
        assert_ne!(check(VlaRequest::provided(&obs, &noise))?, changed);
        let rng = RngKey::new(7, 0, 0);
        let generated = check(VlaRequest::generated(&obs, rng))?;
        assert_ne!(
            generated,
            check(VlaRequest::generated(&obs, RngKey::new(7, 0, 1)))?
        );
        assert_eq!(
            runner.infer_host_f32(&VlaRequest::generated(&obs, rng))?,
            generated
        );
        assert_eq!(runner.execution_mode(), "graph");
        runner.clear_prepared()?;
        assert_eq!(runner.execution_mode(), "unprepared");
        assert_eq!(generated, check(VlaRequest::generated(&obs, rng))?);
        obs.token_ids.push(4);
        assert!(replay.run(&VlaRequest::generated(&obs, rng)).is_err());
        Ok(())
    }
}
