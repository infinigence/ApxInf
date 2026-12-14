//! π0.5 on HIP as a [`VlaRuntime`]: a prepared plan owns fixed device inputs
//! and one activation arena, and each run refills the inputs and reuses both.
//!
//! A graph records RGB conversion (when applicable), vision, the language
//! prefix and every flow step. Uploads and noise generation stay outside so
//! each replay consumes the current request.

use std::cell::RefCell;
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, NormalGenerator, Result, Tensor};
use apxinf_hip::graph::HipGraph;
use apxinf_hip::native::{self, HipArena, HipDeviceBytes};
use half::bf16;

use super::config::Config;
use super::model::HipPi05Model;
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent,
    PreparationStatus, PreparedInference, VisionObservation, VlaContract, VlaRequest, VlaRuntime,
};

pub struct HipPi05Runner {
    model: Rc<HipPi05Model>,
    /// The implicit plan `infer` keeps, for the most recent shape only: an
    /// arena is large, so a replacement is built after the old one is gone.
    prepared: RefCell<Option<(InferenceSpec, Rc<HipPi05Prepared>)>>,
}

impl HipPi05Runner {
    pub fn new(model: Rc<HipPi05Model>) -> Self {
        Self {
            model,
            prepared: RefCell::new(None),
        }
    }

    pub fn model(&self) -> &Rc<HipPi05Model> {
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
    ) -> Result<HipPi05Prepared> {
        HipPi05Prepared::new(Rc::clone(&self.model), *spec, policy, sample)
    }
}

/// One fixed-shape plan: device inputs at fixed addresses, the arena, and the
/// generator that fills the noise buffer in place.
pub struct HipPi05Prepared {
    spec: InferenceSpec,
    // Retire the graph before the model, arena and inputs whose addresses it records.
    graph: Option<(HipGraph, Tensor)>,
    fallback_reason: Option<String>,
    model: Rc<HipPi05Model>,
    arena: HipArena,
    patches: Tensor,
    images: Option<HipDeviceBytes>,
    token_ids: HipDeviceBytes,
    noise: Tensor,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
}

impl HipPi05Prepared {
    fn new(
        model: Rc<HipPi05Model>,
        spec: InferenceSpec,
        policy: ExecutionPolicy,
        sample: Option<&VlaRequest<'_>>,
    ) -> Result<Self> {
        spec.validate()?;
        let config = model.config();
        if spec.token_count > config.max_token_len {
            return Err(Error::Other(format!(
                "π0.5 token count {} exceeds maximum {}",
                spec.token_count, config.max_token_len
            )));
        }
        let ctx = model.context();
        let patches = ctx.to_device(&Tensor::zeros(patch_shape(config), DType::BF16))?;
        let noise = ctx.to_device(&Tensor::zeros(noise_shape(config), DType::BF16))?;
        let images = spec
            .image_layout
            .map(|_| HipDeviceBytes::new(ctx, image_bytes(config)))
            .transpose()?;
        let token_ids = HipDeviceBytes::new(ctx, spec.token_count * 4)?;
        let normal_generator = native::normal_generator(ctx, noise.clone())?;
        let arena = HipArena::new(ctx, HipPi05Model::arena_bytes(config, spec.token_count))?;
        let mut plan = Self {
            spec,
            graph: None,
            fallback_reason: None,
            model,
            arena,
            patches,
            images,
            token_ids,
            noise,
            normal_generator: RefCell::new(normal_generator),
        };
        if policy == ExecutionPolicy::Eager {
            return Ok(plan);
        }

        // Prime BLAS outside capture. With a real request, the optional GEMM
        // tuner sees its data. Shape-only preparation needs valid raw buffers.
        if let Some(sample) = sample {
            plan.bind_inputs(sample)?;
        } else {
            plan.token_ids.upload(&vec![0; plan.token_ids.len()])?;
            if let Some(images) = &plan.images {
                images.upload(&vec![0; images.len()])?;
            }
        }
        plan.forward()?;
        let ctx = plan.model.context();
        ctx.synchronize()?;
        // SAFETY: forward uses only plan-owned device buffers, fixed weights
        // and the reset arena. It neither transfers nor synchronizes, and
        // the plan keeps the captured output slot alive for every replay.
        match unsafe { HipGraph::capture(ctx, || plan.forward()) } {
            Ok(graph) => plan.graph = Some(graph),
            Err(err) if policy == ExecutionPolicy::PreferGraph => {
                ctx.stream_status()?;
                plan.fallback_reason = Some(err.to_string());
            }
            Err(err) => return Err(err),
        }
        Ok(plan)
    }

    fn bind_inputs(&self, request: &VlaRequest<'_>) -> Result<()> {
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

    fn forward(&self) -> Result<Tensor> {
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

impl PreparedInference for HipPi05Prepared {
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

impl VlaRuntime for HipPi05Runner {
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

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let action = self.infer(request)?;
        self.model.context().to_cpu(action.tensor())?.to_f32_vec()
    }
}

fn kernel_layout(layout: ImageLayout) -> native::ImageLayout {
    match layout {
        ImageLayout::Nhwc => native::ImageLayout::Nhwc,
        ImageLayout::Nchw => native::ImageLayout::Nchw,
    }
}

fn patch_shape(config: &Config) -> Vec<usize> {
    vec![
        config.num_views * config.patches_per_view(),
        3 * config.patch_size * config.patch_size,
    ]
}

fn noise_shape(config: &Config) -> Vec<usize> {
    vec![config.action_horizon, config.action_dim]
}

fn image_bytes(config: &Config) -> usize {
    config.num_views * 3 * config.image_size * config.image_size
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
    use super::*;
    use crate::hip_pi05::{checkpoint::Checkpoint, config::GemmaConfig};
    use crate::vla::Observation;
    use apxinf_core::RngKey;
    use apxinf_hip::HipContext;
    use std::sync::Arc;

    #[test]
    #[ignore = "requires hip:0 with graph support"]
    fn replay_reads_current_inputs_and_matches_eager() -> Result<()> {
        let ctx = Arc::new(HipContext::new(0)?);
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
        let model = HipPi05Model::new(ctx.clone(), config.clone(), &checkpoint)?;
        let runner = HipPi05Runner::new(Rc::new(model));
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
                |plan: &HipPi05Prepared| ctx.to_cpu(plan.run(&request)?.tensor())?.to_f32_vec();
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
