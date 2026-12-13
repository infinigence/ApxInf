//! Fixed buffers hold each request's RGB or patches, tokens and initial noise.
//! One MACA graph covers RGB patchification through the last flow step.

use std::cell::RefCell;
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, NormalGenerator, Result, Tensor};
use apxinf_maca::graph::MacaGraph;
use apxinf_maca::native::{self, MacaArena, MacaDeviceBytes};
use half::bf16;

use super::config::Config;
use super::model::MacaPi05Model;
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent,
    PreparationStatus, PreparedInference, VisionObservation, VlaContract, VlaRequest, VlaRuntime,
};

pub struct MacaPi05Runner {
    model: Rc<MacaPi05Model>,
    /// The implicit plan `infer` keeps, for the most recent shape only: an
    /// arena is large, so a replacement is built after the old one is gone.
    prepared: RefCell<Option<MacaPi05Prepared>>,
}

impl MacaPi05Runner {
    pub fn new(model: Rc<MacaPi05Model>) -> Self {
        Self {
            model,
            prepared: RefCell::new(None),
        }
    }

    pub fn model(&self) -> &Rc<MacaPi05Model> {
        &self.model
    }

    fn build(
        &self,
        spec: InferenceSpec,
        policy: ExecutionPolicy,
        sample: Option<&VlaRequest<'_>>,
    ) -> Result<MacaPi05Prepared> {
        let mut plan = MacaPi05Prepared::new(Rc::clone(&self.model), spec)?;
        if let Some(sample) = sample {
            plan.bind_inputs(sample)?;
        } else {
            // Shape-only preparation uses zeroed patch/noise tensors and
            // initializes byte buffers before the first kernel reads them.
            plan.token_ids.upload_u32(&vec![0; spec.token_count])?;
            if let Some(images) = &plan.images {
                images.upload(&vec![0; images.len()])?;
            }
        }
        let ctx = self.model.context();
        plan.forward()?;
        ctx.synchronize()?;
        if policy != ExecutionPolicy::Eager {
            // SAFETY: forward only enqueues device operations on this stream.
            // The plan retains the model, inputs and arena at fixed addresses
            // until after the captured graph has been destroyed.
            let captured = unsafe { MacaGraph::capture(ctx, || plan.forward()) };
            match captured {
                Ok(pair) => plan.graph = Some(pair),
                Err(error) if policy == ExecutionPolicy::PreferGraph => {
                    ctx.synchronize()?;
                    plan.fallback_reason = Some(error.to_string());
                }
                Err(error) => return Err(error),
            }
        }
        Ok(plan)
    }
}

/// One fixed-shape plan: device inputs at fixed addresses, the arena, and the
/// generator that fills the noise buffer in place.
pub struct MacaPi05Prepared {
    graph: Option<(MacaGraph, Tensor)>,
    fallback_reason: Option<String>,
    spec: InferenceSpec,
    model: Rc<MacaPi05Model>,
    arena: MacaArena,
    patches: Tensor,
    images: Option<MacaDeviceBytes>,
    token_ids: MacaDeviceBytes,
    noise: Tensor,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
}

impl Drop for MacaPi05Prepared {
    fn drop(&mut self) {
        // Explicit plans may be dropped while replay is still queued.
        if self.graph.is_some() {
            let _ = self.model.context().synchronize();
        }
    }
}

impl MacaPi05Prepared {
    fn new(model: Rc<MacaPi05Model>, spec: InferenceSpec) -> Result<Self> {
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
            .map(|_| MacaDeviceBytes::new(ctx, image_bytes(config)))
            .transpose()?;
        let token_ids = MacaDeviceBytes::new(ctx, spec.token_count * 4)?;
        let normal_generator = native::normal_generator(ctx, noise.clone())?;
        let arena = MacaArena::new(ctx, MacaPi05Model::arena_bytes(config, spec.token_count))?;
        Ok(Self {
            graph: None,
            fallback_reason: None,
            spec,
            model,
            arena,
            patches,
            images,
            token_ids,
            noise,
            normal_generator: RefCell::new(normal_generator),
        })
    }

    fn validate_request(config: &Config, request: &VlaRequest<'_>) -> Result<()> {
        let observation = request.observation;
        observation.validate()?;
        if observation.token_ids.len() > config.max_token_len {
            return Err(Error::Contract("PI0.5 MACA token limit exceeded"));
        }
        if observation
            .token_ids
            .iter()
            .any(|&id| id as usize >= config.vocab_size)
        {
            return Err(Error::Other(
                "PI0.5 MACA token ID outside vocabulary".into(),
            ));
        }
        if observation.state.is_some()
            || observation.action_mask.is_some()
            || request.metadata.attention_mask.is_some()
            || request.metadata.image_grid_thw.is_some()
            || request.metadata.embodiment_id.is_some()
            || request.metadata.planning.is_some()
        {
            return Err(Error::Other(
                "PI0.5 MACA expects state encoded in tokens and no masks or metadata".into(),
            ));
        }
        let check = |tensor: &Tensor, shape: [usize; 2]| {
            if tensor.device() != Device::Cpu
                || tensor.shape().dims() != shape
                || !matches!(tensor.dtype(), DType::F32 | DType::F16 | DType::BF16)
            {
                return Err(Error::Other(format!(
                    "PI0.5 MACA expected a floating point CPU tensor of shape {shape:?}"
                )));
            }
            Ok(())
        };
        match &observation.vision {
            VisionObservation::Patches(p) => check(p, [config.patch_rows(), config.patch_width()])?,
            VisionObservation::RgbU8 { bytes, .. } if bytes.len() != image_bytes(config) => {
                return Err(Error::DataLengthMismatch {
                    expected: image_bytes(config),
                    got: bytes.len(),
                });
            }
            _ => {}
        }
        if let InitialLatent::Provided(noise) = request.initial_latent {
            check(noise, [config.action_horizon, config.action_dim])?;
        }
        Ok(())
    }

    fn bind_inputs(&self, request: &VlaRequest<'_>) -> Result<()> {
        let observation = request.observation;
        let ctx = self.model.context();
        match &observation.vision {
            VisionObservation::Patches(patches) => {
                native::upload(ctx, &host_bf16(patches)?, &self.patches)?;
            }
            VisionObservation::RgbU8 { bytes, .. } => {
                self.images.as_ref().expect("RGB plan").upload(bytes)?;
            }
        }
        self.token_ids.upload_u32(&observation.token_ids)?;
        match request.initial_latent {
            InitialLatent::Provided(latent) => {
                native::upload(ctx, &host_bf16(latent)?, &self.noise)?;
            }
            InitialLatent::Generate { rng } => {
                self.normal_generator.borrow_mut().generate(rng)?;
            }
        }
        Ok(())
    }

    fn run_bound(&self) -> Result<Action> {
        if let Some((graph, output)) = &self.graph {
            graph.launch(self.model.context())?;
            return Ok(Action::new(output.clone()));
        }
        self.forward().map(Action::new)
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

impl PreparedInference for MacaPi05Prepared {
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

    /// The returned action lives in the arena until the next run overwrites it.
    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        if !self.spec.matches(request.observation) {
            return Err(Error::Other(format!(
                "prepared PI0.5 spec {:?} does not match observation {:?}",
                self.spec,
                request.observation.inference_spec()
            )));
        }
        Self::validate_request(self.model.config(), request)?;
        self.bind_inputs(request)?;
        self.run_bound()
    }
}

impl VlaRuntime for MacaPi05Runner {
    fn model_variant(&self) -> Option<&'static str> {
        Some("bf16")
    }

    fn contract(&self) -> VlaContract {
        let c = self.model.config();
        VlaContract {
            action_shape: [c.action_horizon, c.action_dim],
            patch_shape: [c.patch_rows(), c.patch_width()],
            max_token_len: c.max_token_len,
            num_views: c.num_views,
            image_size: c.image_size,
            patch_size: c.patch_size,
            accepts_rgb_u8: true,
        }
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let spec = request.observation.inference_spec();
        if let Some(plan) = self.prepared.borrow().as_ref().filter(|p| p.spec == spec) {
            return plan.run(request);
        }
        // A rejected observation must leave the active plan usable.
        MacaPi05Prepared::validate_request(self.model.config(), request)?;
        self.clear_prepared()?;
        let plan = self.build(spec, ExecutionPolicy::PreferGraph, Some(request))?;
        let action = plan.run_bound()?;
        *self.prepared.borrow_mut() = Some(plan);
        Ok(action)
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(self.build(*spec, policy, None)?))
    }

    fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        MacaPi05Prepared::validate_request(self.model.config(), sample)?;
        Ok(Box::new(self.build(
            sample.observation.inference_spec(),
            policy,
            Some(sample),
        )?))
    }

    fn execution_mode(&self) -> &'static str {
        match self.prepared.borrow().as_ref() {
            Some(plan) if plan.graph.is_some() => "graph",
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
    vec![config.patch_rows(), config.patch_width()]
}

fn noise_shape(config: &Config) -> Vec<usize> {
    vec![config.action_horizon, config.action_dim]
}

fn image_bytes(config: &Config) -> usize {
    config.num_views * 3 * config.image_size * config.image_size
}

fn host_bf16(tensor: &Tensor) -> Result<Tensor> {
    if tensor.dtype() == DType::BF16 {
        return Ok(tensor.clone());
    }
    let values: Vec<bf16> = tensor
        .to_f32_vec()?
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    Tensor::from_bf16(tensor.shape().clone(), &values)
}
