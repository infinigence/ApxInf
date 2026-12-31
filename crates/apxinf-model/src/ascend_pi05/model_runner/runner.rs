//! PI0.5 Ascend runner: eager + graph capture execution (BF16 and selective INT8).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use apxinf_core::{DType, Device, Error, NormalGenerator, Result, Tensor};
use half::bf16;

use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent, Observation,
    PreparationStatus, PreparedInference, VisionObservation, VlaRequest, VlaRuntime,
};

use crate::ascend_pi05::backend::{
    self, capture, transfers, CapturedGraph, Context, DeviceBuffer, ExecutionSession,
    ImageLayout as KernelImageLayout, PinnedReplay, RawStream,
};
use crate::ascend_pi05::model::{ModelVariant, PreparedForward};
use crate::ascend_pi05::Pi05Config;

use super::staged_replay::StagedReplay;

enum ReplayPlan {
    Single(CapturedGraph),
    Staged(StagedReplay),
}

impl ReplayPlan {
    fn stream(&self) -> RawStream {
        match self {
            Self::Single(graph) => graph.stream(),
            Self::Staged(graph) => graph.stream(),
        }
    }

    fn replay(&self) -> Result<()> {
        match self {
            Self::Single(graph) => graph.replay(),
            Self::Staged(graph) => graph.replay(),
        }
    }
}

struct EagerInputs {
    patches: Tensor,
    raw_images: Option<DeviceBuffer>,
    noise: Tensor,
    token_ids: DeviceBuffer,
    session: ExecutionSession,
}

struct PreparedBuffers {
    patches: Tensor,
    noise: Tensor,
    token_ids: DeviceBuffer,
    normal_generator: Box<dyn NormalGenerator>,
}

/// Owning prepared PI0.5 inference plan (eager or graph-captured).
pub struct Pi05PreparedInference {
    spec: InferenceSpec,
    config: Arc<Pi05Config>,
    model: ModelVariant,
    inputs: EagerInputs,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
    captured_graph: Option<ReplayPlan>,
    pinned_replay: Option<RefCell<PinnedReplay>>,
    prepared_forward: Option<PreparedForward>,
    /// Output tensor from the capture run. After graph replay, this tensor's
    /// device buffer contains the new inference result.
    capture_output: Option<Tensor>,
    fallback_reason: Option<String>,
    // Release buffers/session before the last context owner.
    backend: Arc<Context>,
}

impl Drop for Pi05PreparedInference {
    fn drop(&mut self) {
        // Synchronize to ensure no pending async ops on the stream.
        let _ = backend::synchronize(&self.backend);
        // Drop captured graph FIRST — aclmdlRIDestroy may reference
        // device memory encoded in the graph (workspace pool, output buffers).
        // Rust drops fields in declaration order, which would free
        // inputs.session (WorkspacePool) before captured_graph, causing
        // aclmdlRIDestroy to segfault on freed pool memory.
        self.pinned_replay.take();
        self.captured_graph.take();
        self.prepared_forward.take();
        // Drop capture_output next — it may reference pool memory.
        self.capture_output.take();
        // Remaining fields (inputs, session/pool, model, etc.) drop in
        // declaration order after this returns.
    }
}

impl Pi05PreparedInference {
    fn input_tokens<'a>(&self, ids: &'a [u32]) -> Result<Cow<'a, [u32]>> {
        if !self.config.libero_single_graph {
            return Ok(Cow::Borrowed(ids));
        }
        self.backend.ensure_context();
        self.model.update_libero_bucket(ids.len())?;
        let mut padded = vec![0; 183];
        padded[..ids.len()].copy_from_slice(ids);
        Ok(Cow::Owned(padded))
    }

    fn run_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        if let (
            Some(graph),
            Some(output),
            Some(staging),
            VisionObservation::Patches(patches),
            InitialLatent::Provided(noise),
        ) = (
            &self.captured_graph,
            &self.capture_output,
            &self.pinned_replay,
            &request.observation.vision,
            request.initial_latent,
        ) {
            let patches = normalize_tensor(
                Some(patches),
                self.inputs.patches.dtype(),
                patch_shape(&self.config),
                "patches",
            )?
            .expect("request patches");
            let noise = normalize_tensor(
                Some(noise),
                self.inputs.noise.dtype(),
                noise_shape(&self.config),
                "initial latent",
            )?
            .expect("provided latent");
            backend::reset_diagnostics();
            let token_ids = self.input_tokens(&request.observation.token_ids)?;
            let actions = staging.borrow_mut().run_on(
                &self.backend,
                graph.stream(),
                || graph.replay(),
                (&patches, &self.inputs.patches),
                (&noise, &self.inputs.noise),
                (&token_ids, &self.inputs.token_ids),
                output,
            )?;
            backend::print_diagnostics();
            return Ok(actions);
        }
        let action = self.run(request)?;
        backend::to_cpu(action.tensor())?.to_f32_vec()
    }

    fn update_eager_inputs(&self, inputs: &EagerInputs, request: &VlaRequest<'_>) -> Result<()> {
        let observation = request.observation;
        backend::synchronize(&self.backend)?;
        let patches = normalize_tensor(
            match &observation.vision {
                VisionObservation::Patches(patches) => Some(patches),
                VisionObservation::RgbU8 { bytes, .. } => {
                    let raw = inputs
                        .raw_images
                        .as_ref()
                        .expect("prepared raw image input");
                    if bytes.len() != raw.size() {
                        return Err(Error::Other(format!(
                            "PI0.5 expected {} raw image bytes, got {}",
                            raw.size(),
                            bytes.len()
                        )));
                    }
                    raw.copy_host_bytes_blocking(bytes)?;
                    None
                }
            },
            self.model.input_dtype(),
            patch_shape(&self.config),
            "patches",
        )?;
        if let Some(patches) = patches.as_ref() {
            transfers::copy_cpu_to_npu(patches, &inputs.patches)?;
        }
        match request.initial_latent {
            InitialLatent::Provided(latent) => {
                let noise = normalize_tensor(
                    Some(latent),
                    self.model.input_dtype(),
                    noise_shape(&self.config),
                    "initial latent",
                )?
                .expect("provided latent is present");
                transfers::copy_cpu_to_npu(&noise, &inputs.noise)?;
            }
            InitialLatent::Generate { rng } => {
                self.normal_generator.borrow_mut().generate(rng)?;
            }
        }
        let token_ids = self.input_tokens(&observation.token_ids)?;
        copy_token_ids(&inputs.token_ids, &token_ids)?;
        Ok(())
    }

    fn run_eager(&self, inputs: &EagerInputs, request: &VlaRequest<'_>) -> Result<Action> {
        self.update_eager_inputs(inputs, request)?;

        // RGB preprocessing if needed
        if let (Some(raw), Some(layout)) = (&inputs.raw_images, self.spec.image_layout) {
            self.model
                .preprocess_rgb(raw, &inputs.patches, kernel_image_layout(layout))?;
        }

        // Phase 5a diagnostics: reset counters before inference
        backend::reset_diagnostics();
        let infer_start = std::time::Instant::now();

        let action = backend::with_session(&inputs.session, || {
            self.model.infer(
                &inputs.patches,
                &inputs.token_ids,
                self.spec.token_count,
                &inputs.noise,
            )
        })?;

        let infer_elapsed = infer_start.elapsed();
        let sync_start = std::time::Instant::now();

        // Single synchronization after the entire forward pass.
        // Replaces ~9600 per-op aclrtSynchronizeStream calls.
        backend::synchronize(&self.backend)?;

        let sync_elapsed = sync_start.elapsed();

        backend::print_diagnostics();

        Ok(Action::new(self.backend.retain_output(&action)?))
    }
}

impl PreparedInference for Pi05PreparedInference {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        let mode = if self.captured_graph.is_some() {
            ExecutionMode::Graph
        } else {
            ExecutionMode::Eager
        };
        PreparationStatus::Ready {
            mode,
            fallback_reason: self.fallback_reason.clone(),
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let observation = request.observation;
        observation.validate()?;
        if graph_spec(&self.config, observation.inference_spec())? != self.spec {
            return Err(Error::Other(format!(
                "prepared PI0.5 spec {:?} does not match observation {:?}",
                self.spec,
                observation.inference_spec()
            )));
        }
        self.update_eager_inputs(&self.inputs, request)?;

        // RGB preprocessing if needed (outside graph/closure — input update)
        if let (Some(raw), Some(layout)) = (&self.inputs.raw_images, self.spec.image_layout) {
            self.model
                .preprocess_rgb(raw, &self.inputs.patches, kernel_image_layout(layout))?;
        }

        backend::reset_diagnostics();
        let infer_start = std::time::Instant::now();

        let action = if let Some(graph) = &self.captured_graph {
            // Graph replay: single aclmdlRIExecuteAsync replaces 4761 per-op dispatches.
            graph.replay()?;
            // The capture_output tensor's device buffer now contains the result.
            self.capture_output.clone().expect("capture output")
        } else {
            // Eager mode: run all 4761 ops through with_session.
            backend::with_session(&self.inputs.session, || {
                self.model.infer(
                    &self.inputs.patches,
                    &self.inputs.token_ids,
                    self.spec.token_count,
                    &self.inputs.noise,
                )
            })?
        };

        let infer_elapsed = infer_start.elapsed();
        let sync_start = std::time::Instant::now();

        backend::synchronize(&self.backend)?;

        let sync_elapsed = sync_start.elapsed();

        let mode_str = if self.captured_graph.is_some() {
            "graph"
        } else {
            "eager"
        };
        backend::print_diagnostics();

        Ok(Action::new(self.backend.retain_output(&action)?))
    }
}

/// PI0.5 Ascend model runner (eager and captured).
pub struct Pi05ModelRunner {
    backend: Arc<Context>,
    config: Arc<Pi05Config>,
    model: ModelVariant,
    prepared: RefCell<Option<(InferenceSpec, std::rc::Rc<Pi05PreparedInference>)>>,
}

impl Pi05ModelRunner {
    pub(in crate::ascend_pi05) fn new(
        backend: Arc<Context>,
        config: Arc<Pi05Config>,
        model: ModelVariant,
    ) -> Self {
        Self {
            backend,
            config,
            model,
            prepared: RefCell::new(None),
        }
    }

    fn prepared_for_request(
        &self,
        request: &VlaRequest<'_>,
    ) -> Result<std::rc::Rc<Pi05PreparedInference>> {
        let observation = request.observation;
        observation.validate()?;
        let spec = graph_spec(&self.config, observation.inference_spec())?;
        let needs_prepare = self
            .prepared
            .borrow()
            .as_ref()
            .map_or(true, |(cached_spec, _)| *cached_spec != spec);
        if needs_prepare {
            self.clear_prepared()?;
        }
        cached_or_build(&mut self.prepared.borrow_mut(), spec, || {
            self.build_prepared(&spec, ExecutionPolicy::PreferGraph)
        })
    }

    fn allocate_prepared_buffers(&self, spec: &InferenceSpec) -> Result<PreparedBuffers> {
        self.backend.ensure_context();
        spec.validate()?;
        if spec.token_count > self.config.max_token_len {
            return Err(Error::Other(format!(
                "PI0.5 token count {} exceeds maximum {}",
                spec.token_count, self.config.max_token_len
            )));
        }
        let dtype = self.model.input_dtype();
        let patches = backend::to_device(
            &self.backend,
            &Tensor::zeros(
                patch_shape(&self.config),
                self.model.input_dtype(),
            ),
        )?;
        let noise = backend::to_device(
            &self.backend,
            &Tensor::zeros(noise_shape(&self.config), dtype),
        )?;
        let normal_generator = backend::create_normal_generator(&self.backend, noise.clone())?;
        let token_ids = DeviceBuffer::alloc_zeros(spec.token_count * 4, self.backend.device_id())?;
        Ok(PreparedBuffers {
            patches,
            noise,
            token_ids,
            normal_generator,
        })
    }

    fn prepare_eager_inputs(
        &self,
        spec: &InferenceSpec,
        patches: Tensor,
        noise: Tensor,
        token_ids: DeviceBuffer,
        raw_images: Option<DeviceBuffer>,
    ) -> Result<EagerInputs> {
        let session = ExecutionSession::with_capacity(
            self.model.workspace_requirements(spec.token_count)?.bytes,
            self.backend.device_id(),
        )?;
        let inputs = EagerInputs {
            patches,
            raw_images,
            noise,
            token_ids,
            session,
        };

        // Phase 5a diagnostics: time the prepare phase
        backend::reset_diagnostics();
        let prepare_start = std::time::Instant::now();

        let output = backend::prepare_with_session(&inputs.session, || {
            if let (Some(raw), Some(layout)) = (&inputs.raw_images, spec.image_layout) {
                self.model
                    .preprocess_rgb(raw, &inputs.patches, kernel_image_layout(layout))?;
            }
            self.model.infer(
                &inputs.patches,
                &inputs.token_ids,
                spec.token_count,
                &inputs.noise,
            )
        })?;

        let prepare_closure_elapsed = prepare_start.elapsed();
        let sync_start = std::time::Instant::now();
        backend::synchronize(&self.backend)?;
        let sync_elapsed = sync_start.elapsed();

        backend::print_diagnostics();

        drop(output);
        Ok(inputs)
    }

    fn build_eager(&self, spec: &InferenceSpec) -> Result<Pi05PreparedInference> {
        let build_start = std::time::Instant::now();
        let PreparedBuffers {
            patches,
            noise,
            token_ids,
            normal_generator,
        } = self.allocate_prepared_buffers(spec)?;
        let raw_images = spec
            .image_layout
            .is_some()
            .then(|| DeviceBuffer::alloc_zeros(image_bytes(&self.config), self.backend.device_id()))
            .transpose()?;
        let inputs = self.prepare_eager_inputs(spec, patches, noise, token_ids, raw_images)?;
        Ok(Pi05PreparedInference {
            spec: *spec,
            backend: Arc::clone(&self.backend),
            config: Arc::clone(&self.config),
            model: self.model.clone(),
            inputs,
            normal_generator: RefCell::new(normal_generator),
            captured_graph: None,
            pinned_replay: None,
            prepared_forward: None,
            capture_output: None,
            fallback_reason: None,
        })
    }

    /// Build a graph-captured prepared inference.
    ///
    /// First runs a warmup pass (same as eager) to stabilize workspace pool
    /// allocations, then captures the forward pass into an RI graph.
    /// Subsequent `run` calls replay the graph (1 dispatch vs 4761).
    fn build_graphed(&self, spec: &InferenceSpec) -> Result<Pi05PreparedInference> {
        let build_start = std::time::Instant::now();
        let PreparedBuffers {
            patches,
            noise,
            token_ids,
            normal_generator,
        } = self.allocate_prepared_buffers(spec)?;
        let raw_images = spec
            .image_layout
            .is_some()
            .then(|| DeviceBuffer::alloc_zeros(image_bytes(&self.config), self.backend.device_id()))
            .transpose()?;
        let inputs = self.prepare_eager_inputs(spec, patches, noise, token_ids, raw_images)?;
        let raw_rgb = inputs.raw_images.is_some();

        // Preprocess RGB outside capture — it uses D2H copy which is
        // forbidden during RI capture.
        if let (Some(raw), Some(layout)) = (&inputs.raw_images, spec.image_layout) {
            self.model
                .preprocess_rgb(raw, &inputs.patches, kernel_image_layout(layout))?;
        }

        let capture_start = std::time::Instant::now();
        let prepared_forward = self.model.prepare_forward()?;
        let capture_single = || {
            capture(&self.backend, &inputs.session, || {
                prepared_forward.infer(&inputs.patches, &inputs.token_ids, spec.token_count, &inputs.noise)
            })
            .map(|(graph, output)| (ReplayPlan::Single(graph), output))
        };
        let staged = if raw_rgb {
            None
        } else {
            match StagedReplay::capture(
                &self.model, &self.backend, &inputs.session,
                &inputs.patches, &inputs.token_ids, spec.token_count, &inputs.noise,
            ) {
                Ok(staged) => staged.map(|(graph, output)| (ReplayPlan::Staged(graph), output)),
                Err(error) => {
                    eprintln!("[apxinf] PI0.5 staged graph capture failed: {error}");
                    None
                }
            }
        };
        let (captured_graph, output) = match staged {
            Some(replay) => replay,
            None => capture_single()?,
        };
        if self.config.libero_single_graph && std::env::var_os("APXINF_PI05_GRAPH_DIAG").is_some() {
            let graph_type = match &captured_graph {
                ReplayPlan::Single(_) => "single",
                ReplayPlan::Staged(_) => "staged",
            };
            eprintln!("[apxinf] PI0.5 LIBERO 951 captured {graph_type} graph");
        }
        let capture_elapsed = capture_start.elapsed();
        let pinned_replay = if backend::supports_pinned_replay() && !raw_rgb && output.dtype() == DType::BF16 {
            PinnedReplay::new(
                inputs.patches.size_in_bytes(),
                inputs.noise.size_in_bytes(),
                inputs.token_ids.size(),
                output.size_in_bytes(),
            )
            .ok()
            .map(RefCell::new)
        } else {
            None
        };

        Ok(Pi05PreparedInference {
            spec: *spec,
            backend: Arc::clone(&self.backend),
            config: Arc::clone(&self.config),
            model: self.model.clone(),
            inputs,
            normal_generator: RefCell::new(normal_generator),
            captured_graph: Some(captured_graph),
            pinned_replay,
            prepared_forward: Some(prepared_forward),
            capture_output: Some(output),
            fallback_reason: None,
        })
    }

    fn build_prepared(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Pi05PreparedInference> {
        let bucket = graph_spec(&self.config, *spec)?;
        let spec = &bucket;
        if matches!(policy, ExecutionPolicy::Eager) {
            return self.build_eager(spec);
        }
        if std::env::var_os("APXINF_NO_GRAPH").is_some() {
            if matches!(policy, ExecutionPolicy::RequireGraph) {
                return Err(Error::Other(
                    "RequireGraph conflicts with APXINF_NO_GRAPH".into(),
                ));
            }
            let mut plan = self.build_eager(spec)?;
            plan.fallback_reason = Some("APXINF_NO_GRAPH disables capture".into());
            return Ok(plan);
        }
        match self.build_graphed(spec) {
            Ok(plan) => Ok(plan),
            Err(e) if matches!(policy, ExecutionPolicy::PreferGraph) => {
                let mut plan = self.build_eager(spec)?;
                plan.fallback_reason = Some(e.to_string());
                Ok(plan)
            }
            Err(e) => Err(e),
        }
    }
}

impl VlaRuntime for Pi05ModelRunner {
    fn model_variant(&self) -> Option<&'static str> {
        Some(self.model.name())
    }

    fn denoise_schedule(&self) -> Option<(usize, f32, &'static str)> {
        Some((
            self.config.num_flow_steps,
            self.config.flow_start_time,
            self.config.denoise_solver.as_str(),
        ))
    }

    fn contract(&self) -> crate::VlaContract {
        crate::VlaContract {
            action_shape: [self.config.action_horizon, self.config.action_dim],
            patch_shape: [
                self.config.num_views * self.config.patches_per_view(),
                3 * self.config.patch_size * self.config.patch_size,
            ],
            max_token_len: self.config.max_token_len,
            num_views: self.config.num_views,
            image_size: self.config.image_size,
            patch_size: self.config.patch_size,
            accepts_rgb_u8: true,
        }
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.prepared_for_request(request)?.run(request)
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(self.build_prepared(spec, policy)?))
    }

    fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        sample.observation.validate()?;
        self.prepare_with_policy(&sample.observation.inference_spec(), policy)
    }

    fn execution_mode(&self) -> &'static str {
        match self.prepared.borrow().as_ref() {
            Some((_, prepared)) => {
                if prepared.captured_graph.is_some() {
                    "graph"
                } else {
                    "eager"
                }
            }
            None => "unprepared",
        }
    }

    fn clear_prepared(&self) -> Result<()> {
        backend::synchronize(&self.backend)?;
        drop(self.prepared.borrow_mut().take());
        Ok(())
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        self.prepared_for_request(request)?.run_host_f32(request)
    }

    fn calibration_amax(&self, request: &VlaRequest<'_>) -> Result<BTreeMap<String, f32>> {
        request.observation.validate()?;
        if self.config.libero_single_graph {
            return Err(Error::Other("PI0.5 calibration requires the variable-length path".into()));
        }
        let prepared = self.build_eager(&request.observation.inference_spec())?;
        prepared.run_eager(&prepared.inputs, request)?;
        // The calibrate method is on the model, called via the model variant
        self.model.calibrate(
            &prepared.inputs.patches,
            &prepared.inputs.token_ids,
            prepared.spec.token_count,
            &prepared.inputs.noise,
        )
    }

    fn calibration_plan(&self) -> Result<Vec<String>> {
        Ok(
            crate::ascend_pi05::Pi05CalibrationPlan::for_config(&self.config)
                .sites()
                .to_vec(),
        )
    }
}

fn kernel_image_layout(layout: ImageLayout) -> KernelImageLayout {
    match layout {
        ImageLayout::Nhwc => KernelImageLayout::Nhwc,
        ImageLayout::Nchw => KernelImageLayout::Nchw,
    }
}

fn patch_shape(config: &Pi05Config) -> Vec<usize> {
    vec![
        config.num_views * config.patches_per_view(),
        3 * config.patch_size * config.patch_size,
    ]
}

fn noise_shape(config: &Pi05Config) -> Vec<usize> {
    vec![config.action_horizon, config.action_dim]
}

fn image_bytes(config: &Pi05Config) -> usize {
    config.num_views * 3 * config.image_size * config.image_size
}

fn graph_spec(config: &Pi05Config, mut spec: InferenceSpec) -> Result<InferenceSpec> {
    if config.libero_single_graph {
        if !(1..=183).contains(&spec.token_count) {
            return Err(Error::Other("PI0.5 LIBERO bucket expects 1 through 183 text tokens".into()));
        }
        spec.token_count = 183;
    }
    Ok(spec)
}

fn copy_token_ids(buffer: &DeviceBuffer, token_ids: &[u32]) -> Result<()> {
    let bytes = token_ids
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    buffer.copy_host_bytes_blocking(&bytes)
}

fn normalize_tensor<'a>(
    tensor: Option<&'a Tensor>,
    dtype: DType,
    shape: Vec<usize>,
    label: &str,
) -> Result<Option<Cow<'a, Tensor>>> {
    let Some(tensor) = tensor else {
        return Ok(None);
    };
    if tensor.device() != Device::Cpu {
        return Err(Error::Other(format!("PI0.5 {label} must be a CPU tensor")));
    }
    if tensor.shape().dims() != shape {
        return Err(Error::Other(format!(
            "PI0.5 {label} shape {:?} does not match {:?}",
            tensor.shape().dims(),
            shape
        )));
    }
    if tensor.dtype() == dtype {
        return Ok(Some(Cow::Borrowed(tensor)));
    }
    let values = tensor.to_f32_vec()?;
    let converted = match dtype {
        DType::BF16 => Tensor::from_bf16(
            shape,
            &values.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
        )?,
        _ => {
            return Err(Error::Other(format!(
                "PI0.5 cannot normalize {label} to {dtype}"
            )))
        }
    };
    Ok(Some(Cow::Owned(converted)))
}

fn cached_or_build<K, V>(
    cache: &mut Option<(K, std::rc::Rc<V>)>,
    key: K,
    build: impl FnOnce() -> Result<V>,
) -> Result<std::rc::Rc<V>>
where
    K: Copy + PartialEq,
{
    if let Some((cached_key, value)) = cache.as_ref() {
        if *cached_key == key {
            return Ok(std::rc::Rc::clone(value));
        }
    }
    drop(cache.take());
    let value = std::rc::Rc::new(build()?);
    *cache = Some((key, std::rc::Rc::clone(&value)));
    Ok(value)
}

impl Pi05ModelRunner {
    pub fn infer_host_f32_with_dump(
        &self,
        request: &VlaRequest<'_>,
    ) -> Result<(
        Vec<f32>,
        std::collections::BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    )> {
        use std::collections::BTreeMap;
        request.observation.validate()?;
        let observation = request.observation;
        let spec = observation.inference_spec();
        if self.config.libero_single_graph {
            return Err(Error::Other("PI0.5 activation dumps require the variable-length path".into()));
        }
        let prepared = self.build_eager(&spec)?;

        // CRITICAL: copy provided noise/patches/token_ids into the prepared
        // eager buffers (otherwise they stay at the zeros from
        // allocate_prepared_buffers). Mirrors run_eager/run update path.
        prepared.update_eager_inputs(&prepared.inputs, request)?;

        // RGB preprocessing if needed (outside session — input update).
        if let (Some(raw), Some(layout)) = (&prepared.inputs.raw_images, spec.image_layout) {
            self.model.preprocess_rgb(
                raw,
                &prepared.inputs.patches,
                kernel_image_layout(layout),
            )?;
        }

        backend::reset_diagnostics();
        let dump = backend::with_session(&prepared.inputs.session, || {
            self.model.infer_with_dump(
                &prepared.inputs.patches,
                &prepared.inputs.token_ids,
                spec.token_count,
                &prepared.inputs.noise,
                None::<usize>,
            )
        })?;
        backend::synchronize(&self.backend)?;

        // Copy all intermediate tensors to host as f32.
        let tensor_to_f32 = |t: &Tensor| -> Result<(Vec<f32>, Vec<usize>)> {
            let cpu = backend::to_cpu(t)?;
            let shape = cpu.shape().dims().to_vec();
            let data = cpu.to_f32_vec()?;
            Ok((data, shape))
        };

        let action_f32 = tensor_to_f32(&dump.action)?;
        let mut captures: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();

        // Vision
        captures.insert(
            "vision.output".to_string(),
            tensor_to_f32(&dump.vision_output)?,
        );
        for (i, layer_out) in dump.vision_layer_outputs.iter().enumerate() {
            captures.insert(
                format!("vision.layer.{i}.output"),
                tensor_to_f32(layer_out)?,
            );
        }

        // Prefix embedding
        captures.insert(
            "prefix.embedding".to_string(),
            tensor_to_f32(&dump.prefix_embedding)?,
        );

        // Language layers
        for (i, layer_out) in dump.language_layer_outputs.iter().enumerate() {
            captures.insert(
                format!("language.layer.{i}.output"),
                tensor_to_f32(layer_out)?,
            );
        }

        // Denoise steps
        for (step, (state, action_layers)) in dump.denoise_step_outputs.iter().enumerate() {
            captures.insert(format!("denoise.step.{step}.state"), tensor_to_f32(state)?);
            for (layer, layer_out) in action_layers.iter().enumerate() {
                captures.insert(
                    format!("denoise.step.{step}.action_layer.{layer}.output"),
                    tensor_to_f32(layer_out)?,
                );
            }
        }

        // First transformer block internals per denoise step.
        // Keys: denoise.step.{step}.block0.{field}
        for (step, internals_opt) in dump.denoise_step_first_block_internals.iter().enumerate() {
            let Some(internals) = internals_opt else {
                continue;
            };
            let prefix = format!("denoise.step.{step}.block0");
            captures.insert(
                format!("{prefix}.normalized"),
                tensor_to_f32(&internals.normalized)?,
            );
            captures.insert(format!("{prefix}.qkv"), tensor_to_f32(&internals.qkv)?);
            captures.insert(
                format!("{prefix}.q_post_rope"),
                tensor_to_f32(&internals.q_post_rope)?,
            );
            captures.insert(
                format!("{prefix}.k_post_rope"),
                tensor_to_f32(&internals.k_post_rope)?,
            );
            captures.insert(format!("{prefix}.v"), tensor_to_f32(&internals.v)?);
            captures.insert(
                format!("{prefix}.attn_out"),
                tensor_to_f32(&internals.attn_out)?,
            );
            captures.insert(
                format!("{prefix}.attn_proj"),
                tensor_to_f32(&internals.attn_proj)?,
            );
            captures.insert(
                format!("{prefix}.post_attn_hidden"),
                tensor_to_f32(&internals.post_attn_hidden)?,
            );
            captures.insert(
                format!("{prefix}.post_attn_norm"),
                tensor_to_f32(&internals.post_attn_norm)?,
            );
            captures.insert(
                format!("{prefix}.geglu_out"),
                tensor_to_f32(&internals.geglu_out)?,
            );
            captures.insert(
                format!("{prefix}.mlp_proj"),
                tensor_to_f32(&internals.mlp_proj)?,
            );
            captures.insert(
                format!("{prefix}.mlp_hidden"),
                tensor_to_f32(&internals.mlp_hidden)?,
            );
            captures.insert(
                format!("{prefix}.mlp_next_norm"),
                tensor_to_f32(&internals.mlp_next_norm)?,
            );
        }

        Ok((action_f32.0, captures))
    }
}
