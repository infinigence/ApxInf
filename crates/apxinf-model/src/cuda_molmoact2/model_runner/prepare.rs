//! Resource preparation, the raw eager execution of one request, and the prepared plan (graph or eager).
//!
//! * Raw eager (`ModelRunner::run`): everything belongs to the request and is created for it, so nothing
//!   from a previous observation can leak into the next. There is no `ExecutionSession`: every native
//!   GEMM/attention execution is created and destroyed per call and each GEMM synchronizes. The only
//!   persistent resource is the BF16 noise buffer the device-side generator fills. This is an internal
//!   path (the tuning pre-run and the reference check of the tests), not the execution mode of `infer`.
//! * Prepared (`Plan`): one fixed token structure (image layout, prefill segments, number of visible
//!   context rows). The plan owns every device buffer the computation touches: the uint8 image buffer,
//!   the BF16 noise buffer (+ its F32 staging buffer for host-supplied noise), the token / context-row
//!   tables, the F32 output, and the workspace and prepared executions for its traversal.
//!   Graph replay uses a parent of independent VLM and expert children for the admitted SM110
//!   profiles, or a whole-model capture for other profiles. Each request rewrites the input
//!   buffers in place and replays the graph. A plan built with
//!   `ExecutionPolicy::Eager` (and the fallback plan of `PreferGraph`) is *prepared eager*: the same
//!   buffers and session, no capture; each request rewrites the buffers and the host enqueues the same
//!   traversal on the prepared executions, with one synchronization at the end. The traversal is
//!   `MolmoAct2Model::forward`, the same function the raw eager path calls.
use crate::cuda_molmoact2::backend::ops::{prepare_with_session, with_session, ExecutionSession};
use crate::cuda_molmoact2::backend::sampling::create_normal_generator;
use crate::cuda_molmoact2::backend::{capture, quantization, CapturedGraph, CudaBuffer, CudaContext, QuantizationArgs, QuantizationSemantic};
use crate::cuda_molmoact2::config::MolmoAct2Config;
use crate::cuda_molmoact2::model::{HostPlan, MolmoAct2Model, RequestPlan};
use crate::vla::*;
use apxinf_core::{DType, Error, NormalGenerator, Result, Shape, Tensor};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::graph::{capture_segmented, prepare_and_drain, probe_high_water, MIB};
use super::runner::{invalid, ModelRunner};

/// Persistent per-runner state of the eager path: the BF16 `[horizon, width]` noise the generator writes.
pub(super) struct Resources {
    noise: Tensor,
    generator: Box<dyn NormalGenerator>,
}

fn alloc_tensor(ctx: &CudaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    CudaBuffer::alloc(bytes, ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), dtype)
        .map_err(Error::Cuda)
}

fn alloc_zeroed_tensor(ctx: &CudaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    CudaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), dtype)
        .map_err(Error::Cuda)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

impl Resources {
    pub fn new(ctx: &CudaContext, cfg: &MolmoAct2Config) -> Result<Self> {
        let ex = &cfg.expert;
        let noise = alloc_tensor(ctx, vec![ex.max_action_horizon, ex.max_action_dim], DType::BF16)?;
        let generator = create_normal_generator(ctx, noise.clone())?;
        Ok(Self { noise, generator })
    }
}

impl ModelRunner {
    /// Raw eager forward pass for one request (no plan, no session; see the module comment).
    pub(in crate::cuda_molmoact2) fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.validate_request(request)?;
        let observation = request.observation;
        let VisionObservation::RgbU8 { bytes, .. } = &observation.vision else {
            return Err(invalid("RGB input required"));
        };
        let (horizon, width) = (self.model.config().expert.max_action_horizon, self.model.config().expert.max_action_dim);

        // Request inputs: images, then the token-derived plan, then the noise.
        let rgb = CudaBuffer::alloc(bytes.len(), self.ctx.device_id()).map_err(Error::Cuda)?;
        rgb.copy_from_host_on(bytes, self.ctx.stream()).map_err(Error::Cuda)?;
        let plan = self.model.plan(&observation.token_ids)?;
        let noise = match request.initial_latent {
            InitialLatent::Provided(noise) => {
                let device = crate::cuda_molmoact2::backend::transfers::to_cuda(
                    &Tensor::from_f32(vec![horizon, width], noise.as_f32()?)?,
                    self.ctx.device_id(),
                )?;
                self.model.noise_to_bf16(&device)?
            }
            InitialLatent::Generate { rng } => {
                // The generator fills the runner's buffer on the context stream; the flow reads it on the
                // same stream and every request ends with a synchronization, so one buffer is safe.
                let mut resources = self.resources.try_borrow_mut().map_err(|_| invalid("runner is already running"))?;
                resources.generator.generate(rng)?;
                resources.noise.clone()
            }
        };

        // Publish independent device storage: the result never aliases a scratch buffer.
        let mut out = alloc_tensor(&self.ctx, vec![horizon, width], DType::F32)?;
        prepare_and_drain(&self.ctx, || self.model.forward(&rgb, &plan, &noise, &mut out))?;
        Ok(Action::new(out))
    }
}

// ----------------------------------------------------------------------------- prepared plan

// The fixed profile's measured real arena fits below 256 MiB on the validation
// prompts. Longer prompts can retry, up to the previous fixed 3 GiB allocation.
const PROBE_CAPACITIES: [usize; 5] = [256 * MIB, 512 * MIB, 1024 * MIB, 2048 * MIB, 3072 * MIB];

#[cfg(test)]
thread_local! {
    static INJECT_CAPTURE_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Make every following capture fail inside its capture scope (tests of the failure paths).
#[cfg(test)]
pub(in crate::cuda_molmoact2) fn inject_capture_failure(on: bool) {
    INJECT_CAPTURE_FAILURE.with(|flag| flag.set(on));
}

enum PreparedExecution {
    Graph(CapturedGraph),
    Eager(ExecutionSession),
}

/// One prepared profile: fixed token structure, stable buffers and prepared executions.
/// `run` binds inputs in place and executes without capturing, tuning or allocating workspace.
pub(in crate::cuda_molmoact2) struct Plan {
    // Dropped first: the graph references every buffer below.
    execution: PreparedExecution,
    plan: RequestPlan,
    structure: HostPlan,
    rgb: CudaBuffer,
    /// BF16 `[horizon, width]` noise the flow reads (graph input).
    noise: Tensor,
    /// F32 `[horizon, width]` device staging for host-supplied noise.
    noise_stage: Tensor,
    generator: RefCell<Box<dyn NormalGenerator>>,
    /// F32 `[horizon, width]` normalized padded actions (graph output).
    out: Tensor,
    spec: InferenceSpec,
    model: Rc<MolmoAct2Model>,
    ctx: Rc<CudaContext>,
    fallback_reason: Option<String>,
    pending_work: Cell<bool>,
    #[cfg(test)]
    pub(super) probe_bytes: usize,
    #[cfg(test)]
    pub(super) fail_after_enqueue: Cell<bool>,
    #[cfg(test)]
    pub(super) recovery_waits: Cell<usize>,
}

impl Plan {
    /// Build a plan for the structure of `sample` (which must already be validated). The sample only
    /// provides the token structure; no image or noise value of it is retained.
    pub fn build(
        model: Rc<MolmoAct2Model>,
        ctx: Rc<CudaContext>,
        sample: &VlaRequest<'_>,
        host: HostPlan,
        policy: ExecutionPolicy,
    ) -> Result<Self> {
        Self::build_with_probe_capacities(model, ctx, sample, host, policy, &PROBE_CAPACITIES)
    }

    pub(super) fn build_with_probe_capacities(
        model: Rc<MolmoAct2Model>,
        ctx: Rc<CudaContext>,
        sample: &VlaRequest<'_>,
        host: HostPlan,
        policy: ExecutionPolicy,
        capacities: &[usize],
    ) -> Result<Self> {
        let cfg = model.config();
        let (horizon, width) = (cfg.expert.max_action_horizon, cfg.expert.max_action_dim);
        let size = cfg.vit.image_size;
        let device = ctx.device_id();
        let plan = model.plan_from(&host)?;
        let rgb = CudaBuffer::alloc_zeros(crate::cuda_molmoact2::math::NUM_VIEWS * size * size * 3, device).map_err(Error::Cuda)?;
        let noise = alloc_zeroed_tensor(&ctx, vec![horizon, width], DType::BF16)?;
        let noise_stage = alloc_zeroed_tensor(&ctx, vec![horizon, width], DType::F32)?;
        let generator = create_normal_generator(&ctx, noise.clone())?;
        let out = alloc_zeroed_tensor(&ctx, vec![horizon, width], DType::F32)?;

        let traverse = || -> Result<()> {
            let mut out = out.clone();
            model.forward(&rgb, &plan, &noise, &mut out)
        };

        let capture_injected = || {
            #[cfg(test)]
            { INJECT_CAPTURE_FAILURE.with(std::cell::Cell::get) }
            #[cfg(not(test))]
            { false }
        };
        let segmented = if !matches!(policy, ExecutionPolicy::Eager)
            && !capture_injected()
            && model.supports_segmented_graph(&plan)
        {
            match capture_segmented(&model, &ctx, &rgb, &plan, &noise, &out, capacities) {
                Ok(result) => {
                    eprintln!("[apxinf] MolmoAct2 using segmented CUDA Graph");
                    Some(result)
                }
                Err(error) => {
                    eprintln!("[apxinf] MolmoAct2 segmented capture unavailable, using whole-model capture: {error}");
                    None
                }
            }
        } else {
            None
        };
        let (execution, fallback_reason, _probe_bytes) = if let Some((graph, probe_bytes)) = segmented {
            (PreparedExecution::Graph(graph), None, probe_bytes)
        } else {
            let (high_water, probe_bytes) = probe_high_water(&ctx, capacities, |probe| {
                prepare_with_session(probe, traverse)
            })?;
            let arena_bytes = (high_water + high_water / 8 + 16 * MIB).next_multiple_of(MIB);
            let session = ExecutionSession::with_capacity(arena_bytes, device)?;
            prepare_and_drain(&ctx, || prepare_with_session(&session, traverse))?;
            let capture_body = || {
                with_session(&session, || {
                    if capture_injected() {
                        return Err(Error::Other("injected capture failure".into()));
                    }
                    traverse()
                })
            };
            let (execution, fallback_reason) = match policy {
                ExecutionPolicy::Eager => (PreparedExecution::Eager(session), None),
                ExecutionPolicy::RequireGraph => (PreparedExecution::Graph(capture(&ctx, capture_body)?), None),
                ExecutionPolicy::PreferGraph => match capture(&ctx, capture_body) {
                    Ok(graph) => (PreparedExecution::Graph(graph), None),
                    Err(error) => {
                        eprintln!("[apxinf] MolmoAct2 graph capture unavailable, using eager: {error}");
                        (PreparedExecution::Eager(session), Some(error.to_string()))
                    }
                },
            };
            (execution, fallback_reason, probe_bytes)
        };
        ctx.synchronize().map_err(Error::Cuda)?;
        model.report_vlm_ffn(&plan);
        let spec = sample.observation.inference_spec();
        Ok(Self {
            execution,
            plan,
            structure: host,
            rgb,
            noise,
            noise_stage,
            generator: RefCell::new(generator),
            out,
            spec,
            model,
            ctx,
            fallback_reason,
            pending_work: Cell::new(false),
            #[cfg(test)]
            probe_bytes: _probe_bytes,
            #[cfg(test)]
            fail_after_enqueue: Cell::new(false),
            #[cfg(test)]
            recovery_waits: Cell::new(0),
        })
    }

    pub fn matches(&self, host: &HostPlan) -> bool {
        self.structure.same_structure(host)
    }

    pub fn is_graph(&self) -> bool {
        matches!(self.execution, PreparedExecution::Graph(_))
    }

    #[cfg(test)]
    pub(super) fn vlm_ffn_selection(&self) -> (usize, usize) {
        self.plan.vlm_ffn_selection()
    }

    /// Bind the request's inputs into the plan's stable buffers and execute. `host` is the analysis of
    /// this request's tokens; a different structure is rejected before any buffer is touched.
    pub fn run_host(&self, request: &VlaRequest<'_>, host: &HostPlan) -> Result<Action> {
        let observation = request.observation;
        let VisionObservation::RgbU8 { bytes, .. } = &observation.vision else {
            return Err(invalid("RGB input required"));
        };
        if !self.structure.same_structure(host) {
            return Err(invalid("the prompt tokens do not have the image layout / context size this plan was prepared for; prepare again"));
        }
        let stream = self.ctx.stream();
        // A successful run already drained this stream. A failed one may still
        // read the plan's inputs or workspace, so drain it before rebinding.
        if self.pending_work.get() {
            self.ctx.synchronize().map_err(Error::Cuda)?;
            #[cfg(test)]
            self.recovery_waits.set(self.recovery_waits.get() + 1);
        }
        self.pending_work.set(true);
        self.model.update_plan(&self.plan, host)?;
        self.rgb.copy_from_host_on(bytes, stream).map_err(Error::Cuda)?;
        match request.initial_latent {
            InitialLatent::Provided(noise) => {
                CudaBuffer::from_tensor(&self.noise_stage)
                    .map_err(Error::Cuda)?
                    .copy_from_host_on(&f32_bytes(noise.as_f32()?), stream)
                    .map_err(Error::Cuda)?;
                let mut bf16 = self.noise.clone();
                quantization(&self.ctx, QuantizationArgs::new(QuantizationSemantic::CastF32ToBf16, &self.noise_stage, &mut bf16))?;
            }
            InitialLatent::Generate { rng } => {
                self.generator.try_borrow_mut().map_err(|_| invalid("plan is already running"))?.generate(rng)?;
            }
        }
        match &self.execution {
            PreparedExecution::Graph(graph) => graph.replay()?,
            PreparedExecution::Eager(session) => {
                let mut out = self.out.clone();
                with_session(session, || self.model.forward(&self.rgb, &self.plan, &self.noise, &mut out))?;
            }
        }
        #[cfg(test)]
        if self.fail_after_enqueue.replace(false) {
            return Err(Error::Other("injected failure after enqueue".into()));
        }
        // The graph output buffer is reused by the next run: publish an independent copy.
        let cfg = self.model.config();
        let (horizon, width) = (cfg.expert.max_action_horizon, cfg.expert.max_action_dim);
        let fresh = alloc_tensor(&self.ctx, vec![horizon, width], DType::F32)?;
        let dst = CudaBuffer::from_tensor(&fresh).map_err(Error::Cuda)?;
        let src = CudaBuffer::from_tensor(&self.out).map_err(Error::Cuda)?;
        dst.copy_from_device_async(&src, horizon * width * 4, stream).map_err(Error::Cuda)?;
        self.ctx.synchronize().map_err(Error::Cuda)?;
        self.pending_work.set(false);
        Ok(Action::new(fresh))
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if self.pending_work.get() {
            // An explicit caller can discard a plan immediately after a failed run.
            // Best effort here; a retained plan reports sync failures on its next run.
            let _ = self.ctx.synchronize();
        }
    }
}

impl PreparedInference for Plan {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        PreparationStatus::Ready {
            mode: if matches!(self.execution, PreparedExecution::Graph(_)) { ExecutionMode::Graph } else { ExecutionMode::Eager },
            fallback_reason: self.fallback_reason.clone(),
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let observation = request.observation;
        observation.validate()?;
        if !self.spec.matches(observation) {
            return Err(invalid(&format!("prepared spec {:?} does not match observation {:?}", self.spec, observation.inference_spec())));
        }
        super::runner::validate_request(self.model.config(), request)?;
        let host = self.model.analyze(&observation.token_ids)?;
        self.run_host(request, &host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn probe_retries_only_workspace_exhaustion_within_the_cap() -> Result<()> {
        let ctx = CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?;
        let attempts = Cell::new(0);
        let alloc = |session: &ExecutionSession| {
            attempts.set(attempts.get() + 1);
            session.workspace().allocate(384, ctx.device_id())?;
            Ok(())
        };
        assert_eq!(probe_high_water(&ctx, &[256, 512], alloc)?, (384, 512));
        assert_eq!(attempts.get(), 2);
        assert!(matches!(probe_high_water(&ctx, &[256], alloc),
            Err(Error::WorkspaceExhausted { required: 512, capacity: 256 })));
        assert_eq!(attempts.get(), 3);
        let error = probe_high_water::<()>(&ctx, &[256, 512], |_| {
            attempts.set(attempts.get() + 1);
            Err(Error::Cuda("injected CUDA error".into()))
        });
        assert!(matches!(error, Err(Error::Cuda(message)) if message == "injected CUDA error"));
        assert_eq!(attempts.get(), 4);
        Ok(())
    }
}
