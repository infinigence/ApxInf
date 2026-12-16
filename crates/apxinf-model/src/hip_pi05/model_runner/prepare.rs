//! The prepared plan: fixed device inputs, the activation arena, and — when
//! the policy asks and the capture succeeds — the forward recorded as one HIP
//! graph launch.
//!
//! Preparation runs the forward once eagerly as a warmup, whatever the
//! policy: the first execution of these shapes performs whatever first-touch
//! work the libraries defer (rocBLAS's per-shape kernel selection, hipBLASLt
//! heuristics, CK's instance check), and recording that into a graph would
//! replay it forever. A graph policy then records the forward as one
//! [`HipGraph`] launch. The preconditions are what the plan was already built
//! on: inputs live at fixed addresses, every activation comes from the arena
//! in a fixed order, and a run never synchronizes before its output is read.
//! Input upload and the RGB-to-patches conversion stay outside the graph: they
//! read host memory the caller rebuilds per request, which a captured copy
//! would replay from a dangling pointer.

#![allow(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, NormalGenerator, Result, RngKey, Tensor};
use apxinf_hip::graph::HipGraph;
use apxinf_hip::native::{self, HipArena, HipDeviceBytes};
use half::bf16;

use super::super::config::Config;
use super::super::model::{HipPi05Model, PrefixMask, RtcApproxGuidance};
use super::super::rtc_approx;
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent,
    PreparationStatus, PreparedInference, RtcApproxRequest, VisionObservation, VlaRequest,
};

/// One fixed-shape plan: device inputs at fixed addresses, the arena, the
/// generator that fills the noise buffer in place, and — when the policy asks
/// and the capture succeeds — the forward recorded as one [`HipGraph`] launch.
pub struct HipPi05Prepared {
    spec: InferenceSpec,
    model: Rc<HipPi05Model>,
    arena: HipArena,
    patches: Tensor,
    images: Option<HipDeviceBytes>,
    token_ids: HipDeviceBytes,
    /// Fixed-address `[gap_start, gap_end]` (`2 x i32`) and `vision_rows + real_tokens`
    /// (`1 x i32`) updated per request in `bind_inputs` so padded prompts share one
    /// captured HIP graph without rebuilding plans when prompt length varies.
    prefix_gap: HipDeviceBytes,
    action_pos_offset: HipDeviceBytes,
    noise: Tensor,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
    /// The forward as one launch, with the arena slot it writes. `None` when
    /// the policy did not ask for a graph, or when capture fell back;
    /// [`Self::fallback_reason`] says which.
    graph: RefCell<Option<(HipGraph, Tensor)>>,
    fallback_reason: Option<String>,
    /// Inferences served by replaying the graph. A capture that fell back, or
    /// a policy that never asked, both leave the eager path in use and the
    /// right answer returned — so without a count, a measurement that never
    /// reached the graph is indistinguishable from one that found no gain.
    replays: Cell<usize>,
    /// Streaming action decoding state, when the checkpoint asks for it.
    stream: Option<StreamState>,
    /// RLinf approximate RTC buffers at fixed device addresses, plus a captured
    /// HIP graph for the guided forward (no extra arena needed).
    rtc_target: Tensor,
    rtc_mask: Tensor,
    rtc_guidance_scale: Tensor,
    rtc_graph: RefCell<Option<(HipGraph, Tensor)>>,
    rtc_replays: Cell<usize>,
}

/// The buffer of staggered chunks a streaming plan carries across inferences.
///
/// These live outside the arena: they are state, not activations, so the graph
/// records their addresses once and every replay reads and writes the same
/// ones.
struct StreamState {
    /// `[slots * chunk, action_dim]`: chunk `s` sits at noise level
    /// `(s + 1) / slots` once the buffer is full.
    buffer: Tensor,
    /// `[chunk, action_dim]`: the chunk a steady step pops. Zero while the
    /// buffer fills, which is what the `zero_delta` cold start emits.
    output: Tensor,
    /// Inferences since the last reset. Below `slots - 1` the plan runs the
    /// eager cold start; from then on every step has the same shape, so the
    /// steady graph replays.
    step: Cell<usize>,
}

impl HipPi05Prepared {
    pub(in crate::hip_pi05) fn new(
        model: Rc<HipPi05Model>,
        spec: InferenceSpec,
        policy: ExecutionPolicy,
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
        // The warmup below runs before any request uploads its ids, and the
        // memory `HipDeviceBytes` hands back is uninitialized. The embedding
        // kernel gathers `table[ids[i] * width]` with no bounds check, so a
        // leftover byte reinterpreted as an id would read far outside the
        // table. Zero the ids so the warmup reads a valid row: id 0, like the
        // zeroed patches and noise around it.
        token_ids.upload_u32(&vec![0u32; spec.token_count])?;
        let prefix_gap = HipDeviceBytes::new(ctx, 2 * std::mem::size_of::<i32>())?;
        prefix_gap.upload_i32(&[0, 0])?;
        let action_pos_offset = HipDeviceBytes::new(ctx, std::mem::size_of::<i32>())?;
        let initial_prefix = config.num_views * config.patches_per_view() + spec.token_count;
        action_pos_offset.upload_i32(&[i32::try_from(initial_prefix).unwrap_or(i32::MAX)])?;
        let normal_generator = native::normal_generator(ctx, noise.clone())?;
        let rtc_target = ctx.to_device(&Tensor::zeros(noise_shape(config), DType::BF16))?;
        let rtc_mask = ctx.to_device(&Tensor::zeros(vec![config.action_horizon], DType::BF16))?;
        let rtc_guidance_scale = ctx.to_device(&Tensor::zeros(
            vec![config.num_flow_steps],
            DType::F32,
        ))?;
        let arena = HipArena::new(ctx, HipPi05Model::arena_bytes(config, spec.token_count))?;
        let stream = if config.streaming() {
            let buffer = ctx.to_device(&Tensor::zeros(
                vec![config.buffer_rows(), config.action_dim],
                DType::BF16,
            ))?;
            let output = ctx.to_device(&Tensor::zeros(noise_shape(config), DType::BF16))?;
            Some(StreamState {
                buffer,
                output,
                step: Cell::new(0),
            })
        } else {
            None
        };
        let mut prepared = Self {
            spec,
            model,
            arena,
            patches,
            images,
            token_ids,
            prefix_gap,
            action_pos_offset,
            noise,
            normal_generator: RefCell::new(normal_generator),
            graph: RefCell::new(None),
            fallback_reason: None,
            replays: Cell::new(0),
            stream,
            rtc_target,
            rtc_mask,
            rtc_guidance_scale,
            rtc_graph: RefCell::new(None),
            rtc_replays: Cell::new(0),
        };

        // Warm up on the zero-initialized inputs, whatever the policy. The
        // first execution of these shapes runs the libraries' first-touch
        // work — rocBLAS's per-shape kernel selection, CK's instance checks —
        // which must not end up recorded into a graph. The forward is a fixed
        // DAG over shapes, so zeros exercise exactly the kernels a real
        // request does.
        prepared.forward()?;
        let (graph, fallback_reason) = match policy {
            ExecutionPolicy::Eager => (None, None),
            ExecutionPolicy::RequireGraph | ExecutionPolicy::PreferGraph => {
                match prepared.capture() {
                    Ok(graph) => (Some(graph), None),
                    Err(error) => {
                        if policy == ExecutionPolicy::RequireGraph {
                            return Err(error);
                        }
                        // PreferGraph falls back — but only onto a stream that
                        // still works. A failure inside the captured region
                        // latches an error on the stream itself, so probe
                        // before promising eager execution.
                        prepared.model.context().stream_status()?;
                        (None, Some(error.to_string()))
                    }
                }
            }
        };
        *prepared.graph.borrow_mut() = graph;
        prepared.fallback_reason = fallback_reason;
        if let Some(reason) = &prepared.fallback_reason {
            eprintln!("[apxinf] PI0.5 HIP graph capture unavailable, using eager: {reason}");
        }
        if !prepared.model.config().streaming()
            && policy != ExecutionPolicy::Eager
            && rtc_preload_enabled()
        {
            // Warm up and capture the RLinf-RTC graph up front so the first
            // guided replan on a live robot never hits a cold-start latency
            // spike. `APXINF_PI05_RTC_PRELOAD=0` skips this and leaves the
            // first guided call to capture lazily.
            prepared.model.context().synchronize()?;
            prepared.arena.reset();
            prepared.forward_rtc_approx()?;
            match prepared.capture_rtc_approx() {
                Ok((rtc_graph, rtc_output)) => {
                    *prepared.rtc_graph.borrow_mut() = Some((rtc_graph, rtc_output));
                }
                Err(error) => {
                    if policy == ExecutionPolicy::RequireGraph {
                        return Err(error);
                    }
                    prepared.model.context().stream_status()?;
                    eprintln!(
                        "[apxinf] PI0.5 HIP RLinf-RTC graph capture unavailable, using eager: {error}"
                    );
                }
            }
        }
        // Leave the plan as `new` found it: inputs zeroed, arena at zero, so
        // the first real run's uploads and replay start from the same state
        // the capture recorded against. The warmup and the capture both ran
        // real streaming steps, which advanced the buffer, so the stream goes
        // back to a fresh cold start too.
        prepared.model.context().synchronize()?;
        prepared.arena.reset();
        prepared.reset_stream(RngKey::new(0, 0, 0))?;
        Ok(prepared)
    }

    /// Back to a fresh cold start: `[noise_0, 0, 0, 0]`, matching official
    /// `PI05FlashVLAPolicy.reset()`, and a zeroed output so cold-start steps
    /// emit zeros.
    fn reset_stream(&self, rng: RngKey) -> Result<()> {
        let Some(stream) = &self.stream else {
            return Ok(());
        };
        let ctx = self.model.context();
        let config = self.model.config();
        let chunk = config.action_horizon;
        stream.step.set(0);
        native::upload(
            ctx,
            &Tensor::zeros(vec![config.buffer_rows(), config.action_dim], DType::BF16),
            &stream.buffer,
        )?;
        {
            let mut gen = self.normal_generator.borrow_mut();
            let slot0 = gen.generate(rng)?;
            native::copy_row_range(ctx, slot0, 0, chunk, &stream.buffer, 0)?;
        }
        native::upload(
            ctx,
            &Tensor::zeros(noise_shape(config), DType::BF16),
            &stream.output,
        )?;
        Ok(())
    }

    /// Restart streaming from a cold buffer. A policy calls this whenever the
    /// episode changes: the buffer carries denoising state across inferences,
    /// so it must not survive a reset of the world.
    pub fn reset_state(&self, rng: RngKey) -> Result<()> {
        self.reset_stream(rng)
    }

    /// The stream's `(buffer, step)` as a host copy, for carrying across a
    /// plan rebuild.
    ///
    /// A streaming buffer is state, not shape: its extent is
    /// `slots * action_horizon`, which no token count touches. Rebuilding the
    /// plan for a different prompt length must not restart the episode.
    pub fn export_stream(&self) -> Result<Option<(Tensor, usize)>> {
        let Some(stream) = &self.stream else {
            return Ok(None);
        };
        let host = self.model.context().to_cpu(&stream.buffer)?;
        Ok(Some((host, stream.step.get())))
    }

    /// Adopt a state from [`export_stream`](Self::export_stream).
    ///
    /// A shape mismatch or a plan that is not streaming drops it rather than
    /// failing: the caller gets a fresh cold start, which is what it would
    /// have had anyway.
    pub fn import_stream(&self, state: Option<(Tensor, usize)>) -> Result<()> {
        let Some(stream) = &self.stream else {
            return Ok(());
        };
        let Some((host, step)) = state else {
            return Ok(());
        };
        if host.shape().dims() != stream.buffer.shape().dims() {
            return Ok(());
        }
        native::upload(self.model.context(), &host, &stream.buffer)?;
        stream.step.set(step);
        Ok(())
    }

    /// `(slots, step)` while streaming, `None` otherwise.
    pub fn stream_state(&self) -> Option<(usize, usize)> {
        let stream = self.stream.as_ref()?;
        Some((self.model.config().num_buffer_slots?, stream.step.get()))
    }

    /// The forward against this plan's fixed inputs. What `run` replays and
    /// what the warmup and capture execute.
    fn forward(&self) -> Result<Tensor> {
        let Some(stream) = &self.stream else {
            return self.model.infer(
                &self.arena,
                &self.patches,
                &self.token_ids,
                self.spec.token_count,
                &self.noise,
            );
        };
        // Streaming warmup and capture always take the steady step: it is the
        // one shape the graph records, and the cold start is eager.
        let mask = PrefixMask {
            gap_pair: &self.prefix_gap,
            action_pos_offset: &self.action_pos_offset,
        };
        self.model.stream_step_steady(
            &self.arena,
            &self.patches,
            &self.token_ids,
            self.spec.token_count,
            &stream.buffer,
            &self.noise,
            &stream.output,
            Some(&mask),
        )?;
        Ok(stream.output.clone())
    }

    /// Record this plan's forward, so later runs replay it as one launch.
    ///
    /// Runs the forward once more under capture. That run's result is
    /// discarded — the warmup already validated the path — but the arena slot
    /// it writes is the slot every replay writes, so it is kept alongside the
    /// graph.
    fn capture(&self) -> Result<(HipGraph, Tensor)> {
        let ctx = self.model.context();
        // The eager warmup left work queued against the arena; capture must
        // not interleave with it.
        ctx.synchronize()?;
        self.arena.reset();
        // SAFETY: the captured region allocates nothing on the device (every
        // activation, the prefix K/V cache, and the attention scratch come
        // from the arena; the weights and modulation constants were
        // allocated at load), copies nothing from host memory, and neither
        // synchronizes nor downloads. Every replay is preceded by
        // `arena.reset()` in `run`, so the addresses the graph records are
        // the addresses it replays against.
        let (graph, output) = unsafe { HipGraph::capture(ctx, || self.forward()) }?;
        Ok((graph, output))
    }

    fn forward_rtc_approx(&self) -> Result<Tensor> {
        self.model.infer_rtc_approx(
            &self.arena,
            &self.patches,
            &self.token_ids,
            self.spec.token_count,
            &self.noise,
            &RtcApproxGuidance {
                target: &self.rtc_target,
                mask: &self.rtc_mask,
                guidance_scale: &self.rtc_guidance_scale,
            },
        )
    }

    fn capture_rtc_approx(&self) -> Result<(HipGraph, Tensor)> {
        let ctx = self.model.context();
        ctx.synchronize()?;
        self.arena.reset();
        let (graph, output) = unsafe { HipGraph::capture(ctx, || self.forward_rtc_approx()) }?;
        Ok((graph, output))
    }

    /// `(replays, graph nodes)`; `(0, 0)` when the plan runs eagerly.
    pub fn graph_usage(&self) -> (usize, usize) {
        (
            self.replays.get(),
            self.graph.borrow().as_ref().map_or(0, |(g, _)| g.nodes()),
        )
    }

    pub fn rtc_graph_usage(&self) -> (usize, usize) {
        (
            self.rtc_replays.get(),
            self.rtc_graph.borrow().as_ref().map_or(0, |(g, _)| g.nodes()),
        )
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
                let images = self.images.as_ref().ok_or_else(|| {
                    Error::Other(
                        "π0.5 plan holds no image buffer for an RGB observation; \
                         spec.matches and bind_inputs disagree"
                            .into(),
                    )
                })?;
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
        let vision_rows = config.num_views * config.patches_per_view();
        if let Some(attn_mask) = request.metadata.attention_mask {
            if attn_mask.len() != observation.token_ids.len() {
                return Err(Error::DataLengthMismatch {
                    expected: observation.token_ids.len(),
                    got: attn_mask.len(),
                });
            }
            let real_tokens = attn_mask.iter().take_while(|&&b| b != 0).count();
            if real_tokens == 0 || attn_mask[real_tokens..].iter().any(|&b| b != 0) {
                return Err(Error::Contract(
                    "π0.5 attention_mask must be right-padded (1..1 followed by 0..0)",
                ));
            }
            let gap_start = i32::try_from(vision_rows + real_tokens)
                .map_err(|_| Error::Contract("prefix gap_start exceeds i32"))?;
            let gap_end = i32::try_from(vision_rows + observation.token_ids.len())
                .map_err(|_| Error::Contract("prefix gap_end exceeds i32"))?;
            self.prefix_gap.upload_i32(&[gap_start, gap_end])?;
            self.action_pos_offset.upload_i32(&[gap_start])?;
        } else {
            let full_prefix = i32::try_from(vision_rows + observation.token_ids.len())
                .map_err(|_| Error::Contract("prefix length exceeds i32"))?;
            self.prefix_gap.upload_i32(&[0, 0])?;
            self.action_pos_offset.upload_i32(&[full_prefix])?;
        }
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
}

impl PreparedInference for HipPi05Prepared {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        PreparationStatus::Ready {
            mode: if self.graph.borrow().is_some() {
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
        // Everything from here to the replay/forward reads and writes only
        // this plan's fixed device buffers, so the graph's recorded addresses
        // stay valid: `bind_inputs` fills them in place, `arena.reset` puts
        // the bump pointer back where the capture started, and the RGB
        // conversion writes the patch buffer the forward reads.
        self.bind_inputs(request)?;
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
        if let Some(stream) = &self.stream {
            let slots = config.num_buffer_slots.expect("a streaming plan has slots");
            let step = stream.step.get();
            stream.step.set(step + 1);
            if step + 1 < slots {
                // If step 0 receives an explicit `InitialLatent::Provided`
                // noise tensor, seed slot 0 with it as well so deterministic
                // alignment tests control every slot without a hidden RNG
                // divergence in slot 0. Normal `Generate` calls keep slot 0 from
                // `reset_stream` and use the step-0 draw for slot 1, matching
                // official `reset()` + `_cold_start(step=0)`.
                if step == 0 && matches!(request.initial_latent, InitialLatent::Provided(_)) {
                    native::copy_row_range(ctx, &self.noise, 0, config.action_horizon, &stream.buffer, 0)?;
                }
                // Cold start: the buffer is not full, so no chunk is clean yet
                // and the policy gets the zeroed output. Eager, because the row
                // count grows with every step and the graph records one shape.
                let mask = PrefixMask {
                    gap_pair: &self.prefix_gap,
                    action_pos_offset: &self.action_pos_offset,
                };
                self.model.stream_step_cold(
                    &self.arena,
                    &self.patches,
                    &self.token_ids,
                    self.spec.token_count,
                    &stream.buffer,
                    &self.noise,
                    step + 1,
                    Some(&mask),
                )?;
                return Ok(Action::new(stream.output.clone()));
            }
        }
        if let Some((graph, output)) = self.graph.borrow().as_ref() {
            self.replays.set(self.replays.get() + 1);
            graph.launch(ctx)?;
            return Ok(Action::new(output.clone()));
        }
        let actions = self.forward()?;
        Ok(Action::new(actions))
    }
}

impl HipPi05Prepared {
    pub fn run_rtc_approx(
        &self,
        request: &VlaRequest<'_>,
        rtc: &RtcApproxRequest<'_>,
    ) -> Result<Action> {
        let observation = request.observation;
        observation.validate()?;
        if self.stream.is_some() {
            return Err(Error::Other(
                "π0.5 RTC guidance applies to the ordinary flow loop, not streaming".into(),
            ));
        }
        if !self.spec.matches(observation) {
            return Err(Error::Other(format!(
                "prepared π0.5 spec {:?} does not match observation {:?}",
                self.spec,
                observation.inference_spec()
            )));
        }
        let config = self.model.config();
        let ctx = self.model.context();
        let dims = rtc.prev_remaining.shape().dims();
        if dims.len() != 2
            || dims[1] != config.action_dim
            || dims[0] == 0
            || dims[0] > config.action_horizon
        {
            return Err(Error::ShapeMismatch {
                expected: format!("[1..={}, {}]", config.action_horizon, config.action_dim),
                got: rtc.prev_remaining.shape().to_string(),
            });
        }
        if rtc.prev_remaining.device() != Device::Cpu {
            return Err(Error::Other(
                "π0.5 RTC: prev_remaining must be a host tensor".into(),
            ));
        }
        if !(rtc.guidance_clip.is_finite() && rtc.guidance_clip >= 0.0) {
            return Err(Error::Other(format!(
                "π0.5 RTC: guidance_clip must be non-negative and finite, got {}",
                rtc.guidance_clip
            )));
        }

        let prev_f32 = rtc.prev_remaining.to_f32_vec()?;
        let (target, mask) = rtc_approx::build_rtc_target_and_mask(
            &prev_f32,
            dims[0],
            config.action_horizon,
            config.action_dim,
            rtc.delay_steps,
            rtc.execution_horizon,
        );
        let scales: Vec<f32> = (0..config.num_flow_steps)
            .map(|step| {
                rtc_approx::rlinf_guidance_scale(step, config.num_flow_steps, rtc.guidance_clip)
            })
            .collect();

        native::upload(
            ctx,
            &Tensor::from_bf16(
                noise_shape(config),
                &target.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
            )?,
            &self.rtc_target,
        )?;
        native::upload(
            ctx,
            &Tensor::from_bf16(
                vec![config.action_horizon],
                &mask.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
            )?,
            &self.rtc_mask,
        )?;
        native::upload(
            ctx,
            &Tensor::from_f32(vec![config.num_flow_steps], &scales)?,
            &self.rtc_guidance_scale,
        )?;

        self.bind_inputs(request)?;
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
        if let Some((graph, output)) = self.rtc_graph.borrow().as_ref() {
            self.rtc_replays.set(self.rtc_replays.get() + 1);
            graph.launch(ctx)?;
            return Ok(Action::new(output.clone()));
        }
        if self.graph.borrow().is_some() {
            // Lazy capture, reachable only when the eager preload is switched
            // off: warm up, record, then replay once so the caller gets a
            // result this request's inputs really produced.
            self.forward_rtc_approx()?;
            match self.capture_rtc_approx() {
                Ok((graph, output)) => {
                    *self.rtc_graph.borrow_mut() = Some((graph, output));
                }
                Err(error) => {
                    self.model.context().stream_status()?;
                    eprintln!(
                        "[apxinf] PI0.5 HIP RLinf-RTC graph capture unavailable, using eager: {error}"
                    );
                }
            }
            if let Some((graph, output)) = self.rtc_graph.borrow().as_ref() {
                self.arena.reset();
                self.rtc_replays.set(self.rtc_replays.get() + 1);
                graph.launch(ctx)?;
                return Ok(Action::new(output.clone()));
            }
        }
        self.arena.reset();
        let actions = self.forward_rtc_approx()?;
        Ok(Action::new(actions))
    }
}

/// Whether a plan warms up and captures the RLinf-RTC graph while it is built.
///
/// On by default, so a live robot's first guided replan is already warm.
/// `APXINF_PI05_RTC_PRELOAD=0` (also `false` / `off` / `no`) restores the lazy
/// capture on the first guided call, which lets a plain π0.5 latency benchmark
/// run in a process that never touches the RTC path.
fn rtc_preload_enabled() -> bool {
    match std::env::var("APXINF_PI05_RTC_PRELOAD") {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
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
