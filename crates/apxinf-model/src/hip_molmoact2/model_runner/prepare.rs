//! The prepared plan: fixed device inputs, the activation arena, the flow
//! schedule, and — when the policy asks and capture succeeds — the forward
//! recorded as one HIP graph launch.
//!
//! Preparation runs the forward once eagerly as a warmup whatever the policy:
//! the first execution of these shapes performs the libraries' first-touch work
//! (rocBLAS's per-shape kernel selection, hipBLASLt heuristics), and recording
//! that into a graph would replay it forever.
//!
//! Two arenas, on purpose. The **schedule** arena holds the per-step modulation
//! tensors, which depend only on the flow schedule and are built once for the
//! life of the plan. The **activation** arena holds everything a run computes;
//! it is reset before every replay so the addresses the graph recorded are the
//! addresses it replays against. Folding them together would make the reset
//! clobber the schedule.
//!
//! Per-request host data — token ids, patches, the image rows and mask derived
//! from the prompt, and the noise — is uploaded **outside** the graph: a
//! captured copy would replay the pointer of a buffer the caller rebuilds.

#![allow(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use apxinf_core::{DType, Error, NormalGenerator, Result, Tensor};
use apxinf_hip::graph::HipGraph;
use apxinf_hip::native::{self, HipArena, HipDeviceBytes, PreparedRowIndices};

use super::super::config::Config;
use super::super::model::{ActionContext, HipMolmoAct2Model};
use super::runner::image_spans;
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, InferenceSpec, InitialLatent, PreparationStatus,
    PreparedInference, VlaRequest,
};

pub struct HipMolmoAct2Prepared {
    spec: InferenceSpec,
    model: Rc<HipMolmoAct2Model>,
    /// Everything a run computes; reset before each replay.
    arena: HipArena,
    /// Owns the schedule tensors; never reset, never dropped before them.
    schedule_arena: HipArena,
    /// The per-step modulation tensors; built once per plan.
    schedule: Vec<Vec<Tensor>>,
    final_schedule: Vec<Tensor>,
    patches: Tensor,
    token_ids: HipDeviceBytes,
    /// Rewritten in place per request: the graph records this address.
    image_rows: PreparedRowIndices,
    image_bitmap: HipDeviceBytes,
    text_positions: HipDeviceBytes,
    action_positions: HipDeviceBytes,
    noise: Tensor,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
    /// One byte per action dimension, rewritten in place per request. Always
    /// present so the graph's kernel set does not depend on the request.
    action_mask: HipDeviceBytes,
    /// The step-0 modulation of block 0, kept for the accuracy gate to compare
    /// against the reference's own conditioning.
    pub first_modulation: Option<Tensor>,
    /// The step-0 final-layer modulation, for the same comparison.
    pub first_final_modulation: Option<Tensor>,
    graph: RefCell<Option<(HipGraph, Tensor)>>,
    fallback_reason: Option<String>,
    replays: Cell<usize>,
}

impl HipMolmoAct2Prepared {
    pub(in crate::hip_molmoact2) fn new(
        model: Rc<HipMolmoAct2Model>,
        spec: InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Self> {
        spec.validate()?;
        let config = model.config();
        if spec.image_layout.is_some() {
            return Err(Error::Other(
                "molmoact2 currently takes preprocessed patches, not raw RGB: the \
                 reference's resize/crop pipeline is the frontend's, and the patch layout \
                 has not been checked against `rgb_to_patches`"
                    .into(),
            ));
        }
        let token_count = spec.token_count;
        if token_count < config.image_tokens() {
            return Err(Error::Other(format!(
                "molmoact2 prompt of {token_count} tokens cannot hold {} image tokens",
                config.image_tokens()
            )));
        }
        let ctx = model.context();

        let patches = ctx.to_device(&Tensor::zeros(
            vec![config.total_patches(), config.vit.patch_width()],
            DType::BF16,
        ))?;
        let noise = ctx.to_device(&Tensor::zeros(
            vec![config.action_horizon, config.action_dim],
            DType::BF16,
        ))?;
        let token_ids = HipDeviceBytes::new(ctx, token_count * 4)?;
        // The warmup runs before any request uploads ids and the memory is
        // uninitialized; the embedding kernel gathers without a bounds check,
        // so a leftover byte read as an id would read outside the table. Zeros
        // are a valid row. The image rows below are rebuilt per request.
        token_ids.upload_u32(&vec![0u32; token_count])?;
        // Placeholder rows of the final count: the storage is allocated once
        // here so the captured graph keeps reading it, and `refill` rewrites
        // the values per request. They must be distinct — the scatter refuses
        // duplicate destinations — and the spec check above guarantees the
        // prompt has room for them.
        let image_rows = PreparedRowIndices::new(
            ctx,
            &(0..config.image_tokens()).collect::<Vec<_>>(),
            token_count,
        )?;
        let image_bitmap = HipDeviceBytes::new(ctx, token_count)?;
        image_bitmap.upload(&vec![0u8; token_count])?;

        // The text stack's positions are the prompt order, and the action
        // expert's are its own chunk; both are fixed for the plan.
        let text_positions = positions(ctx, token_count)?;
        let action_positions = positions(ctx, config.action_horizon)?;
        let normal_generator = native::normal_generator(ctx, noise.clone())?;
        // The schedule length is the config's own step count: a frontend that
        // wants another count overrides it at load time, so a plan is always
        // built for exactly what the loaded model says.
        let steps = config.num_flow_steps;
        let schedule_arena = HipArena::new(ctx, schedule_bytes(config, steps))?;
        let (schedule, final_schedule) = model.prepare_modulations(&schedule_arena, steps)?;
        let first_modulation = schedule.first().and_then(|rows| rows.first()).cloned();
        let first_final = final_schedule.first().cloned();
        let arena = HipArena::new(ctx, HipMolmoAct2Model::arena_bytes(config, token_count))?;
        // Unmasked by default: every dimension active until a request says
        // otherwise. `run` rewrites this in place.
        let action_mask = HipDeviceBytes::new(ctx, config.action_dim)?;
        action_mask.upload(&vec![1u8; config.action_dim])?;

        let mut prepared = Self {
            spec,
            model,
            arena,
            schedule_arena,
            schedule,
            final_schedule,
            patches,
            token_ids,
            image_rows,
            image_bitmap,
            text_positions,
            action_positions,
            noise,
            normal_generator: RefCell::new(normal_generator),
            first_modulation,
            first_final_modulation: first_final,
            action_mask,
            graph: RefCell::new(None),
            fallback_reason: None,
            replays: Cell::new(0),
        };

        // Warm up on the zero inputs whatever the policy, so the libraries'
        // first-touch work never lands inside a capture. The arena is a bump
        // allocator: the warmup leaves it at its high-water mark, so it has to
        // be rewound before the capture allocates or the capture runs out and
        // falls back.
        prepared.arena.reset();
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
                        (None, Some(format!("graph capture fell back: {error}")))
                    }
                }
            }
        };
        *prepared.graph.borrow_mut() = graph;
        prepared.fallback_reason = fallback_reason;
        Ok(prepared)
    }

    /// Upload what the request changes, then replay. Everything the graph
    /// reads is written here, before the launch.
    pub fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let config = self.model.config();
        let observations = request.observation;
        if observations.token_ids.len() != self.spec.token_count {
            return Err(Error::Other(format!(
                "molmoact2 plan was built for {} tokens, request has {}",
                self.spec.token_count,
                observations.token_ids.len()
            )));
        }
        self.token_ids.upload_u32(&observations.token_ids)?;

        // The image rows and the query-type mask come from the prompt's own
        // content, so they are re-derived per request even though the plan is
        // keyed by shape alone: two prompts of the same length can put their
        // image spans in different places.
        let (rows, bitmap) = image_spans(config, &observations.token_ids)?;
        if rows.len() != config.image_tokens() {
            return Err(Error::Other(
                "molmoact2 image row count changed under a prepared plan".into(),
            ));
        }
        self.image_rows.refill(&rows)?;
        self.image_bitmap.upload(&bitmap)?;

        let crate::vla::VisionObservation::Patches(patches) = &observations.vision else {
            return Err(Error::Other(
                "molmoact2 currently takes preprocessed patches, not raw RGB".into(),
            ));
        };
        // The processor emits `(views, patches, width)` and the runtime works
        // in `(views * patches, width)`. The flattening is view-major either
        // way, so a matching element count means the same grid in a different
        // 2-D view; both are accepted rather than forcing the caller to
        // reshape what the checkpoint's own processor produced.
        if patches.numel() != self.patches.numel() {
            return Err(Error::Other(format!(
                "molmoact2 patches hold {} values, the plan holds {} ({:?})",
                patches.numel(),
                self.patches.numel(),
                self.patches.shape().dims()
            )));
        }
        let flat = if patches.shape().dims() == self.patches.shape().dims() {
            patches.clone()
        } else {
            patches.reshape(self.patches.shape().dims().to_vec())?
        };
        // The frontend hands patches over in F32, the kernels take BF16: the
        // conversion belongs here, once, rather than in every caller.
        let flat = match flat.dtype() {
            DType::BF16 => flat,
            DType::F32 => {
                let values = flat.as_f32()?;
                let half: Vec<half::bf16> =
                    values.iter().map(|v| half::bf16::from_f32(*v)).collect();
                Tensor::from_bf16(flat.shape().dims().to_vec(), &half)?
            }
            other => {
                return Err(Error::Other(format!(
                    "molmoact2 patches must be f32 or bf16, got {other:?}"
                )))
            }
        };
        native::upload(self.model.context(), &flat, &self.patches)?;

        match request.initial_latent {
            InitialLatent::Generate { rng } => {
                self.normal_generator.borrow_mut().generate(rng)?;
            }
            InitialLatent::Provided(latent) => {
                // Same seam as the patches: the frontend's latents are F32 and
                // the flow's start trajectory is BF16 device storage.
                let latent = match latent.dtype() {
                    DType::BF16 => latent.clone(),
                    DType::F32 => {
                        let half: Vec<half::bf16> = latent
                            .as_f32()?
                            .iter()
                            .map(|v| half::bf16::from_f32(*v))
                            .collect();
                        Tensor::from_bf16(latent.shape().dims().to_vec(), &half)?
                    }
                    other => {
                        return Err(Error::Other(format!(
                            "molmoact2 initial latent must be f32 or bf16, got {other:?}"
                        )))
                    }
                };
                native::upload(self.model.context(), &latent, &self.noise)?;
            }
        }

        let config = self.model.config();
        let mask: Vec<u8> = match observations.action_mask.as_ref() {
            Some(mask) => {
                let values = mask.as_f32()?;
                // The mask is per action dimension and the reference broadcasts
                // one row over the horizon (`_action_dim_valid_mask` expands a
                // [1, max_action_dim] mask across the chunk). Accept either the
                // [action_dim] vector the Rust callers pass or the
                // [rows, action_dim] tensor the Python binding validates
                // against `action_shape`, and use its first row.
                let per_dim: &[f32] = if values.len() == config.action_dim {
                    &values
                } else if config.action_dim > 0 && values.len() % config.action_dim == 0 {
                    &values[..config.action_dim]
                } else {
                    return Err(Error::Other(format!(
                        "molmoact2 action mask has {} entries, expected {} or a multiple of it",
                        values.len(),
                        config.action_dim
                    )));
                };
                per_dim.iter().map(|v| u8::from(*v != 0.0)).collect()
            }
            None => vec![1u8; config.action_dim],
        };
        self.action_mask.upload(&mask)?;

        self.arena.reset();
        let output = match self.graph.borrow().as_ref() {
            Some((graph, output)) => {
                graph.launch(self.model.context())?;
                self.replays.set(self.replays.get() + 1);
                output.clone()
            }
            None => self.forward()?,
        };
        Ok(Action::new(output))
    }

    /// The recorded forward, allocation order fixed by the arena.
    fn forward(&self) -> Result<Tensor> {
        let image_tokens = self.model.encode_vision(&self.arena, &self.patches)?;
        let prefill = self.model.text_prefill(
            &self.arena,
            &self.token_ids,
            &image_tokens,
            &self.image_rows,
            &self.image_bitmap,
            &self.text_positions,
            self.spec.token_count,
        )?;
        let context: ActionContext =
            self.model
                .prepare_context(&self.arena, &prefill.kv, self.spec.token_count)?;
        self.model.flow(
            &self.arena,
            &self.noise,
            self.schedule.len(),
            &self.schedule,
            &self.final_schedule,
            &context,
            &self.action_positions,
            Some(&self.action_mask),
        )
    }

    fn capture(&self) -> Result<(HipGraph, Tensor)> {
        // Capture records this forward's addresses, so it must start from the
        // same arena base every replay starts from.
        self.arena.reset();
        // The forward allocates from the arena and never synchronizes or
        // downloads; every replay is preceded by `arena.reset()`.
        // SAFETY: the closure issues only arena-backed kernels against fixed
        // input addresses, and nothing it reads from the host is rebuilt per
        // call. See `HipGraph::capture` for the guarantees it cannot check.
        unsafe { HipGraph::capture(self.model.context(), || self.forward()) }
    }

    /// Bytes of the activation arena this plan has used at its high-water
    /// mark, against the capacity reservation in the model.
    pub fn arena_peak(&self) -> usize {
        self.arena.peak()
    }

    /// A one-word summary of the execution mode, for benchmark logs.
    pub fn status_line(&self) -> &'static str {
        if self.graph.borrow().is_some() {
            "graph"
        } else {
            "eager (capture fell back)"
        }
    }

    /// Inferences served by replaying the graph.
    pub fn graph_replays(&self) -> usize {
        self.replays.get()
    }

    /// `(replays, graph nodes)`; `(0, 0)` when the plan runs eagerly.
    pub fn graph_usage(&self) -> (usize, usize) {
        (
            self.replays.get(),
            self.graph.borrow().as_ref().map_or(0, |(g, _)| g.nodes()),
        )
    }
}

impl PreparedInference for HipMolmoAct2Prepared {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        match &self.graph.borrow().as_ref() {
            Some(_) => PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                fallback_reason: None,
            },
            None => PreparationStatus::Ready {
                mode: ExecutionMode::Eager,
                fallback_reason: self.fallback_reason.clone(),
            },
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        HipMolmoAct2Prepared::run(self, request)
    }
}

fn positions(ctx: &std::sync::Arc<apxinf_hip::HipContext>, tokens: usize) -> Result<HipDeviceBytes> {
    // The rotary kernel reads `(t, h, w)` per token; a plain sequence puts
    // every token at its own index and leaves the spatial axes at zero.
    let bytes = HipDeviceBytes::new(ctx, tokens * 3 * 4)?;
    let mut values = Vec::with_capacity(tokens * 3);
    for index in 0..tokens as u32 {
        values.extend_from_slice(&[index, 0, 0]);
    }
    bytes.upload_u32(&values)?;
    Ok(bytes)
}

/// Bytes the schedule arena needs: one `[9 * width]` row per block per step,
/// plus a `[2 * width]` final row, in F32 until the GEMM output rounds them.
fn schedule_bytes(config: &Config, steps: usize) -> usize {
    let width = config.action.hidden_size;
    let rows = steps * (config.action.num_layers * 9 * width + 2 * width);
    // Two BF16 element slots per row plus slack for the conditioning vectors.
    2 * rows * 2 + (4 << 20)
}
