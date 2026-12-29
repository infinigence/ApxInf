// SPDX-License-Identifier: Apache-2.0
//! Per-request bindings, GPU sampling, execution policy and prepared CUDA Graph lifetime.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::{size_of, size_of_val};
use std::rc::Rc;

use apxinf_core::{DType, Error, NormalGenerator, Result, Shape};

use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent,
    PreparationStatus, PreparedInference, VisionObservation, VlaContract, VlaRequest, VlaRuntime,
};

use super::backend::{
    capture, sampling, Array, CapturedGraph, CudaBuffer, CudaContext, ExecutionSession, Op,
};
use super::model::{Forward, Inputs, Model};
use super::VARIANT;

const RGB_BYTES: usize = 2 * 256 * 256 * 3;
const NOISE: [usize; 2] = [40, 132];
const ACTION: [usize; 2] = [16, 7];

fn invalid(message: &str) -> Error {
    Error::Other(format!("UltraFast GR00T: {message}"))
}

fn validate_spec(spec: &InferenceSpec) -> Result<()> {
    if spec.image_layout != Some(ImageLayout::Nhwc) || !(138..=160).contains(&spec.token_count) {
        return Err(invalid(
            "expected two NHWC views and 138..=160 tokens including the image template",
        ));
    }
    Ok(())
}

fn validate_tokens(ids: &[u32]) -> Result<()> {
    if !(138..=160).contains(&ids.len())
        || ids[..4] != [151644, 872, 198, 151652]
        || ids[68..70] != [151653, 151652]
        || ids[134] != 151653
        || ids[ids.len() - 2..] != [151645, 198]
        || ids[4..68].iter().chain(&ids[70..134]).any(|&v| v != 151655)
        || ids[135..ids.len() - 2].iter().any(|&v| v >= 151643)
    {
        return Err(invalid("invalid two-view Cosmos prompt or vocabulary ID"));
    }
    Ok(())
}

// Keep the latent aligned even for odd token counts. The generator and
// encoder use this same view for both kinds of request.
fn noise_offset(state_bytes: usize, id_bytes: usize) -> usize {
    (state_bytes + id_bytes).next_multiple_of(16)
}

// Validate before plan creation or device access. Round the latent once:
// the BF16 values checked for overflow are exactly those uploaded.
fn pack_controls(request: &VlaRequest<'_>) -> Result<Vec<u8>> {
    let obs = request.observation;
    validate_spec(&obs.inference_spec())?;
    validate_tokens(&obs.token_ids)?;
    if !matches!(&obs.vision, VisionObservation::RgbU8{bytes,..} if bytes.len()==RGB_BYTES) {
        return Err(invalid("expected 2 x 256 x 256 x 3 raw RGB bytes"));
    }
    let meta = request.metadata;
    if obs.action_mask.is_some()
        || meta.planning.is_some()
        || meta.embodiment_id.is_some_and(|id| id != 2)
        || meta.image_grid_thw.is_some_and(|g| g != [[1, 16, 16]; 2])
        || meta
            .attention_mask
            .is_some_and(|m| m.len() != obs.token_ids.len() || m.iter().any(|&v| v != 1))
    {
        return Err(invalid(
            "expected unmasked LIBERO category 2 and two 1x16x16 grids",
        ));
    }
    let state = obs
        .state
        .as_ref()
        .ok_or_else(|| invalid("raw state required"))?;
    let values = state.as_f32()?;
    if state.shape().dims() != [8] || values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("expected eight finite F32 state values"));
    }
    let noise = match request.initial_latent {
        InitialLatent::Generate { .. } => &[][..],
        InitialLatent::Provided(t) if t.shape().dims() == NOISE => t.as_f32()?,
        _ => return Err(invalid("expected F32 noise [40,132]")),
    };
    let offset = noise_offset(size_of_val(values), size_of_val(obs.token_ids.as_slice()));
    let mut data = Vec::with_capacity(offset + noise.len() * size_of::<half::bf16>());
    data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    data.extend(obs.token_ids.iter().flat_map(|v| v.to_le_bytes()));
    if !noise.is_empty() {
        data.resize(offset, 0);
        for &x in noise {
            let value = half::bf16::from_f32(x);
            if !value.is_finite() {
                return Err(invalid("expected finite noise representable as BF16"));
            }
            data.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(data)
}

impl Inputs {
    fn new(ctx: &CudaContext, len: usize) -> Result<Self> {
        let zeros = |op: Op, rows: usize, idx: usize| -> Result<Array> {
            let arg = &op.spec(rows)?.args[idx];
            arg.bind(CudaBuffer::alloc_zeros(arg.bytes()?, ctx.device_id()).map_err(Error::Cuda)?)
        };
        let step = |i: i32| -> Result<Array> {
            let array = zeros(Op::Encode, 0, 3)?;
            array
                .storage()
                .copy_from_host_on(&i.to_le_bytes(), ctx.stream())
                .map_err(Error::Cuda)?;
            Ok(array)
        };
        // State, token IDs and optional noise occupy disjoint views of one
        // allocation. Keep the RGB slice separate to avoid another host copy.
        let state = &Op::State.spec(0)?.args[0];
        let ids = &Op::Embed.spec(len)?.args[0];
        let noise = &Op::Encode.spec(0)?.args[0];
        let ids_offset = state.bytes()?;
        let noise_offset = noise_offset(ids_offset, ids.bytes()?);
        let controls = CudaBuffer::alloc_zeros(noise_offset + noise.bytes()?, ctx.device_id())
            .map_err(Error::Cuda)?;
        let view = |offset, size| controls.view(offset, size).map_err(Error::Cuda);
        Ok(Self {
            rgb: zeros(Op::Image, 0, 0)?,
            state: state.bind(view(0, state.bytes()?)?)?,
            ids: ids.bind(view(ids_offset, ids.bytes()?)?)?,
            noise: noise.bind(view(noise_offset, noise.bytes()?)?)?,
            controls,
            steps: [step(0)?, step(1)?, step(2)?, step(3)?],
            output: zeros(Op::Decode, 0, 2)?,
        })
    }

    fn upload(
        &self,
        ctx: &CudaContext,
        request: &VlaRequest<'_>,
        controls: &[u8],
        generator: &RefCell<Box<dyn NormalGenerator>>,
    ) -> Result<()> {
        let obs = request.observation;
        let VisionObservation::RgbU8 { bytes, .. } = &obs.vision else {
            return Err(invalid("raw RGB required"));
        };
        // Each pageable host copy synchronizes this stream. Upload all small
        // inputs together, omitting the noise tail when sampling on device.
        self.rgb
            .storage()
            .copy_from_host_on(bytes, ctx.stream())
            .map_err(Error::Cuda)?;
        self.controls
            .copy_from_host_on(controls, ctx.stream())
            .map_err(Error::Cuda)?;
        if let InitialLatent::Generate { rng } = request.initial_latent {
            generator.borrow_mut().generate(rng)?;
        }
        Ok(())
    }
}

// Plans have independent request buffers and arenas. The single stream,
// immutable checkpoint and prepared operator code are shared by the model.
struct Plan {
    spec: InferenceSpec,
    graph: Option<CapturedGraph>,
    fallback: Option<String>,
    session: ExecutionSession,
    input: Inputs,
    generator: RefCell<Box<dyn NormalGenerator>>,
    model: Rc<Model>,
}

impl Plan {
    fn new(model: Rc<Model>, spec: InferenceSpec, policy: ExecutionPolicy) -> Result<Self> {
        validate_spec(&spec)?;
        let ctx = model.backend.context();
        let input = Inputs::new(ctx, spec.token_count)?;
        let tensor = input
            .noise
            .storage()
            .as_tensor(Shape::new(NOISE.to_vec()), DType::BF16)
            .map_err(Error::Cuda)?;
        let generator = RefCell::new(sampling::create_normal_generator(ctx, tensor)?);
        let run = |s: &ExecutionSession| {
            Forward {
                model: &model,
                ws: s.workspace(),
                input: &input,
                len: spec.token_count,
            }
            .run()
        };
        // This is a logical upper bound. The second pass allocates only the
        // measured peak, with the same order and lease lifetimes as capture.
        let mut session = ExecutionSession::with_virtual_capacity(512 << 20)?;
        session.prepare_right_sized(ctx.device_id(), |s| s.prepare(|| run(s)))?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let (graph, fallback) = if policy == ExecutionPolicy::Eager {
            (None, None)
        } else {
            match capture(ctx, || session.run(|| run(&session))) {
                Ok(graph) => (Some(graph), None),
                Err(err) if policy == ExecutionPolicy::PreferGraph => (None, Some(err.to_string())),
                Err(err) => return Err(err),
            }
        };
        Ok(Self {
            spec,
            graph,
            fallback,
            session,
            input,
            generator,
            model,
        })
    }

    fn mode(&self) -> ExecutionMode {
        if self.graph.is_some() {
            ExecutionMode::Graph
        } else {
            ExecutionMode::Eager
        }
    }

    fn execute(&self, request: &VlaRequest<'_>, controls: &[u8]) -> Result<()> {
        if !self.spec.matches(request.observation) {
            return Err(invalid("request does not match the prepared shape"));
        }
        let ctx = self.model.backend.context();
        self.input.upload(ctx, request, controls, &self.generator)?;
        if let Some(graph) = &self.graph {
            graph.replay()?;
        } else {
            self.session.run(|| {
                Forward {
                    model: &self.model,
                    ws: self.session.workspace(),
                    input: &self.input,
                    len: self.spec.token_count,
                }
                .run()
            })?;
        }
        Ok(())
    }

    // As with other prepared VLA plans this is a borrowed device result:
    // the plan may overwrite it on the next execution.
    fn device_action(&self) -> Result<Action> {
        self.model
            .backend
            .context()
            .synchronize()
            .map_err(Error::Cuda)?;
        let tensor = self
            .input
            .output
            .storage()
            .as_tensor(Shape::new(ACTION.to_vec()), DType::F32)
            .map_err(Error::Cuda)?;
        Ok(Action::new(tensor))
    }

    fn host_action(&self) -> Result<Vec<f32>> {
        let ctx = self.model.backend.context();
        let mut raw = [0u8; 16 * 7 * 4];
        self.input
            .output
            .storage()
            .copy_to_host_on(&mut raw, ctx.stream())
            .map_err(Error::Cuda)?;
        let values: Vec<_> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite action"));
        }
        Ok(values)
    }
}

impl PreparedInference for Plan {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }
    fn status(&self) -> PreparationStatus {
        PreparationStatus::Ready {
            mode: self.mode(),
            fallback_reason: self.fallback.clone(),
        }
    }
    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let controls = pack_controls(request)?;
        self.execute(request, &controls)?;
        self.device_action()
    }
}

pub(super) struct ModelRunner {
    model: Rc<Model>,
    policy: ExecutionPolicy,
    plans: RefCell<HashMap<InferenceSpec, Rc<Plan>>>,
    mode: Cell<&'static str>,
}

impl ModelRunner {
    pub fn new(model: Model, policy: ExecutionPolicy) -> Self {
        Self {
            model: Rc::new(model),
            policy,
            plans: RefCell::new(HashMap::new()),
            mode: Cell::new("unprepared"),
        }
    }

    fn execute(&self, request: &VlaRequest<'_>) -> Result<Rc<Plan>> {
        let controls = pack_controls(request)?;
        let spec = request.observation.inference_spec();
        let cached = self.plans.borrow().get(&spec).cloned();
        let plan = if let Some(plan) = cached {
            plan
        } else {
            let plan = Rc::new(Plan::new(self.model.clone(), spec, self.policy)?);
            self.plans.borrow_mut().insert(spec, plan.clone());
            plan
        };
        plan.execute(request, &controls)?;
        self.mode.set(match plan.mode() {
            ExecutionMode::Graph => "cuda-graph",
            ExecutionMode::Eager if plan.fallback.is_some() => "eager-fallback",
            ExecutionMode::Eager => "eager",
        });
        Ok(plan)
    }
}

impl VlaRuntime for ModelRunner {
    fn model_variant(&self) -> Option<&'static str> {
        Some(VARIANT)
    }
    fn contract(&self) -> VlaContract {
        VlaContract {
            action_shape: ACTION,
            patch_shape: [512, 1536],
            max_token_len: 160,
            num_views: 2,
            image_size: 256,
            patch_size: 16,
            accepts_rgb_u8: true,
        }
    }
    fn initial_latent_shape(&self) -> Vec<usize> {
        NOISE.to_vec()
    }
    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.execute(request)?.device_action()
    }
    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        self.execute(request)?.host_action()
    }
    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, self.policy)
    }
    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(Plan::new(self.model.clone(), *spec, policy)?))
    }
    fn prepare_for(
        &self,
        request: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        pack_controls(request)?;
        self.prepare_with_policy(&request.observation.inference_spec(), policy)
    }
    fn clear_prepared(&self) -> Result<()> {
        self.plans.borrow_mut().clear();
        self.mode.set("unprepared");
        Ok(())
    }
    fn execution_mode(&self) -> &'static str {
        self.mode.get()
    }
}

#[cfg(test)]
mod tests;
