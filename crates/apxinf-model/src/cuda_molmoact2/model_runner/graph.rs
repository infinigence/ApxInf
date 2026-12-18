//! Capture the VLM and first expert step in independently prepared child graphs.
use crate::cuda_molmoact2::backend::ops::ExecutionSession;
use crate::cuda_molmoact2::backend::{capture, CapturedGraph, CudaBuffer, CudaContext};
use crate::cuda_molmoact2::model::{ExpertContext, ExpertStep, MolmoAct2Model, RequestPlan, VlmGroup, GRAPH_GROUPS, GRAPH_GROUP_LAYERS};
use apxinf_core::{Error, Result, Tensor};
use std::rc::Rc;

pub(super) const MIB: usize = 1 << 20;

pub(super) fn prepare_and_drain<T>(ctx: &CudaContext, prepare: impl FnOnce() -> Result<T>) -> Result<T> {
    // Even a failed traversal can leave work referring to the session or plan.
    let result = prepare();
    ctx.synchronize().map_err(Error::Cuda)?;
    result
}

pub(super) fn probe_high_water<T>(
    ctx: &CudaContext,
    capacities: &[usize],
    prepare: impl Fn(&ExecutionSession) -> Result<T>,
) -> Result<(usize, usize)> {
    for (i, &capacity) in capacities.iter().enumerate() {
        let probe = ExecutionSession::with_capacity(capacity, ctx.device_id())?;
        match prepare_and_drain(ctx, || prepare(&probe)) {
            Ok(_) => return Ok((probe.used(), capacity)),
            Err(Error::WorkspaceExhausted { .. }) if i + 1 < capacities.len() => {}
            Err(error) => return Err(error),
        }
    }
    unreachable!("probe requires at least one capacity")
}

fn capture_child<T>(
    ctx: &CudaContext,
    capacities: &[usize],
    probe_bytes: &mut usize,
    work: impl Fn() -> Result<T>,
) -> Result<(CapturedGraph, T)> {
    let (high_water, probe_capacity) = probe_high_water(ctx, capacities, |session| session.prepare(&work))?;
    *probe_bytes = (*probe_bytes).max(probe_capacity);
    let capacity = (high_water + high_water / 8 + 16 * MIB).next_multiple_of(MIB);
    let session = ExecutionSession::with_isolated_provider_scratch(capacity, ctx.device_id())?;
    drop(prepare_and_drain(ctx, || session.prepare(&work))?);
    let mut output = None;
    let graph = capture(ctx, || {
        output = Some(session.run(work)?);
        Ok(())
    })?;
    // Populate the captured addresses before preparing any consumer child.
    prepare_and_drain(ctx, || graph.replay())?;
    Ok((graph, output.expect("capture succeeded without invoking its closure")))
}

pub(super) fn capture_segmented(
    model: &MolmoAct2Model,
    ctx: &CudaContext,
    rgb: &CudaBuffer,
    plan: &RequestPlan,
    noise: &Tensor,
    out: &Tensor,
    capacities: &[usize],
) -> Result<(CapturedGraph, usize)> {
    let mut probe_bytes = 0;
    let (prefix, embedding) = capture_child(ctx, capacities, &mut probe_bytes, || {
        model.embed_observation(rgb, plan)
    })?;
    let mut vlm = Vec::with_capacity(GRAPH_GROUPS);
    let mut expert = Vec::with_capacity(GRAPH_GROUPS);
    let embedding = crate::cuda_molmoact2::model::VlmState::from_residual(embedding);
    let mut vlm_outputs: Vec<VlmGroup> = Vec::with_capacity(GRAPH_GROUPS);
    let mut expert_outputs: Vec<ExpertStep> = Vec::with_capacity(GRAPH_GROUPS);
    let mut context = ExpertContext::with_capacity(GRAPH_GROUPS * GRAPH_GROUP_LAYERS);
    for group in 0..GRAPH_GROUPS {
        let first = group * GRAPH_GROUP_LAYERS;
        let input = vlm_outputs.last().map_or(&embedding, |previous| &previous.state);
        let (child, output) = capture_child(ctx, capacities, &mut probe_bytes, || {
            model.prefill_group(input, plan, first..first + GRAPH_GROUP_LAYERS)
        })?;
        vlm.push((child, vec![group]));
        vlm_outputs.push(output);

        let (child, (state, projected)) = capture_child(ctx, capacities, &mut probe_bytes, || {
            model.expert_step_group(plan, &vlm_outputs[group], first, expert_outputs.last(), noise)
        })?;
        let mut dependencies = vec![group + 1];
        if group > 0 {
            dependencies.push(GRAPH_GROUPS + group);
        }
        expert.push((child, dependencies));
        expert_outputs.push(state);
        context.append(projected)?;
    }
    let terminal = &expert_outputs[GRAPH_GROUPS - 1];
    let (tail, ()) = capture_child(ctx, capacities, &mut probe_bytes, || {
        model.finish_flow(terminal, &context, out)
    })?;
    let mut children = Vec::with_capacity(2 * GRAPH_GROUPS + 2);
    children.push((prefix, vec![]));
    children.extend(vlm);
    children.extend(expert);
    children.push((tail, vec![2 * GRAPH_GROUPS]));
    let boundaries = Rc::new((embedding, vlm_outputs, expert_outputs, context));
    // SAFETY: every child has distinct writable scratch. Edges order both recurrences, the
    // corresponding VLM-to-expert K/V handoff, and the tail. Recorded VLM joins use
    // independent, scratch-free norms of live Q and K projections. Plan owns the remaining
    // operands and drains before dropping the graph when replay could still be pending.
    let graph = unsafe { CapturedGraph::compose(ctx, children, boundaries)? };
    Ok((graph, probe_bytes))
}
