use apxinf_core::{Result, Tensor};

pub(super) use apxinf_ascend::l3::{ops, transfers};
pub(super) use apxinf_ascend::l3::{AscendNewContext as Context, GemmArgs};

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use ops::attention::AttentionVisibility;

pub(super) fn upload(ctx: &Context, tensor: &Tensor) -> Result<Tensor> {
    ctx.ensure_context();
    ctx.retain_output(&transfers::to_npu(tensor, ctx.device_id())?)
}

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) fn try_action_row_view(
    ctx: &Context,
    input: &Tensor,
    start: usize,
    rows: usize,
) -> Result<Option<Tensor>> {
    ops::shape_ops::try_row_view(ctx, input, start, rows)
}

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) fn prompt_ids_row_view(
    ctx: &Context,
    packed: &Tensor,
    start: usize,
    rows: usize,
) -> Result<Tensor> {
    ops::shape_ops::try_i32_row_view_of_f32(ctx, packed, start, rows)?
        .ok_or(apxinf_core::Error::Contract("unaligned Nano prompt IDs"))?
        .reshape(vec![rows])
}

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use apxinf_ascend::l3::{capture, CapturedGraph, ExecutionSession};

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) fn replay_and_wait(ctx: &Context, graph: &CapturedGraph) -> Result<()> {
    let execution = graph.replay();
    // WALL-OSS captures on the context's primary stream with `capture`.
    let synchronization = ctx
        .inner()
        .synchronize_stream()
        .map_err(apxinf_core::Error::Other);
    execution.and(synchronization)
}
