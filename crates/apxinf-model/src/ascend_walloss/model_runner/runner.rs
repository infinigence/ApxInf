use std::path::Path;

use apxinf_core::{Error, Result, Tensor};

use super::super::{
    backend::{
        capture, replay_and_wait, transfers::to_cpu, CapturedGraph, Context, ExecutionSession,
    },
    load,
    model::{NanoModel, PreparedForward},
};
use super::canonical::{prepare_inputs, refresh_values, BoundLayout, HostInputs, NanoBf16Request};

/// Native BF16 runner for the standard 910 provider. Accepts canonical
/// requests and returns an owned host FP32 normalized action chunk.
pub struct NanoBf16Runner {
    model: NanoModel,
    visual_positions: Tensor,
    vocabulary: usize,
    ctx: Context,
    action_shape: [usize; 2],
}

impl NanoBf16Runner {
    pub fn load(root: &Path, device: usize, action_shape: [usize; 2]) -> Result<Self> {
        load::load(root, device, action_shape)
    }

    pub(in crate::ascend_walloss) fn new(
        model: NanoModel,
        visual_positions: Tensor,
        vocabulary: usize,
        ctx: Context,
        action_shape: [usize; 2],
    ) -> Self {
        Self {
            model,
            visual_positions,
            vocabulary,
            ctx,
            action_shape,
        }
    }

    pub fn prepare<'a>(
        &'a self,
        request: &NanoBf16Request<'_>,
        workspace: usize,
    ) -> Result<PreparedNanoBf16<'a>> {
        let (inputs, value_staging) = self
            .host_inputs(request)?
            .upload(&self.ctx, self.model.geometry())?;
        let bound_layout = BoundLayout::new(request, &inputs);
        let forward = self.model.prepare(&self.ctx, inputs)?;
        let session = ExecutionSession::with_strict_capacity(workspace, self.ctx.device_id())?;
        Ok(PreparedNanoBf16 {
            captured: None,
            bindings_ready: true,
            bound_layout: Some(bound_layout),
            value_staging,
            runner: self,
            forward,
            session,
        })
    }

    /// Warm up and capture the same forward used by the eager plan.
    /// Capture errors are returned to the caller without selecting eager.
    pub fn prepare_graph<'a>(
        &'a self,
        sample: &NanoBf16Request<'_>,
        workspace: usize,
    ) -> Result<PreparedNanoBf16<'a>> {
        let mut plan = self.prepare(sample, workspace)?;
        plan.run()?;
        plan.capture()?;
        Ok(plan)
    }

    fn host_inputs(&self, request: &NanoBf16Request<'_>) -> Result<HostInputs> {
        prepare_inputs(
            self.model.geometry(),
            &self.visual_positions,
            self.vocabulary,
            request,
            self.action_shape,
        )
    }
}

pub struct PreparedNanoBf16<'a> {
    // Destroy the graph before dropping any captured addresses.
    captured: Option<(CapturedGraph, Tensor, bool, bool)>,
    bindings_ready: bool,
    bound_layout: Option<BoundLayout>,
    value_staging: Tensor,
    runner: &'a NanoBf16Runner,
    forward: PreparedForward<'a>,
    session: ExecutionSession,
}

impl PreparedNanoBf16<'_> {
    fn capture(&mut self) -> Result<()> {
        let (graph, output) = capture(&self.runner.ctx, &self.session, || self.forward.enqueue())?;
        self.captured = Some((
            graph,
            output,
            self.forward.inputs.vision_frame_batched,
            self.forward.prefill_short(),
        ));
        Ok(())
    }

    /// Validate the new request, then update the existing device bindings.
    /// A different token/patch shape, image token span layout, or RTC prefix
    /// length requires a new plan. Position tables and masks can be refreshed
    /// within the prepared profile. A change in the Vision attention dispatch
    /// refreshes the capture on the same buffers.
    pub fn run_request(&mut self, request: &NanoBf16Request<'_>) -> Result<Tensor> {
        self.refresh_request(request)?;
        self.run()
    }

    fn refresh_request(&mut self, request: &NanoBf16Request<'_>) -> Result<()> {
        if self
            .bound_layout
            .as_ref()
            .is_some_and(|layout| layout.matches(self.runner.model.geometry(), request))
        {
            self.bindings_ready = false;
            refresh_values(
                &self.runner.ctx,
                &self.forward.inputs,
                &mut self.value_staging,
                request,
                self.runner.vocabulary,
                self.runner.action_shape,
            )?;
        } else {
            let host = self.runner.host_inputs(request)?;
            host.validate_profile(&self.forward.inputs)?;
            self.bindings_ready = false;
            self.bound_layout = None;
            host.update(
                &self.runner.ctx,
                &mut self.forward.inputs,
                &mut self.value_staging,
            )?;
            self.bound_layout = Some(BoundLayout::new(request, &self.forward.inputs));
        }
        self.bindings_ready = true;
        Ok(())
    }

    /// Execute the current bindings and return an owned host action tensor.
    pub fn run(&mut self) -> Result<Tensor> {
        if !self.bindings_ready {
            return Err(Error::Contract("Nano input bindings must be refreshed"));
        }
        let ctx = &self.runner.ctx;
        ctx.ensure_context();
        if self
            .captured
            .as_ref()
            .is_some_and(|(_, _, frame_batched, short)| {
                *frame_batched != self.forward.inputs.vision_frame_batched
                    || *short != self.forward.prefill_short()
            })
        {
            self.capture()?;
        }
        if let Some((graph, output, _, _)) = &self.captured {
            replay_and_wait(ctx, graph)?;
            return to_cpu(output);
        }
        let execution = self.session.run(|| self.forward.enqueue());
        let synchronization = ctx.synchronize();
        let output = execution?;
        synchronization?;
        to_cpu(&output)
    }
}
