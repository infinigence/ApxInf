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
        let mut forward = self.model.prepare(&self.ctx, inputs)?;
        let session = ExecutionSession::with_strict_capacity(workspace, self.ctx.device_id())?;
        let prefix_key = if forward.suffix_ready() {
            prefix_key(request)
        } else {
            None
        };
        if prefix_key.is_some() {
            let seeded = session.run(|| forward.seed_prefix());
            let synchronized = self.ctx.synchronize();
            seeded?;
            synchronized?;
        }
        Ok(PreparedNanoBf16 {
            captured: None,
            bindings_ready: true,
            bound_layout: Some(bound_layout),
            value_staging,
            runner: self,
            forward,
            session,
            prefix_key,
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

/// Fixed 64-token prefix identity: leading prompt token IDs, positions and the
/// visible prefix length (which changes the causal mask of rows below 64).
#[derive(Clone, PartialEq, Eq)]
struct PrefixKey {
    tokens: Vec<u32>,
    positions: Vec<[u32; 3]>,
    visible: usize,
}

fn prefix_key(request: &NanoBf16Request<'_>) -> Option<PrefixKey> {
    (request.token_ids.len() >= 64 && request.prompt_positions.len() >= 64).then(|| PrefixKey {
        tokens: request.token_ids[..64].to_vec(),
        positions: request.prompt_positions[..64].to_vec(),
        visible: request.prompt_valid.min(64),
    })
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
    prefix_key: Option<PrefixKey>,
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

    /// Seed the cached prefix when the 320-row suffix path is active.
    fn seed_prefix(&mut self) -> Result<()> {
        let seeded = self.session.run(|| self.forward.seed_prefix());
        let synchronized = self.runner.ctx.synchronize();
        seeded?;
        synchronized
    }

    /// Validate the new request, then update the existing device bindings.
    /// A different token/patch shape, image token span layout, or RTC prefix
    /// length requires a new plan. Position tables and masks can be refreshed
    /// within the prepared profile. A change in the Vision attention dispatch
    /// refreshes the capture on the same buffers.
    pub fn run_request(&mut self, request: &NanoBf16Request<'_>) -> Result<Tensor> {
        self.refresh_request(request)?;
        if self.forward.suffix_ready() {
            match prefix_key(request) {
                Some(key) if self.prefix_key.as_ref() != Some(&key) => {
                    self.seed_prefix()?;
                    self.prefix_key = Some(key);
                }
                Some(_) => {}
                None => self.prefix_key = None,
            }
        } else {
            self.prefix_key = None;
        }
        let result = self.run();
        if result.is_err() {
            // The queued request uploads borrow host inputs that are released
            // when this call returns; drain the stream before reporting.
            let _ = self.runner.ctx.synchronize();
        }
        result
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
        if !self.forward.suffix_ready() {
            // A full prefill overwrites the cached KV prefix rows.
            self.prefix_key = None;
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
