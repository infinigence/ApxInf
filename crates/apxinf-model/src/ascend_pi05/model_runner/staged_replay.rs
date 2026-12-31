use apxinf_core::{Error, Result, Tensor};

use crate::ascend_pi05::backend::{capture_regions, synchronize, CaptureStream, CapturedGraph, Context, DeviceBuffer, ExecutionSession, RawStream, ReplayEvent};
use crate::ascend_pi05::model::ModelVariant;

pub(in crate::ascend_pi05) struct StagedReplay {
    // Destroy graphs before the stream they were captured on.
    graphs: Vec<CapturedGraph>,
    secondary: CaptureStream,
    _secondary_session: ExecutionSession,
    prefix_ready: Vec<ReplayEvent>,
    action_ready: ReplayEvent,
    primary: RawStream,
    backend: std::sync::Arc<Context>,
    failed: std::cell::Cell<bool>,
}

impl StagedReplay {
    pub(in crate::ascend_pi05) fn capture(
        model: &ModelVariant,
        ctx: &std::sync::Arc<Context>,
        session: &ExecutionSession,
        patches: &Tensor,
        ids: &DeviceBuffer,
        count: usize,
        noise: &Tensor,
    ) -> Result<Option<(Self, Tensor)>> {
        const ACTION_ARENA_BYTES: usize = 96 * 1024 * 1024;
        let Some(cuts) = model.overlap_cuts(count) else {
            return Ok(None);
        };
        let primary = ctx.raw_stream();
        let secondary = CaptureStream::new(ctx)?;
        let secondary_session = ExecutionSession::with_capacity(ACTION_ARENA_BYTES, ctx.device_id())?;
        let prefix_ready = cuts
            .iter()
            .map(|_| ReplayEvent::new().map_err(Error::Other))
            .collect::<Result<Vec<_>>>()?;
        let action_ready = ReplayEvent::new().map_err(Error::Other)?;
        let (graphs, output) = capture_regions(ctx, session, |regions| {
            model.infer_overlapped(patches, ids, count, noise, cuts, regions, &secondary, &secondary_session)
        })?;
        if graphs.len() != 2 * (cuts.len() + 1) {
            return Err(Error::Other("unexpected number of PI0.5 staged regions".into()));
        }
        Ok(Some((
            Self {
                graphs,
                secondary,
                _secondary_session: secondary_session,
                prefix_ready,
                action_ready,
                primary,
                backend: std::sync::Arc::clone(ctx),
                failed: std::cell::Cell::new(false),
            },
            output,
        )))
    }

    pub(super) fn stream(&self) -> RawStream {
        self.primary
    }

    pub(in crate::ascend_pi05) fn replay(&self) -> Result<()> {
        if self.failed.get() {
            return Err(Error::Other("previous PI0.5 staged graph submission failed".into()));
        }
        let result = self.submit();
        if result.is_err() {
            self.failed.set(true);
            // A context-wide fence also drains any secondary work whose
            // completion event could not be enqueued.
            let _ = synchronize(&self.backend);
        }
        result
    }

    fn submit(&self) -> Result<()> {
        let stages = self.prefix_ready.len();
        let (prefix, action) = self.graphs.split_at(stages + 1);
        let secondary = self.secondary.raw();
        prefix[0].replay()?;
        self.prefix_ready[0].record(self.primary).map_err(Error::Other)?;
        for (stage, event) in self.prefix_ready.iter().enumerate() {
            // Queue the prefix one region ahead of action so the next cache
            // publication can proceed while action consumes the current one.
            prefix[stage + 1].replay()?;
            if let Some(next) = self.prefix_ready.get(stage + 1) {
                next.record(self.primary).map_err(Error::Other)?;
            }
            event.wait_on(secondary).map_err(Error::Other)?;
            action[stage].replay()?;
        }
        self.action_ready.record(secondary).map_err(Error::Other)?;
        self.action_ready.wait_on(self.primary).map_err(Error::Other)?;
        // The join ensures all waits have completed before reuse.
        for event in &self.prefix_ready {
            event.reset_on(self.primary).map_err(Error::Other)?;
        }
        self.action_ready.reset_on(self.primary).map_err(Error::Other)?;
        action[stages].replay()
    }
}
