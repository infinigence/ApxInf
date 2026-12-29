//! Model/phase-level preparation and CUDA Graph capture.
//!
//! Fixed operators only enqueue work on the active stream. A phase owns this
//! wrapper when it also contains persistent GEMM or Attention executions.

use apxinf_core::Result;

use crate::{capture, CapturedGraph, CudaContext, ExecutionSession, WhileGraph};

/// A prepared model phase with one captured graph.
///
/// The phase, rather than an individual fixed operator, owns graph lifetime.
pub struct PreparedPhase {
    /// Declared first so it drops first: tearing the graph down releases the
    /// captured nodes before the arena those nodes may address.
    ///
    /// `CapturedGraph::drop` destroys the exec, which CUDA defers until that
    /// exec's in-flight launches finish, and then drops the resources retained
    /// during capture. Each retained `Execution::drop` synchronizes the stream
    /// before releasing its buffers, so by the time `session` below is dropped
    /// no replay of this phase can still be running.
    graph: CapturedGraph,
    /// Held only to outlive `graph`.
    ///
    /// Captured nodes address this arena only for operators that took the
    /// `workspace::output_buffer` path; one that writes into a caller-owned
    /// tensor does not, and such a phase leaves the arena untouched (qwen38's
    /// decode phases are entirely of that kind — see `workspace_used`). The
    /// field is kept regardless, so the arena cannot outlive its graph in
    /// either case.
    session: ExecutionSession,
    /// Arena high-water mark of the preparation traversal.
    ///
    /// Snapshotted rather than read on demand: every session traversal resets
    /// the arena offset on entry, and the prepared GEMM/Attention executions
    /// hold the workspace views they were given during preparation, so they do
    /// not re-allocate when the phase is captured. Reading
    /// `session.workspace().used()` afterwards therefore reports nearly zero
    /// and says nothing about what the phase needs.
    prepared_workspace_used: usize,
}

fn reject_relaxed_capture(session: &ExecutionSession) -> Result<()> {
    if session.is_relaxed() {
        return Err(apxinf_core::Error::Other(
            "CUDA Graph capture is not supported on a relaxed execution session".into(),
        ));
    }
    Ok(())
}

impl PreparedPhase {
    /// Run `operation` once to prepare native executions, then again to
    /// capture the same phase.
    pub fn prepare_and_capture(
        ctx: &CudaContext,
        session: ExecutionSession,
        mut operation: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        reject_relaxed_capture(&session)?;
        crate::ops::prepare_with_session(&session, &mut operation)?;
        // Read before capture: `with_session` below resets the offset.
        let prepared_workspace_used = session.workspace().used();
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
        let graph = crate::ops::with_session(&session, || capture(ctx, operation))?;
        Ok(Self {
            graph,
            session,
            prepared_workspace_used,
        })
    }

    /// Prepare and capture a phase that lives inside a WHILE conditional body.
    ///
    /// Both traversals hold a device-meta guard, so the operators publish no
    /// runtime position/length metadata from host staging:
    /// the captured body carries only device reads, and the loop advances them
    /// in a device step of its own. `operation` runs eagerly with `None` to
    /// select native executions (a device step cannot run outside the graph),
    /// then again inside the capture with the conditional handle it must set.
    pub fn prepare_and_capture_while(
        ctx: &CudaContext,
        session: ExecutionSession,
        while_graph: WhileGraph,
        mut operation: impl FnMut(Option<crate::WhileHandle>) -> Result<()>,
    ) -> Result<Self> {
        reject_relaxed_capture(&session)?;
        {
            let _device_meta = crate::graph::enter_device_meta();
            crate::ops::prepare_with_session(&session, || operation(None))?;
        }
        // Read before capture: `with_session` below resets the offset.
        let prepared_workspace_used = session.workspace().used();
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
        let graph = crate::ops::with_session(&session, || {
            let _device_meta = crate::graph::enter_device_meta();
            while_graph.capture(ctx, |handle| operation(Some(handle)))
        })?;
        Ok(Self {
            graph,
            session,
            prepared_workspace_used,
        })
    }

    /// Prepare and capture a straight-line phase whose loop-carried decode
    /// state is published from the device, like a WHILE body but without a
    /// conditional node: `operation` runs the whole block eagerly to select the
    /// native executions, then again inside the capture.
    pub fn prepare_and_capture_device_meta(
        ctx: &CudaContext,
        session: ExecutionSession,
        mut operation: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        reject_relaxed_capture(&session)?;
        {
            let _device_meta = crate::graph::enter_device_meta();
            crate::ops::prepare_with_session(&session, &mut operation)?;
        }
        // Read before capture: `with_session` below resets the offset.
        let prepared_workspace_used = session.workspace().used();
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
        let graph = crate::ops::with_session(&session, || {
            let _device_meta = crate::graph::enter_device_meta();
            capture(ctx, operation)
        })?;
        Ok(Self {
            graph,
            session,
            prepared_workspace_used,
        })
    }

    /// Node audit of the captured graph: `(nodes, memcpy nodes)`.
    pub fn audit(&self) -> Result<(i64, i64)> {
        self.graph.audit()
    }

    /// Node audit of the conditional body graph this phase captured into, if it
    /// was captured as a WHILE body (see [`Self::prepare_and_capture_while`]).
    pub fn body_audit(&self) -> Result<Option<(i64, i64)>> {
        self.graph.body_audit()
    }

    /// Replay the prepared phase on its original stream.
    pub fn replay(&self) -> Result<()> {
        self.graph.replay()
    }

    /// Execute the phase eagerly with the same prepared resources used by the
    /// captured graph. This is primarily useful for eager/captured parity
    /// checks without changing selected operator recipes.
    pub fn run(&self, operation: impl FnOnce() -> Result<()>) -> Result<()> {
        crate::ops::with_session(&self.session, operation)
    }

    /// Node count of the captured graph; see `CapturedGraph::node_count`.
    pub fn node_count(&self) -> Result<usize> {
        self.graph.node_count()
    }

    /// Arena bytes this phase actually needs.
    ///
    /// Measured during preparation, which is the traversal that sub-allocates;
    /// see [`Self::prepared_workspace_used`]'s field documentation. Compare
    /// against [`Self::workspace_capacity`] to size the reservation.
    pub fn workspace_used(&self) -> usize {
        self.prepared_workspace_used
    }

    /// Arena bytes reserved by `cudaMalloc` when the phase was built.
    pub fn workspace_capacity(&self) -> usize {
        self.session.workspace().capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxed_session_rejects_prepared_capture() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let session = ExecutionSession::dynamic(ctx.device_id()).unwrap();
        let error = PreparedPhase::prepare_and_capture(&ctx, session, || Ok(()))
            .err()
            .expect("prepared capture on a relaxed session must be rejected");
        assert!(
            error.to_string().contains("relaxed execution session"),
            "{error}"
        );
        assert!(!crate::workspace::is_capturing());

        let session = ExecutionSession::dynamic(ctx.device_id()).unwrap();
        let error = PreparedPhase::prepare_and_capture_device_meta(&ctx, session, || Ok(()))
            .err()
            .expect("device-meta prepared capture on a relaxed session must be rejected");
        assert!(
            error.to_string().contains("relaxed execution session"),
            "{error}"
        );
        assert!(!crate::workspace::is_capturing());
    }
}
