//! Capture only device work on a prepared plan's fixed stream.

use std::cell::Cell;
use std::ffi::c_void;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::Arc;

use apxinf_core::{Error, Result};

use crate::ffi::{self, check};
use crate::{MacaContext, Stream};

thread_local! {
    static CAPTURING: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn ensure_eager() -> Result<()> {
    if CAPTURING.with(Cell::get) {
        return Err(Error::Contract(
            "apxinf-maca: no allocations, host transfers, sync or nested graphs during capture",
        ));
    }
    Ok(())
}

pub struct MacaGraph {
    exec: *mut c_void,
    stream: Arc<Stream>,
    nodes: i32,
}

impl Drop for MacaGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() && self.stream.bind().is_ok() {
            unsafe { ffi::apxinf_maca_graph_destroy(self.exec) };
        }
    }
}

impl MacaGraph {
    /// Record the warmed-up inference and return its output handles for replay.
    ///
    /// # Safety
    /// The caller must keep all recorded allocations and the context alive,
    /// with the same shapes and addresses, until every replay finishes.
    /// Only enqueue device work on this stream inside `work`.
    pub unsafe fn capture<T>(
        ctx: &MacaContext,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<(Self, T)> {
        let mut graph = Self {
            exec: std::ptr::null_mut(),
            stream: Arc::clone(&ctx.stream),
            nodes: 0,
        };
        let stream = {
            let mut state = ctx.stream.host_access()?;
            let stream = ctx.stream()?;
            check("mcStreamBeginCapture", unsafe {
                ffi::apxinf_maca_graph_capture_begin(stream)
            })?;
            *state = Some(Vec::new());
            stream
        };
        CAPTURING.with(|flag| flag.set(true));
        let result = catch_unwind(AssertUnwindSafe(work));
        // Always close capture, including on error or panic. Drop also frees a
        // partial capture if the shim returned a handle before reporting failure.
        let status = unsafe {
            ffi::apxinf_maca_graph_capture_end(stream, &mut graph.exec, &mut graph.nodes)
        };
        CAPTURING.with(|flag| flag.set(false));
        // No lock spans work(), so even destructors running during unwind
        // can queue a free. Drain before propagating any error or panic.
        let mut state = ctx.stream.capture_state();
        for ptr in state.take().unwrap_or_default() {
            unsafe { ffi::apxinf_maca_free(ptr, 0, stream) };
        }
        drop(state);
        let output = match result {
            Err(payload) => resume_unwind(payload),
            Ok(output) => output?,
        };
        check("mcStreamEndCapture", status)?;
        if graph.exec.is_null() || graph.nodes <= 0 {
            return Err(Error::Contract("apxinf-maca: empty graph capture"));
        }
        Ok((graph, output))
    }

    pub fn nodes(&self) -> usize {
        self.nodes as usize
    }

    pub fn launch(&self, ctx: &MacaContext) -> Result<()> {
        ensure_eager()?;
        if !Arc::ptr_eq(&self.stream, &ctx.stream) {
            return Err(Error::Contract(
                "apxinf-maca: graph belongs to another stream",
            ));
        }
        check("mcGraphLaunch", unsafe {
            ffi::apxinf_maca_graph_launch(self.exec, ctx.stream()?)
        })
    }
}
