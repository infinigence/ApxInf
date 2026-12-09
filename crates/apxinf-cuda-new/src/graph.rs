//! Safe public CUDA Graph capture boundary.

use crate::context::CudaContext;
use crate::ffi;
use apxinf_core::{Error, Result};
use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::Arc;

pub struct CapturedGraph {
    exec: ffi::cudaGraphExec_t,
    graph: ffi::cudaGraph_t,
    /// Body graph of a conditional node this capture filled, when there was
    /// one. Owned by `graph`; kept only so callers can audit it.
    body: Option<ffi::cudaGraph_t>,
    stream: Arc<crate::CudaStream>,
    _resources: Vec<Rc<dyn Any>>,
}

impl CapturedGraph {
    pub fn replay(&self) -> Result<()> {
        self.stream
            .with_current_device(|| unsafe {
                ffi::check_cuda(ffi::cudaGraphLaunch(self.exec, self.stream.handle()))
            })
            .map_err(Error::Cuda)
    }

    /// The captured graph itself, for structural audits.
    pub fn graph(&self) -> ffi::cudaGraph_t {
        self.graph
    }

    /// Conditional body graph this capture filled, if any (see
    /// [`WhileGraph::capture`]). Read-only: the parent graph owns it.
    pub fn body_graph(&self) -> Option<*mut std::ffi::c_void> {
        self.body
    }
}

impl apxinf_core::Graph for CapturedGraph {
    fn replay(&self) -> Result<()> {
        CapturedGraph::replay(self)
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        let _ = self.stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaGraphExecDestroy(self.exec))?;
            ffi::check_cuda(ffi::cudaGraphDestroy(self.graph))
        });
    }
}

thread_local! {
    static DEVICE_META_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scope in which loop-carried decode state is published from the device.
///
/// While one is alive on the thread, operators that would otherwise publish
/// their runtime metadata from host staging (position rows, attention lengths)
/// leave it alone, so a WHILE conditional body carries no host copy. Both the
/// preparation and the capture traversal of that body must hold one.
pub struct DeviceMetaGuard(());

impl Drop for DeviceMetaGuard {
    fn drop(&mut self) {
        DEVICE_META_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

pub(crate) fn enter_device_meta() -> DeviceMetaGuard {
    DEVICE_META_DEPTH.with(|depth| depth.set(depth.get() + 1));
    DeviceMetaGuard(())
}

/// Whether the current thread is publishing loop-carried decode state from the
/// device instead of from host staging (see [`DeviceMetaGuard`]).
pub fn device_meta() -> bool {
    DEVICE_META_DEPTH.with(|depth| depth.get() > 0)
}

/// A CUDA 13 WHILE conditional node together with its empty body graph.
///
/// The body is filled by [`Self::capture`] through
/// `cudaStreamBeginCaptureToGraph`, and the instantiated executable is the
/// parent graph: launching it runs the conditional, which runs the body for as
/// long as the device keeps the handle non-zero.
pub struct WhileGraph {
    parent: Option<ffi::cudaGraph_t>,
    body: ffi::cudaGraph_t,
    handle: u64,
}

impl WhileGraph {
    /// Adopt a conditional node created by the native side, which returns the
    /// parent graph, its empty body graph and the condition handle (created with
    /// a default launch value of 1).
    pub(crate) fn from_parts(
        parent: ffi::cudaGraph_t,
        body: ffi::cudaGraph_t,
        handle: u64,
    ) -> Self {
        Self {
            parent: Some(parent),
            body,
            handle,
        }
    }

    /// Host-side value of the condition handle, handed to the device step that
    /// sets it.
    pub fn handle(&self) -> u64 {
        self.handle
    }

    /// Capture `operation` into the body graph and instantiate the parent.
    pub fn capture(
        mut self,
        ctx: &CudaContext,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<CapturedGraph> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "nested CUDA Graph capture is not supported".into(),
            ));
        }
        let parent = match self.parent.take() {
            Some(parent) => parent,
            None => return Err(Error::Other("WHILE graph was already captured".into())),
        };
        let destroy_parent = || unsafe {
            let _ = ffi::cudaGraphDestroy(parent);
        };
        let began = ctx.stream().set_current_device().and_then(|_| unsafe {
            ffi::check_cuda(ffi::cudaStreamBeginCaptureToGraph(
                ctx.stream().handle(),
                self.body,
                std::ptr::null(),
                std::ptr::null(),
                0,
                ffi::cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal,
            ))
        });
        if let Err(error) = began {
            destroy_parent();
            return Err(Error::Cuda(error));
        }
        crate::workspace::begin_capture_retention(ctx.device_id(), ctx.stream().handle() as usize);
        let operation_result = catch_unwind(AssertUnwindSafe(operation));
        let mut ended: ffi::cudaGraph_t = std::ptr::null_mut();
        let end_status = ctx.stream().set_current_device().and_then(|_| unsafe {
            ffi::check_cuda(ffi::cudaStreamEndCapture(ctx.stream().handle(), &mut ended))
        });
        let retained = crate::workspace::end_capture_retention();
        let end_status = match end_status {
            Ok(()) => Ok(()),
            Err(error) => {
                clear_capture_error();
                Err(error)
            }
        };
        match operation_result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                destroy_parent();
                return Err(error);
            }
            Err(payload) => {
                destroy_parent();
                resume_unwind(payload);
            }
        }
        end_status.map_err(|error| {
            destroy_parent();
            Error::Cuda(error)
        })?;
        if ended != self.body {
            destroy_parent();
            return Err(Error::Other(
                "captured stream did not fill the WHILE body graph".into(),
            ));
        }
        let mut exec: ffi::cudaGraphExec_t = std::ptr::null_mut();
        let status = unsafe { ffi::cudaGraphInstantiate(&mut exec, parent, 0) };
        if let Err(error) = ffi::check_cuda(status) {
            destroy_parent();
            return Err(Error::Cuda(error));
        }
        Ok(CapturedGraph {
            exec,
            graph: parent,
            body: Some(self.body),
            stream: ctx.shared_stream(),
            _resources: retained,
        })
    }
}

impl Drop for WhileGraph {
    fn drop(&mut self) {
        if let Some(parent) = self.parent.take() {
            unsafe {
                let _ = ffi::cudaGraphDestroy(parent);
            }
        }
    }
}

pub(crate) fn begin(ctx: &CudaContext) -> std::result::Result<(), String> {
    let mode = ffi::cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal;
    // Keep this device current until `end`; switching devices during capture
    // can invalidate a thread-local capture.
    ctx.stream().set_current_device()?;
    unsafe {
        ffi::check_cuda(ffi::cudaStreamBeginCapture(ctx.stream().handle(), mode))?;
    }
    crate::workspace::begin_capture_retention(ctx.device_id(), ctx.stream().handle() as usize);
    Ok(())
}

pub(crate) fn end(ctx: &CudaContext) -> std::result::Result<CapturedGraph, String> {
    let device_status = ctx.stream().set_current_device();
    let stream = ctx.stream().handle();
    let mut graph: ffi::cudaGraph_t = std::ptr::null_mut();
    let end_status = device_status
        .and_then(|_| unsafe { ffi::check_cuda(ffi::cudaStreamEndCapture(stream, &mut graph)) });
    let retained = crate::workspace::end_capture_retention();
    if end_status.is_err() {
        clear_capture_error();
    }
    end_status?;
    let mut exec: ffi::cudaGraphExec_t = std::ptr::null_mut();
    let status = unsafe { ffi::cudaGraphInstantiate(&mut exec, graph, 0) };
    if let Err(error) = ffi::check_cuda(status) {
        unsafe {
            let _ = ffi::cudaGraphDestroy(graph);
        }
        return Err(error);
    }
    Ok(CapturedGraph {
        exec,
        graph,
        body: None,
        stream: ctx.shared_stream(),
        _resources: retained,
    })
}

/// Discard a failed or unwinding capture without instantiating its graph.
pub(crate) fn abort(ctx: &CudaContext) {
    let _ = ctx.stream().set_current_device();
    let mut graph = std::ptr::null_mut();
    unsafe {
        let _ = ffi::cudaStreamEndCapture(ctx.stream().handle(), &mut graph);
        if !graph.is_null() {
            let _ = ffi::cudaGraphDestroy(graph);
        }
    }
    let _ = crate::workspace::end_capture_retention();
    clear_capture_error();
}

fn clear_capture_error() {
    unsafe {
        if matches!(ffi::cudaPeekAtLastError(), 900 | 901) {
            let _ = ffi::cudaGetLastError();
        }
    }
}

/// Capture asynchronous work submitted by `operation` into a CUDA Graph.
/// Prepared executions used by the closure are retained by the graph.
pub fn capture(ctx: &CudaContext, operation: impl FnOnce() -> Result<()>) -> Result<CapturedGraph> {
    if crate::workspace::is_capturing() {
        return Err(Error::Other(
            "nested CUDA Graph capture is not supported".into(),
        ));
    }
    begin(ctx).map_err(Error::Cuda)?;
    let operation_result = catch_unwind(AssertUnwindSafe(operation));
    let graph_result = end(ctx).map_err(Error::Cuda);
    match operation_result {
        Ok(Ok(())) => graph_result,
        Ok(Err(error)) => {
            drop(graph_result);
            Err(error)
        }
        Err(payload) => {
            drop(graph_result);
            resume_unwind(payload)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_eager_and_capture_recover(ctx: &CudaContext) {
        assert!(!crate::workspace::is_capturing());
        assert_eq!(unsafe { ffi::cudaPeekAtLastError() }, ffi::CUDA_SUCCESS);
        let buffer = crate::CudaBuffer::alloc(16, ctx.device_id()).unwrap();
        let fill = |value| unsafe {
            ffi::check_cuda(ffi::cudaMemsetAsync(
                buffer.ptr(),
                value,
                buffer.len(),
                ctx.stream().handle(),
            ))
            .map_err(Error::Cuda)
        };
        fill(0x5a).unwrap();
        ctx.synchronize().unwrap();
        let mut actual = [0; 16];
        buffer.copy_to_host(&mut actual).unwrap();
        assert_eq!(actual, [0x5a; 16]);
        let graph = capture(ctx, || fill(0x2a)).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        buffer.copy_to_host(&mut actual).unwrap();
        assert_eq!(actual, [0x2a; 16]);
    }

    #[test]
    fn captured_async_zero_replays() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let buffer = crate::CudaBuffer::alloc(32, ctx.device_id()).unwrap();
        let fill = |value| unsafe {
            ffi::check_cuda(ffi::cudaMemsetAsync(
                buffer.ptr(),
                value,
                buffer.len(),
                ctx.stream().handle(),
            ))
            .map_err(Error::Cuda)
        };
        fill(0x5a).unwrap();
        let graph = capture(&ctx, || {
            buffer.zero_async(ctx.stream()).map_err(Error::Cuda)
        })
        .unwrap();
        fill(0x2a).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        let mut actual = [0xff; 32];
        buffer.copy_to_host(&mut actual).unwrap();
        assert_eq!(actual, [0; 32]);
    }

    #[test]
    fn failed_capture_preserves_operation_error_and_recovers() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let result = capture(&ctx, || ctx.synchronize().map_err(Error::Cuda));
        let error = result.err().expect("capture synchronization must fail");
        assert!(error.to_string().contains("CUDA error 900:"), "{error}");
        assert_eager_and_capture_recover(&ctx);
    }

    #[test]
    fn invalidated_capture_preserves_end_error_and_recovers() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let result = capture(&ctx, || {
            assert!(ctx.synchronize().is_err());
            Ok(())
        });
        let error = result.err().expect("invalidated capture must fail to end");
        assert!(error.to_string().contains("CUDA error 901:"), "{error}");
        assert_eager_and_capture_recover(&ctx);
    }

    #[test]
    fn invalidated_capture_preserves_panic_and_recovers() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _ = capture(&ctx, || {
                assert!(ctx.synchronize().is_err());
                panic!("capture recovery fixture");
            });
        }));
        let payload = result
            .err()
            .expect("capture must resume the original panic");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"capture recovery fixture")
        );
        assert_eager_and_capture_recover(&ctx);
    }

    #[test]
    fn capture_cleanup_preserves_unrelated_cuda_errors() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let _ctx = CudaContext::new(0).unwrap();
        let error = unsafe { ffi::cudaSetDevice(-1) };
        assert_ne!(error, ffi::CUDA_SUCCESS);
        assert!(!matches!(error, 900 | 901));
        assert_eq!(unsafe { ffi::cudaPeekAtLastError() }, error);
        clear_capture_error();
        assert_eq!(unsafe { ffi::cudaGetLastError() }, error);
    }
}
