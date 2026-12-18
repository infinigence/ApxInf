//! Safe public CUDA Graph capture boundary.

use crate::context::CudaContext;
use crate::ffi;
use apxinf_core::{Error, Result};
use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::Arc;

/// One node at the capture frontier of a CUDA stream. The next launch can
/// depend on this node's ordinary completion, independent of its launch hint.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CaptureCompletion {
    capture_id: std::ffi::c_ulonglong,
    node: ffi::cudaGraphNode_t,
}

impl CaptureCompletion {
    /// Returns a checkpoint only when the stream capture has a single frontier node.
    pub fn current(ctx: &CudaContext) -> Result<Option<Self>> {
        if !crate::workspace::is_capturing() {
            return Ok(None);
        }
        let stream = ctx.stream();
        crate::workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
        let mut capture_id = 0;
        let mut node = std::ptr::null_mut();
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::apxinf_capture_completion_node(
                stream.handle(), &mut capture_id, &mut node,
            ))
        }).map_err(Error::Cuda)?;
        Ok((!node.is_null()).then_some(Self { capture_id, node }))
    }

    /// Record a projected Q/K normalization site for unsafe graph composition.
    /// Capturing or replaying this child on its own keeps the stream order.
    pub fn record_projection_norm_join(
        ctx: &CudaContext, projections: [Self; 3], norms: [Self; 2],
    ) -> Result<()> {
        let nodes = [projections[0], projections[1], projections[2], norms[0], norms[1]];
        if Self::current(ctx)? != Some(norms[1]) || nodes.iter().enumerate().any(|(i, node)| {
            node.capture_id != norms[1].capture_id || nodes[..i].contains(node)
        }) {
            return Ok(());
        }
        PROJECTION_NORM_JOINS.with(|joins| joins.borrow_mut().push(nodes.map(|node| node.node)));
        Ok(())
    }
}

type ProjectionNormJoin = [ffi::cudaGraphNode_t; 5];
thread_local! {
    static PROJECTION_NORM_JOINS: std::cell::RefCell<Vec<ProjectionNormJoin>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn take_projection_norm_joins() -> Vec<ProjectionNormJoin> {
    PROJECTION_NORM_JOINS.with(|joins| std::mem::take(&mut *joins.borrow_mut()))
}

pub struct CapturedGraph {
    exec: ffi::cudaGraphExec_t,
    graph: ffi::cudaGraph_t,
    stream: Arc<crate::CudaStream>,
    _resources: Vec<Rc<dyn Any>>,
    projection_norm_joins: Vec<ProjectionNormJoin>,
}

impl CapturedGraph {
    /// Instantiate a parent from child graphs in dependency order. Dependencies are
    /// indices of earlier children. The parent retains each child's captured resources.
    ///
    /// # Safety
    /// `children` must order all accesses to storage shared by their CUDA operations.
    /// Resources that the children do not own must remain live until replay completes.
    /// At each recorded projection/normalization join, the norm nodes must read
    /// only their own projection and immutable inputs, write distinct live
    /// outputs, and use no scratch shared with one another or the projections.
    /// The caller must drain pending work before composing or dropping the parent.
    pub unsafe fn compose(
        ctx: &CudaContext,
        children: Vec<(Self, Vec<usize>)>,
        boundaries: Rc<dyn Any>,
    ) -> Result<Self> {
        let stream = ctx.shared_stream();
        if children.is_empty() || crate::workspace::is_capturing() {
            return Err(Error::Other("parent graph requires children outside capture".into()));
        }
        for (index, (child, dependencies)) in children.iter().enumerate() {
            if !Arc::ptr_eq(&stream, &child.stream) || dependencies.iter().any(|&dep| dep >= index) {
                return Err(Error::Other("invalid child graph stream or dependency".into()));
            }
        }

        let (graph, exec) = stream.with_current_device(|| unsafe {
            let mut graph = std::ptr::null_mut();
            ffi::check_cuda(ffi::cudaGraphCreate(&mut graph, 0))?;
            let result = (|| {
                let mut nodes = Vec::with_capacity(children.len());
                for (child, dependencies) in &children {
                    let dependencies: Vec<_> = dependencies.iter().map(|&i| nodes[i]).collect();
                    let mut node = std::ptr::null_mut();
                    for join in &child.projection_norm_joins {
                        ffi::check_cuda(ffi::apxinf_graph_join_projection_norms(
                            child.graph, join.as_ptr(),
                        ))?;
                    }
                    ffi::check_cuda(ffi::cudaGraphAddChildGraphNode(
                        &mut node, graph, dependencies.as_ptr(), dependencies.len(), child.graph,
                    ))?;
                    nodes.push(node);
                }
                instantiate(graph)
            })();
            if result.is_err() {
                let _ = ffi::cudaGraphDestroy(graph);
            }
            result.map(|exec| (graph, exec))
        }).map_err(Error::Cuda)?;
        let children: Vec<_> = children.into_iter().map(|(child, _)| child).collect();
        Ok(Self {
            exec, graph, stream, _resources: vec![Rc::new(children), boundaries],
            projection_norm_joins: Vec::new(),
        })
    }

    pub fn replay(&self) -> Result<()> {
        self.stream
            .with_current_device(|| unsafe {
                ffi::check_cuda(ffi::cudaGraphLaunch(self.exec, self.stream.handle()))
            })
            .map_err(Error::Cuda)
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
    let projection_norm_joins = take_projection_norm_joins();
    if end_status.is_err() {
        clear_capture_error();
    }
    end_status?;
    match instantiate(graph) {
        Ok(exec) => Ok(CapturedGraph {
            exec, graph, stream: ctx.shared_stream(), _resources: retained, projection_norm_joins,
        }),
        Err(error) => {
            unsafe { let _ = ffi::cudaGraphDestroy(graph); }
            Err(error)
        }
    }
}

fn instantiate(graph: ffi::cudaGraph_t) -> std::result::Result<ffi::cudaGraphExec_t, String> {
    let mut exec = std::ptr::null_mut();
    unsafe {
        ffi::check_cuda(ffi::cudaGraphInstantiate(
            &mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0,
        ))?;
    }
    Ok(exec)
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
    let _ = take_projection_norm_joins();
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
