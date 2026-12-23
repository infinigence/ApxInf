//! Safe public CUDA Graph capture boundary.

use crate::context::CudaContext;
use crate::ffi;
use apxinf_core::{DType, Error, Result, Tensor};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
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

    /// Node count of the captured graph (read-only query; `nodes == NULL`
    /// returns just the count).
    pub fn node_count(&self) -> Result<usize> {
        self.stream
            .with_current_device(|| unsafe {
                let mut count: usize = 0;
                ffi::check_cuda(ffi::cudaGraphGetNodes(
                    self.graph,
                    std::ptr::null_mut(),
                    &mut count,
                ))?;
                Ok(count)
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

struct GraphOwner<'a> {
    ctx: &'a CudaContext,
    raw: ffi::cudaGraph_t,
}

impl Drop for GraphOwner<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.stream().with_current_device(|| unsafe {
                ffi::check_cuda(ffi::cudaGraphDestroy(self.raw))
            });
        }
    }
}

fn capture_into(
    ctx: &CudaContext,
    target: ffi::cudaGraph_t,
    operation: impl FnOnce() -> Result<()>,
) -> Result<Vec<Rc<dyn Any>>> {
    let stream = ctx.stream().handle();
    ctx.stream().set_current_device().map_err(Error::Cuda)?;
    ffi::check_cuda(unsafe { ffi::apxinf_graph_capture_into(stream, target) })
        .map_err(Error::Cuda)?;
    crate::workspace::begin_capture_retention(ctx.device_id(), stream as usize);
    let result = catch_unwind(AssertUnwindSafe(operation));
    let mut captured = std::ptr::null_mut();
    let end_status = ctx
        .stream()
        .set_current_device()
        .and_then(|_| unsafe { ffi::check_cuda(ffi::cudaStreamEndCapture(stream, &mut captured)) });
    let resources = crate::workspace::end_capture_retention();
    // Conditional bodies keep their captured order. Do not leak segment join
    // markers into a later standalone capture on this thread.
    let _ = take_projection_norm_joins();
    if end_status.is_err() {
        clear_capture_error();
    }
    match result {
        Ok(result) => result?,
        Err(payload) => resume_unwind(payload),
    }
    end_status.map_err(Error::Cuda)?;
    if captured != target {
        return Err(Error::Other(
            "CUDA Graph capture returned an unexpected graph".into(),
        ));
    }
    Ok(resources)
}

/// Capture `prefix`, then run at most one branch selected by a device I32 scalar.
/// Values outside `[first, first + branches.len())` run no branch. All work uses
/// the context stream. Branches must be prepared before calling this function.
/// Requires a CUDA 13 toolkit and runtime.
pub fn capture_switch(
    ctx: &CudaContext,
    selector: &Tensor,
    first: i32,
    prefix: impl FnOnce() -> Result<()>,
    branches: &mut [impl FnMut() -> Result<()>],
) -> Result<CapturedGraph> {
    capture_switch_bodies(ctx, selector, first, prefix, branches.len(), |i, body| {
        capture_into(ctx, body, &mut branches[i])
    })
}

/// Prepare and capture each mutually exclusive branch into the same arena.
/// One traversal must not consume another branch's arena contents. Inputs and
/// outputs that survive the traversal must live outside the session arena.
/// The session is private to this call; replay uses only captured resources.
pub fn capture_switch_with_workspace(
    ctx: &CudaContext,
    selector: &Tensor,
    first: i32,
    prefix: impl FnOnce() -> Result<()>,
    branches: &mut [impl FnMut() -> Result<()>],
    workspace_bytes: usize,
) -> Result<CapturedGraph> {
    if crate::workspace::is_capturing() || crate::workspace::has_active_session() {
        return Err(Error::Other(
            "cannot prepare CUDA Graph switch inside capture or execution session".into(),
        ));
    }
    let session = crate::ExecutionSession::with_capacity_pinning_prepared_buffers(
        workspace_bytes,
        ctx.device_id(),
    )?;
    capture_switch_bodies(ctx, selector, first, prefix, branches.len(), |i, body| {
        let operation = &mut branches[i];
        session.prepare(&mut *operation)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        capture_into(ctx, body, || session.run(operation))
    })
}

/// Capture a prefix, followed by a loop controlled by a device I32 scalar.
/// The prefix initializes the predicate; the body must eventually clear it.
/// Prepare both traversals before capture. Requires CUDA 13.
pub fn capture_while(
    ctx: &CudaContext,
    predicate: &Tensor,
    prefix: impl FnOnce() -> Result<()>,
    body: impl FnOnce() -> Result<()>,
) -> Result<CapturedGraph> {
    if crate::workspace::is_capturing() {
        return Err(Error::Other(
            "nested CUDA Graph capture is not supported".into(),
        ));
    }
    ctx.stream().set_current_device().map_err(Error::Cuda)?;
    let mut root = GraphOwner {
        ctx,
        raw: std::ptr::null_mut(),
    };
    ffi::check_cuda(unsafe { ffi::cudaGraphCreate(&mut root.raw, 0) }).map_err(Error::Cuda)?;
    let resources = append_while(ctx, root.raw, predicate, prefix, body)?;
    instantiate_root(root, resources)
}

fn append_while(
    ctx: &CudaContext,
    root: ffi::cudaGraph_t,
    predicate: &Tensor,
    prefix: impl FnOnce() -> Result<()>,
    body: impl FnOnce() -> Result<()>,
) -> Result<Vec<Rc<dyn Any>>> {
    if predicate.dtype() != DType::I32 || predicate.shape().dims() != [1] {
        return Err(Error::Other(
            "CUDA Graph loop predicate must be I32 [1]".into(),
        ));
    }
    let predicate = crate::CudaBuffer::from_tensor(predicate).map_err(Error::Cuda)?;
    if predicate.device() != ctx.device_id() || predicate.address().ptr() as usize % 4 != 0 {
        return Err(Error::Other(
            "invalid CUDA Graph loop predicate device or alignment".into(),
        ));
    }
    let mut handle = 0;
    ffi::check_cuda(unsafe { ffi::apxinf_graph_switch_handle(root, &mut handle) })
        .map_err(Error::Cuda)?;
    let test = || {
        crate::workspace::retain_buffer(&predicate);
        ffi::check_cuda(unsafe {
            ffi::apxinf_graph_while_test(ctx.stream().handle(), handle, predicate.ptr().cast())
        })
        .map_err(Error::Cuda)
    };
    let mut resources = capture_into(ctx, root, || {
        prefix()?;
        test()
    })?;
    let mut graph_body = std::ptr::null_mut();
    ffi::check_cuda(unsafe { ffi::apxinf_graph_while_add(root, handle, &mut graph_body) })
        .map_err(Error::Cuda)?;
    resources.extend(capture_into(ctx, graph_body, || {
        body()?;
        test()
    })?);
    Ok(resources)
}

/// Append serial switches to one graph, sharing a workspace across their bodies.
/// Each switch has its own first selector value. Selectors above its range
/// choose its last body; selectors below the range skip that switch.
pub fn capture_clamped_switches_with_workspace<F: FnMut() -> Result<()>>(
    ctx: &CudaContext,
    selector: &Tensor,
    prefix: impl FnOnce() -> Result<()>,
    switches: &mut [(i32, Vec<F>)],
    workspace_bytes: usize,
) -> Result<CapturedGraph> {
    capture_clamped_switches(ctx, selector, switches, workspace_bytes, |root| {
        capture_into(ctx, root, prefix)
    })
}

/// Capture a device-controlled loop before the serial tail switches, with one
/// graph executable. The loop prefix and body must be prepared by the caller.
pub fn capture_while_with_clamped_switches<F: FnMut() -> Result<()>>(
    ctx: &CudaContext,
    predicate: &Tensor,
    prefix: impl FnOnce() -> Result<()>,
    body: impl FnOnce() -> Result<()>,
    selector: &Tensor,
    switches: &mut [(i32, Vec<F>)],
    workspace_bytes: usize,
) -> Result<CapturedGraph> {
    capture_clamped_switches(ctx, selector, switches, workspace_bytes, |root| {
        append_while(ctx, root, predicate, prefix, body)
    })
}

fn capture_clamped_switches<F: FnMut() -> Result<()>>(
    ctx: &CudaContext,
    selector: &Tensor,
    switches: &mut [(i32, Vec<F>)],
    workspace_bytes: usize,
    capture_prefix: impl FnOnce(ffi::cudaGraph_t) -> Result<Vec<Rc<dyn Any>>>,
) -> Result<CapturedGraph> {
    if crate::workspace::is_capturing() || crate::workspace::has_active_session() {
        return Err(Error::Other(
            "cannot prepare serial CUDA Graph switches inside capture or session".into(),
        ));
    }
    if selector.dtype() != DType::I32 || selector.shape().dims() != [1] {
        return Err(Error::Other(
            "CUDA Graph switch selector must be I32 [1]".into(),
        ));
    }
    let selector = crate::CudaBuffer::from_tensor(selector).map_err(Error::Cuda)?;
    if selector.device() != ctx.device_id() || selector.address().ptr() as usize % 4 != 0 {
        return Err(Error::Other(
            "invalid CUDA Graph switch selector device or alignment".into(),
        ));
    }
    if switches.is_empty() {
        return Err(Error::Other("no CUDA Graph switches to capture".into()));
    }
    let session = crate::ExecutionSession::for_serial_switches(workspace_bytes, ctx.device_id())?;
    ctx.stream().set_current_device().map_err(Error::Cuda)?;
    let mut root = GraphOwner {
        ctx,
        raw: std::ptr::null_mut(),
    };
    ffi::check_cuda(unsafe { ffi::cudaGraphCreate(&mut root.raw, 0) }).map_err(Error::Cuda)?;
    let mut resources = capture_prefix(root.raw)?;
    let summarize = std::env::var_os("APXINF_CUDA_GRAPH_MEMORY_SUMMARY").is_some();
    let report_memory = |first, branch, phase| match ctx.memory_info() {
        Ok((free, total)) => eprintln!(
            "[cuda-graph-memory] first={first} branch={branch} phase={phase} free_bytes={free} total_bytes={total}"
        ),
        Err(error) => eprintln!(
            "[cuda-graph-memory] first={first} branch={branch} phase={phase} error={error}"
        ),
    };
    for (first, branches) in switches {
        let count = u32::try_from(branches.len())
            .map_err(|_| Error::Other("CUDA Graph switch has too many branches".into()))?;
        let last = i32::try_from(i64::from(*first) + i64::from(count) - 1)
            .ok()
            .filter(|_| count != 0)
            .ok_or_else(|| Error::Other("invalid CUDA Graph switch range".into()))?;
        append_switch(
            ctx,
            root.raw,
            &selector,
            *first,
            last,
            count,
            &mut |i, body| {
                if summarize {
                    report_memory(*first, i, "before_prepare");
                }
                session.prepare(&mut branches[i])?;
                ctx.synchronize().map_err(Error::Cuda)?;
                if summarize {
                    report_memory(*first, i, "after_prepare");
                }
                let captured = capture_into(ctx, body, || session.run(&mut branches[i]));
                if summarize {
                    report_memory(*first, i, "after_capture");
                }
                captured
            },
            &mut resources,
        )?;
    }
    instantiate_root(root, resources)
}

fn capture_switch_bodies(
    ctx: &CudaContext,
    selector: &Tensor,
    first: i32,
    prefix: impl FnOnce() -> Result<()>,
    branch_count: usize,
    mut capture_branch: impl FnMut(usize, ffi::cudaGraph_t) -> Result<Vec<Rc<dyn Any>>>,
) -> Result<CapturedGraph> {
    if crate::workspace::is_capturing() {
        return Err(Error::Other(
            "nested CUDA Graph capture is not supported".into(),
        ));
    }
    if selector.dtype() != DType::I32 || selector.shape().dims() != [1] {
        return Err(Error::Other(
            "CUDA Graph switch selector must be I32 [1]".into(),
        ));
    }
    let count = u32::try_from(branch_count)
        .map_err(|_| Error::Other("CUDA Graph switch has too many branches".into()))?;
    if count == 0 || i64::from(first) + i64::from(count) - 1 > i64::from(i32::MAX) {
        return Err(Error::Other("invalid CUDA Graph switch range".into()));
    }
    let selector = crate::CudaBuffer::from_tensor(selector).map_err(Error::Cuda)?;
    if selector.device() != ctx.device_id() || selector.address().ptr() as usize % 4 != 0 {
        return Err(Error::Other(
            "invalid CUDA Graph switch selector device or alignment".into(),
        ));
    }
    ctx.stream().set_current_device().map_err(Error::Cuda)?;
    let mut root = GraphOwner {
        ctx,
        raw: std::ptr::null_mut(),
    };
    ffi::check_cuda(unsafe { ffi::cudaGraphCreate(&mut root.raw, 0) }).map_err(Error::Cuda)?;
    let mut resources = capture_into(ctx, root.raw, prefix)?;
    append_switch(
        ctx,
        root.raw,
        &selector,
        first,
        i32::MAX,
        count,
        &mut capture_branch,
        &mut resources,
    )?;
    instantiate_root(root, resources)
}

fn append_switch(
    ctx: &CudaContext,
    root: ffi::cudaGraph_t,
    selector: &crate::CudaBuffer,
    first: i32,
    last: i32,
    count: u32,
    capture_branch: &mut impl FnMut(usize, ffi::cudaGraph_t) -> Result<Vec<Rc<dyn Any>>>,
    resources: &mut Vec<Rc<dyn Any>>,
) -> Result<()> {
    let mut handle = 0;
    ffi::check_cuda(unsafe { ffi::apxinf_graph_switch_handle(root, &mut handle) })
        .map_err(Error::Cuda)?;
    resources.extend(capture_into(ctx, root, || {
        crate::workspace::retain_buffer(selector);
        ffi::check_cuda(unsafe {
            ffi::apxinf_graph_switch_select(
                ctx.stream().handle(),
                handle,
                selector.ptr().cast(),
                first,
                last,
            )
        })
        .map_err(Error::Cuda)
    })?);
    let mut bodies = vec![std::ptr::null_mut(); count as usize];
    ffi::check_cuda(unsafe {
        ffi::apxinf_graph_switch_add(root, handle, count, bodies.as_mut_ptr())
    })
    .map_err(Error::Cuda)?;
    for (i, body) in bodies.into_iter().enumerate() {
        resources.extend(capture_branch(i, body).map_err(|e| {
            Error::Other(format!(
                "prepare or capture CUDA Graph switch branch {i}: {e}"
            ))
        })?);
    }
    Ok(())
}

fn instantiate_root(
    mut root: GraphOwner<'_>,
    resources: Vec<Rc<dyn Any>>,
) -> Result<CapturedGraph> {
    let mut exec = std::ptr::null_mut();
    ffi::check_cuda(unsafe {
        ffi::cudaGraphInstantiate(
            &mut exec,
            root.raw,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    })
    .map_err(Error::Cuda)?;
    Ok(CapturedGraph {
        exec,
        graph: std::mem::replace(&mut root.raw, std::ptr::null_mut()),
        stream: root.ctx.shared_stream(),
        _resources: resources,
        projection_norm_joins: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA 13 and a GPU"]
    fn captured_while_resets_predicate_across_replays() -> Result<()> {
        use crate::transfers::{copy_cpu_to_cuda_on, copy_cuda_to_cuda, to_cpu, to_cuda_on};
        let _lock = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
        let scalar = |value| Tensor::from_i32(vec![1], &[value]);
        let init = |value| to_cuda_on(&ctx, &scalar(value)?);
        let input = init(0)?;
        let predicate = init(0)?;
        let output = init(0)?;
        let next = init(0)?;
        let one = init(1)?;
        let zero = init(0)?;
        let sentinel = init(-1)?;
        let prefix = || {
            copy_cuda_to_cuda(&ctx, &input, &predicate)?;
            copy_cuda_to_cuda(&ctx, &sentinel, &output)?;
            copy_cuda_to_cuda(&ctx, &one, &next)
        };
        let body = || {
            copy_cuda_to_cuda(&ctx, &next, &output)?;
            copy_cuda_to_cuda(&ctx, &next, &predicate)?;
            copy_cuda_to_cuda(&ctx, &zero, &next)
        };
        let tail_output = init(0)?;
        let tail = || copy_cuda_to_cuda(&ctx, &one, &tail_output);
        let mut switches = [(0, vec![tail])];
        let standalone = capture_while(&ctx, &predicate, prefix, body)?;
        let composed = capture_while_with_clamped_switches(
            &ctx,
            &predicate,
            || {
                copy_cuda_to_cuda(&ctx, &zero, &tail_output)?;
                prefix()
            },
            body,
            &output,
            &mut switches,
            4096,
        )?;
        for graph in [&standalone, &composed] {
            for (value, expected) in [(0, -1), (1, 0), (0, -1), (1, 0)] {
                copy_cpu_to_cuda_on(&ctx, &scalar(value)?, &input)?;
                graph.replay()?;
                ctx.synchronize().map_err(Error::Cuda)?;
                assert_eq!(to_cpu(&output)?.as_i32()?, &[expected]);
                if std::ptr::eq(graph, &composed) {
                    assert_eq!(to_cpu(&tail_output)?.as_i32()?, &[value]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn captured_d2d_copy_keeps_both_buffers_alive() -> Result<()> {
        use crate::transfers::{copy_cuda_to_cuda, to_cpu, to_cuda_on};
        let _lock = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
        let device_tensor = |value| to_cuda_on(&ctx, &Tensor::from_i32(vec![1], &[value])?);
        let source = device_tensor(17)?;
        let intermediate = device_tensor(0)?;
        let output = device_tensor(0)?;
        let graph = capture(&ctx, || {
            copy_cuda_to_cuda(&ctx, &source, &intermediate)?;
            copy_cuda_to_cuda(&ctx, &intermediate, &output)
        })?;
        drop(source);
        drop(intermediate);
        assert_eq!(graph._resources.len(), 3);
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        assert_eq!(to_cpu(&output)?.as_i32()?, &[17]);
        Ok(())
    }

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
