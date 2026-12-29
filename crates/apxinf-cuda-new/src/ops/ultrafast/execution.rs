// SPDX-License-Identifier: Apache-2.0
//! Normalize fixed signatures, prepare once per stream and enqueue with fresh bindings.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Error, Result};

use crate::ffi::abi::{status, ultrafast as abi};
use crate::{workspace, CudaBuffer, CudaContext, CudaStream};

use super::{Access, Args, Array, Op, Spec, SPECS};

const IMAGE_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ultrafast.bin"));
#[repr(align(16))]
struct Image([u8; IMAGE_BYTES.len()]);
static IMAGE: Image = Image(*include_bytes!(concat!(env!("OUT_DIR"), "/ultrafast.bin")));

struct Bindings<'a> {
    spec: &'static Spec,
    args: &'a [&'a Array],
    pointers: [*mut c_void; 10],
}

struct Execution {
    raw: NonNull<c_void>,
    stream: Arc<CudaStream>,
}

impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.with_current_device(|| {
            // SAFETY: the last owner releases this handle on the original device.
            unsafe { abi::apxinf_ultrafast_destroy(self.raw.as_ptr()) };
            Ok(())
        });
    }
}

/// Per-stream cache of pointer-independent kernels. Graphs retain the modules
/// and registered buffers, even if this cache is dropped before replay.
pub struct Library {
    stream: Arc<CudaStream>,
    scratch: CudaBuffer,
    plans: RefCell<HashMap<(Op, usize), Rc<Execution>>>,
}

impl Library {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        if ctx.caps().sm != 89 {
            return Err(Error::Other(format!(
                "UltraFast requires SM89, found SM{}",
                ctx.caps().sm
            )));
        }
        // One stream-ordered cuBLASLt scratch allocation, shared by all shapes.
        if workspace::is_measurement() || workspace::is_capturing() {
            return Err(Error::Other(
                "create the UltraFast library outside preparation and capture".into(),
            ));
        }
        let capacity = SPECS.iter().map(|s| s.workspace).max().unwrap_or_default();
        let scratch = CudaBuffer::alloc(capacity, ctx.device_id()).map_err(Error::Cuda)?;
        Ok(Self {
            stream: ctx.shared_stream(),
            scratch,
            plans: RefCell::new(HashMap::new()),
        })
    }

    fn plan(&self, spec: &'static Spec) -> Result<Rc<Execution>> {
        let key = (spec.op, spec.rows);
        if let Some(plan) = self.plans.borrow().get(&key) {
            return Ok(plan.clone());
        }
        if !workspace::may_prepare_native_resources() {
            return Err(Error::Other(format!(
                "prepare {:?} before CUDA Graph capture",
                spec.op
            )));
        }
        let mut raw = ptr::null_mut();
        // SAFETY: id and statically linked image come from the same build.
        unsafe {
            status::check(abi::apxinf_ultrafast_prepare(
                &spec.native(),
                self.scratch.len() as u64,
                IMAGE.0.as_ptr(),
                IMAGE.0.len() as u64,
                self.stream.handle(),
                &mut raw,
            ))?;
        }
        let raw =
            NonNull::new(raw).ok_or_else(|| Error::Cuda("null UltraFast execution".into()))?;
        let plan = Rc::new(Execution {
            raw,
            stream: self.stream.clone(),
        });
        self.plans.borrow_mut().insert(key, plan.clone());
        Ok(plan)
    }

    /// Launch in the binding order of Op::spec. Only explicit ReadWrite
    /// arguments may be modified in place. Overlapping read-only views are legal.
    pub fn launch(&self, op: Op, rows: usize, args: &[&Array]) -> Result<()> {
        self.execute(Args {
            spec: op.spec(rows)?,
            arrays: args,
        })
    }

    /// Enqueue an already resolved signature. The measurement traversal checks
    /// all bindings without preparing native resources or touching the GPU.
    pub fn execute(&self, args: Args<'_>) -> Result<()> {
        let bindings = self.normalize(args)?;
        if workspace::is_measurement() {
            return Ok(());
        }
        self.enqueue(bindings)
    }

    fn normalize<'a>(&self, call: Args<'a>) -> Result<Bindings<'a>> {
        let Args { spec, arrays: args } = call;
        let op = spec.op;
        if args.len() != spec.args.len() {
            return Err(Error::Other(format!(
                "{op:?} requires {} bindings",
                spec.args.len()
            )));
        }
        let mut pointers = [ptr::null_mut(); 10];
        for (i, (a, b)) in args.iter().zip(spec.args).enumerate() {
            if a.element != b.element
                || a.shape() != b.shape
                || a.stride != b.stride
                || a.storage.device() != self.stream.device()
            {
                return Err(Error::Other(format!(
                    "{op:?} binding {} requires {:?} {:?} stride {} on CUDA{}, got {:?} {:?} stride {} on CUDA{}",
                    b.name, b.element, b.shape, b.stride, self.stream.device(), a.element, a.shape(), a.stride, a.storage.device()
                )));
            }
            let start = a.storage.ptr() as usize;
            for (j, other) in args[..i].iter().enumerate() {
                if b.access == Access::Read && spec.args[j].access == Access::Read {
                    continue;
                }
                let p = other.storage.ptr() as usize;
                if start < p.saturating_add(other.storage.len())
                    && p < start.saturating_add(a.storage.len())
                {
                    return Err(Error::Other(format!(
                        "{op:?} writable overlap between {} and {}",
                        b.name, spec.args[j].name
                    )));
                }
            }
            pointers[i] = a.storage.ptr();
        }
        Ok(Bindings {
            spec,
            args,
            pointers,
        })
    }

    fn enqueue(&self, bindings: Bindings<'_>) -> Result<()> {
        let Bindings {
            spec,
            args,
            pointers,
        } = bindings;
        workspace::validate_capture_target(self.stream.device(), self.stream.handle() as usize)?;
        self.stream.set_current_device().map_err(Error::Cuda)?;
        let plan = self.plan(spec)?;
        workspace::use_execution(&plan)?;
        if spec.workspace != 0 {
            workspace::retain_buffer(&self.scratch);
        }
        // The graph owns the allocation. Its temporary leases must still
        // expire at the same operator boundaries as the sizing traversal.
        for a in args {
            workspace::retain_buffer(&a.storage.retained_for_execution());
        }
        // SAFETY: the catalog establishes extent, layout, order and alignment.
        // The driver consumes the pointer array synchronously. Device buffers
        // and the module are pinned by the enclosing capture, if any.
        unsafe {
            status::check(abi::apxinf_ultrafast_enqueue(
                plan.raw.as_ptr(),
                pointers.as_ptr(),
                args.len() as u32,
                self.scratch.ptr(),
                self.scratch.len() as u64,
                self.stream.handle(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Rejected requests must not create partially initialized native state.
    // All of these checks precede the first CUDA API call.
    fn rejected(spec: abi::Spec, limit: u64, size: u64) {
        let mut handle = ptr::dangling_mut::<c_void>();
        // SAFETY: the spec and output are live, and size never exceeds IMAGE.
        // The invalid contract must be rejected before accessing a stream.
        let result = unsafe {
            abi::apxinf_ultrafast_prepare(
                &spec,
                limit,
                IMAGE.0.as_ptr(),
                size,
                ptr::null_mut(),
                &mut handle,
            )
        };
        assert_ne!(result, 0);
        assert!(handle.is_null());
    }

    #[test]
    fn incompatible_abi_or_resources_are_rejected() {
        let s = Op::VisionDown.spec(0).unwrap();
        let correct = s.native();
        let cap = s.workspace as u64;
        let size = IMAGE.0.len() as u64;
        assert_eq!(cap, 1 << 20);
        let mutations: [fn(&mut abi::Spec); 7] = [
            |x: &mut abi::Spec| x.spec_version += 1,
            |x: &mut abi::Spec| x.size -= 1,
            |x: &mut abi::Spec| x.implementation_version += 1,
            |x: &mut abi::Spec| x.build_id[0] ^= 1,
            |x: &mut abi::Spec| x.build_id[1] ^= 1,
            |x: &mut abi::Spec| x.implementation = 0,
            |x: &mut abi::Spec| x.rows = u32::MAX,
        ];
        for alter in mutations {
            let mut bad = correct;
            alter(&mut bad);
            rejected(bad, cap, size);
        }
        rejected(correct, cap - 1, size);
        rejected(correct, cap, size - 1);
    }
}
