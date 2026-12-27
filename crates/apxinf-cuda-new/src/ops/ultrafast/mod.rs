// SPDX-License-Identifier: Apache-2.0
//! Fixed SM89 kernels with a shared, generated argument contract. All device
//! storage belongs to the caller. There is no model scheduling or JIT here.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Error, Result};

use crate::ffi::abi::{status, ultrafast as abi};
use crate::{workspace, CudaBuffer, CudaContext, CudaStream};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    U8,
    I8,
    I32,
    I64,
    F32,
    F64,
    Bf16,
    E4M3,
}

impl Element {
    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::E4M3 => 1,
            Self::Bf16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub name: &'static str,
    pub element: Element,
    pub shape: &'static [usize],
    pub stride: usize,
    pub access: Access,
}

#[derive(Debug)]
pub struct Spec {
    id: u32,
    pub op: Op,
    pub rows: usize,
    pub args: &'static [Binding],
}

include!(concat!(env!("OUT_DIR"), "/ultrafast.rs"));
const IMAGE_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ultrafast.bin"));
#[repr(align(16))]
struct Image([u8; IMAGE_BYTES.len()]);
static IMAGE: Image = Image(*include_bytes!(concat!(env!("OUT_DIR"), "/ultrafast.bin")));

impl Op {
    /// Rows selects an exact specialization. Fixed-shape ops take zero.
    pub fn spec(self, rows: usize) -> Result<&'static Spec> {
        resolve(self, rows)
            .ok_or_else(|| Error::Other(format!("unsupported UltraFast shape {self:?}({rows})")))
    }
}

/// A dense tensor or row-strided matrix. Strides count elements, not bytes.
#[derive(Clone)]
pub struct Array {
    storage: CudaBuffer,
    element: Element,
    shape: Box<[usize]>,
    stride: usize,
}

fn extent(element: Element, shape: &[usize], stride: usize) -> Result<usize> {
    let invalid = || {
        Error::Other(format!(
            "invalid UltraFast layout {element:?} {shape:?} stride {stride}"
        ))
    };
    let (&width, prefix) = shape.split_last().ok_or_else(invalid)?;
    if shape.contains(&0) || stride < width || (shape.len() != 2 && stride != width) {
        return Err(invalid());
    }
    let rows = prefix
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(invalid)?;
    (rows - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(width))
        .and_then(|n| n.checked_mul(element.bytes()))
        .ok_or_else(invalid)
}

impl Binding {
    pub fn bytes(&self) -> Result<usize> {
        extent(self.element, self.shape, self.stride)
    }

    pub fn bind(&self, storage: CudaBuffer) -> Result<Array> {
        Array::strided(storage, self.element, self.shape, self.stride)
    }
}

impl Array {
    pub fn dense(storage: CudaBuffer, element: Element, shape: &[usize]) -> Result<Self> {
        Self::strided(storage, element, shape, shape.last().copied().unwrap_or(0))
    }

    pub fn strided(
        storage: CudaBuffer,
        element: Element,
        shape: &[usize],
        stride: usize,
    ) -> Result<Self> {
        let bytes = extent(element, shape, stride)?;
        if storage.len() != bytes || !(storage.ptr() as usize).is_multiple_of(16) {
            return Err(Error::Other(format!(
                "UltraFast requires aligned {bytes} byte storage, got {} bytes",
                storage.len()
            )));
        }
        Ok(Self {
            storage,
            element,
            shape: shape.into(),
            stride,
        })
    }

    /// Zero-copy slice of the underlying allocation. Offset and stride count elements.
    pub fn view(&self, offset: usize, shape: &[usize], stride: usize) -> Result<Self> {
        let start = offset
            .checked_mul(self.element.bytes())
            .ok_or_else(|| Error::Other("UltraFast view offset overflow".into()))?;
        let bytes = extent(self.element, shape, stride)?;
        let storage = self.storage.view(start, bytes).map_err(Error::Cuda)?;
        Self::strided(storage, self.element, shape, stride)
    }

    pub fn storage(&self) -> &CudaBuffer {
        &self.storage
    }
    pub fn element(&self) -> Element {
        self.element
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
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
    plans: RefCell<HashMap<u32, Rc<Execution>>>,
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
        let scratch = CudaBuffer::alloc(8_519_680, ctx.device_id()).map_err(Error::Cuda)?;
        Ok(Self {
            stream: ctx.shared_stream(),
            scratch,
            plans: RefCell::new(HashMap::new()),
        })
    }

    fn plan(&self, spec: &'static Spec) -> Result<Rc<Execution>> {
        if let Some(plan) = self.plans.borrow().get(&spec.id) {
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
                spec.id,
                IMAGE.0.as_ptr(),
                IMAGE.0.len(),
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
        self.plans.borrow_mut().insert(spec.id, plan.clone());
        Ok(plan)
    }

    /// Launch in the binding order of Op::spec. Only explicit ReadWrite
    /// arguments may be modified in place. Overlapping read-only views are legal.
    pub fn launch(&self, op: Op, rows: usize, args: &[&Array]) -> Result<()> {
        let spec = op.spec(rows)?;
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
        if workspace::is_measurement() {
            return Ok(());
        }
        workspace::validate_capture_target(self.stream.device(), self.stream.handle() as usize)?;
        self.stream.set_current_device().map_err(Error::Cuda)?;
        let plan = self.plan(spec)?;
        workspace::use_execution(&plan)?;
        workspace::retain_buffer(&self.scratch);
        // The graph owns the allocation. Its temporary leases must still
        // expire at the same operator boundaries as the sizing traversal.
        for a in args {
            workspace::retain_buffer(&a.storage.retained_for_execution());
        }
        // SAFETY: the catalog establishes extent, layout, order and alignment.
        // The driver consumes the pointer array synchronously. Device buffers
        // and the module are pinned by the enclosing capture, if any.
        unsafe {
            status::check(abi::apxinf_ultrafast_launch(
                plan.raw.as_ptr(),
                pointers.as_ptr(),
                args.len(),
                self.scratch.ptr(),
                self.scratch.len(),
                self.stream.handle(),
            ))
        }
    }
}

#[cfg(test)]
mod tests;
