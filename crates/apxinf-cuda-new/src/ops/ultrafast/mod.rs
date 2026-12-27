// SPDX-License-Identifier: Apache-2.0
//! Fixed SM89 kernels with a shared, generated argument contract. All device
//! storage belongs to the caller. There is no model scheduling or JIT here.

pub(crate) mod contracts;
mod execution;

use apxinf_core::{Error, Result};
pub use execution::Library;

use crate::ffi::abi::ultrafast as abi;
use crate::CudaBuffer;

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
    implementation: u64,
    /// Maximum bytes of stream-ordered scratch needed by this signature.
    pub workspace: usize,
    pub op: Op,
    pub rows: usize,
    pub args: &'static [Binding],
}

include!(concat!(env!("OUT_DIR"), "/ultrafast.rs"));
impl Spec {
    pub const VERSION: u32 = abi::SPEC_VERSION;
    pub const IMPLEMENTATION_VERSION: u32 = abi::IMPLEMENTATION_VERSION;
    pub const BUILD_ID: [u64; 2] = abi::BUILD_ID;

    /// Stable across catalog reordering. Rows select the fixed configuration.
    pub fn implementation_id(&self) -> u64 {
        self.implementation
    }

    fn native(&self) -> abi::Spec {
        abi::Spec {
            spec_version: Self::VERSION,
            size: std::mem::size_of::<abi::Spec>() as u32,
            rows: self.rows as u32,
            implementation_version: Self::IMPLEMENTATION_VERSION,
            implementation: self.implementation,
            build_id: Self::BUILD_ID,
        }
    }
}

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

/// The spec is static, and the views live through the enqueue. Only the
/// catalog can construct a spec, including its checked per-operand extents.
pub struct Args<'a> {
    pub spec: &'static Spec,
    pub arrays: &'a [&'a Array],
}

#[cfg(test)]
mod tests;
