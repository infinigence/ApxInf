pub(crate) mod file_rows;

use crate::{ffi, MetalDeviceCaps};
use apxinf_core::{Error, Result};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::{c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::NonNull,
    rc::Rc,
    time::{Duration, Instant},
};

fn error(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}
fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(error(
            unsafe { CStr::from_ptr(ffi::apx_mlx_error()) }
                .to_string_lossy()
                .into_owned(),
        ))
    }
}
fn dims(shape: &[usize]) -> Result<Vec<i32>> {
    shape
        .iter()
        .map(|&x| i32::try_from(x).map_err(|_| error("MLX shape exceeds i32")))
        .collect()
}

fn normalize_axis(axis: i32, rank: usize) -> Result<usize> {
    let rank = i32::try_from(rank).map_err(|_| error("MLX rank exceeds i32"))?;
    let normalized = if axis < 0 { axis + rank } else { axis };
    if normalized < 0 || normalized >= rank {
        return Err(error("axis is outside the array rank"));
    }
    Ok(normalized as usize)
}

/// Process-wide MLX allocator observations, in bytes. This is not per stream,
/// model, Rust ownership graph, or system resident memory. Cached buffers are
/// separate from active allocations. Synchronize before lifecycle comparisons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub active_bytes: usize,
    pub cache_bytes: usize,
    pub peak_bytes: usize,
}
pub fn memory_stats() -> Result<MemoryStats> {
    let mut stats = MemoryStats::default();
    check(unsafe {
        ffi::apx_mlx_memory_stats(
            &mut stats.active_bytes,
            &mut stats.cache_bytes,
            &mut stats.peak_bytes,
        )
    })?;
    Ok(stats)
}
pub fn runtime_version() -> &'static str {
    unsafe { CStr::from_ptr(ffi::apx_mlx_version()) }
        .to_str()
        .unwrap_or("")
}
pub fn loaded_library_path() -> Result<std::path::PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut path = std::ptr::null();
    check(unsafe { ffi::apx_mlx_loaded_library_path(&mut path) })?;
    if path.is_null() {
        return Err(error("Loaded MLX library path is absent"));
    }
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    Ok(std::ffi::OsStr::from_bytes(bytes).into())
}
/// Reset the process-wide peak allocator observation. Use an isolated process
/// for qualification; another model in this process shares the observation.
pub fn reset_peak_memory() -> Result<()> {
    check(unsafe { ffi::apx_mlx_reset_peak_memory() })
}
/// Cap the process-wide MLX allocator cache at `limit` bytes; returns the previous limit.
pub fn set_cache_limit(limit: usize) -> Result<usize> {
    let mut previous = 0;
    check(unsafe { ffi::apx_mlx_set_cache_limit(limit, &mut previous) })?;
    Ok(previous)
}
/// Release cached allocator buffers process-wide. Active arrays remain valid.
/// Synchronize first when measuring release, and use an isolated test process.
pub fn clear_cache() -> Result<()> {
    check(unsafe { ffi::apx_mlx_clear_cache() })
}

/// Set the process-wide MLX allocation guideline and return the previous value.
/// MLX can exceed this value for one operation. It is not a physical memory cap.
pub fn set_memory_limit(limit: usize) -> Result<usize> {
    let mut previous = 0;
    check(unsafe { ffi::apx_mlx_set_memory_limit(limit, &mut previous) })?;
    Ok(previous)
}
fn count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d).ok_or_else(|| error("MLX shape overflow"))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum MlxDType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
    U32 = 4,
    Bool = 5,
    U8 = 6,
}
impl MlxDType {
    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::Bool | Self::U8 => 1,
            _ => 4,
        }
    }
    fn from_code(code: i32) -> Result<Self> {
        match code {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::BF16),
            3 => Ok(Self::I32),
            4 => Ok(Self::U32),
            5 => Ok(Self::Bool),
            6 => Ok(Self::U8),
            _ => Err(error("invalid native dtype")),
        }
    }
}

/// Quantization format supported by MLX 0.32.4 quantized matrix ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum QuantMode {
    Affine = 0,
    Nvfp4 = 1,
    Mxfp8 = 2,
}

fn metal_caps(index: i32) -> Result<MetalDeviceCaps> {
    let (mut name, mut architecture) = (std::ptr::null(), std::ptr::null());
    check(unsafe { ffi::apx_mlx_device_info(index, &mut name, &mut architecture) })?;
    // SAFETY: on success both point to NUL-terminated strings in MLX's
    // process-lifetime device information map.
    let text = |p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    Ok(MetalDeviceCaps::new(text(name), text(architecture)))
}

/// Cache limit that every Metal stream construction applies, unless the
/// caller has already chosen one with [`set_cache_limit`]. MLX keeps freed
/// buffers for reuse and, by default, lets that cache grow to its memory
/// limit; each new input shape adds buffers that later shapes rarely reuse.
pub const DEFAULT_CACHE_LIMIT_BYTES: usize = 1 << 30;

#[derive(Clone)]
pub struct Stream(Rc<StreamInner>);
/// Cumulative observations for one logical execution stream and its clones.
/// Host byte counts cover successful explicit bridge uploads/downloads only;
/// they do not estimate driver transfers or MLX's internal allocations.
/// `eval_calls` counts attempted evaluation boundaries, including downloads.
/// Counters saturate instead of wrapping and never reset implicitly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamCounters {
    pub trace_callbacks: usize,
    pub uploads_bytes: usize,
    pub downloads_bytes: usize,
    pub eval_calls: usize,
}
struct StreamInner {
    raw: NonNull<c_void>,
    metal: Option<usize>,
    caps: Option<MetalDeviceCaps>,
    counters: Cell<StreamCounters>,
}
impl Drop for StreamInner {
    fn drop(&mut self) {
        unsafe { ffi::apx_mlx_stream_free(self.raw.as_ptr()) }
    }
}
impl Stream {
    /// CPU stream for semantic tests and explicit diagnostics only.
    pub fn cpu() -> Result<Self> {
        Self::create(false, 0)
    }
    pub fn metal(index: usize) -> Result<Self> {
        if index != 0 {
            return Err(Error::UnsupportedDevice(apxinf_core::Device::Metal(index)));
        }
        let stream = Self::create(true, index)?;
        check(unsafe { ffi::apx_mlx_default_cache_limit(DEFAULT_CACHE_LIMIT_BYTES) })?;
        Ok(stream)
    }
    fn create(gpu: bool, index: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        let index_i = i32::try_from(index).map_err(|_| error("device index exceeds i32"))?;
        check(unsafe { ffi::apx_mlx_stream_new(gpu as i32, index_i, &mut raw) })?;
        let mut inner = StreamInner {
            raw: NonNull::new(raw).ok_or_else(|| error("null MLX stream"))?,
            metal: gpu.then_some(index),
            caps: None,
            counters: Cell::new(StreamCounters::default()),
        };
        if gpu {
            inner.caps = Some(metal_caps(index_i)?);
        }
        Ok(Self(Rc::new(inner)))
    }
    pub fn metal_index(&self) -> Option<usize> {
        self.0.metal
    }
    /// Device facts of a Metal stream; `None` for a CPU stream.
    pub fn metal_caps(&self) -> Option<&MetalDeviceCaps> {
        self.0.caps.as_ref()
    }
    pub fn counters(&self) -> StreamCounters {
        self.0.counters.get()
    }
    fn record(&self, update: impl FnOnce(&mut StreamCounters)) {
        let mut counters = self.counters();
        update(&mut counters);
        self.0.counters.set(counters);
    }
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { ffi::apx_mlx_sync(self.raw()) })
    }
    pub fn eval(&self, arrays: &[Array]) -> Result<()> {
        let p = self.inputs(arrays.iter())?;
        self.record(|c| c.eval_calls = c.eval_calls.saturating_add(1));
        check(unsafe { ffi::apx_mlx_eval(self.raw(), p.as_ptr(), p.len()) })
    }
    /// Enqueues evaluation of `arrays` and returns without waiting, so host
    /// work (such as a Neural Engine prediction) overlaps the device. A later
    /// [`eval`](Self::eval), download or dependent evaluation waits for it.
    pub fn async_eval(&self, arrays: &[Array]) -> Result<()> {
        let p = self.inputs(arrays.iter())?;
        self.record(|c| c.eval_calls = c.eval_calls.saturating_add(1));
        check(unsafe { ffi::apx_mlx_async_eval(p.as_ptr(), p.len()) })
    }
    fn raw(&self) -> ffi::Handle {
        self.0.raw.as_ptr()
    }
    pub(crate) fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    fn inputs<'a>(&self, arrays: impl Iterator<Item = &'a Array>) -> Result<Vec<*const c_void>> {
        arrays
            .map(|a| {
                if self.same(a.stream()) {
                    Ok(a.raw() as *const c_void)
                } else {
                    Err(error("MLX operands belong to different execution streams"))
                }
            })
            .collect()
    }
    fn op(&self, op: i32, arrays: &[&Array], ints: &[i32], floats: &[f32]) -> Result<Array> {
        let p = self.inputs(arrays.iter().copied())?;
        let mut out = std::ptr::null_mut();
        check(unsafe {
            ffi::apx_mlx_op(
                self.raw(),
                op,
                p.as_ptr(),
                p.len(),
                ints.as_ptr(),
                ints.len(),
                floats.as_ptr(),
                floats.len(),
                &mut out,
            )
        })?;
        unsafe { Array::own(self.clone(), out) }
    }
}

/// Immutable lazy array, bound to one thread and retained execution stream.
/// Clone shares the native graph; every exposed operation is functional.
///
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<apxinf_mlx::Array>();
/// ```
#[derive(Clone)]
pub struct Array(Rc<ArrayInner>);
struct ArrayInner {
    raw: NonNull<c_void>,
    stream: Stream,
    shape: Vec<usize>,
    dtype: MlxDType,
}
impl Drop for ArrayInner {
    fn drop(&mut self) {
        unsafe { ffi::apx_mlx_array_free(self.raw.as_ptr()) }
    }
}
impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxArray")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .finish()
    }
}
impl Array {
    unsafe fn own(stream: Stream, raw: ffi::Handle) -> Result<Self> {
        let raw = NonNull::new(raw).ok_or_else(|| error("null MLX array"))?;
        let mut shape = [0i32; 32];
        let mut rank = 0;
        let mut dtype = 0;
        if let Err(e) = check(ffi::apx_mlx_array_info(
            raw.as_ptr(),
            shape.as_mut_ptr(),
            shape.len(),
            &mut rank,
            &mut dtype,
        )) {
            ffi::apx_mlx_array_free(raw.as_ptr());
            return Err(e);
        }
        let dt = match MlxDType::from_code(dtype) {
            Ok(v) => v,
            Err(e) => {
                ffi::apx_mlx_array_free(raw.as_ptr());
                return Err(e);
            }
        };
        Ok(Self(Rc::new(ArrayInner {
            raw,
            stream,
            shape: shape[..rank].iter().map(|&x| x as usize).collect(),
            dtype: dt,
        })))
    }
    unsafe fn copy_handle(stream: Stream, raw: *const c_void) -> Result<Self> {
        let mut owned = std::ptr::null_mut();
        check(ffi::apx_mlx_array_clone(raw, &mut owned))?;
        Self::own(stream, owned)
    }
    fn raw(&self) -> ffi::Handle {
        self.0.raw.as_ptr()
    }
    pub fn stream(&self) -> &Stream {
        &self.0.stream
    }
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn dtype(&self) -> MlxDType {
        self.0.dtype
    }
    pub fn numel(&self) -> usize {
        self.shape().iter().product()
    }
    pub fn from_bytes(
        stream: &Stream,
        shape: &[usize],
        dtype: MlxDType,
        bytes: &[u8],
    ) -> Result<Self> {
        let expected = count(shape)?
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| error("upload length overflow"))?;
        if expected != bytes.len() {
            return Err(error("upload length differs from shape/dtype"));
        }
        let d = dims(shape)?;
        let mut out = std::ptr::null_mut();
        check(unsafe {
            ffi::apx_mlx_array_new(
                stream.raw(),
                d.as_ptr(),
                d.len(),
                dtype as i32,
                bytes.as_ptr(),
                bytes.len(),
                &mut out,
            )
        })?;
        let array = unsafe { Self::own(stream.clone(), out) }?;
        stream.record(|c| c.uploads_bytes = c.uploads_bytes.saturating_add(bytes.len()));
        Ok(array)
    }
    pub fn from_f32(stream: &Stream, shape: &[usize], data: &[f32]) -> Result<Self> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_ne_bytes()).collect();
        Self::from_bytes(stream, shape, MlxDType::F32, &bytes)
    }
    pub fn from_i32(stream: &Stream, shape: &[usize], data: &[i32]) -> Result<Self> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_ne_bytes()).collect();
        Self::from_bytes(stream, shape, MlxDType::I32, &bytes)
    }
    pub fn from_u32(stream: &Stream, shape: &[usize], data: &[u32]) -> Result<Self> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_ne_bytes()).collect();
        Self::from_bytes(stream, shape, MlxDType::U32, &bytes)
    }
    pub fn from_u8(stream: &Stream, shape: &[usize], data: &[u8]) -> Result<Self> {
        Self::from_bytes(stream, shape, MlxDType::U8, data)
    }
    pub fn scalar(stream: &Stream, value: f32, dtype: MlxDType) -> Result<Self> {
        Self::from_f32(stream, &[], &[value])?.cast(dtype)
    }
    pub fn full(stream: &Stream, shape: &[usize], val: &Array, dtype: MlxDType) -> Result<Self> {
        count(shape)?
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| error("full array byte extent overflow"))?;
        let mut p = vec![dtype as i32];
        p.extend(dims(shape)?);
        stream.op(79, &[val], &p, &[])
    }
    pub fn zeros(stream: &Stream, shape: &[usize], dtype: MlxDType) -> Result<Self> {
        count(shape)?
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| error("zero array byte extent overflow"))?;
        let mut p = vec![dtype as i32];
        p.extend(dims(shape)?);
        stream.op(28, &[], &p, &[])
    }
    pub fn arange(
        stream: &Stream,
        start: f32,
        stop: f32,
        step: f32,
        dtype: MlxDType,
    ) -> Result<Self> {
        if !start.is_finite() || !stop.is_finite() || !step.is_finite() || step == 0.0 {
            return Err(error("invalid arange"));
        }
        stream.op(18, &[], &[dtype as i32], &[start, stop, step])
    }
    pub fn eval(&self) -> Result<()> {
        self.stream().eval(&[self.clone()])
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0; self.numel() * self.dtype().size_in_bytes()];
        self.stream()
            .record(|c| c.eval_calls = c.eval_calls.saturating_add(1));
        check(unsafe {
            ffi::apx_mlx_array_read(self.stream().raw(), self.raw(), out.as_mut_ptr(), out.len())
        })?;
        self.stream()
            .record(|c| c.downloads_bytes = c.downloads_bytes.saturating_add(out.len()));
        Ok(out)
    }
    /// Like [`to_bytes`](Self::to_bytes), but waits only for this array's
    /// computation, not for other work queued on its stream, and adds no
    /// operation: work submitted later with [`Stream::async_eval`] keeps
    /// running. The array must be row-contiguous (for example a kernel output).
    pub fn to_bytes_ready(&self) -> Result<Vec<u8>> {
        let mut out = vec![0; self.numel() * self.dtype().size_in_bytes()];
        self.stream()
            .record(|c| c.eval_calls = c.eval_calls.saturating_add(1));
        check(unsafe { ffi::apx_mlx_array_read_ready(self.raw(), out.as_mut_ptr(), out.len()) })?;
        self.stream()
            .record(|c| c.downloads_bytes = c.downloads_bytes.saturating_add(out.len()));
        Ok(out)
    }
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        Ok(self
            .cast(MlxDType::F32)?
            .to_bytes()?
            .chunks_exact(4)
            .map(|x| f32::from_ne_bytes(x.try_into().unwrap()))
            .collect())
    }
    pub fn to_u32_scalar(&self) -> Result<u32> {
        if self.numel() != 1 {
            return Err(error("scalar read requires one element"));
        }
        let bytes = self.cast(MlxDType::U32)?.to_bytes()?;
        Ok(u32::from_ne_bytes(bytes.try_into().unwrap()))
    }
    /// Fast scalar readback for an already-evaluated contiguous `U32` or `I32`
    /// scalar array without enqueueing an extra `cast + contiguous + sync`.
    pub fn to_u32_scalar_ready(&self) -> Result<u32> {
        if self.numel() != 1 {
            return Err(error("scalar read requires one element"));
        }
        if matches!(self.dtype(), MlxDType::U32 | MlxDType::I32) {
            let bytes = self.to_bytes_ready()?;
            Ok(u32::from_ne_bytes(bytes.try_into().unwrap()))
        } else {
            self.to_u32_scalar()
        }
    }
    pub fn cast(&self, dtype: MlxDType) -> Result<Self> {
        self.stream().op(0, &[self], &[dtype as i32], &[])
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        if count(shape)? != self.numel() {
            return Err(error(format!(
                "reshape changes element count: {:?} -> {:?}",
                self.shape(),
                shape
            )));
        }
        self.stream().op(1, &[self], &dims(shape)?, &[])
    }
    pub fn transpose(&self, axes: &[usize]) -> Result<Self> {
        if axes.len() != self.shape().len()
            || axes.iter().any(|&x| x >= axes.len())
            || (0..axes.len()).any(|x| axes.iter().filter(|&&v| v == x).count() != 1)
        {
            return Err(error("invalid permutation"));
        }
        self.stream().op(2, &[self], &dims(axes)?, &[])
    }
    pub fn contiguous(&self) -> Result<Self> {
        self.stream().op(3, &[self], &[], &[])
    }
    pub fn copy(&self) -> Result<Self> {
        self.stream().op(33, &[self], &[], &[])
    }
    pub fn slice(&self, start: &[usize], stop: &[usize]) -> Result<Self> {
        if start.len() != self.shape().len()
            || stop.len() != start.len()
            || start
                .iter()
                .zip(stop)
                .zip(self.shape())
                .any(|((&a, &b), &d)| a > b || b > d)
        {
            return Err(error("invalid array slice"));
        }
        let mut p = dims(start)?;
        p.extend(dims(stop)?);
        self.stream().op(4, &[self], &p, &[])
    }
    pub fn slice_axis(&self, axis: usize, start: usize, end: usize) -> Result<Self> {
        if axis >= self.shape().len() {
            return Err(error("invalid slice axis"));
        }
        let mut begin = vec![0; self.shape().len()];
        let mut stop = self.shape().to_vec();
        begin[axis] = start;
        stop[axis] = end;
        self.slice(&begin, &stop)
    }
    pub fn concat(arrays: &[&Array], axis: usize) -> Result<Self> {
        let a = arrays.first().ok_or_else(|| error("concat needs inputs"))?;
        a.stream().op(
            5,
            arrays,
            &[i32::try_from(axis).map_err(|_| error("axis exceeds i32"))?],
            &[],
        )
    }
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        count(shape)?
            .checked_mul(self.dtype().size_in_bytes())
            .ok_or_else(|| error("broadcast byte extent overflow"))?;
        self.stream().op(6, &[self], &dims(shape)?, &[])
    }
    pub fn matmul(&self, b: &Self) -> Result<Self> {
        self.binary(7, b)
    }
    pub fn add(&self, b: &Self) -> Result<Self> {
        self.binary(8, b)
    }
    pub fn mul(&self, b: &Self) -> Result<Self> {
        self.binary(9, b)
    }
    pub fn div(&self, b: &Self) -> Result<Self> {
        self.binary(10, b)
    }
    pub fn pow(&self, b: &Self) -> Result<Self> {
        self.binary(11, b)
    }
    pub fn sub(&self, b: &Self) -> Result<Self> {
        self.binary(22, b)
    }
    pub fn less_equal(&self, b: &Self) -> Result<Self> {
        self.binary(26, b)
    }
    pub fn equal(&self, b: &Self) -> Result<Self> {
        self.binary(36, b)
    }
    fn binary(&self, op: i32, b: &Self) -> Result<Self> {
        self.stream().op(op, &[self, b], &[], &[])
    }
    pub fn rsqrt(&self) -> Result<Self> {
        self.unary(12)
    }
    pub fn exp(&self) -> Result<Self> {
        self.unary(13)
    }
    pub fn sigmoid(&self) -> Result<Self> {
        self.unary(14)
    }
    pub fn neg(&self) -> Result<Self> {
        self.unary(23)
    }
    pub fn cos(&self) -> Result<Self> {
        self.unary(24)
    }
    pub fn sin(&self) -> Result<Self> {
        self.unary(25)
    }
    pub fn isfinite(&self) -> Result<Self> {
        self.unary(34)
    }
    fn unary(&self, op: i32) -> Result<Self> {
        self.stream().op(op, &[self], &[], &[])
    }
    pub fn softmax(&self, axis: i32) -> Result<Self> {
        self.stream().op(15, &[self], &[axis], &[])
    }
    pub fn sum(&self, axes: &[i32], keepdims: bool) -> Result<Self> {
        self.reduce(16, axes, keepdims)
    }
    pub fn mean(&self, axes: &[i32], keepdims: bool) -> Result<Self> {
        self.reduce(17, axes, keepdims)
    }
    fn reduce(&self, op: i32, axes: &[i32], keepdims: bool) -> Result<Self> {
        let mut p = vec![keepdims as i32];
        p.extend(axes);
        self.stream().op(op, &[self], &p, &[])
    }
    pub fn max(&self, axis: i32) -> Result<Self> {
        self.stream().op(35, &[self], &[axis], &[])
    }
    pub fn take(&self, indices: &Self, axis: i32) -> Result<Self> {
        self.stream().op(19, &[self, indices], &[axis], &[])
    }
    pub fn slice_update(&self, update: &Self, index: &Self, axes: &[i32]) -> Result<Self> {
        self.stream().op(20, &[self, update, index], axes, &[])
    }
    pub fn argmax(&self, axis: i32) -> Result<Self> {
        self.stream().op(21, &[self], &[axis], &[])
    }
    pub fn where_select(&self, yes: &Self, no: &Self) -> Result<Self> {
        self.stream().op(27, &[self, yes, no], &[], &[])
    }
    pub fn nan_to_num(&self, nan: f32, posinf: f32, neginf: f32) -> Result<Self> {
        self.stream().op(37, &[self], &[], &[nan, posinf, neginf])
    }
    /// Stock MLX fused RMSNorm; callers must select its rounding contract
    /// deliberately instead of substituting it for an ordered family norm.
    pub fn fast_rms_norm(&self, weight: &Self, epsilon: f32) -> Result<Self> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(error("RMSNorm epsilon must be finite and positive"));
        }
        self.stream().op(38, &[self, weight], &[], &[epsilon])
    }
    /// Stock MLX fused RMSNorm without a weight multiplication.
    pub fn fast_rms_norm_unweighted(&self, epsilon: f32) -> Result<Self> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(error("RMSNorm epsilon must be finite and positive"));
        }
        self.stream().op(38, &[self], &[], &[epsilon])
    }
    /// Stock MLX fused LayerNorm over the last axis, with optional affine terms.
    pub fn fast_layer_norm(
        &self,
        weight: Option<&Self>,
        bias: Option<&Self>,
        epsilon: f32,
    ) -> Result<Self> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(error("LayerNorm epsilon must be finite and positive"));
        }
        let mut a = vec![self];
        a.extend(weight);
        a.extend(bias);
        let flags = [weight.is_some() as i32, bias.is_some() as i32];
        self.stream().op(42, &a, &flags, &[epsilon])
    }
    pub fn erf(&self) -> Result<Self> {
        self.unary(40)
    }
    pub fn abs(&self) -> Result<Self> {
        self.unary(44)
    }
    pub fn logaddexp(&self, b: &Self) -> Result<Self> {
        self.binary(41, b)
    }
    pub fn maximum(&self, b: &Self) -> Result<Self> {
        self.binary(45, b)
    }
    pub fn minimum(&self, b: &Self) -> Result<Self> {
        self.binary(46, b)
    }
    /// `beta * self + alpha * (a @ b)`, rounded once like MLX `addmm`.
    pub fn addmm(&self, a: &Self, b: &Self, alpha: f32, beta: f32) -> Result<Self> {
        self.stream().op(47, &[self, a, b], &[], &[alpha, beta])
    }
    /// MLX `linalg::norm` (2-norm for vectors) over `axes`.
    pub fn norm(&self, axes: &[i32], keepdims: bool) -> Result<Self> {
        self.reduce(48, axes, keepdims)
    }
    /// Softmax over one axis; `precise` accumulates in FP32 for low-precision input.
    pub fn softmax_with(&self, axis: i32, precise: bool) -> Result<Self> {
        self.stream().op(49, &[self], &[axis, precise as i32], &[])
    }
    pub fn tanh(&self) -> Result<Self> {
        self.unary(50)
    }
    pub fn sqrt(&self) -> Result<Self> {
        self.unary(51)
    }
    /// MLX `clip` with array bounds; pass scalars in the operand's dtype to
    /// match MLX Python's scalar promotion.
    pub fn clip(&self, min: &Self, max: &Self) -> Result<Self> {
        self.stream().op(52, &[self, min, max], &[], &[])
    }
    /// MLX `repeat` along one axis: each element is repeated `repeats` times.
    pub fn repeat(&self, repeats: usize, axis: i32) -> Result<Self> {
        let repeats = i32::try_from(repeats).map_err(|_| error("repeat count exceeds i32"))?;
        self.stream().op(54, &[self], &[repeats, axis], &[])
    }
    /// MLX `conv2d`: input `[N, H, W, C_in]`, weight `[C_out, KH, KW, C_in / groups]`.
    pub fn conv2d(
        &self,
        weight: &Self,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Result<Self> {
        let p = [
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            groups,
        ]
        .iter()
        .map(|&v| i32::try_from(v).map_err(|_| error("conv2d parameter exceeds i32")))
        .collect::<Result<Vec<_>>>()?;
        if [p[0], p[1], p[4], p[5], p[6]].contains(&0) {
            return Err(error("conv2d stride, dilation and groups must be positive"));
        }
        self.stream().op(53, &[self, weight], &p, &[])
    }
    /// The MLX threefry PRNG key for `seed`, as `mx.random.key(seed)`.
    pub fn random_key(stream: &Stream, seed: u64) -> Result<Self> {
        stream.op(
            55,
            &[],
            &[seed as u32 as i32, (seed >> 32) as u32 as i32],
            &[],
        )
    }
    /// Standard normal samples from `key`, as `mx.random.normal(shape, dtype, key=key)`.
    pub fn random_normal(shape: &[usize], dtype: MlxDType, key: &Self) -> Result<Self> {
        if key.dtype() != MlxDType::U32 || key.shape() != [2] {
            return Err(error("random key must be a uint32 [2] array"));
        }
        let mut p = vec![dtype as i32];
        p.extend(dims(shape)?);
        key.stream().op(56, &[key], &p, &[])
    }
    /// Two keys from `key`, as `mx.random.split(key)`: the next state and the
    /// subkey that MLX's global key sequence hands to one random call.
    pub fn random_split(key: &Self) -> Result<(Self, Self)> {
        if key.dtype() != MlxDType::U32 || key.shape() != [2] {
            return Err(error("random key must be a uint32 [2] array"));
        }
        let both = key.stream().op(61, &[key], &[], &[])?;
        let row = |i: usize| both.slice(&[i, 0], &[i + 1, 2])?.reshape(&[2]);
        Ok((row(0)?, row(1)?))
    }
    /// One sample index per row along `axis` from unnormalized log
    /// probabilities, as `mx.random.categorical(logits, axis, key=key)`; uint32.
    pub fn categorical(&self, axis: i32, key: &Self) -> Result<Self> {
        if key.dtype() != MlxDType::U32 || key.shape() != [2] {
            return Err(error("random key must be a uint32 [2] array"));
        }
        self.stream().op(62, &[self, key], &[axis], &[])
    }
    /// MLX `argpartition`: indices whose element `kth` is in sorted position,
    /// with smaller elements before it and larger ones after, along `axis`.
    pub fn argpartition(&self, kth: usize, axis: i32) -> Result<Self> {
        let kth = i32::try_from(kth).map_err(|_| error("argpartition kth exceeds i32"))?;
        self.stream().op(57, &[self], &[kth, axis], &[])
    }
    /// Write values at checked host indices with the given shape along `axis`.
    /// Negative indices count from the end. Invalid indices fail before upload.
    /// Arbitrary device index arrays are not accepted: MLX does not bound their writes.
    pub fn put_along_axis(
        &self,
        indices: &[i32],
        index_shape: &[usize],
        values: &Self,
        axis: i32,
    ) -> Result<Self> {
        let normalized = normalize_axis(axis, self.shape().len())?;
        if index_shape.len() != self.shape().len() {
            return Err(error("index rank must match the source rank"));
        }
        let width = i32::try_from(self.shape()[normalized])
            .map_err(|_| error("indexed dimension exceeds i32"))?;
        if indices
            .iter()
            .any(|&index| index < -width || index >= width)
        {
            return Err(error(
                "put_along_axis index is outside the indexed dimension",
            ));
        }
        let indices = Self::from_i32(self.stream(), index_shape, indices)?;
        self.stream()
            .op(58, &[self, &indices, values], &[normalized as i32], &[])
    }
    /// Keep the largest `count` values along `axis`, masking the rest with -inf.
    /// Ties follow MLX argpartition. Generated indices stay on the device.
    pub fn top_k_mask(&self, count: usize, axis: i32) -> Result<Self> {
        let normalized = normalize_axis(axis, self.shape().len())?;
        let width = self.shape()[normalized];
        if count == 0 || count > width {
            return Err(error(
                "top_k_mask count must be between 1 and the axis length",
            ));
        }
        if !matches!(self.dtype(), MlxDType::F32 | MlxDType::F16 | MlxDType::BF16) {
            return Err(error("top_k_mask requires floating-point values"));
        }
        if count == width {
            return Ok(self.clone());
        }
        let order = self.neg()?.argpartition(count - 1, normalized as i32)?;
        let mut start = vec![0; self.shape().len()];
        start[normalized] = count;
        let indices = order.slice(&start, self.shape())?;
        let masked = Self::scalar(self.stream(), f32::NEG_INFINITY, self.dtype())?;
        self.stream()
            .op(58, &[self, &indices, &masked], &[normalized as i32], &[])
    }
    /// MLX constant `pad` with zeros: `low[d]` and `high[d]` elements before
    /// and after axis `d`.
    pub fn pad(&self, low: &[usize], high: &[usize]) -> Result<Self> {
        let rank = self.shape().len();
        if low.len() != rank || high.len() != rank {
            return Err(error("pad widths must cover every axis"));
        }
        let mut p = vec![rank as i32];
        p.extend(dims(low)?);
        p.extend(dims(high)?);
        let zero = Self::zeros(self.stream(), &[], self.dtype())?;
        self.stream().op(59, &[self, &zero], &p, &[])
    }
    /// MLX `conv_transpose1d`: input `[N, L, C_in]`, weight `[C_out, K, C_in / groups]`.
    pub fn conv_transpose1d(
        &self,
        weight: &Self,
        stride: usize,
        padding: usize,
        dilation: usize,
        output_padding: usize,
        groups: usize,
    ) -> Result<Self> {
        let p = [stride, padding, dilation, output_padding, groups]
            .iter()
            .map(|&v| i32::try_from(v).map_err(|_| error("conv_transpose1d parameter exceeds i32")))
            .collect::<Result<Vec<_>>>()?;
        if p[0] == 0 || p[2] == 0 || p[4] == 0 {
            return Err(error(
                "conv_transpose1d stride, dilation and groups must be positive",
            ));
        }
        self.stream().op(60, &[self, weight], &p, &[])
    }
    /// MLX `conv1d`: input `[N, L, C_in]`, weight `[C_out, K, C_in / groups]`.
    pub fn conv1d(
        &self,
        weight: &Self,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        let p = [stride, padding, dilation, groups]
            .iter()
            .map(|&v| i32::try_from(v).map_err(|_| error("conv1d parameter exceeds i32")))
            .collect::<Result<Vec<_>>>()?;
        if p[0] == 0 || p[2] == 0 || p[3] == 0 {
            return Err(error("conv1d stride, dilation and groups must be positive"));
        }
        self.stream().op(43, &[self, weight], &p, &[])
    }
    /// MLX fast attention semantics; model caller owns its numerical contract.
    pub fn sdpa(
        &self,
        k: &Self,
        v: &Self,
        scale: f32,
        causal: bool,
        mask: Option<&Self>,
    ) -> Result<Self> {
        let mut a = vec![self, k, v];
        if let Some(m) = mask {
            a.push(m)
        }
        self.stream().op(29, &a, &[causal as i32], &[scale])
    }
    pub fn rope(
        &self,
        offset: &Self,
        dims: usize,
        traditional: bool,
        base: f32,
        scale: f32,
    ) -> Result<Self> {
        self.stream().op(
            30,
            &[self, offset],
            &[
                i32::try_from(dims).map_err(|_| error("rope dims exceed i32"))?,
                traditional as i32,
            ],
            &[base, scale],
        )
    }
    /// Safe nonnegative-stride view of a contiguous, owned source extent.
    pub fn as_strided(&self, shape: &[usize], strides: &[usize], offset: usize) -> Result<Self> {
        if shape.len() != strides.len() {
            return Err(error("strides rank mismatch"));
        }
        let end = shape.iter().zip(strides).try_fold(offset, |n, (&d, &s)| {
            n.checked_add(
                d.saturating_sub(1)
                    .checked_mul(s)
                    .ok_or_else(|| error("strided extent overflow"))?,
            )
            .ok_or_else(|| error("strided extent overflow"))
        })?;
        let elements = count(shape)?;
        if offset > self.numel() || (elements > 0 && end >= self.numel()) {
            return Err(error("strided view exceeds source extent"));
        }
        let mut p = vec![shape.len() as i32];
        p.extend(dims(shape)?);
        p.extend(dims(strides)?);
        p.push(i32::try_from(offset).map_err(|_| error("stride offset exceeds i32"))?);
        let source = self.contiguous()?;
        self.stream().op(32, &[&source], &p, &[])
    }
    pub fn quantize(&self, group_size: i32, bits: i32) -> Result<[Self; 3]> {
        let mut out = [std::ptr::null_mut(); 3];
        check(unsafe {
            ffi::apx_mlx_quantize(
                self.stream().raw(),
                self.raw(),
                group_size,
                bits,
                out.as_mut_ptr(),
            )
        })?;
        let values = own_many(self.stream(), &mut out)?;
        Ok(values.try_into().unwrap())
    }
    pub fn quantized_matmul(
        &self,
        weight: &Self,
        scales: &Self,
        biases: &Self,
        transpose: bool,
        group_size: i32,
        bits: i32,
    ) -> Result<Self> {
        self.stream().op(
            31,
            &[self, weight, scales, biases],
            &[transpose as i32, group_size, bits],
            &[],
        )
    }
    /// Affine dequantization with MLX's inferred output dtype (the scales dtype).
    /// The receiver contains packed uint32 weights, including selected rows.
    pub fn dequantize(
        &self,
        scales: &Self,
        biases: &Self,
        group_size: i32,
        bits: i32,
    ) -> Result<Self> {
        self.stream()
            .op(39, &[self, scales, biases], &[group_size, bits], &[])
    }
    /// Bitcast view of the underlying bytes as `dtype` (MLX `mx::view`).
    pub fn view(&self, dtype: MlxDType) -> Result<Self> {
        self.stream().op(63, &[self], &[dtype as i32], &[])
    }
    /// Indexed quantized matrix multiplication (`mx::gather_qmm`) supporting
    /// `affine`, `nvfp4`, and `mxfp8` carriers.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm(
        &self,
        weight: &Self,
        scales: &Self,
        biases: Option<&Self>,
        lhs_indices: Option<&Self>,
        rhs_indices: Option<&Self>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
        global_scale: Option<&Self>,
        sorted_indices: bool,
    ) -> Result<Self> {
        let mut arrays = vec![self, weight, scales];
        if let Some(b) = biases {
            arrays.push(b);
        }
        if let Some(l) = lhs_indices {
            arrays.push(l);
        }
        if let Some(r) = rhs_indices {
            arrays.push(r);
        }
        if let Some(g) = global_scale {
            arrays.push(g);
        }
        let ints = [
            mode as i32,
            group_size,
            bits,
            transpose as i32,
            sorted_indices as i32,
            biases.is_some() as i32,
            lhs_indices.is_some() as i32,
            rhs_indices.is_some() as i32,
            global_scale.is_some() as i32,
        ];
        self.stream().op(64, &arrays, &ints, &[])
    }
    /// Quantized matrix multiplication with explicit [`QuantMode`] and optional biases.
    #[allow(clippy::too_many_arguments)]
    pub fn quantized_matmul_mode(
        &self,
        weight: &Self,
        scales: &Self,
        biases: Option<&Self>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Result<Self> {
        let mut arrays = vec![self, weight, scales];
        if let Some(b) = biases {
            arrays.push(b);
        }
        let ints = [
            mode as i32,
            group_size,
            bits,
            transpose as i32,
            biases.is_some() as i32,
        ];
        self.stream().op(65, &arrays, &ints, &[])
    }
    /// Dequantization with explicit [`QuantMode`], optional biases, and optional output dtype.
    pub fn dequantize_mode(
        &self,
        scales: &Self,
        biases: Option<&Self>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
        out_dtype: Option<MlxDType>,
    ) -> Result<Self> {
        let mut arrays = vec![self, scales];
        if let Some(b) = biases {
            arrays.push(b);
        }
        let ints = [
            mode as i32,
            group_size,
            bits,
            biases.is_some() as i32,
            out_dtype.map_or(-1, |d| d as i32),
        ];
        self.stream().op(66, &arrays, &ints, &[])
    }
    /// Scaled dot-product attention with optional mask and optional attention sinks.
    pub fn sdpa_with_sinks(
        &self,
        k: &Self,
        v: &Self,
        scale: f32,
        causal: bool,
        mask: Option<&Self>,
        sinks: Option<&Self>,
    ) -> Result<Self> {
        let mut arrays = vec![self, k, v];
        if let Some(m) = mask {
            arrays.push(m);
        }
        if let Some(s) = sinks {
            arrays.push(s);
        }
        let ints = [causal as i32, mask.is_some() as i32, sinks.is_some() as i32];
        self.stream().op(67, &arrays, &ints, &[scale])
    }
    pub fn argsort(&self, axis: i32) -> Result<Self> {
        self.stream().op(68, &[self], &[axis], &[])
    }
    /// Inclusive cumulative sum along `axis`, as `mx.cumsum(x, axis)`; float32.
    pub fn cumsum(&self, axis: i32) -> Result<Self> {
        self.stream().op(80, &[self], &[axis, 0], &[])
    }
    pub fn take_along_axis(&self, indices: &Self, axis: i32) -> Result<Self> {
        self.stream().op(69, &[self, indices], &[axis], &[])
    }
    pub fn log(&self) -> Result<Self> {
        self.unary(70)
    }
    pub fn stop_gradient(&self) -> Result<Self> {
        self.unary(71)
    }
    pub fn slice_strided(
        &self,
        start: &[usize],
        stop: &[usize],
        strides: &[usize],
    ) -> Result<Self> {
        let rank = self.shape().len();
        if start.len() != rank
            || stop.len() != rank
            || strides.len() != rank
            || strides.contains(&0)
            || start
                .iter()
                .zip(stop)
                .zip(self.shape())
                .any(|((&a, &b), &d)| a > b || b > d)
        {
            return Err(error("invalid strided array slice"));
        }
        let mut p = dims(start)?;
        p.extend(dims(stop)?);
        p.extend(dims(strides)?);
        self.stream().op(72, &[self], &p, &[])
    }
    pub fn slice_update_static(
        &self,
        update: &Self,
        start: &[usize],
        stop: &[usize],
    ) -> Result<Self> {
        let rank = self.shape().len();
        if start.len() != rank
            || stop.len() != rank
            || start
                .iter()
                .zip(stop)
                .zip(self.shape())
                .any(|((&a, &b), &d)| a > b || b > d)
        {
            return Err(error("invalid static slice_update bounds"));
        }
        let mut p = dims(start)?;
        p.extend(dims(stop)?);
        self.stream().op(73, &[self, update], &p, &[])
    }
    pub fn greater_equal(&self, b: &Self) -> Result<Self> {
        self.binary(74, b)
    }
    pub fn less(&self, b: &Self) -> Result<Self> {
        self.binary(75, b)
    }
    pub fn logical_and(&self, b: &Self) -> Result<Self> {
        self.binary(76, b)
    }
    pub fn floor_divide(&self, b: &Self) -> Result<Self> {
        self.binary(77, b)
    }
    pub fn array_equal(&self, b: &Self) -> Result<Self> {
        self.binary(78, b)
    }
    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        Ok(self
            .cast(MlxDType::I32)?
            .to_bytes()?
            .chunks_exact(4)
            .map(|x| i32::from_ne_bytes(x.try_into().unwrap()))
            .collect())
    }
    /// Fast vector readback for an already-evaluated contiguous `I32` array,
    /// avoiding a redundant `cast + contiguous + synchronize` round-trip.
    pub fn to_i32_vec_ready(&self) -> Result<Vec<i32>> {
        if self.dtype() == MlxDType::I32 {
            Ok(self
                .to_bytes_ready()?
                .chunks_exact(4)
                .map(|x| i32::from_ne_bytes(x.try_into().unwrap()))
                .collect())
        } else {
            self.to_i32_vec()
        }
    }
    pub fn to_u32_vec(&self) -> Result<Vec<u32>> {
        Ok(self
            .cast(MlxDType::U32)?
            .to_bytes()?
            .chunks_exact(4)
            .map(|x| u32::from_ne_bytes(x.try_into().unwrap()))
            .collect())
    }
    /// Fast vector readback for an already-evaluated contiguous `U32` array,
    /// avoiding a redundant `cast + contiguous + synchronize` round-trip.
    pub fn to_u32_vec_ready(&self) -> Result<Vec<u32>> {
        if self.dtype() == MlxDType::U32 {
            Ok(self
                .to_bytes_ready()?
                .chunks_exact(4)
                .map(|x| u32::from_ne_bytes(x.try_into().unwrap()))
                .collect())
        } else {
            self.to_u32_vec()
        }
    }
    pub fn to_bool_scalar(&self) -> Result<bool> {
        if self.numel() != 1 || self.dtype() != MlxDType::Bool {
            return Err(error("bool scalar read requires one bool element"));
        }
        let bytes = self.to_bytes()?;
        Ok(bytes[0] != 0)
    }
}
fn own_many(stream: &Stream, raw: &mut [ffi::Handle]) -> Result<Vec<Array>> {
    let mut out = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let handle = std::mem::replace(&mut raw[i], std::ptr::null_mut());
        match unsafe { Array::own(stream.clone(), handle) } {
            Ok(v) => out.push(v),
            Err(e) => {
                for p in &mut raw[i + 1..] {
                    unsafe { ffi::apx_mlx_array_free(*p) };
                    *p = std::ptr::null_mut();
                }
                return Err(e);
            }
        }
    }
    Ok(out)
}

/// Reads the tensors of SafeTensors files whose names satisfy `keep` into
/// evaluated arrays attributed to `stream`. Other tensors are never read.
///
/// MLX reads each file on its CPU device, without a host staging copy.
/// Tensor names must be unique across files, and every kept tensor must have
/// a bridge dtype; MLX-format affine checkpoints store packed weights as U32.
/// Checkpoint keys, shapes and quantization belong to the model family. Bytes
/// read count as uploads, and each file is one evaluation boundary.
pub fn load_safetensors<P: AsRef<Path>>(
    stream: &Stream,
    files: &[P],
    keep: impl Fn(&str) -> bool,
) -> Result<HashMap<String, Array>> {
    struct Loaded(NonNull<c_void>);
    impl Drop for Loaded {
        fn drop(&mut self) {
            unsafe { ffi::apx_mlx_safetensors_free(self.0.as_ptr()) }
        }
    }
    let mut out = HashMap::new();
    for file in files {
        let file = file.as_ref();
        let label = |e: Error| error(format!("SafeTensors {}: {e}", file.display()));
        let path = CString::new(file.as_os_str().as_bytes())
            .map_err(|_| error("NUL in SafeTensors path"))?;
        let mut raw = std::ptr::null_mut();
        let mut count = 0;
        check(unsafe { ffi::apx_mlx_safetensors_load(path.as_ptr(), &mut raw, &mut count) })
            .map_err(label)?;
        let loaded = Loaded(NonNull::new(raw).ok_or_else(|| error("null SafeTensors load"))?);
        let mut arrays = Vec::with_capacity(count);
        for index in 0..count {
            let mut name = std::ptr::null();
            let mut handle = std::ptr::null_mut();
            check(unsafe {
                ffi::apx_mlx_safetensors_entry(loaded.0.as_ptr(), index, &mut name, &mut handle)
            })
            .map_err(label)?;
            let name = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            if !keep(&name) {
                // An unevaluated load reads nothing; release the handle.
                unsafe { ffi::apx_mlx_array_free(handle) };
                continue;
            }
            let array = unsafe { Array::own(stream.clone(), handle) }
                .map_err(|e| label(error(format!("tensor `{name}`: {e}"))))?;
            if out.contains_key(&name) {
                return Err(label(error(format!("duplicate tensor `{name}`"))));
            }
            arrays.push(array.clone());
            out.insert(name, array);
        }
        stream.eval(&arrays).map_err(label)?;
        let bytes = arrays
            .iter()
            .map(|a| a.numel() * a.dtype().size_in_bytes())
            .sum::<usize>();
        stream.record(|c| c.uploads_bytes = c.uploads_bytes.saturating_add(bytes));
    }
    Ok(out)
}

type TraceFn = dyn Fn(&[Array]) -> Result<Vec<Array>>;
struct Trace {
    stream: Stream,
    body: Box<TraceFn>,
    error: RefCell<Option<String>>,
}
/// Owns a pure tracing closure. Changing state is explicit array input/output.
pub struct Compiled {
    raw: NonNull<c_void>,
    trace: Box<Trace>,
    outputs: usize,
}
impl Compiled {
    pub fn new(
        stream: &Stream,
        outputs: usize,
        body: impl Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    ) -> Result<Self> {
        Self::with_shapeless(stream, outputs, false, body)
    }
    pub fn with_shapeless(
        stream: &Stream,
        outputs: usize,
        shapeless: bool,
        body: impl Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    ) -> Result<Self> {
        if outputs == 0 {
            return Err(error("compiled callable needs outputs"));
        }
        let mut trace = Box::new(Trace {
            stream: stream.clone(),
            body: Box::new(body),
            error: RefCell::new(None),
        });
        let mut out = std::ptr::null_mut();
        check(unsafe {
            ffi::apx_mlx_compile_new(
                trace_callback,
                (&mut *trace as *mut Trace).cast(),
                outputs,
                shapeless as i32,
                &mut out,
            )
        })?;
        Ok(Self {
            raw: NonNull::new(out).ok_or_else(|| error("null compiled function"))?,
            trace,
            outputs,
        })
    }
    pub fn call(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        let p = self.trace.stream.inputs(inputs.iter())?;
        let mut out = vec![std::ptr::null_mut(); self.outputs];
        *self.trace.error.borrow_mut() = None;
        let status = unsafe {
            ffi::apx_mlx_compile_call(
                self.raw.as_ptr(),
                p.as_ptr(),
                p.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if status != 0 {
            if let Some(e) = self.trace.error.borrow_mut().take() {
                return Err(error(e));
            }
            check(status)?;
        }
        own_many(&self.trace.stream, &mut out)
    }
    /// Evaluate all returned arrays before publishing any of them as new state.
    pub fn call_and_eval(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        let out = self.call(inputs)?;
        self.trace.stream.eval(&out)?;
        Ok(out)
    }

    /// Warm one exact input profile, then verify it replays without tracing.
    /// Use only during preparation: this evaluates the pure function twice and
    /// returns the second result. It does not publish model state. A disabled
    /// or unavailable compiler that returns the original eager body fails here.
    /// This observes Rust trace callbacks, not Metal pipeline/JIT compilation.
    pub fn prepare(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        self.prepare_timed(inputs).map(|(output, _, _)| output)
    }

    /// [`prepare`](Self::prepare) plus the host wall-clock of each of its two
    /// `call_and_eval`s: `t₁` brackets the first call (trace + compile + Metal
    /// JIT + eval) and `t₂` the replay (pure GPU work), so `t₁ − t₂` is the
    /// trace/compile cost. Additive; [`prepare`](Self::prepare) is exactly this
    /// call with the two durations dropped.
    pub fn prepare_timed(&self, inputs: &[Array]) -> Result<(Vec<Array>, Duration, Duration)> {
        let first = Instant::now();
        self.call_and_eval(inputs)?;
        let t1 = first.elapsed();
        let before = self.trace.stream.counters().trace_callbacks;
        let replay = Instant::now();
        let output = self.call_and_eval(inputs)?;
        let t2 = replay.elapsed();
        if self.trace.stream.counters().trace_callbacks != before {
            return Err(error("MLX prepared profile retraced on replay; required compiled execution is unavailable"));
        }
        Ok((output, t1, t2))
    }

    /// Compile an exact input profile and verify reuse without evaluating it.
    /// This prepares the MLX graph, not Metal pipelines or allocator workspaces.
    /// The first evaluation can still incur device compilation and allocation.
    pub fn prepare_trace(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        self.call(inputs)?;
        let before = self.trace.stream.counters().trace_callbacks;
        let output = self.call(inputs)?;
        if self.trace.stream.counters().trace_callbacks != before {
            return Err(error("MLX prepared profile retraced on replay; required compiled execution is unavailable"));
        }
        Ok(output)
    }
}
impl Drop for Compiled {
    fn drop(&mut self) {
        unsafe { ffi::apx_mlx_compile_free(self.raw.as_ptr()) }
    }
}
unsafe extern "C" fn trace_callback(
    ctx: ffi::Handle,
    inputs: *const *const c_void,
    count: usize,
    outputs: *mut ffi::Handle,
    nout: usize,
) -> i32 {
    let trace = &*(ctx as *const Trace);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        trace
            .stream
            .record(|c| c.trace_callbacks = c.trace_callbacks.saturating_add(1));
        // An empty C++ vector may have a null data pointer. Rust slices still
        // require a non-null pointer at length zero.
        let handles = if count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(inputs, count)
        };
        let input = handles
            .iter()
            .map(|&p| Array::copy_handle(trace.stream.clone(), p))
            .collect::<Result<Vec<_>>>()?;
        let out = (trace.body)(&input)?;
        if out.len() != nout {
            return Err(error("trace output count differs from declared contract"));
        }
        trace.stream.inputs(out.iter())?;
        // Native owns each cloned handle, including partial-output failure cleanup.
        for (i, a) in out.iter().enumerate() {
            check(ffi::apx_mlx_array_clone(a.raw(), outputs.add(i)))?;
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            *trace.error.borrow_mut() = Some(e.to_string());
            -1
        }
        Err(_) => {
            *trace.error.borrow_mut() = Some("panic in MLX tracing closure".into());
            -1
        }
    }
}

/// Prepared custom Metal primitive. Source validity and operand geometry remain
/// the safe model-neutral wrapper's contract; no Python execution is involved.
/// Compile-time argument of a custom Metal kernel template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateArg {
    DType(MlxDType),
    Int(i32),
    Bool(bool),
}

pub struct MetalKernel {
    raw: NonNull<c_void>,
    stream: Stream,
    input_count: usize,
    output_count: usize,
}
impl MetalKernel {
    /// Inputs are made row-contiguous before each launch.
    pub fn new(
        stream: &Stream,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
    ) -> Result<Self> {
        Self::build(stream, name, inputs, outputs, source, header, true, false)
    }

    /// Inputs keep their layout, so broadcast or sliced views are not copied;
    /// the source must index every input through its `<name>_strides`.
    pub fn new_strided(
        stream: &Stream,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
    ) -> Result<Self> {
        Self::build(stream, name, inputs, outputs, source, header, false, false)
    }

    /// Full options constructor supporting `row_contiguous` and `atomic_outputs`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        stream: &Stream,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
        row_contiguous: bool,
        atomic_outputs: bool,
    ) -> Result<Self> {
        Self::build(
            stream,
            name,
            inputs,
            outputs,
            source,
            header,
            row_contiguous,
            atomic_outputs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        stream: &Stream,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
        row_contiguous: bool,
        atomic_outputs: bool,
    ) -> Result<Self> {
        if stream.metal_index().is_none() {
            return Err(error("custom Metal kernels require a Metal stream"));
        }
        let cs = |s: &str| CString::new(s).map_err(|_| error("NUL in Metal source/name"));
        let name = cs(name)?;
        let source = cs(source)?;
        let header = cs(header)?;
        let ins = inputs.iter().map(|s| cs(s)).collect::<Result<Vec<_>>>()?;
        let outs = outputs.iter().map(|s| cs(s)).collect::<Result<Vec<_>>>()?;
        let ip: Vec<_> = ins.iter().map(|s| s.as_ptr()).collect();
        let op: Vec<_> = outs.iter().map(|s| s.as_ptr()).collect();
        let mut raw = std::ptr::null_mut();
        check(unsafe {
            ffi::apx_mlx_metal_new_opts(
                name.as_ptr(),
                source.as_ptr(),
                header.as_ptr(),
                ip.as_ptr(),
                ip.len(),
                op.as_ptr(),
                op.len(),
                row_contiguous as i32,
                atomic_outputs as i32,
                &mut raw,
            )
        })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| error("null Metal kernel"))?,
            stream: stream.clone(),
            input_count: inputs.len(),
            output_count: outputs.len(),
        })
    }
    /// # Safety
    /// The source must bound every read/write by the supplied tensor geometry,
    /// including every indirect index. It must match declared types and avoid
    /// races. Arbitrary Metal source can access raw memory; callers expose only
    /// reviewed, shape-checked model-neutral wrappers around this primitive.
    pub unsafe fn call(
        &self,
        inputs: &[Array],
        output_specs: &[(&[usize], MlxDType)],
        grid: [usize; 3],
        threadgroup: [usize; 3],
        templates: &[(&str, TemplateArg)],
    ) -> Result<Vec<Array>> {
        self.call_with_init(inputs, output_specs, grid, threadgroup, templates, None)
    }

    /// # Safety
    /// Same safety contract as [`call`](Self::call), plus optional output zero/constant initialization.
    pub unsafe fn call_with_init(
        &self,
        inputs: &[Array],
        output_specs: &[(&[usize], MlxDType)],
        grid: [usize; 3],
        threadgroup: [usize; 3],
        templates: &[(&str, TemplateArg)],
        init_value: Option<f32>,
    ) -> Result<Vec<Array>> {
        if inputs.len() != self.input_count || output_specs.len() != self.output_count {
            return Err(error("Metal kernel arity mismatch"));
        }
        let p = self.stream.inputs(inputs.iter())?;
        let mut shapes = Vec::new();
        let mut ranks = Vec::new();
        let mut types = Vec::new();
        for &(s, t) in output_specs {
            count(s)?;
            shapes.extend(dims(s)?);
            ranks.push(s.len());
            types.push(t as i32)
        }
        let g = dims(&grid)?;
        let tg = dims(&threadgroup)?;
        if g.contains(&0) || tg.contains(&0) {
            return Err(error("zero Metal launch geometry"));
        }
        let names = templates
            .iter()
            .map(|(n, _)| CString::new(*n).map_err(|_| error("NUL in Metal template name")))
            .collect::<Result<Vec<_>>>()?;
        let name_ptrs: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let (kinds, values): (Vec<i32>, Vec<i32>) = templates
            .iter()
            .map(|(_, arg)| match *arg {
                TemplateArg::DType(d) => (0, d as i32),
                TemplateArg::Int(v) => (1, v),
                TemplateArg::Bool(v) => (2, v as i32),
            })
            .unzip();
        let mut out = vec![std::ptr::null_mut(); self.output_count];
        check(ffi::apx_mlx_metal_call_opts(
            self.stream.raw(),
            self.raw.as_ptr(),
            p.as_ptr(),
            p.len(),
            shapes.as_ptr(),
            ranks.as_ptr(),
            types.as_ptr(),
            self.output_count,
            g.as_ptr(),
            tg.as_ptr(),
            name_ptrs.as_ptr(),
            kinds.as_ptr(),
            values.as_ptr(),
            templates.len(),
            init_value.is_some() as i32,
            init_value.unwrap_or(0.0),
            out.as_mut_ptr(),
        ))?;
        own_many(&self.stream, &mut out)
    }
}
impl Drop for MetalKernel {
    fn drop(&mut self) {
        unsafe { ffi::apx_mlx_metal_free(self.raw.as_ptr()) }
    }
}
