//! Prepared convolution resources owned by the execution session.
use super::contracts::Normalized;
use crate::ffi::abi::{conv1d as abi, status};
use crate::{CudaBuffer, CudaContext};
use apxinf_core::{Error, Result};
use std::{rc::Rc, sync::Arc};

// The largest tensor-op candidate observed for the vocoder convolutions
// requests 114086416 B (108.8 MiB), so the previous 64 MiB default silently
// dropped it and left only SIMT engines on shapes such as 73600x192 k=7 p=6
// and 220800x96.
const WORKSPACE_LIMIT_DEFAULT_MIB: u64 = 128;
const WORKSPACE_LIMIT_MIN_MIB: u64 = 16;
const WORKSPACE_LIMIT_MAX_MIB: u64 = 512;

fn workspace_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("APXINF_CONV1D_WORKSPACE_MIB")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(WORKSPACE_LIMIT_DEFAULT_MIB)
            .clamp(WORKSPACE_LIMIT_MIN_MIB, WORKSPACE_LIMIT_MAX_MIB)
            * 1024
            * 1024
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExecutionKey {
    spec: abi::Spec,
    accumulation: super::contracts::Conv1dAccumulation,
    device: usize,
    input: usize,
    weight: usize,
    bias: usize,
    output: usize,
    stream: usize,
}

struct Execution {
    raw: abi::Execution,
    stream: Arc<crate::CudaStream>,
    _storage: Vec<CudaBuffer>,
}
impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        unsafe { abi::apxinf_conv1d_destroy(self.raw) }
    }
}

pub(super) fn execute(ctx: &CudaContext, normalized: Normalized) -> Result<()> {
    let key = ExecutionKey {
        spec: normalized.spec,
        accumulation: normalized.accumulation,
        device: ctx.device_id(),
        input: normalized.bindings.input as usize,
        weight: normalized.bindings.weight as usize,
        bias: normalized.bindings.bias as usize,
        output: normalized.bindings.output as usize,
        stream: normalized.bindings.stream as usize,
    };
    let execution =
        if let Some(execution) = crate::workspace::lookup_execution::<_, Execution>(&key) {
            // The preparation traversal moved these bindings into the cached
            // execution, so their arena leases stay alive until the session
            // ends. A capture-time cache hit creates fresh leases for the same
            // addresses; release them at the same boundary or every later
            // arena allocation diverges from the prepared address sequence.
            if crate::workspace::is_capturing() {
                for buffer in &normalized.storage {
                    crate::workspace::retain_buffer(buffer);
                }
            }
            execution
        } else {
            if !crate::workspace::may_prepare_native_resources() {
                return Err(Error::Other(
                    "Conv1d execution cache miss; prepare the same bindings first".into(),
                ));
            }
            let mut raw = std::ptr::null_mut();
            let limit = workspace_limit();
            unsafe {
                status::check(abi::apxinf_conv1d_prepare(
                    ctx.runtime(),
                    &normalized.spec,
                    &normalized.bindings,
                    limit,
                    u32::from(
                        normalized.accumulation == super::contracts::Conv1dAccumulation::OrderedF32,
                    ),
                    &mut raw,
                ))?;
            }
            let summary = unsafe { abi::apxinf_conv1d_summary(raw) };
            let text = if summary.is_null() {
                "null".to_owned()
            } else {
                unsafe { std::ffi::CStr::from_ptr(summary) }
                    .to_string_lossy()
                    .into_owned()
            };
            let s = &normalized.spec;
            if text.starts_with("direct.conv1d.v1") && !cfg!(test) {
                let total = s.batch * s.out_length * s.out_channels;
                let clamped = if total > 65_535_i64 * 256 {
                    " grid_clamped"
                } else {
                    ""
                };
                eprintln!(
                    "[conv1d] warn: direct_simt_fallback in={}x{} out={}x{} k={} stride={} padding={} groups={} total={}{} limit={}",
                    s.in_length,
                    s.in_channels,
                    s.out_length,
                    s.out_channels,
                    s.kernel,
                    s.stride,
                    s.padding,
                    s.groups,
                    total,
                    clamped,
                    limit
                );
            }
            if std::env::var_os("APXINF_CONV1D_SUMMARY").is_some() {
                eprintln!(
                    "[conv1d] sem={} dtype={} in={}x{} out={}x{} k={} stride={} groups={} direct_cl={} :: {} limit={}",
                    if s.semantic == abi::SEMANTIC_CONV_TRANSPOSE1D {
                        "conv_transpose1d"
                    } else {
                        "conv1d"
                    },
                    match s.dtype {
                        0 => "f32",
                        1 => "f16",
                        _ => "bf16",
                    },
                    s.in_length,
                    s.in_channels,
                    s.out_length,
                    s.out_channels,
                    s.kernel,
                    s.stride,
                    s.groups,
                    s.direct_channel_last,
                    text,
                    limit
                );
            }
            if raw.is_null() {
                return Err(Error::Other(
                    "Conv1d prepare returned null execution".into(),
                ));
            }
            let execution = Rc::new(Execution {
                raw,
                stream: ctx.shared_stream(),
                _storage: normalized.storage,
            });
            crate::workspace::store_execution(key, execution.clone());
            execution
        };
    crate::workspace::use_execution(&execution)?;
    crate::workspace::validate_capture_target(ctx.device_id(), execution.stream.handle() as usize)?;
    execution.stream.set_current_device().map_err(Error::Cuda)?;
    unsafe {
        status::check(abi::apxinf_conv1d_enqueue(execution.raw))?;
    }
    if crate::workspace::is_capturing() || crate::workspace::has_active_session() {
        Ok(())
    } else {
        ctx.synchronize().map_err(Error::Cuda)
    }
}
