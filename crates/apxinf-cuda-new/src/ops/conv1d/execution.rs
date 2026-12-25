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
struct Shape {
    spec: abi::Spec,
    accumulation: super::contracts::Conv1dAccumulation,
    device: usize,
    weight: usize,
    bias: usize,
    stream: usize,
}

/// Operand addresses that come out of a pooled arena; they do not recur
/// across traversals of a relaxed session.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Pooled {
    input: usize,
    output: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExecutionKey {
    shape: Shape,
    pooled: Pooled,
}

impl ExecutionKey {
    fn same_execution_shape(&self, other: &Self) -> bool {
        self.shape == other.shape
    }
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
        shape: Shape {
            spec: normalized.spec,
            accumulation: normalized.accumulation,
            device: ctx.device_id(),
            weight: normalized.bindings.weight as usize,
            bias: normalized.bindings.bias as usize,
            stream: normalized.bindings.stream as usize,
        },
        pooled: Pooled {
            input: normalized.bindings.input as usize,
            output: normalized.bindings.output as usize,
        },
    };
    if crate::workspace::is_measurement() {
        // Mirror the prepare traversal, whose cached execution keeps these
        // arena leases until the session ends; no native plan is created.
        if crate::workspace::lookup_execution::<_, Vec<CudaBuffer>>(&key).is_none() {
            crate::workspace::store_execution(key, Rc::new(normalized.storage));
        }
        return Ok(());
    }
    let execution = if let Some(execution) =
        crate::workspace::lookup_execution::<_, Execution>(&key)
    {
        // The cached execution may own bindings from an earlier arena
        // generation. Pin the current leases in both pinning preparation
        // and capture so the allocator sees the same live ranges.
        for buffer in &normalized.storage {
            crate::workspace::retain_buffer(buffer);
        }
        execution
    } else {
        // Relaxed sessions: an entry matching on every non-address field
        // but bound to different pooled addresses can never hit again,
        // so drop it before preparing a fresh one.
        if crate::workspace::is_relaxed_session_active() {
            let _ = crate::workspace::with_execution_cache::<ExecutionKey, Execution, ()>(|map| {
                map.retain(|k, _| !(k.same_execution_shape(&key) && *k != key));
            });
        }
        if !crate::workspace::may_prepare_native_resources() {
            return Err(Error::Other(
                "Conv1d execution cache miss; prepare the same bindings first".into(),
            ));
        }
        let trace_memory = std::env::var_os("APXINF_CUDA_PROVIDER_MEMORY_SUMMARY").is_some();
        let free = || {
            trace_memory
                .then(|| ctx.memory_info().ok().map(|(free, _)| free))
                .flatten()
        };
        let before = free();
        let mut raw = std::ptr::null_mut();
        let limit = workspace_limit();
        unsafe {
            status::check(abi::apxinf_conv1d_prepare(
                ctx.runtime(),
                &normalized.spec,
                &normalized.bindings,
                limit,
                u32::from(normalized.accumulation == super::contracts::Conv1dAccumulation::OrderedF32),
                &mut raw,
            ))?;
        }
        let after_native = free();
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
                "[conv1d] sem={} dtype={} in={}x{} out={}x{} k={} stride={} groups={} direct_cl={} align={}/{}/{}/{} :: {} limit={}",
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
                s.input_alignment,
                s.weight_alignment,
                s.bias_alignment,
                s.output_alignment,
                text,
                limit
            );
        }
        if raw.is_null() {
            return Err(Error::Other(
                "Conv1d prepare returned null execution".into(),
            ));
        }
        // Relaxed sessions: do not retain operand storage on the cached
        // execution (see gemm_execution.rs for the full rationale). Provider
        // scratch is still retained because the native execution writes to it.
        let storage = if crate::workspace::is_relaxed_session_active() {
            Vec::new()
        } else {
            normalized.storage
        };
        let mut execution = Execution {
            raw,
            stream: ctx.shared_stream(),
            _storage: storage,
        };
        let bytes = unsafe { abi::apxinf_conv1d_scratch_bytes(raw) } as usize;
        if let Some(scratch) = crate::workspace::provider_scratch(ctx, bytes)? {
            unsafe {
                status::check(abi::apxinf_conv1d_bind_scratch(
                    raw,
                    scratch.ptr(),
                    scratch.len() as u64,
                ))?;
            }
            execution._storage.push(scratch);
        }
        if let (Some(before), Some(after_native), Some(after_bind)) = (before, after_native, free())
        {
            eprintln!(
                "[provider-memory] op=conv1d before={before} after_native={after_native} after_bind={after_bind} scratch={bytes} in_len={} in_channels={} out_channels={} kernel={} choice={text}",
                s.in_length, s.in_channels, s.out_channels, s.kernel
            );
        }
        let execution = Rc::new(execution);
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
