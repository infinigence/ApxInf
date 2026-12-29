#[cfg(test)]
use std::ffi::CStr;
use std::ffi::CString;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Error, Result};

use super::contracts::Normalized;
use crate::ffi::abi::{attention as abi, status};
use crate::{CudaBuffer, CudaContext};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Shape {
    spec: abi::Spec,
    device: usize,
    stream: usize,
    scale: u32,
    output_scale: u32,
    workspace_limit: u64,
    graph_safe: bool,
    deterministic: bool,
    online_tune: bool,
    allow_fallback: bool,
    cache_dir: Option<String>,
}

/// Operand addresses that come out of a pooled arena; they do not recur
/// across traversals of a relaxed session.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Pooled {
    query: usize,
    key: usize,
    value: usize,
    offsets: usize,
    decode_meta: usize,
    output: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExecutionKey {
    shape: Shape,
    pooled: Pooled,
}

impl ExecutionKey {
    fn new(ctx: &CudaContext, normalized: &Normalized) -> Self {
        Self {
            shape: Shape {
                spec: normalized.spec,
                device: ctx.device_id(),
                stream: normalized.bindings.stream as usize,
                scale: normalized.bindings.scale.to_bits(),
                output_scale: normalized.bindings.output_scale.to_bits(),
                workspace_limit: normalized.policy.workspace_limit as u64,
                graph_safe: normalized.policy.graph_safe,
                deterministic: normalized.policy.deterministic,
                online_tune: normalized.policy.online_tune,
                allow_fallback: normalized.policy.allow_fallback,
                cache_dir: normalized.policy.cache_dir.clone(),
            },
            pooled: Pooled {
                query: normalized.bindings.query as usize,
                key: normalized.bindings.key as usize,
                value: normalized.bindings.value as usize,
                offsets: normalized.bindings.offsets as usize,
                decode_meta: normalized.bindings.decode_meta as usize,
                output: normalized.bindings.output as usize,
            },
        }
    }

    /// True when this key and `other` describe the same native execution and
    /// can only differ in the pooled operand addresses (`query`, `key`,
    /// `value`, `offsets`, `decode_meta`, `output`). Used by relaxed-session
    /// eviction: the older entry is bound to pooled addresses that will not
    /// recur, so it can never hit again.
    fn same_execution_shape(&self, other: &Self) -> bool {
        self.shape == other.shape
    }
}

pub(crate) struct Execution {
    raw: abi::Execution,
    stream: Arc<crate::CudaStream>,
    _storage: Vec<CudaBuffer>,
    _resources: Vec<Rc<dyn std::any::Any>>,
    #[cfg(test)]
    summary: String,
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        unsafe { abi::apxinf_attention_destroy(self.raw) }
    }
}

pub(crate) fn prepare(ctx: &CudaContext, normalized: Normalized) -> Result<Rc<Execution>> {
    let key = ExecutionKey::new(ctx, &normalized);
    if let Some(execution) = crate::workspace::lookup_execution(&key) {
        crate::ops::pipeline_stats::record_attention_hit();
        crate::workspace::use_execution(&execution)?;
        return Ok(execution);
    }
    crate::ops::pipeline_stats::record_attention_miss();
    // Relaxed sessions: the pooled operand addresses in this key will not
    // recur on later traversals, so any cached entry with the same execution
    // shape is permanently stale — it can never hit again while it pins a
    // native workspace. Evict it now instead of letting one accumulate per
    // traversal.
    if crate::workspace::is_relaxed_session_active() {
        let _ = crate::workspace::with_execution_cache::<ExecutionKey, Execution, ()>(|map| {
            let retained = map.len();
            map.retain(|k, _| !(k.same_execution_shape(&key) && *k != key));
            crate::ops::pipeline_stats::record_attention_evicted((retained - map.len()) as u64);
        });
    }
    if !crate::workspace::may_prepare_native_resources() {
        return Err(Error::Other(
            "Attention execution cache miss during capture; prepare the same bindings first".into(),
        ));
    }

    let cache = normalized
        .policy
        .cache_dir
        .as_ref()
        .map(|path| CString::new(path.as_str()))
        .transpose()
        .map_err(|_| Error::Other("cache path contains NUL".into()))?;
    let policy = abi::Policy {
        workspace_limit: normalized.policy.workspace_limit as u64,
        online_tune: normalized.policy.online_tune as u32,
        allow_fallback: normalized.policy.allow_fallback as u32,
        graph_safe: normalized.policy.graph_safe as u32,
        deterministic: normalized.policy.deterministic as u32,
        cache_dir: cache
            .as_ref()
            .map_or(std::ptr::null(), |path| path.as_ptr()),
    };
    let mut raw = std::ptr::null_mut();
    unsafe {
        status::check(abi::apxinf_attention_prepare(
            ctx.runtime(),
            &normalized.spec,
            &policy,
            &normalized.bindings,
            &mut raw,
        ))?;
    }
    if raw.is_null() {
        return Err(Error::Other(
            "native Attention prepare returned a null execution".into(),
        ));
    }
    // Relaxed sessions: do not retain operand storage on the cached
    // execution (see gemm_execution.rs for the full rationale — key hits
    // imply identical buffers at identical addresses; retention would pin
    // pool blocks and starve the cache). Strict/capture sessions keep it.
    let retained_storage = if crate::workspace::is_relaxed_session_active() {
        Vec::new()
    } else {
        normalized
            .storage
            .iter()
            .map(CudaBuffer::retained_for_execution)
            .collect()
    };
    #[cfg(test)]
    let summary = unsafe { CStr::from_ptr(abi::apxinf_attention_summary(raw)) }
        .to_string_lossy()
        .into_owned();
    let mut execution = Execution {
        raw,
        stream: ctx.shared_stream(),
        _storage: retained_storage,
        _resources: normalized.resources,
        #[cfg(test)]
        summary,
        _not_send: PhantomData,
    };
    let scratch_bytes = unsafe { abi::apxinf_attention_scratch_bytes(raw) } as usize;
    if let Some(scratch) = crate::workspace::provider_scratch(ctx, scratch_bytes)? {
        // Attention prepare only allocates scratch (it runs no kernels), so
        // the private buffers are quiesced and rebinding is safe here. See
        // framework::Scratch::bind for the full contract.
        unsafe {
            status::check(abi::apxinf_attention_bind_scratch(
                raw,
                scratch.ptr(),
                scratch.len() as u64,
            ))?;
        }
        execution._storage.push(scratch);
    }
    let execution = Rc::new(execution);
    crate::workspace::store_execution(key, Rc::clone(&execution));
    crate::workspace::use_execution(&execution)?;
    Ok(execution)
}

pub(crate) fn execute(ctx: &CudaContext, normalized: Normalized) -> Result<()> {
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    let execution = prepare(ctx, normalized)?;
    crate::workspace::validate_capture_target(
        execution.stream.device(),
        execution.stream.handle() as usize,
    )?;
    execution.stream.set_current_device().map_err(Error::Cuda)?;
    unsafe { status::check(abi::apxinf_attention_enqueue(execution.raw))? };
    // Prepared attention resources and outputs remain owned by the active
    // session; stream order is sufficient until the model synchronizes at its
    // session boundary. Per-op synchronization here serializes graph prep.
    if crate::workspace::is_capturing() || crate::workspace::has_active_session() {
        Ok(())
    } else {
        ctx.synchronize().map_err(Error::Cuda)
    }
}

#[cfg(test)]
impl Execution {
    pub(crate) fn summary(&self) -> &str {
        &self.summary
    }

    pub(crate) fn enqueue_for_test(&self) -> Result<()> {
        self.stream.set_current_device().map_err(Error::Cuda)?;
        unsafe { status::check(abi::apxinf_attention_enqueue(self.raw)) }
    }
}

#[cfg(test)]
pub(crate) fn validate_candidates(
    ctx: &CudaContext,
    normalized: &Normalized,
    expected: &[f32],
) -> Result<()> {
    let expected_len = (normalized.spec.batch as usize)
        .checked_mul(normalized.spec.query_tokens as usize)
        .and_then(|value| value.checked_mul(normalized.spec.query_heads as usize))
        .and_then(|value| value.checked_mul(normalized.spec.head_dim as usize))
        .ok_or_else(|| Error::Other("Attention validation output size overflow".into()))?;
    if expected.len() != expected_len || expected.iter().any(|value| !value.is_finite()) {
        return Err(Error::Other(
            "Attention validation output does not match the L3 semantic".into(),
        ));
    }
    let cache = normalized
        .policy
        .cache_dir
        .as_ref()
        .map(|path| CString::new(path.as_str()))
        .transpose()
        .map_err(|_| Error::Other("cache path contains NUL".into()))?;
    let policy = abi::Policy {
        workspace_limit: normalized.policy.workspace_limit as u64,
        online_tune: normalized.policy.online_tune as u32,
        allow_fallback: normalized.policy.allow_fallback as u32,
        graph_safe: normalized.policy.graph_safe as u32,
        deterministic: normalized.policy.deterministic as u32,
        cache_dir: cache
            .as_ref()
            .map_or(std::ptr::null(), |path| path.as_ptr()),
    };
    unsafe {
        status::check(abi::apxinf_attention_test_validate_candidates(
            ctx.runtime(),
            &normalized.spec,
            &policy,
            &normalized.bindings,
            expected.as_ptr(),
            expected.len() as u64,
        ))
    }
}
