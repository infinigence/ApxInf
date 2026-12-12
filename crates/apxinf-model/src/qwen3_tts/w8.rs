//! Weight-only int8 copies of the decode projections.
//!
//! Every projection is streamed once per frame, so frame time is set by the
//! weight bytes. Quantizing the rank-2 BF16 weights per input channel halves
//! that traffic; the int8 GEMV folds the per-channel scale into the
//! activation and keeps the K reduction in FP32.
//!
//! Copies are keyed by the BF16 tensor they came from, because the projection
//! call sites only see the tensor. Every copy is built at model load, before
//! any graph capture: quantizing inside a capture would allocate on a
//! captured stream.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use apxinf_core::{Result, Storage, Tensor};
use apxinf_cuda_new::ops::quantization;
use apxinf_cuda_new::CudaContext as Context;

/// `APXINF_QWEN3TTS_W8=1` routes eligible single-row projections through the
/// int8 weight. Read once: a captured graph bakes in the branch it took.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APXINF_QWEN3TTS_W8")
            .map(|value| value == "1")
            .unwrap_or(false)
    })
}

/// Quantized values, per-input-channel scales, and the `[K, N]` shape they
/// were built from. The shape is part of the entry because a weight view
/// shares its storage address with the matrix it slices.
type Entry = (Tensor, Tensor, Vec<usize>);

fn registry() -> &'static Mutex<HashMap<usize, Entry>> {
    static REGISTRY: OnceLock<Mutex<HashMap<usize, Entry>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn guard() -> std::sync::MutexGuard<'static, HashMap<usize, Entry>> {
    match registry().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Device address of a tensor's storage. `None` for a host tensor, which the
/// projections never see.
fn key(weight: &Tensor) -> Option<usize> {
    match weight.storage() {
        Storage::Gpu { handle, .. } => Some(handle.ptr()),
        _ => None,
    }
}

/// Int8 weight and its per-input-channel scales, if this exact matrix has a
/// copy. A view of a registered weight must not match: its int8 operand
/// covers columns the view does not.
pub(crate) fn find(weight: &Tensor) -> Option<(Tensor, Tensor)> {
    let guard = guard();
    let (values, scales, dims) = guard.get(&key(weight)?)?;
    if dims.as_slice() != weight.shape().dims() {
        return None;
    }
    Some((values.clone(), scales.clone()))
}

/// Quantize a `[K, N]` BF16 weight per input channel and register the copy.
/// Load-time only: the caller must not be inside a graph capture.
pub(crate) fn register(ctx: &Context, weight: &Tensor) -> Result<()> {
    let address = key(weight)
        .ok_or_else(|| apxinf_core::Error::Other("INT8 weight must live on the device".into()))?;
    let quantized = quantization::quantize_rows_i8(ctx, weight)?;
    let dims = weight.shape().dims().to_vec();
    guard().insert(address, (quantized.values, quantized.scales, dims));
    Ok(())
}

pub(crate) fn clear() {
    guard().clear();
}
