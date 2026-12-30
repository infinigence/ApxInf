//! Bounded native 910B specializations.
use super::rope::{RopeArgs, RopeSemantic};
use crate::runtime::execution::context::AscendNewContext;
use apxinf_core::{DType, Device, Error, Result, Tensor};
use std::ffi::{c_char, c_void, CStr};

use super::norm::native::*;
use super::pointwise::native::*;
use super::attention::native::*;
use super::gemm::native::*;
use super::rope::native::*;
extern "C" {
    fn aclrtGetLastError(level: i32) -> i32;
    fn aclrtGetSocName() -> *const c_char;
    fn aclrtGetDeviceInfo(device_id: u32, attr: i32, value: *mut i64) -> i32;

}

// ── Process-stable fusion switches ─────────────────────────────────────
//
// The `910b-selective-int8` feature opts into the native path.
// `APXINF_910B_NONGEMM` overrides the default for all candidates, and an
// individual `APXINF_910B_*` variable set to "0" disables that candidate.
const QKV_BIAS_V2_MIN_ROWS: usize = 768;

fn is_910b() -> bool {
    let name = unsafe { aclrtGetSocName() };
    !name.is_null()
        && unsafe { CStr::from_ptr(name) }
            .to_bytes()
            .starts_with(b"Ascend910B")
}

fn flags() -> &'static std::collections::HashMap<&'static str, Option<bool>> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static CACHE: OnceLock<HashMap<&'static str, Option<bool>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let on = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|value| !matches!(value.as_str(), "0" | "false" | "off" | ""))
        };
        let master = if is_910b() {
            on("APXINF_910B_NONGEMM")
        } else {
            Some(false)
        };
        let mut map = HashMap::new();
        for (key, var) in [
            ("action_input_norm", "APXINF_910B_ACTION_INPUT_NORM"),
            ("action_euler", "APXINF_910B_ACTION_EULER"),
            ("overlap_qkv", "APXINF_910B_OVERLAP_QKV"),
            ("action_attention_output", "APXINF_910B_ACTION_ATTENTION_OUTPUT"),
            ("action_gate_up", "APXINF_910B_ACTION_GATE_UP"),
            ("action_down_split_k", "APXINF_910B_ACTION_DOWN_SPLIT_K"),
            ("small_mqa", "APXINF_910B_SMALL_MQA"),
            ("small_mqa_qk", "APXINF_910B_SMALL_MQA_QK"),
            ("small_mqa_pv", "APXINF_910B_SMALL_MQA_PV"),
            ("small_mqa_packed_value", "APXINF_910B_SMALL_MQA_PACKED_VALUE"),
            ("v_qkv_bias", "APXINF_910B_V_QKV_BIAS"),
            ("v_qkv_cube", "APXINF_910B_V_QKV_CUBE"),
            ("v_out_cube", "APXINF_910B_V_OUT_CUBE"),
            ("v_attention", "APXINF_910B_V_ATTENTION"),
            ("v_ffn_fuse", "APXINF_910B_V_FFN_FUSE"),
            ("v_fc1_addmm", "APXINF_910B_V_FC1_ADDMM"),
            ("v_fc1_cube", "APXINF_910B_V_FC1_CUBE"),
            ("v_fc2", "APXINF_910B_V_FC2"),
            ("v_add_layer_norm", "APXINF_910B_V_ADD_LAYER_NORM"),
            ("v_gelu_dynamic_quant", "APXINF_910B_V_GELU_DYNAMIC_QUANT"),
            ("v_ffn_padded", "APXINF_910B_V_FFN_PADDED"),
            ("l_dynamic_quant", "APXINF_910B_L_DYNAMIC_QUANT"),
            ("l_kv_direct", "APXINF_910B_L_KV_DIRECT"),
            ("l_rope_packed_prefix", "APXINF_910B_L_ROPE_PACKED_PREFIX"),
            ("l_rope_v2", "APXINF_910B_L_ROPE_V2"),
            ("v_bias_gelu", "APXINF_910B_V_BIAS_GELU"),
            ("v_qkv_bias_v2", "APXINF_910B_V_QKV_BIAS_V2"),
            ("l_geglu_v2", "APXINF_910B_L_GEGLU_V2"),
            ("l_geglu_dynamic_quant", "APXINF_910B_L_GEGLU_DYNAMIC_QUANT"),
            ("l_geglu_paired", "APXINF_910B_L_GEGLU_PAIRED"),
            ("l_down", "APXINF_910B_L_DOWN"),
            ("l_add_rms_dynamic_quant", "APXINF_910B_L_ADD_RMS_DYNAMIC_QUANT"),
            ("l_add_rounded_rms_norm", "APXINF_910B_L_ADD_ROUNDED_RMS_NORM"),
            ("narrow_geglu_v2", "APXINF_910B_NARROW_GEGLU_V2"),
        ] {
            let setting = if on(var) == Some(false) {
                Some(false)
            } else {
                master
            };
            map.insert(key, setting);
        }
        map.insert("master", master);
        map
    })
}

pub(crate) fn experiment_flag(name: &str) -> bool {
    fusion_flag(name, false)
}

fn fusion_flag(name: &str, default: bool) -> bool {
    flags()
        .get(name)
        .is_some_and(|setting| setting.unwrap_or(default))
}

/// Prefer adding vision bias during QKV splitting so the projection can use
/// the immutable-weight GEMM path.
pub fn prefer_qkv_bias_fusion(rows: usize) -> bool {
    fusion_flag("v_qkv_bias", rows >= QKV_BIAS_V2_MIN_ROWS)
}

/// Prefer fused vision residual and normalization for the measured INT8 geometry.
pub fn prefer_vision_ffn_fusion(rows: usize, width: usize, quantized_fc2: bool) -> bool {
    let measured = rows == 768 && width == 1152 && quantized_fc2 && supports_native_fusions();
    fusion_flag("v_ffn_fuse", measured)
}

/// Prefer the combined vision FC1 projection and bias on the measured geometry.
pub fn prefer_vision_fc1_addmm(input: &Tensor, weight: &Tensor) -> bool {
    input.shape().dims() == [768, 1152]
        && weight.shape().dims() == [1152, 4304]
        && supports_native_fusions()
        && fusion_flag("v_fc1_addmm", true)
}

/// Write language K/V directly into the padded cache for the measured W8A8 path.
pub fn prefer_language_kv_direct(padded_cache: bool, quantized_mlp: bool) -> bool {
    fusion_flag("l_kv_direct", padded_cache && quantized_mlp && supports_native_fusions())
}

/// The measured wide language GeGLU and quantizer geometry on the 910B4.
pub fn prefer_geglu_dynamic_quant(rows: usize, packed_cols: usize) -> bool {
    if (rows, packed_cols) != (951, 32768)
        || !fusion_flag("l_geglu_v2", true)
        || !fusion_flag("l_geglu_dynamic_quant", true)
    {
        return false;
    }
    supports_native_fusions()
}

#[cfg(apxinf_910b4_geglu_quant_vector)]
pub(super) fn prefer_geglu_paired_dynamic_quant(rows: usize, packed_cols: usize) -> bool {
    prefer_geglu_dynamic_quant(rows, packed_cols) && fusion_flag("l_geglu_paired", true)
}

pub(super) fn prefer_small_mqa() -> bool {
    supports_native_fusions() && fusion_flag("small_mqa", true)
}

#[cfg(apxinf_910b4_rope_vector)]
pub(super) fn prefer_packed_small_mqa_value() -> bool {
    prefer_small_mqa() && fusion_flag("small_mqa_packed_value", true)
}

#[cfg(apxinf_910b4_rope_vector)]
pub(super) fn prefer_rope_packed_prefix_value() -> bool {
    prefer_packed_small_mqa_value()
        && fusion_flag("l_rope_packed_prefix", true)
        && !experiment_flag("l_rope_v2")
}

pub(super) fn prefer_add_rms_dynamic_quant() -> bool {
    supports_native_fusions() && fusion_flag("l_add_rms_dynamic_quant", true)
}

pub(super) fn prefer_add_rounded_rms_norm() -> bool {
    supports_native_fusions() && fusion_flag("l_add_rounded_rms_norm", true)
}

pub(super) fn supports_native_fusions() -> bool {
    let name = unsafe { aclrtGetSocName() };
    if name.is_null() {
        return false;
    }
    let name = unsafe { CStr::from_ptr(name) }.to_bytes();
    if cfg!(apxinf_910b1) {
        name == b"Ascend910B1"
    } else {
        name.starts_with(b"Ascend910B4")
    }
}

fn supported(ctx: &AscendNewContext, tensors: &[&Tensor]) -> bool {
    tensors
        .iter()
        .all(|t| t.dtype() == DType::BF16 && t.device() == Device::Npu(ctx.device_id()))
}
fn ptr(t: &Tensor) -> Result<*mut c_void> {
    super::gemm::device_ptr(t).map(|p| p as *mut c_void)
}
fn status(code: i32) -> Result<()> {
    // ACL_RT_THREAD_LEVEL = 0; enqueue stays asynchronous.
    let code = if code == 0 {
        unsafe { aclrtGetLastError(0) }
    } else {
        code
    };
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Other(format!("910B fusion launch failed: {code}")))
    }
}
fn rows_1024(x: &Tensor) -> Option<u32> {
    let dims = x.shape().dims();
    if dims.last() != Some(&1024) || x.numel() == 0 {
        return None;
    }
    u32::try_from(x.numel() / 1024)
        .ok()
        .filter(|r| *r <= u32::MAX / 1024)
}
pub(super) fn try_adarms(
    ctx: &AscendNewContext,
    x: &Tensor,
    style: &Tensor,
    out: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    // Modulation may contain a third gate segment; AdaRMS reads only the first two.
    if !supported(ctx, &[x, style, out])
        || x.shape() != out.shape()
        || !(style.numel() == 2048 || style.numel() == 3072)
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    status(unsafe {
        launch_adarms(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(style)?,
            ptr(out)?,
            rows,
            1024,
            eps,
        )
    })?;
    Ok(true)
}
pub(super) fn try_gate(
    ctx: &AscendNewContext,
    x: &Tensor,
    style: &Tensor,
    residual: &Tensor,
    out: &Tensor,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    if !supported(ctx, &[x, style, residual, out])
        || x.shape() != out.shape()
        || x.shape() != residual.shape()
        || style.numel() != 3072
    {
        return Ok(false);
    }
    status(unsafe {
        launch_pointwise(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(style)?,
            ptr(residual)?,
            ptr(out)?,
            rows,
            1024,
            1,
        )
    })?;
    Ok(true)
}
/// iter_4: fused `ada_gate_residual` + `adaptive_rms_norm`.
///
/// BF16 action down-projection followed by gated residual and adaptive RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn try_action_down_gate(
    ctx: &AscendNewContext,
    activation: &Tensor,
    weight: &Tensor,
    version: super::gemm::WeightVersion,
    residual: &Tensor,
    gate: &Tensor,
    style: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    try_action_down_gate_with_scratch(
        ctx, activation, weight, version, residual, gate, style, eps, None,
    )
}

/// Caller-owned output buffers for successive ordered action down launches.
#[derive(Default)]
pub struct ActionDownScratch {
    #[cfg(apxinf_910b4_action_down)]
    outputs: Option<(Tensor, Tensor)>,
}

/// With scratch, the returned tensors share its storage. Order all consumers
/// before the next call that writes the same scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn try_action_down_gate_with_scratch(
    ctx: &AscendNewContext,
    activation: &Tensor,
    weight: &Tensor,
    version: super::gemm::WeightVersion,
    residual: &Tensor,
    gate: &Tensor,
    style: &Tensor,
    eps: f32,
    scratch: Option<&mut ActionDownScratch>,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(not(apxinf_910b4_action_down))]
    {
        let _ = (ctx, activation, weight, version, residual, gate, style, eps, scratch);
        Ok(None)
    }
    #[cfg(apxinf_910b4_action_down)]
    {
        const PARTIAL_BYTES: u64 = 2 * 50 * 1024 * 4;
        if !supports_native_fusions()
            || !fusion_flag("action_down_split_k", true)
            || activation.shape().dims() != [50, 4096]
            || weight.shape().dims() != [4096, 1024]
            || residual.shape().dims() != [50, 1024]
            || gate.numel() != 3072
            || !matches!(style.numel(), 2048 | 3072)
            || !eps.is_finite()
            || eps <= 0.0
            || !supported(ctx, &[activation, weight, residual, gate, style])
        {
            return Ok(None);
        }
        let packed = super::gemm::pack_bf16_l0b_weight(ctx, weight, version, 128)?;
        let allocate = || -> Result<(Tensor, Tensor)> {
            Ok((
                ctx.allocate_output(residual.shape().clone(), DType::BF16)?,
                ctx.allocate_output(residual.shape().clone(), DType::BF16)?,
            ))
        };
        let (hidden, normalized) = if let Some(scratch) = scratch {
            let outputs = match &mut scratch.outputs {
                Some(outputs) if outputs.0.device() == residual.device() => outputs,
                slot => slot.insert(allocate()?),
            };
            super::gemm::validate_bindings(
                ctx,
                &[activation, &packed, residual, gate, style],
                &[&outputs.0, &outputs.1],
            )?;
            outputs.clone()
        } else {
            allocate()?
        };
        let (a, b, r, g, s, h, n) = (
            ptr(activation)?, ptr(&packed)?, ptr(residual)?, ptr(gate)?, ptr(style)?,
            ptr(&hidden)?, ptr(&normalized)?,
        );
        // The session may reuse partials after both ordered launches have been enqueued.
        crate::runtime::acl_tensor::run_op(
            |bytes, _| {
                *bytes = PARTIAL_BYTES;
                0
            },
            |partials, _, _, stream| unsafe {
                launch_pi05_action_down_split_k(stream, a, b, partials);
                let code = aclrtGetLastError(0);
                if code != 0 {
                    return code;
                }
                launch_pi05_action_down_merge_norm(stream, partials, r, g, s, h, n, eps);
                aclrtGetLastError(0)
            },
            ctx.raw_stream(),
            "action_down_split_k",
        )
        .map_err(|err| Error::Other(format!("PI0.5 action down split-K: {err}")))?;
        Ok(Some((hidden, normalized)))
    }
}

/// Writes BOTH outputs (`hidden` = the gate residual, `normalized` = the norm). Returns false
/// when any input falls outside the fused kernel's contract so callers keep the two-kernel path.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_adarms_gate(
    ctx: &AscendNewContext,
    x: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    // A single row leaves 23 of the 24 blocks with an empty loop, and on this part the kernel
    // wrote nothing at all in that case (measured: rows=1 -> both outputs untouched, while
    // rows=50 and rows=183 match bit-exactly). The model only uses this path at 50 rows, so
    // short inputs keep the two-kernel route until that block-count edge case is understood.
    if rows < 8
        || !supported(
            ctx,
            &[x, residual, gate_style, norm_style, hidden, normalized],
        )
        || x.shape() != residual.shape()
        || x.shape() != hidden.shape()
        || x.shape() != normalized.shape()
        || gate_style.numel() != 3072
        || !(norm_style.numel() == 2048 || norm_style.numel() == 3072)
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    let stream = ctx.raw_stream();
    let x = ptr(x)?;
    let residual = ptr(residual)?;
    let gate_style = ptr(gate_style)?;
    let style = ptr(norm_style)?;
    let hidden = ptr(hidden)?;
    let normalized = ptr(normalized)?;

    #[cfg(apxinf_910b4_adarms_gate_vector)]
    if rows == 50 && supports_native_fusions() {
        status(unsafe {
            launch_adarms_gate_vector(stream, x, residual, gate_style, style, hidden, normalized, eps)
        })?;
        return Ok(true);
    }
    status(unsafe {
        launch_adarms_gate(stream, x, residual, gate_style, style, hidden, normalized, rows, 1024, eps)
    })?;
    Ok(true)
}
pub(super) fn supports_rope(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    let d = a.qkv.shape().dims();
    if !supported(ctx, &[a.qkv, a.q, a.k, a.v])
        || d.len() != 2
        || d[0] == 0
        || a.head_dim != 256
        || a.q_heads == 0
        || a.kv_heads == 0
    {
        return false;
    }
    let Some(heads) = a
        .kv_heads
        .checked_mul(2)
        .and_then(|k| a.q_heads.checked_add(k))
    else {
        return false;
    };
    // C5.9 fused_qkv_rope kernel contract: rows are tiled at most 4/block into
    // at most kAivCount blocks, each holding a [tileMax, width] row tile; the
    // host launcher rejects rows > 65535, so gate here to keep the unfused path.
    if heads > 16 || d[1] != heads * 256 || d[0] > 65535 || d[0] > u32::MAX as usize / (heads * 256)
    {
        return false;
    }
    let Some(kv_rows) = a.kv_output_offset.checked_add(d[0]) else {
        return false;
    };
    let Some(kv_elements) = kv_rows
        .checked_mul(a.kv_heads)
        .and_then(|n| n.checked_mul(256))
    else {
        return false;
    };
    a.q.numel() == d[0] * a.q_heads * 256
        && a.k.numel() >= kv_elements
        && a.v.numel() >= kv_elements
}
/// Trusted view of the caller's `AscendNewContext`.
///
/// `AscendNewContext` owns the ACL `AscendContext` privately but only exposes ACL handles
/// through the locking accessors (`raw_stream` / `ensure_context`). The runtime put the C ABI
/// back to its pre-amendment arity, so the own-flag has been removed and the type's layout is
/// again exactly what this crate lays out: `device_id` at offset 0 then the handle fields.
///
/// This trait is deliberately private and implemented only for `AscendNewContext`; nothing
/// outside the crate can mint it, so the view never applies to an unrelated type.
trait ContextLayout {
    /// Device ordinal of the ACL device currently bound to the calling thread.
    fn bound_device_id(&self) -> usize;
}

impl ContextLayout for AscendNewContext {
    fn bound_device_id(&self) -> usize {
        self.device_id()
    }
}

/// AIV (vector-core) count of the device bound to `ctx`, read from the ACL runtime.
///
/// `aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM (=201), &value)` is the ACL
/// runtime's own device query -- the same value `torch_npu` exposes as
/// `get_device_properties().vector_core_num`, and the same value the platform config INI
/// declares (`vector_core_cnt`, 64 on Ascend950PR_9589 / 40 on Ascend910B4). The native
/// launcher needs it to bound its launch dimension with the real device rather than a
/// compile-time constant (an AIV over-subscription on a device with fewer vector cores).
///
/// Invalid core counts are returned as errors.
fn device_vector_core_num(device_id: usize) -> Result<u32> {
    // ACL_DEV_ATTR_VECTOR_CORE_NUM, see include/acl/acl_rt.h (aclrtDevAttr).
    const ACL_DEV_ATTR_VECTOR_CORE_NUM: i32 = 201;
    let mut value: i64 = 0;
    let ret =
        unsafe { aclrtGetDeviceInfo(device_id as u32, ACL_DEV_ATTR_VECTOR_CORE_NUM, &mut value) };
    // iter_26: this used to return 0 on any failure and let each caller substitute a literal
    // (40 in geglu_blocks, 64 in the native `blocks_for_rows`). That quietly turned every
    // launch geometry back into a hard-coded constant on the devices where the query failed.
    // A failed query is a real error now: we do not know how many cores we have, so we must
    // not guess. Callers get the Result and propagate it.
    if ret != 0 {
        return Err(Error::Other(format!(
            "aclrtGetDeviceInfo(ACL_DEV_ATTR_VECTOR_CORE_NUM, device {device_id}) failed: ret={ret}"
        )));
    }
    if value <= 0 || value > u32::MAX as i64 {
        return Err(Error::Other(format!(
            "aclrtGetDeviceInfo(ACL_DEV_ATTR_VECTOR_CORE_NUM, device {device_id}) returned an \
             unusable core count: {value}"
        )));
    }
    Ok(value as u32)
}

fn vector_blocks(ctx: &AscendNewContext, rows: u32) -> Result<u32> {
    Ok(device_vector_core_num(ctx.device_id())?.min(rows))
}

/// Caller has checked supports_rope and holds cached cos/sin buffers alive.
pub(super) fn enqueue_rope(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    cos: usize,
    sin: usize,
) -> Result<()> {
    let offset = a.kv_output_offset * a.kv_heads * 256 * 2;
    let stream = ctx.raw_stream();
    let x = ptr(a.qkv)?;
    let q = ptr(a.q)?;
    let k = (super::gemm::device_ptr(a.k)? + offset) as *mut _;
    let v = (super::gemm::device_ptr(a.v)? + offset) as *mut _;
    let rows = a.qkv.shape().dims()[0] as u32;
    let cores = device_vector_core_num(ctx.bound_device_id())?;

    #[cfg(apxinf_910b4_rope_vector)]
    if supports_native_fusions() && a.q_heads == 8 && a.kv_heads == 1 && matches!(rows, 50 | 951) {
        let blocks = cores.min(if rows == 50 { 17 } else { 40 });
        return status(unsafe {
            launch_rope_vector(stream, x, cos as *mut _, sin as *mut _, q, k, v, rows, blocks)
        });
    }

    status(unsafe {
        launch_rope(
            stream,
            x,
            cos as *mut _,
            sin as *mut _,
            q,
            k,
            v,
            rows,
            a.q_heads as u32,
            a.kv_heads as u32,
            256,
            1,
            cores,
        )
    })
}

#[cfg(apxinf_910b4_rope_vector)]
pub(super) fn enqueue_rope_with_packed_action_value(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    packed_value: &Tensor,
    cos: usize,
    sin: usize,
    store_dense_value: bool,
) -> Result<()> {
    let row_bytes = 256 * DType::BF16.size_in_bytes();
    let nz_row_bytes = 16 * DType::BF16.size_in_bytes();
    let offset = a.kv_output_offset;
    let suffix = |tensor, row_bytes| -> Result<*mut c_void> {
        Ok((super::gemm::device_ptr(tensor)? + offset * row_bytes) as *mut _)
    };
    let dense_value = if store_dense_value {
        suffix(a.v, row_bytes)?
    } else {
        std::ptr::null_mut()
    };
    status(unsafe {
        launch_pi05_action_rope_packed_value(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut _,
            sin as *mut _,
            ptr(a.q)?,
            suffix(a.k, row_bytes)?,
            dense_value,
            suffix(packed_value, nz_row_bytes)?,
            vector_blocks(ctx, if store_dense_value { 17 } else { 20 })?,
        )
    })
}

#[cfg(apxinf_910b4_rope_vector)]
pub(super) fn enqueue_rope_with_packed_prefix_value(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    packed_value: &Tensor,
    cos: usize,
    sin: usize,
) -> Result<()> {
    let padded_shape = [super::attention::SMALL_MQA_PADDED_KEYS, 256];
    let clear_dense_tail = a.k.shape().dims() == padded_shape && a.v.shape().dims() == padded_shape;
    status(unsafe {
        launch_pi05_prefix_rope_packed_value(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut _,
            sin as *mut _,
            ptr(a.q)?,
            ptr(a.k)?,
            ptr(a.v)?,
            ptr(packed_value)?,
            clear_dense_tail,
            vector_blocks(ctx, 40)?,
        )
    })
}

#[cfg(apxinf_910b4_rope_vector)]
pub(super) fn enqueue_pack_padded_mqa_value(
    ctx: &AscendNewContext,
    value: &Tensor,
    packed_value: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_pi05_pack_prefix_value(ctx.raw_stream(), ptr(value)?, ptr(packed_value)?)
    })
}

/// Vision FC1 bias+GELU, bit-exact with Add->Gelu (real-op probe on 910B).
pub(super) fn supports_bias_gelu(
    ctx: &AscendNewContext,
    input: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> bool {
    let d = input.shape().dims();
    !d.is_empty()
        && d.len() >= 2
        && supported(ctx, &[input, bias, out])
        && input.shape() == out.shape()
        && bias.numel() == *d.last().unwrap()
        && bias.numel() % 16 == 0
        && input.numel() > 0
        && input.numel() <= u32::MAX as usize
        && *d.last().unwrap() <= 8192
}
pub(super) fn enqueue_bias_gelu(
    ctx: &AscendNewContext,
    input: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let d = input.shape().dims();
    let cols = *d.last().unwrap();
    let rows = input.numel() / cols;
    status(unsafe {
        launch_fused_bias_gelu(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(bias)?,
            ptr(out)?,
            rows as u32,
            cols as u32,
            vector_blocks(ctx, rows as u32)?,
        )
    })
}

/// Row-blocked variant for the long prefix cases. Rotated sweeps selected it
/// only at M=951 (3view); M=695 showed no trustworthy throughput gain, so the
/// 2view prefix and the action expert keep the original kernel.
pub(super) fn supports_rope_v2(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    supports_rope(ctx, a) && a.qkv.shape().dims()[0] >= 768
}

/// Caller has checked supports_rope_v2 and holds cached cos/sin buffers alive.
pub(super) fn enqueue_rope_v2(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    cos: usize,
    sin: usize,
) -> Result<()> {
    let offset = a.kv_output_offset * a.kv_heads * 256 * 2;
    status(unsafe {
        launch_rope_v2(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut _,
            sin as *mut _,
            ptr(a.q)?,
            (super::gemm::device_ptr(a.k)? + offset) as *mut _,
            (super::gemm::device_ptr(a.v)? + offset) as *mut _,
            a.qkv.shape().dims()[0] as u32,
            a.q_heads as u32,
            a.kv_heads as u32,
            256,
            1,
            vector_blocks(ctx, a.qkv.shape().dims()[0] as u32)?,
        )
    })
}

/// Return the biased action residual and its adaptive RMS normalization.
pub fn try_action_input_norm(
    ctx: &AscendNewContext,
    projection: &Tensor,
    bias: &Tensor,
    style: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(apxinf_910b4_action_input_norm)]
    if supports_native_fusions()
        && fusion_flag("action_input_norm", true)
        && projection.shape().dims() == [50, 1024]
        && bias.shape().dims() == [1024]
        && style.shape().dims() == [3072]
        && eps.is_finite()
        && eps > 0.0
        && supported(ctx, &[projection, bias, style])
    {
        let inputs = [ptr(projection)?, ptr(bias)?, ptr(style)?];
        if inputs.iter().all(|&address| (address as usize) % 32 == 0) {
            let hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
            let normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
            super::gemm::validate_bindings(ctx, &[projection, bias, style], &[&hidden, &normalized])?;
            status(unsafe {
                aclrtlaunch_pi05_action_input_norm(
                    18,
                    ctx.raw_stream(),
                    inputs[0],
                    inputs[1],
                    inputs[2],
                    ptr(&hidden)?,
                    ptr(&normalized)?,
                    eps,
                )
            })?;
            return Ok(Some((hidden, normalized)));
        }
    }
    let _ = (ctx, projection, bias, style, eps);
    Ok(None)
}

/// Enqueue the BF16 velocity-bias and Euler update for PI0.5 action geometry.
/// Returns false when the caller should use separate pointwise operations.
pub fn try_action_euler(
    ctx: &AscendNewContext,
    state: &Tensor,
    velocity: &Tensor,
    bias: &Tensor,
    output: &mut Tensor,
    dt: f32,
) -> Result<bool> {
    #[cfg(apxinf_910b4_action_euler)]
    if supports_native_fusions()
        && fusion_flag("action_euler", true)
        && [state, velocity, &*output]
            .iter()
            .all(|tensor| tensor.shape().dims() == [50, 32])
        && bias.shape().dims() == [32]
        && supported(ctx, &[state, velocity, bias, output])
    {
        super::gemm::validate_bindings(ctx, &[state, velocity, bias], &[output])?;
        let state = ptr(state)?;
        let velocity = ptr(velocity)?;
        let bias = ptr(bias)?;
        let output = ptr(output)?;
        if [state, velocity, bias, output]
            .iter()
            .all(|&address| (address as usize) % 32 == 0)
        {
            status(unsafe {
                aclrtlaunch_pi05_action_euler(
                    1, ctx.raw_stream(), state, velocity, bias, output, dt,
                )
            })?;
            return Ok(true);
        }
    }
    let _ = (ctx, state, velocity, bias, output, dt);
    Ok(false)
}

#[cfg(apxinf_910b4_action_gate_up)]
pub(super) enum ActionGeglu {
    Unavailable,
    Projected,
    Activated,
}

#[cfg(apxinf_910b4_action_gate_up)]
pub(super) fn try_action_geglu(
    ctx: &AscendNewContext,
    args: &super::gemm::GemmArgs<'_>,
    activated: &mut Tensor,
) -> Result<ActionGeglu> {
    use super::gemm::{GemmImpl, GemmQuantization, pack_bf16_l0b_weight, validate_bindings};

    let Some(version) = args.weight_version else {
        return Ok(ActionGeglu::Unavailable);
    };
    if args.a.shape().dims() != [50, 1024]
        || args.b.shape().dims() != [1024, 8192]
        || args.out.shape().dims() != [50, 8192]
        || !supported(ctx, &[args.a, args.b, args.out])
        || args.policy.impl_preference != GemmImpl::AclnnMatmul
        || !matches!(args.quantization, GemmQuantization::None)
        || args.alpha != 1.0
        || args.output_scale != 1.0
        || !supports_native_fusions()
        || !fusion_flag("action_gate_up", true)
    {
        return Ok(ActionGeglu::Unavailable);
    }
    validate_bindings(ctx, &[args.a, args.b], &[args.out])?;
    let packed = pack_bf16_l0b_weight(ctx, args.b, version, 256)?;
    #[cfg(apxinf_910b4_geglu_vector)]
    let tile_major = fusion_flag("narrow_geglu_v2", true) && vector_blocks(ctx, 24)? == 24;
    #[cfg(not(apxinf_910b4_geglu_vector))]
    let tile_major = false;
    let projected = ptr(args.out)?;
    let stream = ctx.raw_stream();
    unsafe { launch_action_gate_up_bf16(stream, ptr(args.a)?, ptr(&packed)?, projected, tile_major) };
    status(0)?;

    #[cfg(apxinf_910b4_geglu_vector)]
    if tile_major {
        unsafe { launch_action_geglu_tiled(stream, projected, ptr(activated)?) };
        status(0)?;
        return Ok(ActionGeglu::Activated);
    }

    Ok(ActionGeglu::Projected)
}

pub(super) fn try_geglu(
    ctx: &AscendNewContext,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dims = input.shape().dims();
    if !supported(ctx, &[input, output])
        || dims.len() != 2
        || !matches!(dims[1], 8192 | 32768)
        || dims[0] == 0
        || dims[0] > 4096
        || output.shape().dims() != [dims[0], dims[1] / 2]
        || input.numel() > u32::MAX as usize
    {
        return Ok(false);
    }
    #[cfg(apxinf_910b4_geglu_vector)]
    if dims == [50, 8192] && supports_native_fusions() && fusion_flag("narrow_geglu_v2", true) {
        status(unsafe {
            launch_geglu_vector(
                ctx.raw_stream(),
                ptr(input)?,
                ptr(output)?,
                50,
                4096,
                vector_blocks(ctx, 20)?,
            )
        })?;
        return Ok(true);
    }
    let pipelined_blocks =
        if dims[1] == 32768 && dims[0] >= 256 && fusion_flag("l_geglu_v2", true) {
            Some(vector_blocks(ctx, dims[0] as u32)?)
        } else if dims == [50, 8192] && fusion_flag("narrow_geglu_v2", true) {
            // The shared-library launch uses the tuned 15-block geometry.
            Some(vector_blocks(ctx, 15)?)
        } else {
            None
        };
    if let Some(blocks) = pipelined_blocks {
        status(unsafe {
            launch_geglu_v2_b(
                ctx.raw_stream(),
                ptr(input)?,
                ptr(output)?,
                dims[0] as u32,
                (dims[1] / 2) as u32,
                blocks,
            )
        })?;
        return Ok(true);
    }
    status(unsafe {
        launch_geglu(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(output)?,
            dims[0] as u32,
            (dims[1] / 2) as u32,
            geglu_blocks(ctx, dims[0], dims[1] / 2)?,
        )
    })?;
    Ok(true)
}

pub(super) fn enqueue_geglu_dynamic_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
    _paired: bool,
) -> Result<()> {
    let rows = input.shape().dims()[0] as u32;
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    let launch = if _paired {
        launch_geglu_paired_dynamic_quant_vector
    } else if supports_native_fusions() {
        launch_geglu_dynamic_quant_vector
    } else {
        launch_geglu_dynamic_quant
    };
    #[cfg(not(apxinf_910b4_geglu_quant_vector))]
    let launch = launch_geglu_dynamic_quant;
    status(unsafe {
        launch(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(codes)?,
            ptr(scales)?,
            rows,
            vector_blocks(ctx, rows)?,
        )
    })
}

/// The caller has validated a W8A8 GEMM with an immutable NZ weight.
#[cfg(apxinf_910b4_language_down)]
pub(super) fn try_language_down(
    ctx: &AscendNewContext,
    gemm: &super::gemm::GemmArgs<'_>,
    weight: &Tensor,
    rows: &Tensor,
    channels: &Tensor,
) -> Result<bool> {
    const BLOCKS: u32 = 20;
    if !fusion_flag("l_down", true)
        || gemm.a.shape().dims() != [951, 16384]
        || gemm.out.shape().dims() != [951, 2048]
        || gemm.out.dtype() != DType::BF16
        || gemm.policy.workspace_limit < w8a8_down_slot_bytes(BLOCKS) as usize
    {
        return Ok(false);
    }
    try_w8a8_down(
        ctx,
        [gemm.a, weight, rows, channels, gemm.out],
        BLOCKS,
        aclrtlaunch_pi05_language_down,
    )
}

/// The caller has validated the padded FC2 geometry and packed its weight to NZ.
#[cfg(apxinf_910b4_vision_gelu_quant)]
pub(super) fn try_vision_fc2(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    rows: &Tensor,
    channels: &Tensor,
    output: &Tensor,
) -> Result<bool> {
    if !fusion_flag("v_fc2", true) {
        return Ok(false);
    }
    try_w8a8_down(
        ctx,
        [input, weight, rows, channels, output],
        18,
        aclrtlaunch_pi05_vision_fc2,
    )
}

#[cfg(any(apxinf_910b4_language_down, apxinf_910b4_vision_gelu_quant))]
const fn w8a8_down_slot_bytes(blocks: u32) -> u64 {
    // Two INT32 tiles per block, as in native/910b/w8a8_down.h.
    blocks as u64 * 2 * 192 * 128 * size_of::<i32>() as u64
}

#[cfg(any(apxinf_910b4_language_down, apxinf_910b4_vision_gelu_quant))]
fn try_w8a8_down(
    ctx: &AscendNewContext,
    bindings: [&Tensor; 5],
    blocks: u32,
    launch: unsafe extern "C" fn(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        slots: *mut c_void,
        output: *mut c_void,
    ) -> i32,
) -> Result<bool> {
    let pool = crate::runtime::current_workspace_pool();
    if pool.is_null() || !supports_native_fusions() || vector_blocks(ctx, 2 * blocks)? != 2 * blocks {
        return Ok(false);
    }
    let [input, weight, rows, channels, out] = bindings;
    let [input, weight, rows, channels, out] =
        [ptr(input)?, ptr(weight)?, ptr(rows)?, ptr(channels)?, ptr(out)?];
    if [input, weight, rows, channels, out]
        .iter()
        .any(|&address| (address as usize) % 32 != 0)
    {
        return Ok(false);
    }

    // All slot accesses are ordered on the session stream. Keep overflow
    // allocations alive for the session or captured graph.
    let pool = unsafe { &*pool };
    let slot_bytes = w8a8_down_slot_bytes(blocks);
    let (slots, overflow) = pool.alloc(slot_bytes).map_err(Error::Other)?;
    if overflow {
        pool.register_overflow(slots, crate::runtime::capture_active());
    }
    let result = status(unsafe {
        launch(blocks, ctx.raw_stream(), input, weight, rows, channels, slots, out)
    });
    if !overflow {
        pool.rewind(slot_bytes);
    }
    result.map(|()| true)
}

/// The caller has validated the fixed [951, 32768] projection and the paired channel scales.
#[cfg(apxinf_910b4_geglu_quant_vector)]
pub(super) fn try_language_gate_up_geglu(
    ctx: &AscendNewContext,
    gemm: &super::gemm::GemmArgs<'_>,
    version: super::gemm::WeightVersion,
    channels: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<bool> {
    use super::gemm::GemmQuantization;

    const ROWS: u32 = 951;
    const CUBE_BLOCKS: u32 = 20;
    const VECTOR_BLOCKS: u32 = 2 * CUBE_BLOCKS;
    const ACTIVATED_BYTES: usize = ROWS as usize * 16384 * size_of::<u16>();
    // Reserve capacity for four 256-row slots per Cube. The mixed kernel
    // uses 192 rows per slot, leaving room to shift the accumulator ring.
    const SLOT_COUNT: usize = 4;
    const SLOT_BYTES: usize = CUBE_BLOCKS as usize * SLOT_COUNT * 256 * 128 * size_of::<i32>();
    const SLOT_USED_BYTES: usize = CUBE_BLOCKS as usize * SLOT_COUNT * 192 * 128 * size_of::<i32>();
    const SLOT_OFFSET: usize = 32 * 1024;
    // Match the quantizer row groups in native/910b/language_geglu_layout.h.
    const PARTIAL_BYTES: usize = (16384 / 64) * (VECTOR_BLOCKS as usize * 24) * size_of::<f32>();
    const _: () = assert!(
        SLOT_BYTES + PARTIAL_BYTES <= ACTIVATED_BYTES
            && SLOT_OFFSET + SLOT_USED_BYTES <= SLOT_BYTES
            && ACTIVATED_BYTES % 32 == 0
            && SLOT_BYTES % 32 == 0
            && SLOT_OFFSET % 32 == 0
    );

    let GemmQuantization::W8A8 { row_scales, .. } = gemm.quantization else {
        return Ok(false);
    };
    let [input, rows, channels, staging, codes, scales] = [
        ptr(gemm.a)?, ptr(row_scales)?, ptr(channels)?,
        ptr(gemm.out)?, ptr(codes)?, ptr(scales)?,
    ];
    if vector_blocks(ctx, VECTOR_BLOCKS)? != VECTOR_BLOCKS
        || [input, rows, channels, staging, codes, scales]
            .iter().any(|&address| (address as usize) % 32 != 0)
    {
        return Ok(false);
    }
    // Place compact BF16 activations, per-Cube INT32 slots and FP32 partial
    // maxima in three disjoint regions of the existing staging allocation.
    let slot_region = staging as usize + ACTIVATED_BYTES;
    let slots = (slot_region + SLOT_OFFSET) as *mut c_void;
    let partial_maxima = (slot_region + SLOT_BYTES) as *mut c_void;
    let weight = super::gemm::pack_language_gate_up_weight(ctx, gemm.b, version)?;
    let weight = ptr(&weight)?;
    let stream = ctx.raw_stream();
    status(unsafe {
        aclrtlaunch_pi05_language_gate_up_geglu(
            CUBE_BLOCKS, stream, input, weight, rows, channels, slots, staging, partial_maxima,
        )
    })?;
    status(unsafe {
        aclrtlaunch_pi05_quantize_rounded_geglu(
            VECTOR_BLOCKS, stream, staging, codes, scales, ROWS, partial_maxima,
        )
    })?;
    Ok(true)
}

#[cfg(apxinf_910b4_language_dynamic_quant)]
pub(super) fn prefer_language_dynamic_quant() -> bool {
    supports_native_fusions() && fusion_flag("l_dynamic_quant", true)
}

#[cfg(apxinf_910b4_language_dynamic_quant)]
pub(super) fn enqueue_language_dynamic_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<()> {
    unsafe { launch_language_dynamic_quant(ctx.raw_stream(), ptr(input)?, ptr(codes)?, ptr(scales)?) };
    status(0)
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
pub(super) fn prefer_vision_gelu_dynamic_quant() -> bool {
    supports_native_fusions() && fusion_flag("v_gelu_dynamic_quant", true)
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
pub(super) fn prefer_vision_ffn_padded() -> bool {
    prefer_vision_gelu_dynamic_quant() && fusion_flag("v_ffn_padded", true)
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
pub(super) fn prefer_vision_fc1_cube(input: &Tensor, output: &Tensor) -> Result<bool> {
    Ok(fusion_flag("v_fc1_cube", true)
        && ptr(input)? as usize % 32 == 0
        && ptr(output)? as usize % 32 == 0)
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
pub(super) fn enqueue_vision_fc1_cube(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    output: &mut Tensor,
) -> Result<()> {
    status(unsafe {
        aclrtlaunch_pi05_vision_fc1_cube(
            18, ctx.raw_stream(), ptr(input)?, ptr(weight)?, ptr(bias)?, ptr(output)?,
        )
    })
}

#[cfg(apxinf_910b4_vision_gelu_quant)]
pub(super) fn enqueue_vision_gelu_dynamic_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
    padded: bool,
) -> Result<()> {
    let launch = if padded {
        launch_vision_gelu_quant_padded
    } else {
        launch_vision_gelu_quant
    };
    unsafe { launch(ctx.raw_stream(), ptr(input)?, ptr(codes)?, ptr(scales)?) };
    status(0)
}

#[cfg(apxinf_910b4_vision_add_layer_norm)]
pub(super) fn try_vision_add_layer_norm(
    ctx: &AscendNewContext,
    args: &super::norm::BiasResidualLayerNormArgs<'_>,
) -> Result<bool> {
    let Some(bias) = args.bias else {
        return Ok(false);
    };
    let matrices = [args.input, args.residual, &*args.hidden, &*args.normalized];
    let vectors = [bias, args.weight, args.norm_bias];
    if !supports_native_fusions()
        || !fusion_flag("v_add_layer_norm", true)
        || !supported(ctx, &matrices)
        || !supported(ctx, &vectors)
        || matrices.iter().any(|t| t.shape().dims() != [768, 1152])
        || vectors.iter().any(|t| t.shape().dims() != [1152])
        || !args.eps.is_finite()
        || args.eps <= 0.0
        || args.output_scale != 1.0
    {
        return Ok(false);
    }
    super::gemm::validate_bindings(
        ctx,
        &[args.input, args.residual, bias, args.weight, args.norm_bias],
        &[args.hidden, args.normalized],
    )?;
    unsafe {
        launch_vision_add_layer_norm(
            ctx.raw_stream(),
            ptr(args.input)?,
            ptr(args.residual)?,
            ptr(bias)?,
            ptr(args.weight)?,
            ptr(args.norm_bias)?,
            ptr(args.hidden)?,
            ptr(args.normalized)?,
            args.eps,
        );
    }
    status(0)?;
    Ok(true)
}

pub(super) fn enqueue_add_rms_dynamic_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    out: &super::norm::AddRmsDynamicQuantOutput,
    eps: f32,
) -> Result<()> {
    let rows = input.shape().dims()[0] as u32;
    let blocks = vector_blocks(ctx, rows)?;
    #[cfg(apxinf_910b4_add_rms_dynamic_quant_vector)]
    return status(unsafe {
        aclrtlaunch_pi05_add_rms_dynamic_quant_vector(
            blocks,
            ctx.raw_stream(),
            ptr(input)?,
            ptr(residual)?,
            ptr(weight)?,
            ptr(&out.hidden)?,
            ptr(&out.codes)?,
            ptr(&out.scales)?,
            rows,
            eps,
        )
    });
    #[cfg(not(apxinf_910b4_add_rms_dynamic_quant_vector))]
    status(unsafe {
        launch_add_rms_dynamic_quant(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(residual)?,
            ptr(weight)?,
            ptr(&out.hidden)?,
            ptr(&out.codes)?,
            ptr(&out.scales)?,
            rows,
            eps,
            blocks,
        )
    })
}

pub(super) fn enqueue_add_rounded_rms_norm(
    ctx: &AscendNewContext,
    args: super::norm::BiasResidualRmsNormArgs<'_>,
) -> Result<()> {
    let rows = args.input.shape().dims()[0] as u32;
    #[cfg(apxinf_910b4_add_rounded_rms_norm_vector)]
    return status(unsafe {
        aclrtlaunch_pi05_add_rounded_rms_norm_vector(
            vector_blocks(ctx, rows)?,
            ctx.raw_stream(),
            ptr(args.input)?,
            ptr(args.residual)?,
            ptr(args.weight)?,
            ptr(args.hidden)?,
            ptr(args.normalized)?,
            rows,
            args.eps,
        )
    });
    #[cfg(not(apxinf_910b4_add_rounded_rms_norm_vector))]
    status(unsafe {
        launch_add_rounded_rms_norm(
            ctx.raw_stream(),
            ptr(args.input)?,
            ptr(args.residual)?,
            ptr(args.weight)?,
            ptr(args.hidden)?,
            ptr(args.normalized)?,
            rows,
            args.eps,
            vector_blocks(ctx, rows)?.min(32),
        )
    })
}

pub(super) fn try_padded_small_mqa_qk(
    ctx: &AscendNewContext,
    query: &Tensor,
    key: &Tensor,
    logits: &mut Tensor,
    overlaps_prefix: bool,
) -> Result<bool> {
    #[cfg(apxinf_910b4_small_mqa_qk)]
    if supports_native_fusions() && fusion_flag("small_mqa_qk", true) {
        // Early action shares Cube capacity with the prefix continuation.
        let blocks = if overlaps_prefix { 10 } else { 20 };
        status(unsafe {
            aclrtlaunch_pi05_padded_small_mqa_qk(
                blocks, ctx.raw_stream(), ptr(query)?, ptr(key)?, ptr(logits)?,
            )
        })?;
        return Ok(true);
    }
    let _ = (ctx, query, key, logits, overlaps_prefix);
    Ok(false)
}

/// Consume the validated padded probabilities and an NZ value cache.
pub(super) fn try_padded_small_mqa_pv(
    ctx: &AscendNewContext,
    probabilities: &Tensor,
    packed_value: &Tensor,
    output: &mut Tensor,
    overlaps_prefix: bool,
) -> Result<bool> {
    #[cfg(apxinf_910b4_small_mqa_pv)]
    if supports_native_fusions() && fusion_flag("small_mqa_pv", true) {
        let probabilities = ptr(probabilities)?;
        let packed_value = ptr(packed_value)?;
        let output = ptr(output)?;
        if [probabilities, packed_value, output]
            .iter()
            .all(|&ptr| (ptr as usize) % 32 == 0)
        {
            // The early action graph shares Cube capacity with the prefix continuation.
            // Its wider groups also halve duplicated probability reads across output columns.
            let blocks = if overlaps_prefix { 10 } else { 16 };
            status(unsafe {
                aclrtlaunch_pi05_padded_small_mqa_pv(
                    blocks, ctx.raw_stream(), probabilities, packed_value, output,
                )
            })?;
            return Ok(true);
        }
    }
    let _ = (ctx, probabilities, packed_value, output, overlaps_prefix);
    Ok(false)
}

/// Padded scores are replaced in place. Compact scores use a separate destination.
pub(super) fn enqueue_small_mqa_scaled_softmax(
    ctx: &AscendNewContext,
    logits: &mut Tensor,
    compact_probs: Option<&mut Tensor>,
    valid_prefix: Option<&crate::runtime::execution::buffer::AscendBuffer>,
) -> Result<()> {
    let input = ptr(logits)?;
    let padded = compact_probs.is_none();
    let output = match compact_probs {
        Some(probs) => ptr(probs)?,
        None => input,
    };
    if let Some(valid_prefix) = valid_prefix {
        if !padded {
            return Err(Error::Other("masked small MQA requires padded scores".into()));
        }
        return status(unsafe {
            launch_padded_small_mqa_dynamic_softmax(
                ctx.raw_stream(), input, output, valid_prefix.raw_ptr() as *mut c_void,
                vector_blocks(ctx, 32)?,
            )
        });
    }
    #[cfg(apxinf_910b4_small_mqa_softmax_vector)]
    if padded && supports_native_fusions() {
        return status(unsafe {
            launch_padded_small_mqa_scaled_softmax_vector(
                ctx.raw_stream(),
                input,
                output,
                vector_blocks(ctx, 40)?,
            )
        });
    }
    let launch: unsafe extern "C" fn(_, _, _, _) -> _ = if padded {
        launch_padded_small_mqa_scaled_softmax
    } else {
        launch_small_mqa_scaled_softmax
    };
    status(unsafe {
        launch(
            ctx.raw_stream(),
            input,
            output,
            vector_blocks(ctx, 32)?,
        )
    })
}

pub(super) fn enqueue_init_padded_small_mqa_cache(
    ctx: &AscendNewContext,
    key: &mut Tensor,
    value: &mut Tensor,
) -> Result<()> {
    status(unsafe { launch_init_padded_small_mqa_cache(ctx.raw_stream(), ptr(key)?, ptr(value)?) })
}

/// iter_5: block count for the geglu kernels.
///
/// The count used to be a flat 40 on every shape. Measured on this part (collected 96.46 us per
/// launch for the 951-row branch), sweeping blocks over the real workload:
///
///   blocks   24     32     40     48     56     64
///   us    120.59  93.01  75.24  63.98  58.75  90.00
///
/// so 40 left roughly a third of the machine idle while 64 over-subscribes and loses it again.
/// The best count tracks how many work units the shape actually has, capped by the live AIV
/// count.
///
/// The two branches are deliberately not treated alike: the wide branch (`cols == 16384`, 951
/// rows -> ~1900 units) is long enough that every extra core pays for itself, whereas the narrow
/// branch has 200 units in total and a launch wide enough to fill the machine just adds start-up
/// cost -- the same effect that made a 56-block adarms/pointwise launch 19-27% slower in iter_2.
fn geglu_blocks(ctx: &AscendNewContext, rows: usize, cols: usize) -> Result<u32> {
    // iter_26: this used to hard-cap the narrow branch at `aiv_budget = 40` (a literal borrowed
    // from the iter_5 scan table on the *wide* branch and never measured on the narrow one) and
    // to fall back to 40 when the device query failed. On this device the DiT branch has
    // rows=50, cols=4096 -> 50 work units, so the cap turned a 50-core workload into 40 blocks
    // (2 units on some cores, 1 on others).
    //
    // The geometry is now purely a function of the live device and the live shape: take the
    // real AIV count, and never launch more blocks than there is work for. `tile` only decides
    // how the work is counted, it no longer gates the block budget.
    let aiv = device_vector_core_num(ctx.bound_device_id())?;
    let tile = if cols % 8192 == 0 { 8192u32 } else { 4096u32 };
    let units = (rows as u32).saturating_mul((cols as u32 / tile).max(1));
    // iter_26: aim for two work units per core.
    //
    // The old code capped the narrow branch at a literal 40; this is the measured replacement.
    // Block-count scan on the DiT shape (50x4096, 50 units, 56 AIV on this device):
    //
    //   25 blocks -> 6.407 us   (2 units per core, balanced)   <- best
    //   40 blocks -> 6.640 us   (the old literal)
    //   50 blocks -> 7.574 us   (1 unit per core, 6 cores idle)
    //
    // So `min(units, aiv)` is the worst of the three: past one unit per core the split stops
    // paying, and finishing in a single round leaves nothing to hide the prologue behind. Two
    // units per core keeps every used core fed and still lets the last round overlap the first
    // one's drain. Above aiv*2 units the cap takes over and behaviour is unchanged (the LLM
    // shape, 1902 units, still gets all 56 cores).
    Ok((units / 2).max(1).min(aiv))
}

/// Reusable storage for native three-view vision attention.
#[derive(Default)]
pub struct VisionAttentionScratch {
    #[cfg(apxinf_910b4_vision_attention)]
    buffers: Option<VisionAttentionBuffers>,
}

#[cfg(apxinf_910b4_vision_attention)]
struct VisionAttentionBuffers {
    scores: Tensor,
    probabilities: Tensor,
    output: Tensor,
}

/// Unmasked vision attention for three independent 256-token views.
pub fn try_vision_attention(
    ctx: &AscendNewContext,
    qkv: [&Tensor; 3],
    policy: &super::attention::AttentionPolicy,
    scratch: &mut VisionAttentionScratch,
) -> Result<Option<Tensor>> {
    #[cfg(apxinf_910b4_vision_attention)]
    {
        use apxinf_core::Shape;

        const BLOCKS: usize = 20;
        const TILE_SLOTS: usize = 2;
        const TILE_ROWS: usize = 128;
        const VIEW_TOKENS: usize = 256;
        const BSND: [usize; 3] = [3 * VIEW_TOKENS, 16, 72];
        const WORKSPACE: usize = BLOCKS * TILE_SLOTS * TILE_ROWS * VIEW_TOKENS * (4 + 2);
        if !supports_native_fusions()
            || !fusion_flag("v_attention", true)
            || policy.workspace_limit < WORKSPACE
            || policy.deterministic
            || !supported(ctx, &qkv)
            || qkv.iter().any(|tensor| tensor.shape().dims() != BSND)
        {
            return Ok(None);
        }
        let [q, k, v] = [ptr(qkv[0])?, ptr(qkv[1])?, ptr(qkv[2])?];
        if [q, k, v].iter().any(|&address| address as usize % 32 != 0) {
            return Ok(None);
        }
        let buffers = match &mut scratch.buffers {
            Some(buffers) => buffers,
            None => {
                let tiles = Shape::new(vec![BLOCKS, TILE_SLOTS, TILE_ROWS, VIEW_TOKENS]);
                scratch.buffers.insert(VisionAttentionBuffers {
                    scores: ctx.allocate_output(tiles.clone(), DType::F32)?,
                    probabilities: ctx.allocate_output(tiles, DType::BF16)?,
                    output: ctx.allocate_output(Shape::new(BSND.to_vec()), DType::BF16)?,
                })
            }
        };
        super::gemm::validate_bindings(
            ctx,
            &qkv,
            &[&buffers.scores, &buffers.probabilities, &buffers.output],
        )?;
        status(unsafe {
            aclrtlaunch_pi05_vision_attention(
                BLOCKS as u32,
                ctx.raw_stream(),
                q,
                k,
                v,
                ptr(&buffers.scores)?,
                ptr(&buffers.probabilities)?,
                ptr(&buffers.output)?,
            )
        })?;
        return Ok(Some(buffers.output.clone()));
    }
    #[cfg(not(apxinf_910b4_vision_attention))]
    {
        let _ = (ctx, qkv, policy, scratch);
        Ok(None)
    }
}

/// Project BF16 QKV on the action stream while the language prefix continues.
pub fn try_overlap_qkv(ctx: &AscendNewContext, args: &super::gemm::GemmArgs<'_>) -> Result<bool> {
    #[cfg(apxinf_910b4_overlap_qkv)]
    {
        use super::gemm::{nz_bf16_weight, validate_bindings, GemmImpl, GemmQuantization};

        let Some(version) = args.weight_version else {
            return Ok(false);
        };
        if !supports_native_fusions()
            || !fusion_flag("overlap_qkv", true)
            || args.policy.impl_preference != GemmImpl::AclnnMatmul
            || args.policy.accumulation_dtype != DType::F32
            || args.policy.deterministic
            || !matches!(args.quantization, GemmQuantization::None)
            || args.alpha != 1.0
            || args.output_scale != 1.0
            || args.a.shape().dims() != [50, 1024]
            || args.b.shape().dims() != [1024, 2560]
            || args.out.shape().dims() != [50, 2560]
            || !supported(ctx, &[args.a, args.b, args.out])
        {
            return Ok(false);
        }
        let a = ptr(args.a)?;
        let out = ptr(args.out)?;
        if a as usize % 32 != 0 || out as usize % 32 != 0 {
            return Ok(false);
        }
        validate_bindings(ctx, &[args.a, args.b], &[args.out])?;
        let packed = nz_bf16_weight(ctx, args.b, version)?;
        status(unsafe {
            aclrtlaunch_pi05_overlap_qkv(10, ctx.raw_stream(), a, ptr(&packed)?, out)
        })?;
        Ok(true)
    }
    #[cfg(not(apxinf_910b4_overlap_qkv))]
    {
        let _ = (ctx, args);
        Ok(false)
    }
}

/// Project the serial BF16 action attention output before gated RMSNorm.
pub fn try_action_attention_output(
    ctx: &AscendNewContext,
    args: &super::gemm::GemmArgs<'_>,
) -> Result<bool> {
    #[cfg(apxinf_910b4_action_attention_output)]
    {
        use super::gemm::{
            nz_bf16_weight, pack_bf16_l0b_weight, validate_bindings, GemmImpl, GemmQuantization,
        };

        let Some(version) = args.weight_version else {
            return Ok(false);
        };
        if !supports_native_fusions()
            || !fusion_flag("action_attention_output", true)
            || args.policy.impl_preference != GemmImpl::AclnnMatmul
            || args.policy.accumulation_dtype != DType::F32
            || args.policy.deterministic
            || !matches!(args.quantization, GemmQuantization::None)
            || args.alpha != 1.0
            || args.output_scale != 1.0
            || args.a.shape().dims() != [50, 2048]
            || args.b.shape().dims() != [2048, 1024]
            || args.out.shape().dims() != [50, 1024]
            || !supported(ctx, &[args.a, args.b, args.out])
        {
            return Ok(false);
        }
        let a = ptr(args.a)?;
        let out = ptr(args.out)?;
        if a as usize % 32 != 0 || out as usize % 32 != 0 {
            return Ok(false);
        }
        validate_bindings(ctx, &[args.a, args.b], &[args.out])?;
        // Eager warmup takes the serial route. Staged capture also needs the
        // vendor NZ layout for the first-step layers that overlap the prefix.
        if !crate::runtime::capture_active() {
            nz_bf16_weight(ctx, args.b, version)?;
        }
        let packed = pack_bf16_l0b_weight(ctx, args.b, version, 64)?;
        status(unsafe {
            aclrtlaunch_pi05_action_attention_output(16, ctx.raw_stream(), a, ptr(&packed)?, out)
        })?;
        Ok(true)
    }
    #[cfg(not(apxinf_910b4_action_attention_output))]
    {
        let _ = (ctx, args);
        Ok(false)
    }
}

/// Project the fixed 910B4 vision attention output into BF16 before residual LayerNorm.
pub fn try_vision_out_cube(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    version: super::gemm::WeightVersion,
    policy: &super::gemm::GemmPolicy,
) -> Result<Option<Tensor>> {
    #[cfg(apxinf_910b4_vision_out_cube)]
    {
        use super::gemm::{nz_bf16_weight, validate_bindings, GemmImpl};

        if !supports_native_fusions()
            || !fusion_flag("v_out_cube", true)
            || policy.impl_preference != GemmImpl::AclnnMatmul
            || policy.accumulation_dtype != DType::F32
            || policy.deterministic
            || input.shape().dims() != [768, 1152]
            || weight.shape().dims() != [1152, 1152]
            || !supported(ctx, &[input, weight])
        {
            return Ok(None);
        }
        let a = ptr(input)?;
        if a as usize % 32 != 0 {
            return Ok(None);
        }
        let packed = nz_bf16_weight(ctx, weight, version)?;
        let output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
        validate_bindings(ctx, &[input, &packed], &[&output])?;
        status(unsafe {
            aclrtlaunch_pi05_vision_out_cube(
                18, ctx.raw_stream(), a, ptr(&packed)?, ptr(&output)?,
            )
        })?;
        return Ok(Some(output));
    }
    #[cfg(not(apxinf_910b4_vision_out_cube))]
    {
        let _ = (ctx, input, weight, version, policy);
        Ok(None)
    }
}

/// Project and add bias in FP32 before writing three BF16 vision QKV tensors.
pub fn try_vision_qkv_cube(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    version: super::gemm::WeightVersion,
    policy: &super::gemm::GemmPolicy,
    outputs: [&mut Tensor; 3],
) -> Result<bool> {
    #[cfg(apxinf_910b4_vision_qkv_cube)]
    {
        use super::gemm::{device_ptr, nz_bf16_weight, validate_bindings, GemmImpl};

        let [q, k, v] = outputs;
        if !supports_native_fusions()
            || !fusion_flag("v_qkv_cube", true)
            || policy.impl_preference != GemmImpl::AclnnMatmul
            || policy.accumulation_dtype != DType::F32
            || input.shape().dims() != [768, 1152]
            || weight.shape().dims() != [1152, 3456]
            || bias.shape().dims() != [3456]
            || [q.shape(), k.shape(), v.shape()].iter().any(|shape| shape.dims() != [768, 16, 72])
            || !supported(ctx, &[input, weight, bias, q, k, v])
        {
            return Ok(false);
        }
        validate_bindings(ctx, &[input, weight, bias], &[q, k, v])?;
        let [a, q, k, v] = [ptr(input)?, ptr(q)?, ptr(k)?, ptr(v)?];
        if [a, q, k, v].iter().any(|&address| address as usize % 32 != 0) {
            return Ok(false);
        }

        let packed = nz_bf16_weight(ctx, weight, version)?;
        let key = (device_ptr(bias)?, version.get(), 1, bias.numel(), 1, bias.numel(), 1);
        let cached = ctx.nz_weights.borrow().get(&key).map(|(_, widened)| widened.clone());
        let widened = match cached {
            Some(tensor) => tensor,
            None => {
                if crate::runtime::capture_active() {
                    return Err(Error::Other("vision QKV bias must prepare before capture".into()));
                }
                let buffer = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(
                    bias.numel() * DType::F32.size_in_bytes(), ctx.device_id(),
                )?;
                let mut tensor = ctx.retain_output(
                    &buffer.as_tensor(bias.shape().clone(), DType::F32)?,
                )?;
                super::shape_ops::cast(ctx, bias, DType::F32, &mut tensor)?;
                ctx.nz_weights.borrow_mut().insert(key, (bias.clone(), tensor.clone()));
                tensor
            }
        };
        status(unsafe {
            aclrtlaunch_pi05_vision_qkv_cube(
                18, ctx.raw_stream(), a, ptr(&packed)?, ptr(&widened)?, q, k, v,
            )
        })?;
        return Ok(true);
    }
    #[cfg(not(apxinf_910b4_vision_qkv_cube))]
    {
        let _ = (ctx, input, weight, bias, version, policy, outputs);
        Ok(false)
    }
}

/// Vision MHA QKV split + bias, one bounded pass over `[rows, (qh+2kh)*dim]`.
pub(super) fn supports_qkv_bias(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    if a.semantic != RopeSemantic::SplitQkvBias || a.kv_output_offset != 0 {
        return false;
    }
    let Some(bias) = a.bias else {
        return false;
    };
    let d = a.qkv.shape().dims();
    if !supported(ctx, &[a.qkv, bias, a.q, a.k, a.v])
        || d.len() != 2
        || d[0] == 0
        || a.head_dim == 0
        || a.q_heads == 0
        || a.kv_heads == 0
    {
        return false;
    }
    let Some(heads) = a
        .kv_heads
        .checked_mul(2)
        .and_then(|k| a.q_heads.checked_add(k))
    else {
        return false;
    };
    let Some(width) = heads.checked_mul(a.head_dim) else {
        return false;
    };
    if width > 4096
        || d[1] != width
        || bias.numel() != width
        || (a.q_heads * a.head_dim) % 16 != 0
        || (a.kv_heads * a.head_dim) % 16 != 0
        || d[0] > u32::MAX as usize / width
    {
        return false;
    }
    let row = |heads: usize, rows: usize| {
        rows.checked_mul(heads)
            .and_then(|n| n.checked_mul(a.head_dim))
    };
    row(a.q_heads, d[0]) == Some(a.q.numel())
        && row(a.kv_heads, d[0]).is_some_and(|n| a.k.numel() >= n)
        && row(a.kv_heads, d[0]).is_some_and(|n| a.v.numel() >= n)
}

/// Choose the row-blocked split+bias for large, supported vision shapes.
pub(super) fn use_qkv_bias_v2(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    fusion_flag("v_qkv_bias_v2", true)
        && supports_qkv_bias(ctx, a)
        && a.qkv.shape().dims()[0] >= QKV_BIAS_V2_MIN_ROWS
}

/// Caller has checked [`use_qkv_bias_v2`].
pub(super) fn enqueue_qkv_bias_v2(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> Result<()> {
    let bias = a
        .bias
        .ok_or_else(|| Error::Other("qkv_bias requires bias".into()))?;
    let rows = a.qkv.shape().dims()[0] as u32;
    let blocks = vector_blocks(ctx, rows)?;
    if rows == 768 && a.q_heads == 16 && a.kv_heads == 16 && a.head_dim == 72 && supports_native_fusions() {
        #[cfg(apxinf_910b4_vision_qkv_bias_vector)]
        return status(unsafe {
            aclrtlaunch_pi05_vision_qkv_bias_vector(
                blocks.min(36),
                ctx.raw_stream(),
                ptr(a.qkv)?,
                ptr(bias)?,
                ptr(a.q)?,
                ptr(a.k)?,
                ptr(a.v)?,
            )
        });
        #[cfg(not(apxinf_910b4_vision_qkv_bias_vector))]
        return status(unsafe {
            launch_vision_qkv_bias_batched(
                ctx.raw_stream(),
                ptr(a.qkv)?,
                ptr(bias)?,
                ptr(a.q)?,
                ptr(a.k)?,
                ptr(a.v)?,
                blocks,
            )
        });
    }
    status(unsafe {
        launch_qkv_bias_v2_b(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            ptr(bias)?,
            ptr(a.q)?,
            ptr(a.k)?,
            ptr(a.v)?,
            rows,
            a.q_heads as u32,
            a.kv_heads as u32,
            a.head_dim as u32,
            blocks,
        )
    })
}

/// Caller has checked [`supports_qkv_bias`]; bias must be present.
pub(super) fn enqueue_qkv_bias(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> Result<()> {
    let bias = a
        .bias
        .ok_or_else(|| Error::Other("qkv_bias requires bias".into()))?;
    status(unsafe {
        launch_qkv_bias(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            ptr(bias)?,
            ptr(a.q)?,
            ptr(a.k)?,
            ptr(a.v)?,
            a.qkv.shape().dims()[0] as u32,
            a.q_heads as u32,
            a.kv_heads as u32,
            a.head_dim as u32,
            vector_blocks(ctx, a.qkv.shape().dims()[0] as u32)?,
        )
    })
}
