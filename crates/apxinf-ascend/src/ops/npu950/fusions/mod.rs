//! Private, bounded BF16 specializations; unsupported shapes use ACLNN.
use super::rope::{RopeArgs, RopeSemantic};
use crate::runtime::execution::context::AscendNewContext;
use apxinf_core::{DType, Device, Error, Result, Tensor};
use std::ffi::{c_char, c_void, CStr};

use super::pointwise::native::*;
use super::norm::native::*;
use super::rope::native::*;
/// CATLASS (dlopen) fused-kernel launcher entries, ported for the 950
/// CATLASS GEMM library (`APXINF_CATLASS_GEMM_SO`). Every launcher stays gated
/// by `cfg(apxinf_catlass_gemm)`, which build.rs sets only when that library
/// was built; without it the module compiles to a few unused native twins and
/// changes no behaviour.
#[cfg(feature = "950-mxfp4")]
mod catlass;

// Re-export, one by one, the catlass entries consumed by the GEMM / pointwise
// / norm op layers. A glob would also widen this module's own native twins.
#[cfg(apxinf_catlass_gemm)]
pub(super) use catlass::{
    try_action_add_rms, try_action_attn_pv_quant, try_action_gateup, try_action_gateup_geglu,
    try_action_qkv, try_action_splitk, try_action_splitk_norm, try_euler_update, try_qkv_rope,
    try_vision_fc,
};
// MXFP4 launchers that have no local wrapper in this module; the rest
// are defined below as `try_*` wrappers that forward to `catlass::`.
#[cfg(feature = "950-mxfp4")]
pub(super) use catlass::{
    try_action_attn_fused, try_action_qk_softmax, try_action_qkv_mx_split_rope, try_dynamic_mx_quant_fast, try_geglu_mx_quant_cat, try_layernorm_mx_quant_cat, try_vit_gelu_pad_mx_quant_cat,
};

extern "C" {
    fn aclrtGetLastError(level: i32) -> i32;
    fn aclrtGetSocName() -> *const c_char;
    fn aclrtGetDeviceInfo(device_id: u32, attr: i32, value: *mut i64) -> i32;
    #[cfg(feature = "950-mxfp4")]
    fn launch_geglu_mx_quant(
        stream: *mut c_void,
        x: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;
    #[cfg(feature = "950-mxfp4")]
    fn launch_vit_gelu_pad_mx_quant(
        stream: *mut c_void,
        x: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        blocks: u32,
    ) -> i32;
    #[cfg(feature = "950-mxfp4")]
    fn launch_dit_gate_add_rmsnorm_mx_quant(
        stream: *mut c_void,
        proj: *mut c_void,
        gate: *mut c_void,
        residual: *mut c_void,
        gamma: *mut c_void,
        hidden_out: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
}

// ── Experiment switches (opt-in, process-stable) ──────────────────────
//
// The enclosing `910b-fusions` feature remains the main opt-in. Inside it,
// each non-GEMM candidate keeps its own switch so baseline behaviour can be
// restored and each change can be attributed. `APXINF_950_NONGEMM=1` arms
// the candidates; individual `APXINF_950_*` variables set to "0" disable one.
fn is_950() -> bool {
    let name = unsafe { aclrtGetSocName() };
    !name.is_null()
        && unsafe { CStr::from_ptr(name) }
            .to_bytes()
            .starts_with(b"Ascend950")
}

fn flags() -> &'static std::collections::HashMap<&'static str, bool> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static CACHE: OnceLock<HashMap<&'static str, bool>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let on = |name: &str, default: bool| match std::env::var(name) {
            Ok(value) => !matches!(value.as_str(), "0" | "false" | "off" | ""),
            Err(_) => default,
        };
        let master = on("APXINF_950_NONGEMM", true) && is_950();
        let mut map = HashMap::new();
        for (key, var) in [
            ("v_qkv_bias", "APXINF_950_V_QKV_BIAS"),
            ("v_ffn_fuse", "APXINF_950_V_FFN_FUSE"),
            ("l_kv_direct", "APXINF_950_L_KV_DIRECT"),
            ("l_rope_v2", "APXINF_950_L_ROPE_V2"),
            ("v_bias_gelu", "APXINF_950_V_BIAS_GELU"),
            ("v_qkv_bias_v2", "APXINF_950_V_QKV_BIAS_V2"),
            ("l_geglu_v2", "APXINF_950_L_GEGLU_V2"),
        ] {
            // r8 probe: isolate the one measured-positive candidate. The other
            // 950 non-GEMM switches measured neutral-to-negative when armed.
            map.insert(key, master && on(var, key == "l_geglu_v2"));
        }
        map.insert("master", master);
        map
    })
}

pub(crate) fn experiment_flag(name: &str) -> bool {
    flags().get(name).copied().unwrap_or(false)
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
        Err(Error::Other(format!("950 fusion launch failed: {code}")))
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
/// Block count for the AdaRMS launch family.
///
/// iter_16 probe: the launchers used to hardcode 24 blocks (a 910B-era AIV
/// count) on every shape. The action-expert shape is rows=50 with 56 AIV on
/// this 950PR, so each used core ran 2-3 rows serially while more than half the
/// vector cores sat idle. The kernel walks rows with a block stride, so the
/// launched grid directly trades per-core row count against start-up cost.
/// `APXINF_950_ADARMS_BLOCKS` overrides the count for the screening scan.
fn adarms_blocks(ctx: &AscendNewContext, rows: u32) -> Result<u32> {
    if let Ok(value) = std::env::var("APXINF_950_ADARMS_BLOCKS") {
        if let Ok(requested) = value.parse::<u32>() {
            if requested > 0 {
                // Never launch empty blocks: rows=1 with 24 blocks was observed
                // to write nothing at all.
                return Ok(requested.min(rows).max(1));
            }
        }
    }
    let aiv = device_vector_core_num(ctx.bound_device_id())?;
    // Measured block-count scan on the real action-expert shape (rows=50,
    // cols=1024, 56 AIV on this 950PR), median of three fresh processes:
    //
    //   8 -> 28.354 ms   18 -> 27.392 ms   32 -> 27.348 ms
    //  12 -> 27.668 ms   20 -> 27.268 ms   40 -> 27.526 ms
    //  16 -> 27.461 ms   22 -> 27.333 ms   48 -> 27.744 ms
    //  24 -> 27.354 ms (old literal)       50 -> 27.864 ms
    //
    // Startup dominates this kernel: each block re-fetches the invariant
    // gate/scale/shift segments and re-initialises its UB, so a wider grid costs
    // more than the row-stride parallelism it buys. Twenty blocks (2-3 rows per
    // block) is the measured minimum for this shape. Tiny shapes keep one row
    // per block, and shapes outside the scanned range keep the old 24-block
    // literal so no unmeasured geometry is changed.
    let blocks = if rows < 16 {
        rows
    } else if rows <= 128 {
        // Round-0029 scan of the double-buffered RegBase cast-codes kernel:
        // 50-row shape optimum is 8 blocks (3.44 us isolated vs 4.36 us at 14).
        8
    } else {
        24
    };
    Ok(blocks.min(aiv).max(1).min(rows))
}

/// Fused single-launch BF16 Euler update for the [50,32] action state.
pub(super) fn try_action_euler(
    ctx: &AscendNewContext,
    state: &Tensor,
    velocity: &Tensor,
    out: &Tensor,
    dt: f32,
) -> Result<bool> {
    if !supported(ctx, &[state, velocity, out])
        || state.shape().dims() != [50, 32]
        || velocity.shape() != state.shape()
        || out.shape() != state.shape()
        || !dt.is_finite()
    {
        return Ok(false);
    }
    status(unsafe {
        launch_euler_update_bf16(
            ctx.raw_stream(),
            ptr(state)?,
            ptr(velocity)?,
            ptr(out)?,
            dt,
        )
    })?;
    Ok(true)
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
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}
/// Round-0030: RegBase adaptive RMS norm producing both the normalized BF16
/// output and cast-only F8 codes, used by the first action-expert layer so its
/// QKV projection consumes codes without a standalone Cast launch.
pub(super) fn try_adarms_cast_codes(
    ctx: &AscendNewContext,
    x: &Tensor,
    style: &Tensor,
    normalized: &Tensor,
    codes: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    if rows < 8
        || !supported(ctx, &[x, style, normalized])
        || x.shape() != normalized.shape()
        || codes.dtype() != DType::F8E4M3
        || codes.shape() != normalized.shape()
        || codes.device() != Device::Npu(ctx.device_id())
        || !(style.numel() == 2048 || style.numel() == 3072)
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    status(unsafe {
        launch_adarms_cast_codes_reg(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(style)?,
            ptr(normalized)?,
            ptr(codes)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}

/// Cast-only AdaRMS codes without the unused normalized BF16 output. Used by
/// the action-expert layer-0 attention norm whose QKV consumes only `codes`.
pub(super) fn try_adarms_cast_codes_only(
    ctx: &AscendNewContext,
    x: &Tensor,
    style: &Tensor,
    codes: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    if rows < 8
        || !supported(ctx, &[x, style])
        || codes.dtype() != DType::F8E4M3
        || codes.shape() != x.shape()
        || codes.device() != Device::Npu(ctx.device_id())
        || !(style.numel() == 2048 || style.numel() == 3072)
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    status(unsafe {
        launch_adarms_cast_codes_only_reg(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(style)?,
            ptr(codes)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}

/// AdaRMS gate + hidden + normalized BF16 without the unused F8 codes.
/// Used by the last action-expert layer whose output feeds `action_out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_adarms_gate_cast_norm(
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
    let all_bf16 = [x, residual, gate_style, norm_style, hidden, normalized]
        .iter()
        .all(|t| t.dtype() == DType::BF16 && t.device() == Device::Npu(ctx.device_id()));
    if rows < 8
        || !all_bf16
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
    status(unsafe {
        launch_adarms_gate_cast_norm_reg(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(residual)?,
            ptr(gate_style)?,
            ptr(norm_style)?,
            ptr(hidden)?,
            ptr(normalized)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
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
    status(unsafe {
        launch_adarms_gate(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(residual)?,
            ptr(gate_style)?,
            ptr(norm_style)?,
            ptr(hidden)?,
            ptr(normalized)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}
/// iter_13: `try_adarms_gate` with an additional per-token FP8 quantization of
/// `normalized` (`codes[M,cols]` F8E4M3, `scales[M]` F32). Used by the action
/// expert so its gate/up projection no longer needs a separate DynamicQuant.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_adarms_gate_quant(
    ctx: &AscendNewContext,
    x: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    let all_bf16 = [x, residual, gate_style, norm_style, hidden, normalized]
        .iter()
        .all(|t| t.dtype() == DType::BF16 && t.device() == Device::Npu(ctx.device_id()));
    if rows < 8
        || !all_bf16
        || codes.dtype() != DType::F8E4M3
        || codes.shape() != normalized.shape()
        || codes.device() != Device::Npu(ctx.device_id())
        || scales.dtype() != DType::F32
        || scales.shape().dims() != [rows as usize]
        || scales.device() != Device::Npu(ctx.device_id())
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
    status(unsafe {
        launch_adarms_gate_quant(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(residual)?,
            ptr(gate_style)?,
            ptr(norm_style)?,
            ptr(hidden)?,
            ptr(normalized)?,
            ptr(codes)?,
            ptr(scales)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}

/// Round-0021: cast-only sibling of `try_adarms_gate_quant` for weights whose
/// channel scales use the INT64 cast-only form. The normalized row is RMS-scaled
/// to roughly unit magnitude, so the per-token absmax rescale is redundant for
/// E4M3 relative precision; dropping it removes a reduction and rescale chain
/// from every action-expert layer.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_adarms_gate_cast(
    ctx: &AscendNewContext,
    x: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    codes: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    let all_bf16 = [x, residual, gate_style, norm_style, hidden, normalized]
        .iter()
        .all(|t| t.dtype() == DType::BF16 && t.device() == Device::Npu(ctx.device_id()));
    if rows < 8
        || !all_bf16
        || codes.dtype() != DType::F8E4M3
        || codes.shape() != normalized.shape()
        || codes.device() != Device::Npu(ctx.device_id())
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
    status(unsafe {
        launch_adarms_gate_cast_reg(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(residual)?,
            ptr(gate_style)?,
            ptr(norm_style)?,
            ptr(hidden)?,
            ptr(normalized)?,
            ptr(codes)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}

/// Round-0025: cast-only sibling that also skips the normalized BF16 output.
/// Used by callers whose next consumer consumes only `codes` (FP8 QKV/gate-up)
/// and `hidden` (the residual stream).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_adarms_gate_cast_codes(
    ctx: &AscendNewContext,
    x: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    codes: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    let all_bf16 = [x, residual, gate_style, norm_style, hidden, normalized]
        .iter()
        .all(|t| t.dtype() == DType::BF16 && t.device() == Device::Npu(ctx.device_id()));
    if rows < 8
        || !all_bf16
        || codes.dtype() != DType::F8E4M3
        || codes.shape() != normalized.shape()
        || codes.device() != Device::Npu(ctx.device_id())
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
    status(unsafe {
        launch_adarms_gate_cast_codes_v2(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(residual)?,
            ptr(gate_style)?,
            ptr(norm_style)?,
            ptr(hidden)?,
            ptr(codes)?,
            rows,
            1024,
            eps,
            adarms_blocks(ctx, rows)?,
        )
    })?;
    Ok(true)
}

pub(super) fn supports_rope(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    let d = a.qkv.shape().dims();
    if !supported(ctx, &[a.qkv, a.q, a.k, a.v])
        || d.len() != 2
        || d[0] == 0
        || a.head_dim != 256
        || (a.q_heads == 0
            && !matches!(a.semantic, crate::ops::npu950::rope::RopeSemantic::SplitKvRope))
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
    (a.q_heads == 0 || a.q.numel() == d[0] * a.q_heads * 256)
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
    let rows = a.qkv.shape().dims()[0] as u32;
    // The expert RoPE shape (rows=50) is launch-bound: the retained launcher
    // filled all 56 AIV cores although only 50 rows exist, and each block
    // re-fetches the same cos/sin segment. A measured scan (three fresh
    // processes per point, 60 iterations) gave medians 26.790 / 26.827 /
    // 26.891 / 26.886 ms for 12 / 14 / 16 / all-AIV blocks on dev6, so tiny
    // shapes use 12 blocks (the floor for identical binaries was ~0.02 ms).
    // Language (951 rows -> rope_v2) and vision (768 rows) keep every AIV.
    let blocks = if rows <= 128 {
        // Round-0034 isolated scan on the paired theta kernel (50-row action
        // shape, 11 graph-batch runs): 9 blocks 4.27 us vs 12 blocks 4.39 us.
        9u32.min(rows).max(1)
    } else {
        device_vector_core_num(ctx.bound_device_id())?
    };
    status(unsafe {
        launch_rope(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut _,
            sin as *mut _,
            ptr(a.q)?,
            (super::gemm::device_ptr(a.k)? + offset) as *mut _,
            (super::gemm::device_ptr(a.v)? + offset) as *mut _,
            rows,
            a.q_heads as u32,
            a.kv_heads as u32,
            256,
            1,
            blocks,
        )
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
    if experiment_flag("l_geglu_v2") && dims[1] == 32768 && dims[0] >= 256 {
        status(unsafe {
            launch_geglu_v2_b(
                ctx.raw_stream(),
                ptr(input)?,
                ptr(output)?,
                dims[0] as u32,
                (dims[1] / 2) as u32,
                vector_blocks(ctx, dims[0] as u32)?,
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
            // iter_15: same work-unit rule as the BF16 GeGLU path. The expert
            // shape (50x4096 -> 50 units) measured 25 blocks at 6.407 us vs
            // 50 blocks at 7.574 us; the language shape (951x16384 -> 1902
            // units) stays at the live AIV count.
            geglu_blocks(ctx, dims[0], dims[1] / 2)?,
        )
    })?;
    Ok(true)
}

/// GeGLU that writes F8_E4M3 codes instead of BF16 (MLP down-projection
/// input). Same kernel contract as `try_geglu`, without the separate Cast.
pub(super) fn try_geglu_f8(
    ctx: &AscendNewContext,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dims = input.shape().dims();
    if !supported(ctx, &[input])
        || dims.len() != 2
        // The language MLP emits cols=32768; the now-FP8 action expert MLP
        // emits cols=8192 (both gate/up halves of mlp_dim=4096). The kernel's
        // 4096-element tile handles either width.
        || !matches!(dims[1], 8192 | 32768)
        || dims[0] == 0
        || dims[0] > 4096
        || output.dtype() != DType::F8E4M3
        || output.shape().dims() != [dims[0], dims[1] / 2]
        || output.device() != Device::Npu(ctx.device_id())
    {
        return Ok(false);
    }
    let cols = dims[1] / 2;
    let tile = if cols % 16384 == 0 { 16384 } else if cols % 8192 == 0 { 8192 } else { 4096 };
    let blocks = if cols == 4096 && dims[0] <= 128 {
        // Round-0034 isolated scan on the 50x4096 shape: 18 blocks 4.85 us
        // vs 20 blocks 5.10 us (min of 11 graph-batch runs).
        18_u32.min(dims[0] as u32).max(1)
    } else {
        vector_blocks(ctx, dims[0] as u32)?
    };
    status(unsafe {
        launch_geglu_f8_reg(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(output)?,
            dims[0] as u32,
            cols as u32,
            tile,
            blocks,
        )
    })?;
    Ok(true)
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
    if cols == 4096 {
        // Expert-only override: the language branch (cols=16384) must keep its
        // all-AIV grid.
        if let Ok(value) = std::env::var("APXINF_950_GEGLU_BLOCKS") {
            if let Ok(requested) = value.parse::<u32>() {
                if requested > 0 {
                    return Ok(requested);
                }
            }
        }
    }
    let aiv = device_vector_core_num(ctx.bound_device_id())?;
    // iter_16: measured scan on the action-expert F8 GeGLU shape (rows=50,
    // cols=4096 -> 50 units), median of fresh processes:
    //
    //   8 -> 27.428 ms   12 -> 27.220 ms   20 -> 27.238 ms
    //  10 -> 27.247 ms   14 -> 27.182 ms   25 -> 27.264 ms (old rule)
    //                   16 -> 27.205 ms   30 -> 27.266 ms
    //
    // Startup again dominates; ~3.5 rows per block is the measured minimum.
    // Keep every other shape on the existing work-unit rule.
    if cols == 4096 && rows <= 128 {
        // iter_27: the expert GeGLU branch measured consistently faster at 20
        // blocks than at the derived 14 on the fixed 50-row replay (three
        // fresh-process pairs, 25.666 vs 25.759 ms combined with the language
        // norm fold). Keep the two-units-per-core floor for other row counts.
        return Ok(20_u32.min(rows as u32).max(1).min(aiv));
    }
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

/// Row-blocked QKV split+bias. Rotated operator sweeps selected it only for
/// the 768-row (3view) vision shape; 512 rows keeps the original kernel.
pub(super) fn supports_qkv_bias_v2(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    supports_qkv_bias(ctx, a) && a.qkv.shape().dims()[0] >= 768
}

/// Caller has checked [`supports_qkv_bias_v2`].
pub(super) fn enqueue_qkv_bias_v2(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> Result<()> {
    let bias = a
        .bias
        .ok_or_else(|| Error::Other("qkv_bias requires bias".into()))?;
    status(unsafe {
        launch_qkv_bias_v2_b(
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

// ── BF16 native GEMM family ───────────────────────────────────────────
//
// The BF16 build runs one kernel per stage of its timeline (action
// QKV/gate-up/down/output, the language QKV/gate-up/down trio, vision
// QKV/FC1 and the norm+Euler fold), carried by
// `libapxinf_950_bf16opt_kernels.so`. These launchers are additive: the FP8
// entry points above keep working unchanged.

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_vision_fc1_gelu_bf16(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        output: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_vision_fc1_gelu(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    output: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_vision_fc1_gelu_bf16(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(bias)?,
            ptr(output)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_vision_fc1_gelu_norm_bf16(
        stream: *mut c_void,
        x1: *mut c_void,
        residual: *mut c_void,
        proj_bias: *mut c_void,
        gamma: *mut c_void,
        beta: *mut c_void,
        hidden_out: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        output: *mut c_void,
        eps: f32,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_vision_fc1_gelu_norm(
    ctx: &AscendNewContext,
    x1: &Tensor,
    residual: &Tensor,
    proj_bias: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
    hidden_out: &Tensor,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    output: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_vision_fc1_gelu_norm_bf16(
            ctx.raw_stream(),
            ptr(x1)?,
            ptr(residual)?,
            ptr(proj_bias)?,
            ptr(gamma)?,
            ptr(beta)?,
            ptr(hidden_out)?,
            ptr(normalized)?,
            ptr(weight)?,
            ptr(bias)?,
            ptr(output)?,
            eps,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_lm_gate_up_geglu(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_lm_down_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_action_output_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_vision_qkv_split_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        out_q: *mut c_void,
        out_k: *mut c_void,
        out_v: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_vision_qkv_split_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_vision_qkv_split_950(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(bias)?,
            ptr(q)?,
            ptr(k)?,
            ptr(v)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_vision_qkv_split_norm_950(
        stream: *mut c_void,
        x1: *mut c_void,
        residual: *mut c_void,
        proj_bias: *mut c_void,
        gamma: *mut c_void,
        beta: *mut c_void,
        hidden_out: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        out_q: *mut c_void,
        out_k: *mut c_void,
        out_v: *mut c_void,
        eps: f32,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_vision_qkv_split_norm_950(
    ctx: &AscendNewContext,
    x1: &Tensor,
    residual: &Tensor,
    proj_bias: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
    hidden_out: &Tensor,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_vision_qkv_split_norm_950(
            ctx.raw_stream(),
            ptr(x1)?,
            ptr(residual)?,
            ptr(proj_bias)?,
            ptr(gamma)?,
            ptr(beta)?,
            ptr(hidden_out)?,
            ptr(normalized)?,
            ptr(weight)?,
            ptr(bias)?,
            ptr(q)?,
            ptr(k)?,
            ptr(v)?,
            eps,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_language_out_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_language_out_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    out: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_language_out_950(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(out)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_output_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    out: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_action_output_950(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(out)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_lm_down_950(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    out: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_lm_down_950(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(out)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_lm_gate_up_geglu(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    output: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_lm_gate_up_geglu(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(output)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_lm_qkv_rope(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_lm_qkv_rope(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_lm_qkv_rope(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            cos as *mut c_void,
            sin as *mut c_void,
            ptr(q)?,
            ptr(key_cache)?,
            ptr(value_cache)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_action_qkv_rope(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
    ) -> i32;
    fn launch_action_norm_qkv_rope(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate: *mut c_void,
        nweight: *mut c_void,
        hidden: *mut c_void,
        eps: f32,
    ) -> i32;
    fn launch_action_norm_only_qkv_rope(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        x: *mut c_void,
        nweight: *mut c_void,
        eps: f32,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_qkv_rope(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    key_cache_ptr: usize,
    value_cache_ptr: usize,
) -> Result<()> {
    status(unsafe {
        launch_action_qkv_rope(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(weight)?,
            ptr(bias)?,
            cos as *mut c_void,
            sin as *mut c_void,
            ptr(q)?,
            key_cache_ptr as *mut c_void,
            value_cache_ptr as *mut c_void,
        )
    })
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_norm_qkv_rope(
    ctx: &AscendNewContext,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    key_cache_ptr: usize,
    value_cache_ptr: usize,
    x: &Tensor,
    residual: &Tensor,
    gate: &Tensor,
    nweight: &Tensor,
    hidden: &Tensor,
    eps: f32,
) -> Result<()> {
    status(unsafe {
        launch_action_norm_qkv_rope(
            ctx.raw_stream(),
            ptr(normalized)?,
            ptr(weight)?,
            ptr(bias)?,
            cos as *mut c_void,
            sin as *mut c_void,
            ptr(q)?,
            key_cache_ptr as *mut c_void,
            value_cache_ptr as *mut c_void,
            ptr(x)?,
            ptr(residual)?,
            ptr(gate)?,
            ptr(nweight)?,
            ptr(hidden)?,
            eps,
        )
    })
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_norm_only_qkv_rope(
    ctx: &AscendNewContext,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    key_cache_ptr: usize,
    value_cache_ptr: usize,
    x: &Tensor,
    nweight: &Tensor,
    eps: f32,
) -> Result<()> {
    status(unsafe {
        launch_action_norm_only_qkv_rope(
            ctx.raw_stream(),
            ptr(normalized)?,
            ptr(weight)?,
            ptr(bias)?,
            cos as *mut c_void,
            sin as *mut c_void,
            ptr(q)?,
            key_cache_ptr as *mut c_void,
            value_cache_ptr as *mut c_void,
            ptr(x)?,
            ptr(nweight)?,
            eps,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_action_down_geglu(
        stream: *mut c_void,
        gate_up: *mut c_void,
        bias: *mut c_void,
        activated: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_down_geglu(
    ctx: &AscendNewContext,
    gate_up: &Tensor,
    bias: Option<&Tensor>,
    activated: &Tensor,
    weight: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let bias_ptr = match bias {
        Some(b) => ptr(b)?,
        None => std::ptr::null_mut(),
    };
    status(unsafe {
        launch_action_down_geglu(
            ctx.raw_stream(),
            ptr(gate_up)?,
            bias_ptr,
            ptr(activated)?,
            ptr(weight)?,
            ptr(out)?,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_action_out_norm_euler(
        stream: *mut c_void,
        projected: *mut c_void,
        gate: *mut c_void,
        residual: *mut c_void,
        norm_weight: *mut c_void,
        normalized: *mut c_void,
        gemm_weight: *mut c_void,
        bias: *mut c_void,
        state: *mut c_void,
        updated: *mut c_void,
        eps: f32,
        dt: f32,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_out_norm_euler(
    ctx: &AscendNewContext,
    projected: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    gemm_weight: &Tensor,
    bias: &Tensor,
    state: &Tensor,
    dt: f32,
    normalized: &Tensor,
    updated: &Tensor,
) -> Result<()> {
    status(unsafe {
        launch_action_out_norm_euler(
            ctx.raw_stream(),
            ptr(projected)?,
            ptr(gate)?,
            ptr(residual)?,
            ptr(norm_weight)?,
            ptr(normalized)?,
            ptr(gemm_weight)?,
            ptr(bias)?,
            ptr(state)?,
            ptr(updated)?,
            eps,
            dt,
        )
    })
}

#[cfg(feature = "950-bf16")]
extern "C" {
    fn launch_action_gate_up_norm(
        stream: *mut c_void,
        projected: *mut c_void,
        residual: *mut c_void,
        gate: *mut c_void,
        norm_weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        out: *mut c_void,
        eps: f32,
    ) -> i32;
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_action_gate_up_norm(
    ctx: &AscendNewContext,
    projected: &Tensor,
    residual: &Tensor,
    gate: &Tensor,
    norm_weight: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &Tensor,
    eps: f32,
) -> Result<()> {
    status(unsafe {
        launch_action_gate_up_norm(
            ctx.raw_stream(),
            ptr(projected)?,
            ptr(residual)?,
            ptr(gate)?,
            ptr(norm_weight)?,
            ptr(hidden)?,
            ptr(normalized)?,
            ptr(weight)?,
            ptr(bias)?,
            ptr(out)?,
            eps,
        )
    })
}

#[cfg(feature = "950-bf16")]
pub(super) fn enqueue_lm_gate_up_geglu_gelu_mul(
    ctx: &AscendNewContext,
    input: &Tensor,
    output: &Tensor,
    rows: usize,
) -> Result<()> {
    let in_shape = apxinf_core::Shape::new(vec![rows * 128, 256]);
    let out_shape = apxinf_core::Shape::new(vec![rows * 128, 128]);
    let acl_in = crate::runtime::acl_tensor::AclTensor::from_device(
        super::gemm::device_ptr(input)?,
        &in_shape,
        DType::BF16,
    );
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(
        super::gemm::device_ptr(output)?,
        &out_shape,
        DType::BF16,
    );
    let approximate = std::ffi::CString::new("tanh").unwrap();
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeluMulGetWorkspaceSize(
                acl_in.raw(),
                approximate.as_ptr(),
                acl_out.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeluMul(ws, size, exec, s)
        },
        ctx.raw_stream(),
        "aclnnGeluMul (LM fallback)",
    )
    .map_err(|e| Error::Other(format!("aclnnGeluMul LM fallback: {e}")))
}

#[cfg(feature = "950-bf16")]
pub(super) fn try_gate_residual_rms(
    ctx: &AscendNewContext,
    x: &Tensor,
    residual: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    if rows == 0
        || !supported(ctx, &[x, residual, gate, weight, hidden, normalized])
        || x.shape() != residual.shape()
        || x.shape() != hidden.shape()
        || x.shape() != normalized.shape()
        || gate.numel() != 1024
        || weight.numel() != 1024
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    status(unsafe {
        launch_gate_residual_rms(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(residual)?,
            ptr(gate)?,
            ptr(weight)?,
            ptr(hidden)?,
            ptr(normalized)?,
            rows,
            1024,
            eps,
            gate_blocks(),
        )
    })?;
    Ok(true)
}

#[cfg(feature = "950-bf16")]
fn gate_blocks() -> u32 {
    // 50 rows over 16 blocks: 12 blocks take 4 rows and 1 takes 2.
    // Full-model paired A/B against 18 blocks: +0.069 ms median (4/4 wins).
    16
}

// ── MXFP4 launcher wrappers (950-mxfp4 build) ─────────────────────────────
// Each entry forwards to the CATLASS launcher in `catlass.rs` and returns
// Ok(false) when the shape/pointer contract does not match, so callers can
// fall back to the plain multi-op path. Gated by `apxinf_catlass_gemm`.
/// Fused Vision MXFP4 QKV GEMM + bias + SplitV. Returns Ok(false) when shape
/// or pointer contracts do not match, so callers fall back to the split path.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_vision_qkv_split_mx(
    ctx: &AscendNewContext,
    input_codes: &Tensor,
    input_scales: &Tensor,
    weights_codes: &Tensor,
    weights_scales: &Tensor,
    bias: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: usize,
    kdim: usize,
    n: usize,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor| t.device() == dev;
    if !on_dev(input_codes) || !on_dev(input_scales) || !on_dev(weights_codes)
        || !on_dev(weights_scales) || !on_dev(bias) || !on_dev(q) || !on_dev(k)
        || !on_dev(v)
        || input_codes.dtype() != DType::E2M1Pair
        || input_scales.dtype() != DType::E8M0
        || weights_codes.dtype() != DType::E2M1Pair
        || weights_scales.dtype() != DType::E8M0
        || bias.dtype() != DType::BF16
        || q.dtype() != DType::BF16 || k.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || rows == 0 || kdim % 64 != 0 || n != 3456
        || bias.numel() != n
        || q.numel() != rows * 1152
        || k.numel() != rows * 1152
        || v.numel() != rows * 1152
    {
        return Ok(false);
    }
    catlass::try_vision_qkv_split_mx(
        ctx, input_codes, input_scales, weights_codes, weights_scales, bias,
        q, k, v, rows, kdim, n,
    )
}

/// Fused Vision residual-add + LayerNorm + MX quant. Returns Ok(false) when
/// geometry is unsupported so the caller keeps the multi-op path.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_layernorm_mx_quant(
    ctx: &AscendNewContext,
    x1: &Tensor,
    x2: Option<&Tensor>,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    hidden_out: Option<&Tensor>,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor| t.device() == dev;
    if !supported(ctx, &[x1, gamma, beta])
        || !on_dev(codes) || !on_dev(scales)
        || x1.dtype() != DType::BF16
        || gamma.dtype() != DType::BF16
        || beta.dtype() != DType::BF16
        || codes.dtype() != DType::E2M1Pair
        || scales.dtype() != DType::E8M0
        || cols != 1152
        || rows == 0
        || x1.shape().dims() != [rows, cols]
        || gamma.numel() != cols
        || beta.numel() != cols
        || codes.size_in_bytes() < rows * cols / 2
        || scales.size_in_bytes() < rows * cols / 32
    {
        return Ok(false);
    }
    if let Some(t) = x2 {
        if t.dtype() != DType::BF16 || t.shape().dims() != [rows, cols] || !on_dev(t) {
            return Ok(false);
        }
    }
    if let Some(t) = pbias {
        if t.dtype() != DType::BF16 || t.numel() != cols || !on_dev(t) {
            return Ok(false);
        }
    }
    if let Some(t) = hidden_out {
        if t.dtype() != DType::BF16 || t.shape().dims() != [rows, cols] || !on_dev(t) {
            return Ok(false);
        }
    }
    catlass::try_layernorm_mx_quant_cat(
        ctx, x1, x2, pbias, gamma, beta, hidden_out, codes, scales, rows, cols, eps,
    )
}

/// Fused Vision MXFP4 GEMM + residual-add + LayerNorm + MX quant.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_vision_gemm_layernorm_mx_quant(
    ctx: &AscendNewContext,
    variant: i32,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    proj_hidden: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
) -> Result<bool> {
    if !supported(ctx, &[residual, gamma, beta, proj_hidden]) {
        return Ok(false);
    }
    catlass::try_vision_gemm_layernorm_mx_quant(
        ctx, variant, a_codes, a_scales, b_codes, b_scales, bias, residual, pbias,
        gamma, beta, proj_hidden, codes, scales, rows, k,
    )
}

/// Fused language-prefix MXFP4 QKV GEMM + split + RoPE.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_language_qkv_mx_split_rope(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    k_ptr: usize,
    v_ptr: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    catlass::try_language_qkv_mx_split_rope(
        ctx, a_codes, a_scales, b_codes, b_scales, cos, sin, q, k_ptr, v_ptr, rows, k, n,
    )
}

/// GeGLU + activation MX quant for the MXFP4 path. `input` is the
/// `[rows, 2*cols]` BF16 QMM output; writes packed E2M1 codes (`[rows, cols/2]`)
/// and E8M0 scales (`[rows, cols/32]`) into the head of the provided buffers.
/// Row-wise BF16 -> MXFP4 activation quant (native), returns false on any
/// geometry/dtype mismatch so the caller keeps the aclnn DynamicMxQuant path.
pub(super) fn try_dynamic_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
) -> Result<bool> {
    if input.dtype() != DType::BF16
        || codes.dtype() != DType::E2M1Pair
        || scales.dtype() != DType::E8M0
        || !supported(ctx, &[input])
        || input.shape().dims() != [rows, cols]
        || cols == 0
        || cols % 64 != 0
        || rows == 0
        || rows > u32::MAX as usize
        || cols > 4096
        || codes.size_in_bytes() < rows * cols / 2
        || scales.size_in_bytes() < rows * cols / 32
    {
        return Ok(false);
    }
    #[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
    {
        catlass::try_dynamic_mx_quant_fast(ctx, input, codes, scales, rows, cols)
    }
    #[cfg(not(all(apxinf_catlass_gemm, feature = "950-mxfp4")))]
    {
        let _ = (ctx, input, codes, scales, rows, cols);
        Ok(false)
    }
}

#[cfg(feature = "950-mxfp4")]
pub(super) fn try_geglu_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if input.dtype() != DType::BF16
        || !supported(ctx, &[input])
        || input.shape().dims() != [rows, 2 * cols]
        || cols == 0
        || cols % 4096 != 0
        || rows == 0
        || rows > u32::MAX as usize
        || cols > u32::MAX as usize
    {
        return Err(Error::Other("geglu_mx_quant geometry/dtype mismatch".into()));
    }
    let aiv = device_vector_core_num(ctx.bound_device_id())? as usize;
    let tasks = rows * (cols / 4096);
    let blocks = tasks.clamp(1, aiv) as u32;
    #[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
    if catlass::try_geglu_mx_quant_cat(ctx, input, codes, scales, rows, cols, blocks)? {
        return Ok(());
    }
    status(unsafe {
        launch_geglu_mx_quant(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            cols as u32,
            blocks,
        )
    })
}

/// Fused action first-layer RMSNorm + MXFP4 activation quant.
pub(super) fn try_dit_rmsnorm_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    gamma: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor| t.device() == dev;
    if !on_dev(input) || !on_dev(gamma) || !on_dev(codes) || !on_dev(scales)
        || input.dtype() != DType::BF16
        || gamma.dtype() != DType::BF16
        || codes.dtype() != DType::E2M1Pair
        || scales.dtype() != DType::E8M0
        || cols != 1024
        || rows == 0
        || rows > 56
        || input.shape().dims() != [rows, cols]
        || gamma.numel() != cols
        || codes.size_in_bytes() < 2 * rows * cols / 2
        || scales.size_in_bytes() < 2 * rows * cols / 32
    {
        return Ok(false);
    }
    #[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
    {
        catlass::try_dit_rmsnorm_mx_quant(ctx, input, gamma, codes, scales, rows, cols, eps)
    }
    #[cfg(not(all(apxinf_catlass_gemm, feature = "950-mxfp4")))]
    {
        let _ = (rows, cols, eps);
        Ok(false)
    }
}

/// Fused vision fc1 MXFP4 GEMM + bias + GELU + zero pad + activation MX quant.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_vit_fc1_gemm_gelu_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    catlass::try_vit_fc1_gemm_gelu_mx(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, codes, scales, rows, k, n,
    )
}

/// Vision fc1 GELU (tanh) + zero pad 4304->4352 + activation MX quant.
#[cfg(feature = "950-mxfp4")]
pub(super) fn try_vit_gelu_pad_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
) -> Result<()> {
    if input.dtype() != DType::BF16
        || !supported(ctx, &[input])
        || input.shape().dims() != [rows, 4304]
        || rows == 0
        || rows > u32::MAX as usize
    {
        return Err(Error::Other(
            "vit_gelu_pad_mx_quant geometry/dtype mismatch".into(),
        ));
    }
    let aiv = device_vector_core_num(ctx.bound_device_id())? as usize;
    let blocks = rows.div_ceil(2).clamp(1, aiv) as u32;
    #[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
    if catlass::try_vit_gelu_pad_mx_quant_cat(ctx, input, codes, scales, rows, blocks)? {
        return Ok(());
    }
    status(unsafe {
        launch_vit_gelu_pad_mx_quant(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            blocks,
        )
    })
}

/// Action expert gate mul + residual add + RMSNorm + activation MX quant.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "950-mxfp4")]
pub(super) fn try_dit_gate_add_rmsnorm_mx_quant(
    ctx: &AscendNewContext,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    eps: f32,
) -> Result<()> {
    if proj.dtype() != DType::BF16
        || gate.dtype() != DType::BF16
        || residual.dtype() != DType::BF16
        || gamma.dtype() != DType::BF16
        || hidden_out.dtype() != DType::BF16
        || !supported(ctx, &[proj, gate, residual, gamma, hidden_out])
        || proj.shape().dims() != [rows, 1024]
        || gate.shape().dims() != [rows, 1024]
        || residual.shape().dims() != [rows, 1024]
        || hidden_out.shape().dims() != [rows, 1024]
        || gamma.numel() != 1024
        || rows == 0
        || rows > u32::MAX as usize
    {
        return Err(Error::Other(
            "dit_gate_add_rmsnorm_mx_quant geometry/dtype mismatch".into(),
        ));
    }
    status(unsafe {
        launch_dit_gate_add_rmsnorm_mx_quant(
            ctx.raw_stream(),
            ptr(proj)?,
            ptr(gate)?,
            ptr(residual)?,
            ptr(gamma)?,
            ptr(hidden_out)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            eps,
            14,
        )
    })
}


/// Fused MXFP4 W4A4 gate/up GEMM + GeGLU + activation MX quant (CatLASS
/// mixed cube/vector kernel). Returns Ok(false) when the CatLASS kernel
/// library or the shape is unavailable so the caller keeps the aclnn path.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_mx_geglu_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    catlass::try_mx_geglu_quant(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, out_codes, out_scales,
        rows, k, n,
    )
}

/// Plain CatLASS MXFP4 W4A4 GEMM writing BF16 [rows, n] with optional F32 bias.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_mx_gemm_plain(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    catlass::try_mx_gemm_plain(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, out, rows, k, n,
    )
}

/// Fused MXFP4 action GEMM + gate-add-RMSNorm + activation MX quant.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_mx_gemm_gate_norm_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    catlass::try_mx_gemm_gate_norm_quant(
        ctx, a_codes, a_scales, b_codes, b_scales, proj, gate, residual, gamma,
        hidden_out, codes, scales, rows, k, n, eps,
    )
}

/// Fused MXFP4 action GEMM + gate-add-RMSNorm + activation MX quant with
/// an optional BF16 normalized output for the final action layer.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_mx_gemm_gate_norm_quant_norm(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    norm_out: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    catlass::try_mx_gemm_gate_norm_quant_norm(
        ctx, a_codes, a_scales, b_codes, b_scales, proj, gate, residual, gamma,
        hidden_out, codes, scales, norm_out, rows, k, n, eps,
    )
}

/// Fused MXFP4 language GEMM + residual-add-RMSNorm + activation MX quant.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_mx_gemm_add_rmsnorm_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    catlass::try_mx_gemm_add_rmsnorm_quant(
        ctx, a_codes, a_scales, b_codes, b_scales, residual, gamma,
        hidden_out, codes, scales, rows, k, n, eps,
    )
}

/// Fully fused BF16 action MQA chain (QK + softmax + PV + MX quant).
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn action_qkv_mx_split_rope(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    k_ptr: usize,
    v_ptr: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    catlass::try_action_qkv_mx_split_rope(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, cos, sin, q, k_ptr, v_ptr,
        rows, k, n,
    )
}

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(crate) fn action_attn_fused(
    ctx: &AscendNewContext,
    q_ptr: usize,
    k_ptr: usize,
    probs: &Tensor,
    v: &Tensor,
    attn_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    partial: &Tensor,
) -> Result<bool> {
    catlass::try_action_attn_fused(ctx, q_ptr, k_ptr, probs, v, attn_out, codes, scales, partial)
}

#[cfg(not(all(apxinf_catlass_gemm, feature = "950-mxfp4")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn action_attn_fused(
    _ctx: &AscendNewContext,
    _q_ptr: usize,
    _k_ptr: usize,
    _probs: &Tensor,
    _v: &Tensor,
    _attn_out: &Tensor,
    _codes: &Tensor,
    _scales: &Tensor,
    _partial: &Tensor,
) -> Result<bool> {
    Ok(false)
}

/// Fused BF16 action-attention PV GEMM + MXFP4 activation quant.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(crate) fn action_attn_pv_quant(
    ctx: &AscendNewContext,
    probs: &Tensor,
    v: &Tensor,
    attn_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
) -> Result<bool> {
    catlass::try_action_attn_pv_quant(ctx, probs, v, attn_out, codes, scales)
}
/// Fused MXFP4 action gate_up GEMM + GeGLU + activation MX quant.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_action_gateup_geglu_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    scratch: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    catlass::try_action_gateup_geglu_mx(
        ctx, a_codes, a_scales, b_codes, b_scales, bias, scratch,
        out_codes, out_scales, rows, k, n,
    )
}

/// Fused BF16 action QK GEMM + row softmax (in-place on the probs buffer).
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(crate) fn action_qk_softmax(
    ctx: &AscendNewContext,
    q_ptr: usize,
    k_ptr: usize,
    out: &Tensor,
) -> Result<bool> {
    catlass::try_action_qk_softmax(ctx, q_ptr, k_ptr, out)
}

#[cfg(not(all(apxinf_catlass_gemm, feature = "950-mxfp4")))]
pub(crate) fn action_qk_softmax(
    _ctx: &AscendNewContext,
    _q_ptr: usize,
    _k_ptr: usize,
    _out: &Tensor,
) -> Result<bool> {
    Ok(false)
}

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(super) fn try_language_qkv_rope(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    cos: usize,
    sin: usize,
) -> Result<bool> {
    catlass::try_language_qkv_rope(ctx, a, cos, sin)
}

#[cfg(not(all(apxinf_catlass_gemm, feature = "950-mxfp4")))]
pub(super) fn try_language_qkv_rope(
    _ctx: &AscendNewContext,
    _a: &RopeArgs<'_>,
    _cos: usize,
    _sin: usize,
) -> Result<bool> {
    Ok(false)
}

/// Fully fused action-expert layer (QKV+RoPE, MQA, output norm, gate_up GeGLU,
/// down norm) in one mixed AIC/AIV kernel.
#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(in crate::ops::npu950) use catlass::ActionLayerFusedArgs;

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(in crate::ops::npu950) fn try_action_layer_fused(
    ctx: &AscendNewContext,
    args: &ActionLayerFusedArgs,
) -> Result<bool> {
    catlass::try_action_layer_fused(ctx, args)
}

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(in crate::ops::npu950) use catlass::VisionLayerPostFusedArgs;

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(in crate::ops::npu950) fn try_vision_layer_post_fused(
    ctx: &AscendNewContext,
    args: &VisionLayerPostFusedArgs,
) -> Result<bool> {
    catlass::try_vision_layer_post_fused(ctx, args)
}

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(in crate::ops::npu950) use catlass::LanguageLayerPostFusedArgs;

#[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
pub(in crate::ops::npu950) fn try_language_layer_post_fused(
    ctx: &AscendNewContext,
    args: &LanguageLayerPostFusedArgs,
) -> Result<bool> {
    catlass::try_language_layer_post_fused(ctx, args)
}
