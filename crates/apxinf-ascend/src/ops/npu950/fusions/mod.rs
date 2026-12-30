//! Private, bounded BF16 specializations; unsupported shapes use ACLNN.
use super::rope::{RopeArgs, RopeSemantic};
use crate::runtime::execution::context::AscendNewContext;
use apxinf_core::{DType, Device, Error, Result, Tensor};
use std::ffi::{c_char, c_void, CStr};

use super::pointwise::native::*;
use super::norm::native::*;
use super::rope::native::*;
extern "C" {
    fn aclrtGetLastError(level: i32) -> i32;
    fn aclrtGetSocName() -> *const c_char;
    fn aclrtGetDeviceInfo(device_id: u32, attr: i32, value: *mut i64) -> i32;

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

extern "C" {
    fn launch_vision_fc1_gelu_bf16(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        output: *mut c_void,
    ) -> i32;
}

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

extern "C" {
    fn launch_lm_gate_up_geglu(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> i32;
}

extern "C" {
    fn launch_lm_down_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

extern "C" {
    fn launch_action_output_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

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

extern "C" {
    fn launch_language_out_950(
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        out: *mut c_void,
    ) -> i32;
}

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

fn gate_blocks() -> u32 {
    // 50 rows over 16 blocks: 12 blocks take 4 rows and 1 takes 2.
    // Full-model paired A/B against 18 blocks: +0.069 ms median (4/4 wins).
    16
}
