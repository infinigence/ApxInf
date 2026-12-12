//! Private, bounded BF16 specializations; unsupported shapes use ACLNN.
use super::rope::{RopeArgs, RopeSemantic};
use crate::l3::context::AscendNewContext;
use apxinf_core::{DType, Device, Error, Result, Tensor};
use std::ffi::{c_char, c_void, CStr};

extern "C" {
    fn launch_geglu(
        stream: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;
    fn launch_geglu_v2_b(
        stream: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;
    fn aclrtGetLastError(level: i32) -> i32;
    fn aclrtGetSocName() -> *const c_char;
    fn aclrtGetDeviceInfo(device_id: u32, attr: i32, value: *mut i64) -> i32;
    fn launch_pointwise(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        y: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        mode: u32,
    ) -> i32;
    fn launch_adarms(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> i32;
    fn launch_adarms_gate(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> i32;
    fn launch_rope(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        rotate: u32,
        vector_core_num: u32,
    ) -> i32;
    fn launch_qkv_bias_v2_b(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        blocks: u32,
    ) -> i32;
    fn launch_qkv_bias(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        blocks: u32,
    ) -> i32;
    fn launch_fused_bias_gelu(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;
    fn launch_rope_v2(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        rotate: u32,
        blocks: u32,
    ) -> i32;
}

// ── Experiment switches (opt-in, process-stable) ──────────────────────
//
// The enclosing `910b-fusions` feature remains the main opt-in. Inside it,
// each non-GEMM candidate keeps its own switch so baseline behaviour can be
// restored and each change can be attributed. `APXINF_910B_NONGEMM=1` arms
// the candidates; individual `APXINF_910B_*` variables set to "0" disable one.
fn is_910b() -> bool {
    let name = unsafe { aclrtGetSocName() };
    !name.is_null()
        && unsafe { CStr::from_ptr(name) }
            .to_bytes()
            .starts_with(b"Ascend910B")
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
        let master = on("APXINF_910B_NONGEMM", false) && is_910b();
        let mut map = HashMap::new();
        for (key, var) in [
            ("v_qkv_bias", "APXINF_910B_V_QKV_BIAS"),
            ("v_ffn_fuse", "APXINF_910B_V_FFN_FUSE"),
            ("l_kv_direct", "APXINF_910B_L_KV_DIRECT"),
            ("l_rope_v2", "APXINF_910B_L_ROPE_V2"),
            ("v_bias_gelu", "APXINF_910B_V_BIAS_GELU"),
            ("v_qkv_bias_v2", "APXINF_910B_V_QKV_BIAS_V2"),
            ("l_geglu_v2", "APXINF_910B_L_GEGLU_V2"),
        ] {
            map.insert(key, master && on(var, true));
        }
        map.insert("master", master);
        map
    })
}

pub(crate) fn experiment_flag(name: &str) -> bool {
    flags().get(name).copied().unwrap_or(false)
}

pub(crate) fn validate_device() -> Result<()> {
    let name = unsafe { aclrtGetSocName() };
    // Ascend950PR reports the same hand-written fusion kernels are available, so the guard
    // accepts both families. This is device enablement only: the kernel sources and their
    // launch geometry are unchanged.
    let bytes = if name.is_null() {
        &b""[..]
    } else {
        unsafe { CStr::from_ptr(name) }.to_bytes()
    };
    if !(bytes.starts_with(b"Ascend910B") || bytes.starts_with(b"Ascend950")) {
        return Err(Error::Other(
            "910b-fusions requires an Ascend910B or Ascend950 device; \
             build with ascend for other devices"
                .into(),
        ));
    }
    Ok(())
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
    status(unsafe {
        launch_rope(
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
            device_vector_core_num(ctx.bound_device_id())?,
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
            geglu_blocks(ctx, dims[0], dims[1] / 2)?,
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
