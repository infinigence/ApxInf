//! Dense BF16 attention on Hygon BW. OpenDAS is optional, DTK MMA
//! handles the other supported unmasked geometries, and the portable
//! implementation supports strided packed QKV and causal masks.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use apxinf_core::{DType, Error, Result, Tensor};

use super::{bf16_ptr, disjoint_outputs, int, long, require_numel, span};
use crate::ffi::{self, check};
use crate::runtime::DcuContext;

// Host dispatches only. Graph replay runs the previously recorded kernels.
static DISPATCHES: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// (portable, DTK MMA, OpenDAS) since the last reset.
pub fn attention_counts() -> (usize, usize, usize) {
    let [portable, dtk, das] = DISPATCHES.each_ref().map(|n| n.load(Ordering::Relaxed));
    (portable, dtk, das)
}

pub fn reset_attention_counts() {
    for n in &DISPATCHES {
        n.store(0, Ordering::Relaxed);
    }
}

/// Resolve once so workspace sizing and graph capture agree.
fn attention_override() -> Option<AttentionKernel> {
    static KERNEL: OnceLock<Option<AttentionKernel>> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        match std::env::var("APXINF_DCU_ATTENTION")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "apxinf" | "native" => Some(AttentionKernel::Reference),
            "dtk" => Some(AttentionKernel::Dtk),
            "" | "auto" => None,
            other => {
                eprintln!("apxinf-dcu: unknown APXINF_DCU_ATTENTION={other}; using auto");
                None
            }
        }
    })
}

/// Extents of one attention call. Query head `h` reads KV head
/// `h / (q_heads / kv_heads)`.
#[derive(Clone, Copy, Debug)]
pub struct AttentionGeometry {
    pub batch: usize,
    pub q_tokens: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Keys every query attends to, from row 0.
    pub kv_tokens: usize,
    /// `None` attends every key. `Some(s)` masks causally: query row `i` of
    /// `q_tokens` sees keys `[0, s + i]`, so `s = kv_tokens - q_tokens` is a
    /// prefill over a cache that already holds the earlier rows.
    pub causal_query_start: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKernel {
    /// apxinf's own kernel.
    Reference,
    /// DTK BF16 matrix instructions with optional key splits for short MQA.
    Dtk,
    /// OpenDAS dense BF16 attention. Needs one F32 log-sum-exp per query head.
    #[cfg(apxinf_dcu_das)]
    Das,
}

fn dtk_supported(arch: &str, g: &AttentionGeometry) -> bool {
    arch == "gfx936"
        && g.batch > 0
        && g.q_tokens > 0
        && g.q_heads > 0
        && g.kv_tokens > 0
        && g.causal_query_start.is_none()
        && ((g.head_dim == 72 && g.kv_heads == g.q_heads) || (g.head_dim == 256 && g.kv_heads == 1))
}

fn dtk_splits(g: &AttentionGeometry) -> usize {
    // Each wave processes 16 keys at a time. Two tiles per split keep the
    // action expert busy without allocating partials for the whole prefix.
    if g.head_dim == 256 && g.q_tokens <= 50 && g.kv_tokens >= 256 {
        g.kv_tokens.div_ceil(32).min(64)
    } else {
        1
    }
}

/// The default kernel for a geometry on a device.
///
/// On gfx936 prefer the compiled OpenDAS specializations for unmasked
/// vision MHA and language/action MQA. DTK MMA covers the other head counts.
pub fn attention_kernel(arch: &str, geometry: &AttentionGeometry) -> AttentionKernel {
    let g = geometry;
    if dtk_supported(arch, g) && attention_override() != Some(AttentionKernel::Reference) {
        #[cfg(apxinf_dcu_das)]
        if matches!(
            (g.head_dim, g.q_heads, g.kv_heads),
            (72, 16, 16) | (256, 8, 1)
        ) && attention_override() != Some(AttentionKernel::Dtk)
        {
            return AttentionKernel::Das;
        }
        return AttentionKernel::Dtk;
    }
    AttentionKernel::Reference
}

/// F32 elements for OpenDAS log-sum-exp or DTK split-KV partials.
pub fn attention_scratch_elements(geometry: &AttentionGeometry, kernel: AttentionKernel) -> usize {
    match kernel {
        #[cfg(apxinf_dcu_das)]
        AttentionKernel::Das => geometry
            .batch
            .saturating_mul(geometry.q_tokens)
            .saturating_mul(geometry.q_heads),
        AttentionKernel::Dtk if dtk_splits(geometry) > 1 => geometry
            .batch
            .saturating_mul(geometry.q_tokens)
            .saturating_mul(geometry.q_heads)
            .saturating_mul(dtk_splits(geometry))
            .saturating_mul(geometry.head_dim.saturating_add(1)),
        _ => 0,
    }
}

/// `out = softmax(q kᵀ / sqrt(head_dim)) v`, optionally causally masked,
/// computed by `kernel`.
///
/// `q` and `out` are `[batch, q_tokens, q_heads, head_dim]`. `k` and `v` are
/// `[batch, rows, kv_heads, head_dim]` with `rows >= kv_tokens`: a cache may
/// hold more rows than the call attends, and only the first `kv_tokens` of
/// each batch are read. Any leading-dimension grouping of these element
/// counts is accepted. `scratch` is an F32 tensor of at least
/// [`attention_scratch_elements`] elements, or `None` when that is zero.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &DcuContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    kernel: AttentionKernel,
    scratch: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    let arch = ctx.caps().base_arch();
    let kernel = match kernel {
        _ if attention_override() == Some(AttentionKernel::Reference) => AttentionKernel::Reference,
        AttentionKernel::Dtk if !dtk_supported(arch, geometry) => AttentionKernel::Reference,
        #[cfg(apxinf_dcu_das)]
        AttentionKernel::Das if attention_kernel(arch, geometry) != kernel => {
            AttentionKernel::Reference
        }
        _ => kernel,
    };
    let needed = attention_scratch_elements(geometry, kernel);
    let workspace = attention_scratch(ctx, scratch, needed)?;
    let start = workspace as usize;
    disjoint_outputs(
        &[
            span(bound.out, 0, out.numel()),
            start..start + needed * size_of::<f32>(),
        ],
        &[
            span(bound.q, 0, q.numel()),
            span(bound.k, 0, k.numel()),
            span(bound.v, 0, v.numel()),
        ],
    )?;
    match kernel {
        AttentionKernel::Reference => {
            launch_native(ctx, geometry, &bound, geometry.q_heads * geometry.head_dim)
        }
        #[cfg(apxinf_dcu_das)]
        AttentionKernel::Das => {
            let g = geometry;
            check("OpenDAS Flash Attention", unsafe {
                ffi::apxinf_dcu_das_attention(
                    bound.q,
                    bound.k,
                    bound.v,
                    bound.out,
                    int(g.batch)?,
                    int(g.q_tokens)?,
                    int(g.q_heads)?,
                    int(g.kv_heads)?,
                    int(g.head_dim)?,
                    int(g.kv_tokens)?,
                    long(bound.kv_batch_stride)?,
                    workspace,
                    1.0 / (g.head_dim as f32).sqrt(),
                    ctx.stream(),
                )
            })?;
            DISPATCHES[2].fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        AttentionKernel::Dtk => {
            let g = geometry;
            let rows = g.q_tokens * (g.q_heads / g.kv_heads);
            // With one KV head all queries share a key window, so a
            // [tokens, heads, d] tensor is also [tokens * heads, 1, d].
            check("DTK attention", unsafe {
                ffi::apxinf_dcu_dtk_attention(
                    bound.q,
                    bound.k,
                    bound.v,
                    bound.out,
                    int(g.batch)?,
                    int(rows)?,
                    int(g.kv_heads)?,
                    int(g.head_dim)?,
                    int(g.kv_tokens)?,
                    long(bound.kv_batch_stride)?,
                    int(dtk_splits(g))?,
                    workspace,
                    1.0 / (g.head_dim as f32).sqrt(),
                    ctx.stream(),
                )
            })?;
            DISPATCHES[1].fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }
}

/// `out = softmax(q kᵀ / sqrt(head_dim)) v` where q, k and v are the column
/// sections of one packed projection, `packed = [batch * q_tokens,
/// q_width + 2 * kv_width]`: q at column 0, k at `q_width`, v at
/// `q_width + kv_width`, as the fused q/k/v GEMM writes them.
///
/// `q_width` must be `q_heads * head_dim` and `kv_width` `kv_heads * head_dim`;
/// every batch's rows are contiguous in `packed`, so the strides are derived.
/// `kv_tokens` may not exceed `q_tokens`: the packed buffer holds exactly one
/// row per query token, so unlike [`attention`] it cannot read a longer cache.
/// This entry point passes interleaved strides to the portable kernel.
pub fn attention_qkv_packed(
    ctx: &DcuContext,
    packed: &Tensor,
    q_width: usize,
    kv_width: usize,
    geometry: &AttentionGeometry,
    out: &Tensor,
) -> Result<()> {
    let AttentionGeometry {
        batch,
        q_tokens,
        q_heads,
        kv_heads,
        head_dim,
        kv_tokens,
        ..
    } = *geometry;
    let q_elements = query_elements(geometry)?;
    if q_heads * head_dim != q_width || kv_heads * head_dim != kv_width {
        return Err(Error::ShapeMismatch {
            expected: format!(
                "sections of q width {q_heads} x {head_dim} and kv width {kv_heads} x {head_dim}"
            ),
            got: format!("q width {q_width}, kv width {kv_width}"),
        });
    }
    if kv_tokens > q_tokens {
        return Err(Error::Other(format!(
            "apxinf-dcu attention: {kv_tokens} keys requested, the packed projection \
             holds {q_tokens}"
        )));
    }
    let row = kv_width
        .checked_mul(2)
        .and_then(|n| n.checked_add(q_width))
        .filter(|&n| n.checked_mul(batch * q_tokens).is_some())
        .ok_or(Error::Contract(
            "apxinf-dcu attention: packed size overflow",
        ))?;
    let dims = packed.shape().dims();
    if dims.len() != 2 || dims[0] != batch * q_tokens || dims[1] != row {
        return Err(Error::ShapeMismatch {
            expected: format!("[{}, {row}]", batch * q_tokens),
            got: packed.shape().to_string(),
        });
    }
    require_numel(out, q_elements, || {
        format!("[{batch}, {q_tokens}, {q_heads}, {head_dim}]")
    })?;
    let base = bf16_ptr(ctx, packed)?;
    let dst = bf16_ptr(ctx, out)?;
    disjoint_outputs(
        &[span(dst, 0, q_elements)],
        &[span(base, 0, packed.numel())],
    )?;
    let element = DType::BF16.size_in_bytes();
    // SAFETY: both offsets stay inside `packed`, whose shape was just checked
    // against `q_width + 2 * kv_width` columns.
    let k = unsafe { (base as *mut u8).add(q_width * element) as *const c_void };
    let v = unsafe { (base as *mut u8).add((q_width + kv_width) * element) as *const c_void };
    let bound = Bound {
        q: base,
        k,
        v,
        out: dst,
        kv_batch_stride: q_tokens * row,
        kv_token_stride: row,
    };
    launch_native(ctx, geometry, &bound, row)
}

/// The pointers and KV layout strides of one validated attention call, shared
/// by every entry point.
struct Bound {
    q: *mut c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    /// Elements between k/v batch entries: `k.numel() / batch`.
    kv_batch_stride: usize,
    /// Elements between k/v rows: `kv_heads * head_dim` for split tensors,
    /// the packed row width for projection sections.
    kv_token_stride: usize,
}

fn query_elements(geometry: &AttentionGeometry) -> Result<usize> {
    let AttentionGeometry {
        batch,
        q_tokens,
        q_heads,
        kv_heads,
        head_dim,
        kv_tokens,
        ..
    } = *geometry;
    if batch == 0
        || q_tokens == 0
        || q_heads == 0
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || head_dim == 0
        || kv_tokens == 0
    {
        return Err(Error::Contract("apxinf-dcu attention: invalid geometry"));
    }
    let q_elements = batch
        .checked_mul(q_tokens)
        .and_then(|n| n.checked_mul(q_heads))
        .and_then(|n| n.checked_mul(head_dim))
        .ok_or(Error::Contract("apxinf-dcu attention: query size overflow"))?;
    // Reject a causal offset outside the valid key window before launching.
    if let Some(start) = geometry.causal_query_start {
        if start >= kv_tokens {
            return Err(Error::Other(format!(
                "apxinf-dcu attention: causal_query_start {start} is not inside the \
                 {kv_tokens}-key window"
            )));
        }
    }
    Ok(q_elements)
}

/// The shape and layout checks every attention entry point owes its caller
/// before any launch, culminating in the device pointers.
fn validate_and_bind(
    ctx: &DcuContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
) -> Result<Bound> {
    let AttentionGeometry {
        batch,
        q_tokens,
        q_heads,
        kv_heads,
        head_dim,
        kv_tokens,
        ..
    } = *geometry;
    let q_elements = query_elements(geometry)?;
    for t in [q, out] {
        require_numel(t, q_elements, || {
            format!("[{batch}, {q_tokens}, {q_heads}, {head_dim}]")
        })?;
    }
    let kv_row = kv_heads * head_dim;
    let per_batch = k.numel() / batch;
    if k.shape() != v.shape()
        || !k.numel().is_multiple_of(batch)
        || !per_batch.is_multiple_of(kv_row)
    {
        return Err(Error::ShapeMismatch {
            expected: format!("K and V of [{batch}, rows, {kv_heads}, {head_dim}]"),
            got: format!("{} and {}", k.shape(), v.shape()),
        });
    }
    if per_batch / kv_row < kv_tokens {
        return Err(Error::Other(format!(
            "apxinf-dcu attention: {kv_tokens} keys requested, the cache holds {}",
            per_batch / kv_row
        )));
    }
    Ok(Bound {
        q: bf16_ptr(ctx, q)?,
        k: bf16_ptr(ctx, k)?,
        v: bf16_ptr(ctx, v)?,
        out: bf16_ptr(ctx, out)?,
        kv_batch_stride: per_batch,
        kv_token_stride: kv_row,
    })
}

/// apxinf's own kernel: F32 scores and probabilities, every geometry.
///
/// `q_token_stride` is the address stride between q rows in elements —
/// `q_heads * head_dim` for a contiguous q, wider for a packed section.
fn launch_native(
    ctx: &DcuContext,
    geometry: &AttentionGeometry,
    bound: &Bound,
    q_token_stride: usize,
) -> Result<()> {
    let AttentionGeometry {
        batch,
        q_tokens,
        q_heads,
        kv_heads,
        head_dim,
        kv_tokens,
        causal_query_start,
    } = *geometry;
    let query_start = match causal_query_start {
        None => -1,
        Some(start) => int(start)?,
    };
    let scale = 1.0 / (head_dim as f32).sqrt();
    check("attention", unsafe {
        ffi::apxinf_dcu_native_attention(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            int(batch)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(q_token_stride)?,
            scale,
            query_start,
            ctx.stream(),
        )
    })?;
    DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn attention_scratch(
    ctx: &DcuContext,
    scratch: Option<&Tensor>,
    needed: usize,
) -> Result<*mut c_void> {
    if needed == 0 {
        return Ok(std::ptr::null_mut());
    }
    let scratch = scratch.ok_or(Error::Contract("apxinf-dcu attention: missing F32 scratch"))?;
    if scratch.dtype() != DType::F32 || scratch.numel() < needed {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {needed} f32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    ctx.ptr(scratch)
}
