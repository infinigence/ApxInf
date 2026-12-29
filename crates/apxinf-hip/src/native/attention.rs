//! Attention, through Composable Kernel's FMHA where it applies and apxinf's
//! own kernel everywhere else.
//!
//! Two providers, for the same reason the GEMM has two: measured on GR00T's
//! four attention shapes, CK runs 6.9x to 17.3x faster than the kernel in
//! `kernels/native_attention.hip`, which reaches under 3% of this device's
//! measured compute ceiling because it launches one block per query row and
//! computes Q.K with a scalar loop. Unlike the GEMM, there is no shape here
//! where the slower provider wins, so CK is used wherever it can be rather
//! than from a measured table.
//!
//! [`AttentionKernel`] is the caller's lever over that choice:
//! [`AttentionKernel::Reference`] runs apxinf's kernel, `Ck` and `CkSplitKv`
//! run CK's flash-attention forward -- split-KV when few query rows face many
//! keys, which one 16-row query tile per head cannot fill. [`attention_kernel`]
//! picks the default for a geometry; callers may force any kernel, which is
//! how tests compare them on the same inputs. Whatever the choice, a call the
//! vendored instances cannot cover falls back at run time to apxinf's kernel,
//! which covers every geometry, and `APXINF_HIP_ATTENTION=apxinf` forces that
//! path outright for A/B measurement.
//!
//! What CK cannot cover: the vendored forward instances take no mask and the
//! two causal alignments of `causal_query_start` (offsets 0 and `kv - q`); an
//! offset in between has no instance. The split-KV instances are unmasked.
//! Either way the C entry reports a routing miss and the call continues on
//! apxinf's kernel.
//!
//! See `crates/apxinf-hip/kernels/ck_attention.hip` for what CK costs in
//! precision and why it does not show end to end.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use apxinf_core::{DType, Error, Result, Tensor};

use super::{bf16_ptr, f32_ptr, int, long, require_numel};
use crate::ffi::{self, check, DTYPE_BF16};
use crate::runtime::HipContext;

/// Which provider served each attention call, as `(apxinf, CK, folded)`.
///
/// The fallback is silent by design -- a causal call, or a build without the
/// vendored CK, lands on apxinf's kernel and returns the right answer -- so
/// without a count an A/B that never reached CK is indistinguishable from one
/// that found no speedup. The same reasoning as the GEMM's dispatch counters,
/// and the same hazard: a test asserting "CK matches the reference" passes
/// most convincingly when CK never ran.
static DISPATCHES: [AtomicUsize; 3] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];

/// `(apxinf, CK)` attention dispatch counts since [`reset_attention_counts`].
///
/// The folded pair has its own accessor, [`folded_attention_count`]: a tuple
/// is already at the end of its useful length, and a test that cares about
/// the folded path names it rather than indexing position three.
pub fn attention_counts() -> (usize, usize) {
    (
        DISPATCHES[0].load(Ordering::Relaxed),
        DISPATCHES[1].load(Ordering::Relaxed),
    )
}

/// Folded-pair attention dispatch count since [`reset_attention_counts`].
pub fn folded_attention_count() -> usize {
    DISPATCHES[2].load(Ordering::Relaxed)
}

pub fn reset_attention_counts() {
    DISPATCHES[0].store(0, Ordering::Relaxed);
    DISPATCHES[1].store(0, Ordering::Relaxed);
    DISPATCHES[2].store(0, Ordering::Relaxed);
}

/// apxinf's own kernel, bypassing provider selection.
///
/// For tests that need both outputs in one process: the provider is resolved
/// once from the environment, so a test cannot get CK and the fallback by
/// setting a variable between calls.
#[doc(hidden)]
pub fn attention_apxinf_for_test(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    launch_native(ctx, geometry, &bound, geometry.q_heads * geometry.head_dim)
}

/// Whether CK may be used at all, from `APXINF_HIP_ATTENTION`.
fn ck_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        match std::env::var("APXINF_HIP_ATTENTION")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "apxinf" | "native" => false,
            // `ck` is a documented value: CK serves, the folded pair is off
            // (see `folded_enabled`), and there is nothing worth warning
            // about.
            "" | "folded" | "auto" | "ck" => true,
            other => {
                eprintln!(
                    "apxinf-hip: APXINF_HIP_ATTENTION={other} is not folded or apxinf; using ck"
                );
                true
            }
        }
    })
}

/// Whether the folded pair may serve its geometries, from
/// `APXINF_HIP_ATTENTION`: an explicit `ck` asks for CK's providers and is
/// the A/B control that runs the split-KV path the folded pair replaced.
/// `apxinf` already forces the reference kernel for every provider, so only
/// `ck` needs its own answer here.
fn folded_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APXINF_HIP_ATTENTION")
            .map(|v| !v.trim().eq_ignore_ascii_case("ck"))
            .unwrap_or(true)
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
    /// CK flash-attention forward.
    Ck,
    /// CK split-KV forward: keys split across `splits` workgroups per query
    /// tile, then combined. Needs [`attention_scratch_elements`] F32 scratch.
    CkSplitKv { splits: usize },
    /// apxinf's folded flash-decoding pair (`kernels/folded_attention.hip`):
    /// query heads sharing one KV head fold into rows, K/V is read ~once, and
    /// the split reduction lands in one combine kernel. Needs
    /// [`attention_scratch_elements`] F32 scratch. Serves pi05's action
    /// expert, where it measured 1.4x faster than `CkSplitKv` plus its
    /// combine (probe `devlocal/pi05-hip/perf/attention_probe.cpp`).
    Folded,
}

/// Key splits for CK split-KV. 4 measured fastest for pi05's action expert
/// (10 queries x 8 heads over 532 keys) on gfx1151: 24 us, against 57 us
/// unsplit; 2 and 8 splits were within 15%.
const SPLITKV_SPLITS: usize = 4;

/// The default kernel for a geometry on a device.
///
/// The vendored CK dispatchers gate on the device name at run time — the
/// forward instances on `gfx115*`, split-KV on `gfx11*` — so any other
/// architecture (CDNA, gfx12) gets apxinf's own kernel rather than a call
/// that cannot resolve. `arch` is `HipDeviceCaps::base_arch()`.
///
/// Within CK's architectures: CK covers head dims up to 256 in multiples of 8
/// (head dim 72 runs on the padded 128 instances); the vendored split-KV
/// instances are head dim 256 only. Split-KV pays off when few query rows face
/// many keys: one 16-row query tile per head cannot fill the GPU. Its
/// instances are unmasked, so a causal geometry takes the fused path instead.
///
/// `Folded` takes the small-GQA slice of that split-KV case — one batch, one
/// KV head, few query rows — and runs the pair from
/// `kernels/folded_attention.hip` instead. That kernel is head-dim-256,
/// q-rows-a-multiple-of-8, wave32 specialized, so the gate stays narrow and
/// everything outside it keeps the CK path.
/// Whether `geometry` on `arch` meets the specialization contract of
/// `kernels/folded_attention.hip`: single batch, single KV head, `head_dim == 256`,
/// unmasked, `q_rows` a positive multiple of 8 up to 128, and a wave32 `gfx11`
/// target. `attention_kernel()` checks these (plus `kv_tokens >= 64` as the
/// profitability threshold); `launch_folded()` re-checks them at launch so a
/// caller passing `AttentionKernel::Folded` directly cannot trigger OOB accesses
/// or silently drop a causal mask.
fn supports_folded_geometry(arch: &str, geometry: &AttentionGeometry) -> bool {
    let q_rows = geometry.q_tokens * geometry.q_heads;
    geometry.causal_query_start.is_none()
        && geometry.batch == 1
        && geometry.kv_heads == 1
        && geometry.head_dim == 256
        && q_rows > 0
        && q_rows.is_multiple_of(8)
        && q_rows <= 128
        && arch.starts_with("gfx11")
}

pub fn attention_kernel(arch: &str, geometry: &AttentionGeometry) -> AttentionKernel {
    let g = geometry;
    if g.head_dim > 256 || !g.head_dim.is_multiple_of(8) {
        return AttentionKernel::Reference;
    }
    if supports_folded_geometry(arch, g) && g.kv_tokens >= 64 {
        return AttentionKernel::Folded;
    }
    if g.causal_query_start.is_none()
        && g.head_dim == 256
        && g.q_tokens <= 16
        && g.kv_tokens >= 256
        && arch.starts_with("gfx11")
    {
        return AttentionKernel::CkSplitKv {
            splits: SPLITKV_SPLITS,
        };
    }
    if arch.starts_with("gfx115") {
        return AttentionKernel::Ck;
    }
    AttentionKernel::Reference
}

/// F32 scratch elements `kernel` needs for `geometry`: split-KV's partial
/// log-sum-exps and outputs, or the folded pair's per-(row, split) partials;
/// zero for the other kernels. The split-KV log-sum-exp block is padded to 64
/// elements so the output block starts 256-byte aligned.
pub fn attention_scratch_elements(geometry: &AttentionGeometry, kernel: AttentionKernel) -> usize {
    match kernel {
        AttentionKernel::CkSplitKv { splits } => {
            let rows = geometry.batch * geometry.q_heads * splits * geometry.q_tokens;
            rows.next_multiple_of(64) + rows * geometry.head_dim
        }
        // `q_rows * 8 * (256 + 2)`: the folded pair's kernel constants.
        AttentionKernel::Folded => geometry.batch * geometry.q_tokens * geometry.q_heads * 8 * 258,
        AttentionKernel::Reference | AttentionKernel::Ck => 0,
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
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    kernel: AttentionKernel,
    scratch: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    attention_with_provider(ctx, q, k, v, geometry, kernel, scratch, out).map(|_| ())
}

/// [`attention`] that also reports which provider served *this* call.
///
/// The process-wide dispatch counters answer "did CK run at all"; a routing
/// assertion in a parallel test suite needs the per-call answer, which no
/// other test's launches or resets can disturb.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn attention_provider_for_test(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    kernel: AttentionKernel,
    scratch: Option<&Tensor>,
    out: &Tensor,
) -> Result<AttentionKernel> {
    attention_with_provider(ctx, q, k, v, geometry, kernel, scratch, out)
}

#[allow(clippy::too_many_arguments)]
fn attention_with_provider(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    kernel: AttentionKernel,
    scratch: Option<&Tensor>,
    out: &Tensor,
) -> Result<AttentionKernel> {
    attention_with_provider_at(ctx, q, k, v, geometry, kernel, scratch, out, 0, 0)
}

/// [`attention`] and [`attention_at`] share this; `q_row_offset` and
/// `out_row_offset` select the query rows and output rows of the larger
/// tensors they may be views into.
#[allow(clippy::too_many_arguments)]
fn attention_with_provider_at(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    kernel: AttentionKernel,
    scratch: Option<&Tensor>,
    out: &Tensor,
    q_row_offset: usize,
    out_row_offset: usize,
) -> Result<AttentionKernel> {
    let bound = validate_and_bind_at(ctx, q, k, v, geometry, out, q_row_offset, out_row_offset)?;
    if !ck_enabled() || kernel == AttentionKernel::Reference {
        launch_native(ctx, geometry, &bound, geometry.q_heads * geometry.head_dim)?;
        return Ok(AttentionKernel::Reference);
    }
    match kernel {
        AttentionKernel::Reference => unreachable!(),
        AttentionKernel::Ck => {
            // With one KV head and no mask, the query heads are independent rows
            // over the same keys: [tokens, heads, d] is [tokens * heads, d] in
            // memory. One head of more rows tiles better (pi05's prefix: 106 us
            // against 124 us on gfx1151). A causal mask gives rows of the same
            // token different key windows, so folding is valid only unmasked.
            let (rows, heads, stride) =
                if geometry.kv_heads == 1 && geometry.causal_query_start.is_none() {
                    (geometry.q_tokens * geometry.q_heads, 1, geometry.head_dim)
                } else {
                    (geometry.q_tokens, geometry.q_heads, geometry.q_heads * geometry.head_dim)
                };
            if launch_ck_fused(ctx, geometry, &bound, rows, heads, stride)? {
                return Ok(AttentionKernel::Ck);
            }
            launch_native(ctx, geometry, &bound, geometry.q_heads * geometry.head_dim)?;
            Ok(AttentionKernel::Reference)
        }
        AttentionKernel::CkSplitKv { splits } => {
            if launch_ck_splitkv(ctx, geometry, &bound, splits, scratch)? {
                return Ok(AttentionKernel::CkSplitKv { splits });
            }
            launch_native(ctx, geometry, &bound, geometry.q_heads * geometry.head_dim)?;
            Ok(AttentionKernel::Reference)
        }
        AttentionKernel::Folded => {
            // Validate the folded kernel's specialization contract at the
            // launch boundary so a direct `AttentionKernel::Folded` caller
            // cannot bypass `attention_kernel()` into an OOB D=256 read/write,
            // a causal-mask drop, or wave64 execution.
            if !supports_folded_geometry(ctx.caps().base_arch(), geometry) {
                return Err(Error::Contract(
                    "apxinf-hip attention: AttentionKernel::Folded requires batch=1, kv_heads=1, \
                     head_dim=256, unmasked, q_tokens*q_heads in 8..=128 (multiple of 8), and a \
                     gfx11 wave32 device",
                ));
            }
            // An explicit `APXINF_HIP_ATTENTION=ck` is the A/B control: CK's
            // split-KV is the path this pair replaced. On a missing scratch,
            // graceful degradation: CK's split-KV fits in less than the folded
            // scratch, so the allocation the caller made covers it.
            if folded_enabled() && launch_folded(ctx, geometry, &bound, scratch)? {
                return Ok(AttentionKernel::Folded);
            }
            if launch_ck_splitkv(ctx, geometry, &bound, SPLITKV_SPLITS, scratch)? {
                return Ok(AttentionKernel::CkSplitKv {
                    splits: SPLITKV_SPLITS,
                });
            }
            launch_native(ctx, geometry, &bound, geometry.q_heads * geometry.head_dim)?;
            Ok(AttentionKernel::Reference)
        }
    }
}

/// The folded pair at a caller-chosen tile, for shapes with many query rows
/// over few keys -- pi05's prefix is 5696 rows over 712 keys, where the tuned
/// 8-row/8-split tile re-reads K/V every 8 rows and splits keys for parallelism
/// it already has. `rows_per_block * 32` threads must fit a 1024-thread block
/// and `q_rows` must divide by `rows_per_block`.
///
/// `key_gap` masks keys `[start, end)` for every query; `None` is the ordinary
/// unmasked pass. `scratch` must hold `q_rows * splits * 258` F32 elements.
#[allow(clippy::too_many_arguments)]
pub fn attention_folded_wide(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    scratch: &Tensor,
    out: &Tensor,
    rows_per_block: usize,
    splits: usize,
    key_gap: Option<(usize, usize)>,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    let q_rows = geometry.batch * geometry.q_tokens * geometry.q_heads;
    let (gap_start, gap_end) = key_gap.unwrap_or((0, 0));
    let scale = 1.0 / (geometry.head_dim as f32).sqrt();
    check("attention (folded wide)", unsafe {
        ffi::apxinf_hip_folded_wide_attention(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            ctx.ptr(scratch)?,
            int(q_rows)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_token_stride)?,
            scale,
            int(gap_start)?,
            int(gap_end)?,
            int(rows_per_block)?,
            int(splits)?,
            ctx.stream(),
        )
    })
}

/// Prefix-tuned WMMA flash attention for batch=1, kv_heads=1, head_dim=256,
/// bidirectional with an optional contiguous key gap `[start, end)` masked to
/// -inf.
pub fn attention_prefix_wmma(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
    key_gap: Option<(usize, usize)>,
    variant: usize,
) -> Result<()> {
    if geometry.batch != 1
        || geometry.kv_heads != 1
        || geometry.head_dim != 256
        || geometry.causal_query_start.is_some()
    {
        return Err(Error::Contract(
            "attention_prefix_wmma requires batch=1, kv_heads=1, head_dim=256, unmasked",
        ));
    }
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    let q_rows = geometry.q_tokens * geometry.q_heads;
    let (gap_start, gap_end) = key_gap.unwrap_or((0, 0));
    let scale = 1.0 / (geometry.head_dim as f32).sqrt();
    check("attention (prefix wmma)", unsafe {
        ffi::apxinf_hip_prefix_wmma_attention(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            int(q_rows)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_token_stride)?,
            scale,
            int(gap_start)?,
            int(gap_end)?,
            int(variant)?,
            ctx.stream(),
        )
    })
}

/// Prefix-tuned WMMA flash attention reading `[gap_start, gap_end)` from a
/// fixed-address device `[i32; 2]` buffer (`gap_pair`), so a captured HIP
/// graph can adjust the masked language-padding range per request.
pub fn attention_prefix_wmma_masked(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
    gap_pair: &super::HipDeviceBytes,
) -> Result<()> {
    if geometry.batch != 1
        || geometry.kv_heads != 1
        || geometry.head_dim != 256
        || geometry.causal_query_start.is_some()
    {
        return Err(Error::Contract(
            "attention_prefix_wmma_masked requires batch=1, kv_heads=1, head_dim=256, unmasked",
        ));
    }
    if gap_pair.len() < 2 * std::mem::size_of::<i32>() {
        return Err(Error::DataLengthMismatch {
            expected: 2 * std::mem::size_of::<i32>(),
            got: gap_pair.len(),
        });
    }
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    let q_rows = geometry.q_tokens * geometry.q_heads;
    let scale = 1.0 / (geometry.head_dim as f32).sqrt();
    DISPATCHES[2].fetch_add(1, Ordering::Relaxed);
    check("attention (prefix wmma masked)", unsafe {
        ffi::apxinf_hip_prefix_wmma_attention_masked(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            int(q_rows)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_token_stride)?,
            scale,
            gap_pair.ptr(),
            ctx.stream(),
        )
    })
}

/// Folded attention on a row range `[q_row_offset, ...)` reading `[gap_start, gap_end)`
/// from a fixed-address device `[i32; 2]` buffer (`gap_pair`).
#[allow(clippy::too_many_arguments)]
pub fn attention_folded_at_masked(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    scratch: &Tensor,
    out: &Tensor,
    q_row_offset: usize,
    out_row_offset: usize,
    gap_pair: &super::HipDeviceBytes,
) -> Result<()> {
    if geometry.batch != 1
        || geometry.kv_heads != 1
        || geometry.head_dim != 256
        || geometry.causal_query_start.is_some()
        || !(geometry.q_tokens * geometry.q_heads).is_multiple_of(8)
    {
        return Err(Error::Contract(
            "attention_folded_at_masked requires batch=1, kv_heads=1, head_dim=256, q_rows % 8 == 0",
        ));
    }
    if gap_pair.len() < 2 * std::mem::size_of::<i32>() {
        return Err(Error::DataLengthMismatch {
            expected: 2 * std::mem::size_of::<i32>(),
            got: gap_pair.len(),
        });
    }
    let q_rows = geometry.batch * geometry.q_tokens * geometry.q_heads;
    let needed = attention_scratch_elements(geometry, AttentionKernel::Folded);
    if scratch.dtype() != DType::F32 || scratch.numel() < needed {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {needed} f32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    let bound = validate_and_bind_at(ctx, q, k, v, geometry, out, q_row_offset, out_row_offset)?;
    let scale = 1.0 / (geometry.head_dim as f32).sqrt();
    DISPATCHES[2].fetch_add(1, Ordering::Relaxed);
    check("attention (folded masked)", unsafe {
        ffi::apxinf_hip_folded_attention_masked(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            ctx.ptr(scratch)?,
            int(q_rows)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_token_stride)?,
            scale,
            gap_pair.ptr(),
            ctx.stream(),
        )
    })
}

/// [`attention`] on a row range of `q` and `out`: query rows
/// `[q_row_offset, q_row_offset + batch * q_tokens)` of each, against the same
/// keys. `k` and `v` are read from row 0 as always, so the caller picks how
/// much of the cache a slice sees through `geometry.kv_tokens`.
///
/// This is what makes a chunk-wise causal pass out of a buffer of staggered
/// chunks: one buffer of `N * C` rows is split into `N` calls of `C` rows, the
/// s-th reading `kv_tokens = prefix + (s + 1) * C`. Every call keeps the
/// geometry the fast kernels are gated on (`q_tokens * q_heads` small and a
/// multiple of 8), which a single call over all `N * C` rows would not.
///
/// `q` and `out` must each hold at least `row_offset + batch * q_tokens` rows
/// of `q_heads * head_dim` elements; the tensors may be larger.
#[allow(clippy::too_many_arguments)]
pub fn attention_at(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    kernel: AttentionKernel,
    scratch: Option<&Tensor>,
    out: &Tensor,
    q_row_offset: usize,
    out_row_offset: usize,
) -> Result<()> {
    attention_with_provider_at(
        ctx,
        q,
        k,
        v,
        geometry,
        kernel,
        scratch,
        out,
        q_row_offset,
        out_row_offset,
    )
    .map(|_| ())
}

/// `out = softmax(q kᵀ / sqrt(head_dim)) v` where q, k and v are the column
/// sections of one packed projection, `packed = [batch * q_tokens,
/// q_width + 2 * kv_width]`: q at column 0, k at `q_width`, v at
/// `q_width + kv_width`, as the fused q/k/v GEMM writes them.
///
/// This is how the fused projection pays off: attention reads the sections in
/// place instead of a split kernel copying them out, so the block spends one
/// GEMM and one attention kernel instead of three, one and a split. The same
/// values are read in the same order as [`attention`] on the split tensors,
/// so the two agree bit for bit -- which is the acceptance contract between
/// them.
///
/// `q_width` must be `q_heads * head_dim` and `kv_width` `kv_heads * head_dim`;
/// every batch's rows are contiguous in `packed`, so the strides are derived.
/// `kv_tokens` may not exceed `q_tokens`: the packed buffer holds exactly one
/// row per query token, so unlike [`attention`] it cannot read a longer cache.
///
/// The kernel is chosen the same way [`attention_kernel`] would: CK where a
/// vendored instance covers the geometry, apxinf's kernel otherwise, with the
/// dispatch counters on both paths.
/// `out = softmax(q k^T / sqrt(dim)) v` for the action expert's cross
/// attention: few query rows (`rows <= 16`) over a long unmasked key set,
/// `[rows / keys, heads * dim]` row-major operands with `heads == kv_heads`.
///
/// Block flash-decoding: grid (key chunks, heads), one 128-thread block per
/// (chunk, head) staging the chunk's K/V in LDS once and amortizing it
/// across every row -- the structure the 2026-11-25 six-version campaign
/// stopped short of (v2 read K/V once at 8 CTAs, warp-level splits had the
/// occupancy but re-read K/V once per row). F32 online softmax per row,
/// chunk partials in `scratch` (F32, `act_cross_scratch_elements`
/// elements), merged by the combine kernel.
///
/// `dim` must be 96 or 64 (`rows <= 16`); other geometries stay on the
/// dispatcher path. `APXINF_HIP_ACT_CROSS=ck` forces that route back: an
/// A/B control, not a fallback.
///
/// `out = softmax(q k^T / sqrt(dim)) v` for the action expert's self
/// attention: a small square (`rows == keys <= 16`, unmasked, e.g. 10x10
/// with 8 heads of 96). One block per head holds the whole problem in LDS,
/// so the kernel is launch overhead plus a microsecond of work where CK's
/// 64-row pipeline charges its fill cost (7.8 us, 26x roofline,
/// 2026-11-25 profile). `APXINF_HIP_ACT_SELF=ck` forces the dispatcher
/// route back: an A/B control, not a fallback.
///
/// `v_row_stride` is the element distance between consecutive rows of `v`:
/// `heads * head_dim` for a dense operand, or the packed row width when `v`
/// is a column-section view of the fused qkv GEMM's output (q and k arrive
/// dense from the RoPE kernel). The kernel addresses with the stride and
/// reads the same elements in the same order, so the two agree bit for bit.
/// F32 scratch elements the act cross pair needs: one stats block
/// (2*128 + 2) per (chunk, head, row). `chunks = ceil(keys / 32)` — the
/// kernel's per-block key chunk.
pub fn act_cross_scratch_elements(rows: usize, heads: usize, keys: usize) -> usize {
    let chunks = (keys + 31) / 32;
    chunks * heads * rows * (2 * 128 + 2) + heads
}

pub fn act_cross_reset_counters(
    ctx: &HipContext,
    scratch: &Tensor,
    rows: usize,
    heads: usize,
    keys: usize,
) -> Result<()> {
    let need = act_cross_scratch_elements(rows, heads, keys);
    // The native counter block is `float*`; a BF16 buffer of sufficient
    // element count would pass a numel-only check and then be reset out of
    // bounds, since each element is half the width the kernel assumes.
    if scratch.dtype() != DType::F32 || scratch.numel() < need {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {need} F32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    let ptr = ctx.ptr(scratch)?;
    check("act_cross_reset_counters", unsafe {
            ffi::apxinf_hip_native_act_cross_reset_counters(
                ptr,
                i32::try_from(rows).map_err(|_| Error::Contract("rows out of i32".into()))?,
                i32::try_from(keys).map_err(|_| Error::Contract("keys out of i32".into()))?,
                i32::try_from(heads).map_err(|_| Error::Contract("heads out of i32".into()))?,
                ctx.stream(),
            )
        })
}

pub fn act_cross_attention_single(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    head_dim: usize,
    eps: f32,
    scratch: &Tensor,
    out: &Tensor,
) -> Result<()> {
    static CK_FORCED: OnceLock<bool> = OnceLock::new();
    if *CK_FORCED.get_or_init(|| {
        std::env::var("APXINF_HIP_ACT_CROSS")
            .map(|v| v.trim().eq_ignore_ascii_case("ck"))
            .unwrap_or(false)
    }) {
        return Err(Error::Contract(
            "apxinf-hip act_cross_attention_single: forced to CK by APXINF_HIP_ACT_CROSS=ck",
        ));
    }
    let rows = q.shape().dims()[0];
    let keys = k.shape().dims()[0];
    let width = heads * head_dim;
    if q.shape().dims()[1] != width
        || k.shape().dims()[1] != width
        || v.shape().dims()[1] != width
        || v.shape().dims()[0] != keys
        || out.shape().dims() != &[rows, width]
    {
        return Err(Error::ShapeMismatch {
            expected: format!("q/k/v/out of width {width}, k/v of {keys} rows"),
            got: format!(
                "q {} / k {} / v {} / out {}",
                q.shape(),
                k.shape(),
                v.shape(),
                out.shape()
            ),
        });
    }
    if rows > 16 || head_dim > 96 || head_dim % 2 != 0 || (head_dim != 96 && head_dim != 64) {
        return Err(Error::Contract(
            "apxinf-hip act_cross_attention_single: geometry outside the small-rows contract",
        ));
    }
    let need = act_cross_scratch_elements(rows, heads, keys);
    // Same dtype gap as `act_cross_reset_counters`: the native side treats
    // scratch as `float*`.
    if scratch.dtype() != DType::F32 || scratch.numel() < need {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {need} F32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    // Validate the operand dtypes before launch, like `act_cross_attention`.
    let (pq, pk, pv, po, ps) = (
        bf16_ptr(ctx, q)?,
        bf16_ptr(ctx, k)?,
        bf16_ptr(ctx, v)?,
        bf16_ptr(ctx, out)?,
        ctx.ptr(scratch)?,
    );
    check("act_cross_attention_single", unsafe {
            ffi::apxinf_hip_native_act_cross_attention_single(
                pq,
                pk,
                pv,
                po,
                ps,
                i32::try_from(rows).map_err(|_| Error::Contract("rows out of i32".into()))?,
                i32::try_from(keys).map_err(|_| Error::Contract("keys out of i32".into()))?,
                i32::try_from(heads).map_err(|_| Error::Contract("heads out of i32".into()))?,
                i32::try_from(head_dim).map_err(|_| Error::Contract("head_dim out of i32".into()))?,
                i64::try_from(width).map_err(|_| Error::Contract("q_stride out of i64".into()))?,
                i64::try_from(width).map_err(|_| Error::Contract("kv_stride out of i64".into()))?,
                eps,
                ctx.stream(),
            )
        })
}

pub fn act_self_attention_mrope(
    ctx: &HipContext,
    qkv: &Tensor,
    table: &Tensor,
    heads: usize,
    head_dim: usize,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    static CK_FORCED: OnceLock<bool> = OnceLock::new();
    if *CK_FORCED.get_or_init(|| {
        std::env::var("APXINF_HIP_ACT_SELF")
            .map(|v| v.trim().eq_ignore_ascii_case("ck"))
            .unwrap_or(false)
    }) {
        return Err(Error::Contract(
            "apxinf-hip act_self_attention_mrope: forced to CK by APXINF_HIP_ACT_SELF=ck",
        ));
    }
    let rows = qkv.shape().dims()[0];
    let qkv_stride = qkv.shape().dims()[1];
    let width = heads * head_dim;
    if rows != 10 || head_dim != 96 || qkv_stride < 3 * width || out.shape().dims() != &[rows, width] {
        return Err(Error::Contract(
            "apxinf-hip act_self_attention_mrope: geometry outside (10, 96) fast contract",
        ));
    }
    check("act_self_attention_mrope", unsafe {
            ffi::apxinf_hip_native_act_self_attention_mrope(
                ctx.ptr(qkv)?,
                ctx.ptr(table)?,
                ctx.ptr(out)?,
                i32::try_from(rows).map_err(|_| Error::Contract("rows out of i32".into()))?,
                i32::try_from(heads).map_err(|_| Error::Contract("heads out of i32".into()))?,
                i32::try_from(head_dim).map_err(|_| Error::Contract("head_dim out of i32".into()))?,
                i64::try_from(qkv_stride).map_err(|_| Error::Contract("qkv_stride out of i64".into()))?,
                eps,
                ctx.stream(),
            )
        })
}

/// `out = softmax(q k^T / sqrt(dim)) v`, the act cross pair. See
/// [`act_cross_scratch_elements`] for `scratch`'s size; the caller owns it
/// (an arena tensor, capture-stable across a plan).
///
/// `q` is the query *projection's* output: the kernel applies the per-head
/// RMS (`eps`) on the way in, folding the standalone norm launch the
/// sequence used to run. Shapes and the S^T precision follow the separate
/// path (the normalized value is rounded to BF16 before it is dotted).
pub fn act_cross_attention(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    head_dim: usize,
    eps: f32,
    scratch: &Tensor,
    out: &Tensor,
) -> Result<()> {
    static CK_FORCED: OnceLock<bool> = OnceLock::new();
    if *CK_FORCED.get_or_init(|| {
        std::env::var("APXINF_HIP_ACT_CROSS")
            .map(|v| v.trim().eq_ignore_ascii_case("ck"))
            .unwrap_or(false)
    }) {
        return Err(Error::Contract(
            "apxinf-hip act_cross_attention: forced to CK by APXINF_HIP_ACT_CROSS=ck",
        ));
    }
    let rows = q.shape().dims()[0];
    let keys = k.shape().dims()[0];
    let width = heads * head_dim;
    if q.shape().dims()[1] != width
        || k.shape().dims()[1] != width
        || v.shape().dims()[1] != width
        || v.shape().dims()[0] != keys
        || out.shape().dims() != &[rows, width]
    {
        return Err(Error::ShapeMismatch {
            expected: format!("q/k/v/out of width {width}, k/v of {keys} rows"),
            got: format!(
                "q {} / k {} / v {} / out {}",
                q.shape(),
                k.shape(),
                v.shape(),
                out.shape()
            ),
        });
    }
    if rows > 16 || head_dim > 96 || head_dim % 2 != 0 || (head_dim != 96 && head_dim != 64) {
        return Err(Error::Contract(
            "apxinf-hip act_cross_attention: geometry outside the small-rows contract",
        ));
    }
    let needed = act_cross_scratch_elements(rows, heads, keys);
    if scratch.dtype() != apxinf_core::DType::F32 || scratch.numel() < needed {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {needed} f32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    let (pq, pk, pv, po, pscratch) = (
        bf16_ptr(ctx, q)?,
        bf16_ptr(ctx, k)?,
        bf16_ptr(ctx, v)?,
        bf16_ptr(ctx, out)?,
        f32_ptr(ctx, scratch)?,
    );
    check("act_cross_attention", unsafe {
        ffi::apxinf_hip_native_act_cross_attention(
            pq,
            pk,
            pv,
            po,
            pscratch,
            int(rows)?,
            int(keys)?,
            int(heads)?,
            int(head_dim)?,
            long(width)?,
            long(width)?,
            eps,
            ctx.stream(),
        )
    })
}

pub fn act_self_attention(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    head_dim: usize,
    v_row_stride: usize,
    out: &Tensor,
) -> Result<()> {
    static CK_FORCED: OnceLock<bool> = OnceLock::new();
    if *CK_FORCED.get_or_init(|| {
        std::env::var("APXINF_HIP_ACT_SELF")
            .map(|v| v.trim().eq_ignore_ascii_case("ck"))
            .unwrap_or(false)
    }) {
        return Err(Error::Contract(
            "apxinf-hip act_self_attention: forced to CK by APXINF_HIP_ACT_SELF=ck",
        ));
    }
    let rows = q.shape().dims()[0];
    let keys = k.shape().dims()[0];
    let width = heads * head_dim;
    if q.shape().dims()[1] != width
        || k.shape().dims()[1] != width
        || v.shape().dims()[1] != width
        || v.shape().dims()[0] != keys
        || out.shape().dims() != &[rows, width]
    {
        return Err(Error::ShapeMismatch {
            expected: format!("q/k/v/out of width {width}, k/v of {keys} rows"),
            got: format!(
                "q {} / k {} / v {} / out {}",
                q.shape(),
                k.shape(),
                v.shape(),
                out.shape()
            ),
        });
    }
    if rows != keys || rows > 16 || head_dim > 256 {
        return Err(Error::Contract(
            "apxinf-hip act_self_attention: geometry outside the small-square contract",
        ));
    }
    // A stride below the dense minimum cannot address the last row.
    if v_row_stride < width {
        return Err(Error::Contract(
            "apxinf-hip act_self_attention: v row stride below the dense minimum",
        ));
    }
    let (pq, pk, pv, po) = (
        bf16_ptr(ctx, q)?,
        bf16_ptr(ctx, k)?,
        bf16_ptr(ctx, v)?,
        bf16_ptr(ctx, out)?,
    );
    check("act_self_attention", unsafe {
        ffi::apxinf_hip_native_act_self_attention(
            pq,
            pk,
            pv,
            po,
            int(rows)?,
            int(heads)?,
            int(head_dim)?,
            long(width)?,
            long(v_row_stride)?,
            ctx.stream(),
        )
    })
}

pub fn attention_qkv_packed(
    ctx: &HipContext,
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
    if batch == 0 || q_heads == 0 || head_dim == 0 {
        return Err(Error::Contract("apxinf-hip attention: invalid geometry"));
    }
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
            "apxinf-hip attention: {kv_tokens} keys requested, the packed projection \
             holds {q_tokens}"
        )));
    }
    let row = q_width + 2 * kv_width;
    let dims = packed.shape().dims();
    if dims.len() != 2 || dims[0] != batch * q_tokens || dims[1] != row {
        return Err(Error::ShapeMismatch {
            expected: format!("[{}, {row}]", batch * q_tokens),
            got: packed.shape().to_string(),
        });
    }
    require_numel(out, batch * q_tokens * q_heads * head_dim, || {
        format!("[{batch}, {q_tokens}, {q_heads}, {head_dim}]")
    })?;
    let base = bf16_ptr(ctx, packed)?;
    let element = DType::BF16.size_in_bytes();
    // SAFETY: both offsets stay inside `packed`, whose shape was just checked
    // against `q_width + 2 * kv_width` columns.
    let k = unsafe { (base as *mut u8).add(q_width * element) as *const c_void };
    let v = unsafe { (base as *mut u8).add((q_width + kv_width) * element) as *const c_void };
    let bound = Bound {
        q: base,
        k,
        v,
        out: bf16_ptr(ctx, out)?,
        kv_batch_stride: q_tokens * row,
        kv_token_stride: row,
    };
    dispatch_attention(ctx, geometry, &bound, row)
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

/// The shape and layout checks every attention entry point owes its caller
/// before any launch, culminating in the device pointers.
fn validate_and_bind(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
) -> Result<Bound> {
    // The offset-free entry points take tensors that are exactly the query
    // block, and that exactness is a contract their callers rely on. A window
    // into a larger buffer goes through `attention_at` instead.
    let q_elements = geometry.batch * geometry.q_tokens * geometry.q_heads * geometry.head_dim;
    for t in [q, out] {
        require_numel(t, q_elements, || {
            format!(
                "[{}, {}, {}, {}]",
                geometry.batch, geometry.q_tokens, geometry.q_heads, geometry.head_dim
            )
        })?;
    }
    validate_and_bind_at(ctx, q, k, v, geometry, out, 0, 0)
}

fn validate_and_bind_at(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
    q_row_offset: usize,
    out_row_offset: usize,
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
    if batch == 0 || kv_heads == 0 || q_heads % kv_heads != 0 || head_dim == 0 || kv_tokens == 0 {
        return Err(Error::Contract("apxinf-hip attention: invalid geometry"));
    }
    let rows = batch * q_tokens;
    let row_width = q_heads * head_dim;
    // A window into a larger buffer: only the range has to be inside, and the
    // tensor has to be a whole number of rows for the row stride to mean
    // anything.
    for (t, offset) in [(q, q_row_offset), (out, out_row_offset)] {
        let needed = (offset + rows) * row_width;
        if t.numel() < needed || !t.numel().is_multiple_of(row_width) {
            return Err(Error::ShapeMismatch {
                expected: format!(
                    "at least {needed} elements: {rows} rows of {row_width} at row offset {offset}"
                ),
                got: t.shape().to_string(),
            });
        }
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
            "apxinf-hip attention: {kv_tokens} keys requested, the cache holds {}",
            per_batch / kv_row
        )));
    }
    // A causal start at or past the last key is never "mask the rows before
    // it": the apxinf kernel would clamp it and return full attention, and
    // the CK path reads it as an alignment it has no instance for. Both are
    // silent nonsense, so refuse it here.
    if let Some(start) = geometry.causal_query_start {
        if start >= kv_tokens {
            return Err(Error::Other(format!(
                "apxinf-hip attention: causal_query_start {start} is not inside the \
                 {kv_tokens}-key window"
            )));
        }
    }
    // BF16 elements are two bytes; every kernel indexes rows off these bases.
    let offset_bytes = |offset: usize| offset * row_width * 2;
    // SAFETY: each pointer is advanced by `offset_bytes`, which the range check
    // above proved stays inside its tensor, and the result is only read or
    // written through `rows * row_width` elements from there.
    let (q_ptr, out_ptr) = unsafe {
        (
            (bf16_ptr(ctx, q)? as *mut u8).add(offset_bytes(q_row_offset)) as *mut c_void,
            (bf16_ptr(ctx, out)? as *mut u8).add(offset_bytes(out_row_offset)) as *mut c_void,
        )
    };
    Ok(Bound {
        q: q_ptr,
        k: bf16_ptr(ctx, k)?,
        v: bf16_ptr(ctx, v)?,
        out: out_ptr,
        kv_batch_stride: per_batch,
        kv_token_stride: kv_row,
    })
}

/// The first `kv_tokens` rows of a strided K/V buffer must fit inside the
/// accessible allocation. `validate_and_bind` checks tightly packed row
/// counts, but the WMMA kernels address row `r` at `r * row_stride`, so a
/// dense-sized buffer passed with a padded stride reads (or, for V, can
/// fault) past its end on the high rows. The bound is
/// `(kv_tokens - 1) * row_stride + dense_row` elements, computed with
/// overflow checks.
///
/// The extent compared is the *storage* size, not `numel`: the fused-qkv
/// callers hand these entries a column view whose declared storage covers
/// the rest of the parent row, which is what the strided read addresses.
/// A plain dense tensor has `storage == numel` and is rejected here.
fn check_strided_kv_capacity(
    what: &str,
    tensor: &Tensor,
    kv_tokens: usize,
    row_stride: usize,
    dense_row: usize,
) -> Result<()> {
    let needed = kv_tokens
        .saturating_sub(1)
        .checked_mul(row_stride)
        .and_then(|tail| tail.checked_add(dense_row))
        .ok_or_else(|| {
            Error::Other(format!("{what}: row-stride arithmetic overflows usize"))
        })?;
    let accessible = tensor.storage().len() / tensor.dtype().size_in_bytes();
    if accessible < needed {
        return Err(Error::ShapeMismatch {
            expected: format!(
                "at least {needed} accessible elements for {kv_tokens} rows at stride \
                 {row_stride} (a padded buffer or a view over one)"
            ),
            got: format!(
                "{accessible} accessible elements ({} declared)",
                tensor.shape()
            ),
        });
    }
    Ok(())
}

/// apxinf's own kernel: F32 scores and probabilities, every geometry.
///
/// `q_token_stride` is the address stride between q rows in elements —
/// `q_heads * head_dim` for a contiguous q, wider for a packed section.
fn launch_native(
    ctx: &HipContext,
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
    DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
    check("attention", unsafe {
        ffi::apxinf_hip_native_attention(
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
    })
}

/// [`attention`](self::attention) with MolmoAct2's query-type mask: a query row
/// whose token is an image token also sees every image key, including ones
/// past its own causal bound and in other image blocks.
///
/// `is_image` holds one byte per key row (`1` = image token), indexed by the
/// key row; a prefill, where query rows and key rows are the same positions,
/// is the case this exists for. The rule the reference applies is
/// `allow(q, k) = (k <= q) or (image[q] and image[k])`, both with and without a
/// causal bound, so `geometry.causal_query_start` still selects the causal
/// part. Only the correctness kernel implements this: CK's instances have no
/// arbitrary mask, so this always takes the native path.
pub fn attention_image_bias(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: &crate::native::HipDeviceBytes,
    out: &Tensor,
) -> Result<()> {
    attention_masked(ctx, q, k, v, geometry, Some(is_image), None, out)
}

/// [`attention_image_bias`](self::attention_image_bias) plus an optional
/// per-key validity bitmap: a key whose byte is `0` is removed from the
/// softmax entirely, rather than scoring zero and still taking weight.
/// MolmoAct2's pooling attention needs this for the patches a 2x2 window
/// leaves out at the edge of a 27-wide patch grid.
#[allow(clippy::too_many_arguments)]
pub fn pooling_attention_biased(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_bias: Option<&Tensor>,
    k_bias: Option<&Tensor>,
    v_bias: Option<&Tensor>,
    geometry: &AttentionGeometry,
    valid_key: Option<&crate::native::HipDeviceBytes>,
    out: &Tensor,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    if let Some(bitmap) = valid_key {
        let needed = geometry.batch * geometry.kv_tokens;
        if bitmap.len() < needed {
            return Err(Error::DataLengthMismatch {
                expected: needed,
                got: bitmap.len(),
            });
        }
    }
    if geometry.q_tokens != 1 || geometry.head_dim != 72 || geometry.kv_tokens == 0 || geometry.kv_tokens > 4 {
        return Err(Error::Contract(
            "pooling_attention_biased requires q_tokens=1, head_dim=72, kv_tokens in 1..=4",
        ));
    }
    let qb_ptr = match q_bias {
        Some(b) => bf16_ptr(ctx, b)?.cast_const(),
        None => std::ptr::null(),
    };
    let kb_ptr = match k_bias {
        Some(b) => bf16_ptr(ctx, b)?.cast_const(),
        None => std::ptr::null(),
    };
    let vb_ptr = match v_bias {
        Some(b) => bf16_ptr(ctx, b)?.cast_const(),
        None => std::ptr::null(),
    };
    let scale = 1.0f32 / (geometry.head_dim as f32).sqrt();
    check("pooling_attention_biased", unsafe {
        ffi::apxinf_hip_native_pooling_attention_biased(
            bound.q,
            bound.k,
            bound.v,
            qb_ptr,
            kb_ptr,
            vb_ptr,
            bound.out,
            valid_key.map_or(std::ptr::null(), |b| b.ptr()),
            int(geometry.batch)?,
            int(geometry.q_heads)?,
            int(geometry.kv_heads)?,
            int(geometry.head_dim)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            scale,
            ctx.stream(),
        )
    })?;
    DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn attention_masked(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: Option<&crate::native::HipDeviceBytes>,
    valid_key: Option<&crate::native::HipDeviceBytes>,
    out: &Tensor,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    if is_image.is_none() && valid_key.is_none() {
        return Err(Error::Contract(
            "apxinf-hip attention_masked: at least one bitmap is required",
        ));
    }
    // `is_image` is indexed by key row (one prompt), `valid_key` by
    // (batch, key row) -- the pooling runs one window per batch entry.
    if let Some(bitmap) = is_image {
        if bitmap.len() < geometry.kv_tokens {
            return Err(Error::DataLengthMismatch {
                expected: geometry.kv_tokens,
                got: bitmap.len(),
            });
        }
    }
    if let Some(bitmap) = valid_key {
        let needed = geometry.batch * geometry.kv_tokens;
        if bitmap.len() < needed {
            return Err(Error::DataLengthMismatch {
                expected: needed,
                got: bitmap.len(),
            });
        }
    }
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
    check("attention_masked", unsafe {
        ffi::apxinf_hip_native_attention_masked(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            is_image.map_or(std::ptr::null(), |b| b.ptr()),
            valid_key.map_or(std::ptr::null(), |b| b.ptr()),
            int(batch)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(q_heads * head_dim)?,
            scale,
            query_start,
            ctx.stream(),
        )
    })
}

/// [`attention_masked`](self::attention_masked) with a tile of query rows per
/// block, so each K/V element is loaded once per tile instead of once per row.
///
/// The arithmetic order is unchanged — the dot accumulates in `head_dim` order,
/// the softmax reduction walks the same tree, and each row's PV sum still runs
/// over keys in order — so the result is bit-identical to the one-row kernel.
/// On the MolmoAct2 text prefill the one-row kernel re-reads ~4 GB of K/V per
/// layer; this one reads a `kAttentionRows`-th of that.
pub fn attention_masked_tiled(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: Option<&crate::native::HipDeviceBytes>,
    valid_key: Option<&crate::native::HipDeviceBytes>,
    out: &Tensor,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    if is_image.is_none() && valid_key.is_none() {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_tiled: at least one bitmap is required",
        ));
    }
    // `is_image` is indexed by key row (one prompt), `valid_key` by
    // (batch, key row) -- the pooling runs one window per batch entry.
    if let Some(bitmap) = is_image {
        if bitmap.len() < geometry.kv_tokens {
            return Err(Error::DataLengthMismatch {
                expected: geometry.kv_tokens,
                got: bitmap.len(),
            });
        }
    }
    if let Some(bitmap) = valid_key {
        let needed = geometry.batch * geometry.kv_tokens;
        if bitmap.len() < needed {
            return Err(Error::DataLengthMismatch {
                expected: needed,
                got: bitmap.len(),
            });
        }
    }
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
    check("attention_masked_tiled", unsafe {
        ffi::apxinf_hip_native_attention_masked_tiled(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            is_image.map_or(std::ptr::null(), |b| b.ptr()),
            valid_key.map_or(std::ptr::null(), |b| b.ptr()),
            int(batch)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(q_heads * head_dim)?,
            scale,
            query_start,
            0,
            ctx.stream(),
        )
    })
}

/// [`attention_masked`](self::attention_masked) that also writes each row's
/// log-sum-exp: `lse[(batch * q_heads + head) * q_tokens + row]`, `-inf` for
/// a row with no visible key. The composite CK path merges two such parts by
/// these values.
pub fn attention_masked_lse(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: Option<&crate::native::HipDeviceBytes>,
    valid_key: Option<&crate::native::HipDeviceBytes>,
    out: &Tensor,
    lse: &Tensor,
) -> Result<()> {
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    if is_image.is_none() && valid_key.is_none() {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_lse: at least one bitmap is required",
        ));
    }
    if lse.dtype() != apxinf_core::DType::F32
        || lse.numel() != geometry.batch * geometry.q_heads * geometry.q_tokens
    {
        return Err(Error::ShapeMismatch {
            expected: format!("[batch * heads * q_tokens] f32 = {}", geometry.batch * geometry.q_heads * geometry.q_tokens),
            got: lse.shape().to_string(),
        });
    }
    for bitmap in [is_image, valid_key].into_iter().flatten() {
        if bitmap.len() < geometry.kv_tokens {
            return Err(Error::DataLengthMismatch {
                expected: geometry.kv_tokens,
                got: bitmap.len(),
            });
        }
    }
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
    let (pq, pk, pv, po, plse) = (
        bf16_ptr(ctx, q)?,
        bf16_ptr(ctx, k)?,
        bf16_ptr(ctx, v)?,
        bf16_ptr(ctx, out)?,
        f32_ptr(ctx, lse)?,
    );
    let null = std::ptr::null();
    check("attention_masked_lse", unsafe {
        ffi::apxinf_hip_native_attention_masked_lse(
            pq,
            pk,
            pv,
            po,
            plse,
            is_image.map_or(null, |b| b.ptr()),
            valid_key.map_or(null, |b| b.ptr()),
            int(batch)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(q_heads * head_dim)?,
            scale,
            query_start,
            ctx.stream(),
        )
    })
}

/// MolmoAct2's "causal OR image-to-image" attention as three device pieces,
/// all CK-or-our-own fast kernels, merged exactly:
///
/// * **A** — CK causal over every row, `mask_top_left`. CK does not export its
///   softmax statistics, so the rows that need to merge (the image rows) get
///   their A-side log-sum-exp from [`causal_lse`], a q·k-only kernel that
///   costs about half of A's traffic.
/// * **B** — the image tail, `image_q ∧ image_k ∧ k > q`: the masked kernel
///   in `past_only` mode, with its log-sum-exp.
/// * **merge** — online-softmax weighted sum over the disjoint key sets.
///
/// The key sets of A and B are disjoint (`k <= q` against `k > q`), so the
/// merge is exact. Text rows have no B keys, so their weight is zero and they
/// take A unchanged.
///
/// The three scratch tensors are caller-owned (an arena plan allocates them
/// once): `out_b` `[q_tokens, q_heads, head_dim]` BF16, `lse_a`/`lse_b`
/// `[q_heads, q_tokens]` F32.
#[allow(clippy::too_many_arguments)]
pub fn attention_masked_ck_composite(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: &crate::native::HipDeviceBytes,
    out_b: &Tensor,
    lse_a: &Tensor,
    lse_b: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let AttentionGeometry { batch, q_tokens, q_heads, head_dim, .. } = *geometry;
    if batch != 1 {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_ck_composite: batch 1 only",
        ));
    }
    if out_b.shape().dims() != &[q_tokens, q_heads, head_dim] {
        return Err(Error::ShapeMismatch {
            expected: format!("[{q_tokens}, {q_heads}, {head_dim}]"),
            got: out_b.shape().to_string(),
        });
    }
    // A: CK causal over every row, with its log-sum-exp exported directly --
    // the vendored set now carries an LSE variant of the d128 masked
    // instantiation, so the merge needs no second statistics pass. Geometries
    // it does not cover fall back to the attention-plus-causal-lse pair.
    let AttentionGeometry {
        q_tokens: a_tokens,
        q_heads: a_heads,
        kv_heads: a_kv_heads,
        head_dim: a_dim,
        kv_tokens: a_kv_tokens,
        causal_query_start: a_start,
        ..
    } = *geometry;
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    let query_start = match a_start {
        None => -1,
        Some(start) => int(start)?,
    };
    let scale = 1.0 / (a_dim as f32).sqrt();
    let ck_lse = unsafe {
        ffi::apxinf_hip_ck_attention_lse(
            DTYPE_BF16,
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            f32_ptr(ctx, lse_a)?,
            int(geometry.batch)?,
            int(a_tokens)?,
            int(a_heads)?,
            int(a_kv_heads)?,
            int(a_dim)?,
            int(a_kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(a_heads * a_dim)?,
            scale,
            query_start,
            ctx.stream(),
        )
    };
    if ck_lse != 0 {
        attention(ctx, q, k, v, geometry, AttentionKernel::Ck, None, out)?;
        causal_lse(ctx, q, k, geometry, is_image, lse_a)?;
    }
    // B: the image tail (`image_q ∧ image_k ∧ k > q`), with its log-sum-exp,
    // on the tiled kernel (the one-row path measured 5x slower here).
    let AttentionGeometry {
        q_tokens,
        q_heads: heads,
        kv_heads,
        head_dim: hdim,
        kv_tokens,
        causal_query_start,
        ..
    } = *geometry;
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    let query_start = match causal_query_start {
        None => -1,
        Some(start) => int(start)?,
    };
    let scale = 1.0 / (hdim as f32).sqrt();
    check("attention_masked_tiled_lse_past", unsafe {
        ffi::apxinf_hip_native_attention_masked_tiled_lse(
            bound.q,
            bound.k,
            bound.v,
            bf16_ptr(ctx, out_b)?,
            f32_ptr(ctx, lse_b)?,
            is_image.ptr(),
            int(q_tokens)?,
            int(heads)?,
            int(kv_heads)?,
            int(hdim)?,
            int(kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(heads * hdim)?,
            scale,
            query_start,
            1,
            ctx.stream(),
        )
    })?;
    // Merge: image rows combine A and B; text rows keep A (B is -inf). The
    // merge reads and writes the same storage `out` already holds: part A
    // wrote it, and the elementwise merge reads each index once, so an
    // in-place pass over a reshaped alias is safe.
    let merged = out.reshape(vec![q_tokens, q_heads, head_dim])?;
    let o_a = out.reshape(vec![q_tokens, q_heads, head_dim])?;
    merge_attention(ctx, &[&o_a, &out_b], &[&lse_a, &lse_b], &merged)
}

/// MolmoAct2's prefill mask on the WMMA path: `(k <= q) OR (image_q AND
/// image_k)`, head_dim 128, batch 1, `kv_tokens == q_tokens`. Same semantics
/// as [`attention_masked_tiled`](self::attention_masked_tiled); the
/// numerics contract is XGH4's (F32 softmax, P rounded to BF16 for both the
/// row sum and the PV product).
///
/// `v_row_stride` overrides the v input's row stride in elements — the packed
/// row width when v is a column section of a fused qkv projection output.
/// `q` and `k` keep their dense strides here (the text path rotates both
/// into dense tensors before the call; only v stays a section).
pub fn attention_masked_wmma(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: &crate::native::HipDeviceBytes,
    v_row_stride: usize,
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
    if batch != 1 || head_dim != 128 || kv_tokens != q_tokens {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_wmma: batch 1, head_dim 128, kv == q",
        ));
    }
    if is_image.len() < q_tokens {
        return Err(Error::DataLengthMismatch {
            expected: q_tokens,
            got: is_image.len(),
        });
    }
    if v_row_stride < kv_heads * head_dim {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_wmma: v row stride below the dense minimum",
        ));
    }
    check_strided_kv_capacity(
        "apxinf-hip attention_masked_wmma: v",
        v,
        kv_tokens,
        v_row_stride,
        kv_heads * head_dim,
    )?;
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    check("attention_masked_wmma", unsafe {
        ffi::apxinf_hip_native_wmma_masked(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            is_image.ptr(),
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(q_heads * head_dim)?,
            long(kv_heads * head_dim)?,
            long(v_row_stride)?,
            ctx.stream(),
        )
    })
}

/// Precompute per-tile `(active_groups, q_img_bits)` and per-32-key-group `k_img_bits`
/// once for all layers sharing `is_image`. `meta` must be at least 64 F32 slots (256 B).
pub fn prep_text_attn_meta(
    ctx: &HipContext,
    is_image: &crate::native::HipDeviceBytes,
    tokens: usize,
    meta: &Tensor,
) -> Result<()> {
    if tokens == 0 || tokens > 512 {
        return Err(Error::Contract(
            "apxinf-hip prep_text_attn_meta: tokens must be in 1..=512",
        ));
    }
    if is_image.len() < tokens {
        return Err(Error::DataLengthMismatch {
            expected: tokens,
            got: is_image.len(),
        });
    }
    if meta.dtype() != apxinf_core::DType::F32 || meta.numel() < 64 {
        return Err(Error::Contract(
            "apxinf-hip prep_text_attn_meta: meta must be F32 with >= 64 elements",
        ));
    }
    check("prep_text_attn_meta", unsafe {
        ffi::apxinf_hip_native_prep_text_attn_meta(
            is_image.ptr(),
            ctx.ptr(meta)? as *mut std::ffi::c_void,
            int(tokens)?,
            ctx.stream(),
        )
    })
}

/// Same as `attention_masked_wmma`, optionally consuming `meta` built by `prep_text_attn_meta`
/// to skip per-CTA `is_image` scans and inner-loop global byte loads.
#[allow(clippy::too_many_arguments)]
pub fn attention_masked_wmma_precomputed(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: &crate::native::HipDeviceBytes,
    meta: Option<&Tensor>,
    v_row_stride: usize,
    out: &Tensor,
) -> Result<()> {
    attention_masked_wmma_precomputed_strided(
        ctx,
        q,
        k,
        v,
        geometry,
        is_image,
        meta,
        geometry.kv_heads * geometry.head_dim,
        v_row_stride,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_masked_wmma_precomputed_strided(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    is_image: &crate::native::HipDeviceBytes,
    meta: Option<&Tensor>,
    k_row_stride: usize,
    v_row_stride: usize,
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
    if batch != 1 || head_dim != 128 || kv_tokens != q_tokens {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_wmma_precomputed: requires batch == 1, head_dim == 128, kv_tokens == q_tokens",
        ));
    }
    if is_image.len() < q_tokens {
        return Err(Error::DataLengthMismatch {
            expected: q_tokens,
            got: is_image.len(),
        });
    }
    if k_row_stride < kv_heads * head_dim || v_row_stride < kv_heads * head_dim {
        return Err(Error::Contract(
            "apxinf-hip attention_masked_wmma_precomputed: k/v row stride below the dense minimum",
        ));
    }
    let dense_row = kv_heads * head_dim;
    check_strided_kv_capacity(
        "apxinf-hip attention_masked_wmma_precomputed: k",
        k,
        kv_tokens,
        k_row_stride,
        dense_row,
    )?;
    check_strided_kv_capacity(
        "apxinf-hip attention_masked_wmma_precomputed: v",
        v,
        kv_tokens,
        v_row_stride,
        dense_row,
    )?;
    let meta_ptr = match meta {
        Some(m) => {
            if m.dtype() != apxinf_core::DType::F32 || m.numel() < 64 {
                return Err(Error::Contract(
                    "apxinf-hip attention_masked_wmma_precomputed: invalid meta buffer",
                ));
            }
            ctx.ptr(m)? as *const std::ffi::c_void
        }
        None => std::ptr::null(),
    };
    let bound = validate_and_bind(ctx, q, k, v, geometry, out)?;
    check("attention_masked_wmma_precomputed", unsafe {
        ffi::apxinf_hip_native_wmma_masked_precomputed(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            is_image.ptr(),
            meta_ptr,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(q_heads * head_dim)?,
            long(k_row_stride)?,
            long(v_row_stride)?,
            ctx.stream(),
        )
    })
}

/// The causal log-sum-exp for MolmoAct2's merge:
/// `lse[head, row] = logsumexp(scale · q[row, head] · k[0..=row])` for every
/// row (text rows merge with weight 1 against B's `-inf`). Reads q and k
/// only, so it costs about half the traffic of the attention it merges with.
pub fn causal_lse(
    ctx: &HipContext,
    q: &Tensor,
    k: &Tensor,
    geometry: &AttentionGeometry,
    is_image: &crate::native::HipDeviceBytes,
    lse: &Tensor,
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
    if lse.dtype() != apxinf_core::DType::F32 || lse.numel() != batch * q_heads * q_tokens {
        return Err(Error::ShapeMismatch {
            expected: format!("[batch * heads * q_tokens] f32 = {}", batch * q_heads * q_tokens),
            got: lse.shape().to_string(),
        });
    }
    if is_image.len() < q_tokens {
        return Err(Error::DataLengthMismatch {
            expected: q_tokens,
            got: is_image.len(),
        });
    }
    // Not `validate_and_bind`: `lse` is a statistics buffer, not an attention
    // output with the query's shape. Bind q and k directly.
    let (pq, pk) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, k)?);
    let kv_batch_stride = k.numel() / batch;
    let kv_token_stride = kv_heads * head_dim;
    let query_start = match causal_query_start {
        None => -1,
        Some(start) => int(start)?,
    };
    let scale = 1.0 / (head_dim as f32).sqrt();
    check("causal_lse", unsafe {
        ffi::apxinf_hip_native_causal_lse(
            pq,
            pk,
            f32_ptr(ctx, lse)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(kv_batch_stride)?,
            long(kv_token_stride)?,
            long(q_heads * head_dim)?,
            scale,
            query_start,
            is_image.ptr(),
            0,
            ctx.stream(),
        )
    })
}

/// Merge `n` partial attention results over disjoint key sets into `out`,
/// weighted by their log-sum-exps: `out = Σ w_i o_i / Σ w_i`.
/// `outs[i]` is `[rows, heads, head_dim]` BF16 and `lses[i]` the matching
/// `[heads, rows]`-major F32 from [`attention_masked_lse`].
pub fn merge_attention(
    ctx: &HipContext,
    outs: &[&Tensor],
    lses: &[&Tensor],
    out: &Tensor,
) -> Result<()> {
    if outs.is_empty() || outs.len() != lses.len() || outs.len() > 3 {
        return Err(Error::Contract(
            "apxinf-hip merge_attention: 1..=3 parts with matching lses",
        ));
    }
    let rows = outs[0].shape().dims()[0];
    let heads = outs[0].shape().dims()[1];
    let head_dim = outs[0].shape().dims()[2];
    for (o, l) in outs.iter().zip(lses) {
        if o.shape().dims() != &[rows, heads, head_dim] || o.dtype() != apxinf_core::DType::BF16 {
            return Err(Error::ShapeMismatch {
                expected: format!("[{rows}, {heads}, {head_dim}] bf16"),
                got: o.shape().to_string(),
            });
        }
        if l.numel() != rows * heads || l.dtype() != apxinf_core::DType::F32 {
            return Err(Error::ShapeMismatch {
                expected: format!("[{heads}, {rows}] f32"),
                got: l.shape().to_string(),
            });
        }
    }
    if out.shape().dims() != &[rows, heads, head_dim] {
        return Err(Error::ShapeMismatch {
            expected: format!("[{rows}, {heads}, {head_dim}]"),
            got: out.shape().to_string(),
        });
    }
    // The pointers travel as kernel arguments, not a device array; the two
    // unused slots of the fixed three are null.
    let null = std::ptr::null();
    let mut parts: Vec<(*const c_void, *const c_void)> = outs
        .iter()
        .zip(lses)
        .map(|(o, l)| Ok((bf16_ptr(ctx, o)? as *const c_void, f32_ptr(ctx, l)? as *const c_void)))
        .collect::<Result<_>>()?;
    while parts.len() < 3 {
        parts.push((null, null));
    }
    let po = bf16_ptr(ctx, out)?;
    let [(o0, l0), (o1, l1), (o2, l2)] = [parts[0], parts[1], parts[2]];
    check("merge_attention", unsafe {
        ffi::apxinf_hip_native_merge_attention(
            o0,
            l0,
            o1,
            l1,
            o2,
            l2,
            outs.len() as i32,
            po,
            rows as i64,
            heads as i32,
            head_dim as i32,
            ctx.stream(),
        )
    })
}

/// apxinf's folded flash-decoding pair (`kernels/folded_attention.hip`).
///
/// The caller (`attention()`) checks [`supports_folded_geometry`] before
/// reaching here, and we assert it again as defense in depth; `scratch`
/// missing is the one runtime gap, returned as `false` for the split-KV
/// fallback. q here is a whole contiguous tensor — the packed projection path
/// never routes to `Folded`.
fn launch_folded(
    ctx: &HipContext,
    geometry: &AttentionGeometry,
    bound: &Bound,
    scratch: Option<&Tensor>,
) -> Result<bool> {
    if !supports_folded_geometry(ctx.caps().base_arch(), geometry) {
        return Err(Error::Contract(
            "apxinf-hip attention: AttentionKernel::Folded geometry/device contract failed",
        ));
    }
    // The pair loads Q, K and V as uint4 (16-byte) vectors straight from the
    // base pointers. A contiguous BF16 view is only guaranteed 2-byte aligned
    // and neither the geometry nor the stride checks imply otherwise, so a
    // view offset by an odd element count must be refused rather than
    // launched.
    if (bound.q as usize) % 16 != 0 || (bound.k as usize) % 16 != 0 || (bound.v as usize) % 16 != 0
    {
        return Err(Error::Contract(
            "apxinf-hip attention: AttentionKernel::Folded requires 16-byte-aligned q, k and v",
        ));
    }
    let Some(scratch) = scratch else {
        return Ok(false);
    };
    let q_rows = geometry.batch * geometry.q_tokens * geometry.q_heads;
    let needed = attention_scratch_elements(geometry, AttentionKernel::Folded);
    if scratch.dtype() != DType::F32 || scratch.numel() < needed {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {needed} f32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    let base = ctx.ptr(scratch)?;
    let scale = 1.0 / (geometry.head_dim as f32).sqrt();
    check("attention (folded)", unsafe {
        ffi::apxinf_hip_folded_attention(
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            base,
            int(q_rows)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_token_stride)?,
            scale,
            // No key gap yet: the kernel takes its original single-range path.
            0,
            0,
            ctx.stream(),
        )
    })?;
    DISPATCHES[2].fetch_add(1, Ordering::Relaxed);
    Ok(true)
}

/// CK's fused flash-attention forward, `rows` query rows of `heads` heads at
/// `q_row_stride` elements apart. Returns `Ok(false)` when no vendored
/// instance covers the call, so the caller falls back to apxinf's kernel.
fn launch_ck_fused(
    ctx: &HipContext,
    geometry: &AttentionGeometry,
    bound: &Bound,
    rows: usize,
    heads: usize,
    q_row_stride: usize,
) -> Result<bool> {
    let query_start = match geometry.causal_query_start {
        None => -1,
        Some(start) => int(start)?,
    };
    let scale = 1.0 / (geometry.head_dim as f32).sqrt();
    let status = unsafe {
        ffi::apxinf_hip_ck_attention(
            DTYPE_BF16,
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            int(geometry.batch)?,
            int(rows)?,
            int(heads)?,
            int(geometry.kv_heads)?,
            int(geometry.head_dim)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            long(q_row_stride)?,
            scale,
            query_start,
            ctx.stream(),
        )
    };
    if status == ffi::NO_CK_INSTANCE {
        return Ok(false);
    }
    check("attention (CK)", status)?;
    DISPATCHES[1].fetch_add(1, Ordering::Relaxed);
    Ok(true)
}

/// CK's split-KV forward: keys split across `splits` workgroups per query
/// tile, combined through F32 partials in `scratch`. Returns `Ok(false)`
/// when the vendored instances cannot serve the call — they are unmasked —
/// so the caller falls back to apxinf's kernel.
fn launch_ck_splitkv(
    ctx: &HipContext,
    geometry: &AttentionGeometry,
    bound: &Bound,
    splits: usize,
    scratch: Option<&Tensor>,
) -> Result<bool> {
    if geometry.causal_query_start.is_some() {
        return Ok(false);
    }
    let AttentionGeometry {
        batch,
        q_tokens,
        q_heads,
        head_dim,
        ..
    } = *geometry;
    let needed = attention_scratch_elements(
        geometry,
        AttentionKernel::CkSplitKv { splits },
    );
    let scratch = scratch
        .ok_or(Error::Contract("apxinf-hip attention: split-KV needs scratch"))?;
    if scratch.dtype() != DType::F32 || scratch.numel() < needed {
        return Err(Error::ShapeMismatch {
            expected: format!("at least {needed} f32 scratch elements"),
            got: format!("{} {}", scratch.shape(), scratch.dtype()),
        });
    }
    let base = ctx.ptr(scratch)?;
    // The log-sum-exp block is padded to 64 elements so the output block
    // starts 256-byte aligned.
    let lse_elements = (batch * q_heads * splits * q_tokens).next_multiple_of(64);
    // SAFETY: the scratch holds `needed` floats, which is the padded
    // log-sum-exp block plus the output block.
    let o_acc = unsafe { base.cast::<f32>().add(lse_elements) };
    let status = unsafe {
        ffi::apxinf_hip_ck_attention_splitkv(
            DTYPE_BF16,
            bound.q,
            bound.k,
            bound.v,
            bound.out,
            int(batch)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(geometry.kv_heads)?,
            int(head_dim)?,
            int(geometry.kv_tokens)?,
            long(bound.kv_batch_stride)?,
            long(bound.kv_token_stride)?,
            int(splits)?,
            base,
            o_acc.cast(),
            1.0 / (head_dim as f32).sqrt(),
            ctx.stream(),
        )
    };
    if status == ffi::NO_CK_INSTANCE {
        return Ok(false);
    }
    check("ck split-KV attention", status)?;
    DISPATCHES[1].fetch_add(1, Ordering::Relaxed);
    Ok(true)
}

/// The provider routing for the packed entry point: CK where a vendored
/// instance covers the geometry, apxinf's kernel otherwise, with the
/// dispatch counters on both paths.
///
/// `q_token_stride` is the address stride between q rows in elements —
/// `q_heads * head_dim` for a contiguous q, wider for a packed section.
fn dispatch_attention(
    ctx: &HipContext,
    geometry: &AttentionGeometry,
    bound: &Bound,
    q_token_stride: usize,
) -> Result<()> {
    if geometry.head_dim == 72
        && geometry.causal_query_start.is_none()
        && geometry.q_tokens >= 128
        && geometry.kv_tokens >= 128
        && (q_token_stride & 3) == 0
        && (bound.kv_token_stride & 3) == 0
        && (bound.kv_batch_stride & 3) == 0
    {
        let scale = 1.0 / (geometry.head_dim as f32).sqrt();
        check("attention (WMMA d72)", unsafe {
            ffi::apxinf_hip_native_wmma_unmasked_d72(
                bound.q,
                bound.k,
                bound.v,
                bound.out,
                int(geometry.batch)?,
                int(geometry.q_tokens)?,
                int(geometry.q_heads)?,
                int(geometry.kv_heads)?,
                int(geometry.kv_tokens)?,
                long(bound.kv_batch_stride)?,
                long(bound.kv_token_stride)?,
                long(q_token_stride)?,
                scale,
                ctx.stream(),
            )
        })?;
        DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    if ck_enabled() {
        let query_start = match geometry.causal_query_start {
            None => -1,
            Some(start) => int(start)?,
        };
        if unsafe {
            ffi::apxinf_hip_ck_attention_supported(
                DTYPE_BF16,
                int(geometry.head_dim)?,
                query_start,
                int(geometry.q_tokens)?,
                int(geometry.kv_tokens)?,
            )
        } == 1
            && launch_ck_fused(
                ctx,
                geometry,
                bound,
                geometry.q_tokens,
                geometry.q_heads,
                q_token_stride,
            )?
        {
            return Ok(());
        }
    }
    launch_native(ctx, geometry, bound, q_token_stride)
}

pub fn act_cross_attention_single_splitk4(
    ctx: &HipContext,
    q_partials: &Tensor,
    q_bias: Option<&Tensor>,
    k: &Tensor,
    v: &Tensor,
    eps: f32,
    scratch: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let keys = k.shape().dims()[0];
    let need = act_cross_scratch_elements(10, 8, keys);
    if q_partials.dtype() != apxinf_core::DType::F32
        || q_partials.numel() < 4 * 10 * 768
        || k.shape().dims()[1] != 768
        || v.shape().dims() != &[keys, 768]
        || out.shape().dims() != &[10, 768]
        || scratch.numel() < need
    {
        return Err(Error::Contract("act_cross_attention_single_splitk4 shape mismatch".into()));
    }
    let pb = match q_bias {
        Some(b) => ctx.ptr(b)? as *const std::ffi::c_void,
        None => std::ptr::null(),
    };
    check("act_cross_attention_single_splitk4", unsafe {
        ffi::apxinf_hip_native_act_cross_attention_single_splitk4(
            ctx.ptr(q_partials)?,
            pb,
            ctx.ptr(k)?,
            ctx.ptr(v)?,
            ctx.ptr(out)?,
            ctx.ptr(scratch)?,
            i32::try_from(keys).map_err(|_| Error::Contract("keys out of i32".into()))?,
            768,
            eps,
            ctx.stream(),
        )
    })
}

/// Elements (in BF16) of one layer's Wave32-512B packed K+V slab for 8 heads x head_dim=96.
pub fn ctx_kv_pack_w32_layer_elements(keys: usize) -> usize {
    let k_tiles = keys.div_ceil(16);
    8 * k_tiles * 12 * 32 * 8
}

/// Fused per-head K RMSNorm (8 heads x 96) + full-row V RMSNorm (768) -> Wave32-512B packed K+V.
pub fn ctx_kv_norm_pack_w32(
    ctx: &HipContext,
    raw_k: &Tensor,
    raw_v: &Tensor,
    layers: usize,
    keys: usize,
    eps: f32,
    kv_pack_all: &Tensor,
) -> Result<()> {
    let total_rows = layers * keys;
    let layer_elems = ctx_kv_pack_w32_layer_elements(keys);
    if layers == 0
        || keys == 0
        || raw_k.shape().dims() != &[total_rows, 768]
        || raw_v.shape().dims() != &[total_rows, 768]
        || kv_pack_all.dtype() != apxinf_core::DType::BF16
        || kv_pack_all.numel() < layers * layer_elems
    {
        return Err(Error::Contract("ctx_kv_norm_pack_w32 shape mismatch"));
    }
    let (pk, pv, pd) = (bf16_ptr(ctx, raw_k)?, bf16_ptr(ctx, raw_v)?, bf16_ptr(ctx, kv_pack_all)?);
    check("ctx_kv_norm_pack_w32", unsafe {
        ffi::apxinf_hip_native_ctx_kv_norm_pack_w32(
            pk,
            pv,
            pd,
            int(layers)?,
            int(keys)?,
            eps,
            ctx.stream(),
        )
    })
}

/// Zero-scratch, single-CTA-per-head Wave32-512B WMMA action cross-attention (10 x keys x 8 x 96)
/// consuming cross_q K_SPLIT=4 F32 partials + optional bias and pre-packed KV slab.
pub fn act_cross_w32_splitk4(
    ctx: &HipContext,
    q_partials: &Tensor,
    q_bias: Option<&Tensor>,
    kv_pack: &Tensor,
    keys: usize,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let need_kv = ctx_kv_pack_w32_layer_elements(keys);
    if keys == 0
        || q_partials.dtype() != apxinf_core::DType::F32
        || q_partials.numel() < 4 * 10 * 768
        || kv_pack.dtype() != apxinf_core::DType::BF16
        || kv_pack.numel() < need_kv
        || out.shape().dims() != &[10, 768]
    {
        return Err(Error::Contract("act_cross_w32_splitk4 shape mismatch"));
    }
    let pb = match q_bias {
        Some(b) => bf16_ptr(ctx, b)? as *const std::ffi::c_void,
        None => std::ptr::null(),
    };
    check("act_cross_w32_splitk4", unsafe {
        ffi::apxinf_hip_native_act_cross_w32_splitk4(
            ctx.ptr(q_partials)?,
            pb,
            bf16_ptr(ctx, kv_pack)?,
            bf16_ptr(ctx, out)?,
            int(keys)?,
            eps,
            ctx.stream(),
        )
    })
}
