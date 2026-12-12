//! The hyper-connection read as three bit-exact Metal kernels.
//!
//! Each decode step visits 81 hyper-connection read sites. Even under
//! `Compiled`, MLX dispatches roughly 18 primitives per site (14 tiny
//! elementwise ops on 32 KiB payloads plus three matmuls), running at the
//! Metal launch floor. These three kernels replace the full site with three
//! dispatches:
//!
//!   norm       grouped RMSNorm + FP32 scale           (4 ops -> 1)
//!   down_act   down + inject GEMV + silu / 2*sigmoid  (7 ops -> 1)
//!   up_mix     up GEMV + sigmoid + stream mean        (7 ops -> 1)
//!
//! Each kernel transcribes MLX's own reduction order and FP contraction mode
//! (default contraction in the RMSNorm and GEMV accumulators; `contract(off)`
//! in the BF16 epilogue helpers), so outputs are bit-identical to the unfused
//! MLX sequence.
//!
//! Portions adapted from EngineTailor, Copyright 2026 Haiyan Qin (MIT); see
//! NOTICE.

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::rc::Rc;

const HC_NORM_WRITE_HEADER: &str = r#"#include <metal_simdgroup>
#pragma clang fp contract(off)
inline bfloat16_t apxinf_hc_exact_write_bf16(float hf, float bf, float gt) {
    bfloat16_t prod = bfloat16_t(bf * gt);
    return bfloat16_t(hf + float(prod));
}
#pragma clang fp contract(on)
"#;

const HC_DOWN_HEADER: &str = r#"#include <metal_simdgroup>
#pragma clang fp contract(off)
inline bfloat16_t apxinf_hc_exact_sigmoid_bf16(bfloat16_t x) {
    bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
    return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}
inline bfloat16_t apxinf_hc_exact_silu_div_bf16(bfloat16_t v, bfloat16_t groups) {
    bfloat16_t q = v / groups;
    return q * apxinf_hc_exact_sigmoid_bf16(q);
}
inline bfloat16_t apxinf_hc_exact_inj_div_bf16(bfloat16_t v, bfloat16_t groups) {
    bfloat16_t q = v / groups;
    return bfloat16_t(2.0f) * apxinf_hc_exact_sigmoid_bf16(q);
}
#pragma clang fp contract(on)
inline float apxinf_hc_deq(uint word, uint j, uint bits, uint mask, float sc, float bi) {
    const uint shift = j * bits;
    const float q = float((word >> shift) & mask);
    return sc * q + bi;
}
"#;

const HC_UP_HEADER: &str = r#"#include <metal_simdgroup>
#pragma clang fp contract(off)
inline bfloat16_t apxinf_hc_exact_sigmoid_bf16(bfloat16_t x) {
    bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
    return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}
inline bfloat16_t apxinf_hc_exact_stream_mean_bf16(
    bfloat16_t u0, bfloat16_t u1, bfloat16_t u2, bfloat16_t u3,
    bfloat16_t n0, bfloat16_t n1, bfloat16_t n2, bfloat16_t n3
) {
    bfloat16_t p0 = apxinf_hc_exact_sigmoid_bf16(u0) * n0;
    bfloat16_t p1 = apxinf_hc_exact_sigmoid_bf16(u1) * n1;
    bfloat16_t p2 = apxinf_hc_exact_sigmoid_bf16(u2) * n2;
    bfloat16_t p3 = apxinf_hc_exact_sigmoid_bf16(u3) * n3;
    bfloat16_t s = p0 + p1;
    s = s + p2;
    s = s + p3;
    return s * bfloat16_t(0.25f);
}
#pragma clang fp contract(on)
inline float apxinf_hc_deq(uint word, uint j, uint bits, uint mask, float sc, float bi) {
    const uint shift = j * bits;
    const float q = float((word >> shift) & mask);
    return sc * q + bi;
}
"#;

/// One site's weights, borrowed for the call.
pub struct HyperReadWeights<'a> {
    /// `1 + w` in FP32, `[groups * width]`.
    pub norm: &'a Array,
    /// `[down_rows, groups * width]` in BF16.
    pub down: &'a Array,
    /// `[groups * width, down_rows]` in BF16.
    pub up: &'a Array,
    /// `[groups, groups * width]` in BF16, absent on the final mixer.
    pub inject: Option<&'a Array>,
}

/// One site's affine quantized weights (4-bit or 8-bit), borrowed for the call.
pub struct HyperReadQuantWeights<'a> {
    /// `1 + w` in FP32, `[groups * width]`.
    pub norm: &'a Array,
    /// Packed `[down_rows + (groups if has_inject), (groups * width) / (32 / bits)]` U32.
    pub down_q: &'a Array,
    /// BF16 scales `[out_n, (groups * width) / group_size]`.
    pub down_s: &'a Array,
    /// BF16 biases `[out_n, (groups * width) / group_size]`.
    pub down_b: &'a Array,
    /// Packed `[groups * width, down_rows / (32 / bits)]` U32.
    pub up_q: &'a Array,
    /// BF16 scales `[groups * width, down_rows / group_size]`.
    pub up_s: &'a Array,
    /// BF16 biases `[groups * width, down_rows / group_size]`.
    pub up_b: &'a Array,
    pub has_inject: bool,
    pub bits: i32,
    pub group_size: i32,
}

/// The three kernels of one hyper-connection read (plus opt-in quantized variants).
///
/// The kernels depend only on the geometry and epsilon, not on a site's
/// weights, so all 81 sites share one `Rc<FusedHyperRead>` and the Metal
/// library is built once.
pub struct FusedHyperRead {
    norm: MetalKernel,
    norm_write: MetalKernel,
    down_act: MetalKernel,
    up_mix: MetalKernel,
    down_act_q: MetalKernel,
    up_mix_q: MetalKernel,
    groups: usize,
    width: usize,
    down_rows: usize,
}

impl FusedHyperRead {
    pub fn new(
        stream: &Stream,
        groups: usize,
        width: usize,
        down_rows: usize,
        epsilon: f32,
    ) -> Result<Rc<Self>> {
        if groups != 4 || width != 2048 {
            return Err(Error::Contract(
                "hyper read requires groups == 4 and width == 2048",
            ));
        }
        if down_rows != 256 {
            return Err(Error::Contract(
                "hyper read requires down_rows == 256",
            ));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::Contract(
                "hyper read epsilon must be finite and positive",
            ));
        }
        let tag = format!("g{groups}_w{width}_r{down_rows}_eps_{:08x}", epsilon.to_bits());
        let norm = MetalKernel::new(
            stream,
            &format!("apxinf_hyper_norm_{tag}"),
            &["x", "scale"],
            &["normed"],
            &include_str!("../native/hyper_norm.metal")
                .replace("EPSILON", &format!("{epsilon:.12e}f")),
            "",
        )?;
        let norm_write = MetalKernel::new(
            stream,
            &format!("apxinf_hyper_norm_write_{tag}"),
            &["x", "branch", "gate", "scale"],
            &["written", "normed"],
            &include_str!("../native/hyper_norm_write.metal")
                .replace("EPSILON", &format!("{epsilon:.12e}f")),
            HC_NORM_WRITE_HEADER,
        )?;
        let down_act = MetalKernel::new(
            stream,
            &format!("apxinf_hyper_down_act_{tag}"),
            &["normed", "down", "inject"],
            &["a", "gate"],
            include_str!("../native/hyper_down_act.metal"),
            HC_DOWN_HEADER,
        )?;
        let up_mix = MetalKernel::new(
            stream,
            &format!("apxinf_hyper_up_mix_{tag}"),
            &["a", "up", "normed"],
            &["mixed"],
            include_str!("../native/hyper_up_mix.metal"),
            HC_UP_HEADER,
        )?;
        let down_act_q = MetalKernel::new(
            stream,
            &format!("apxinf_hyper_down_act_q_{tag}"),
            &["normed", "w_q", "w_s", "w_b"],
            &["a", "gate"],
            include_str!("../native/hyper_down_act_q.metal"),
            HC_DOWN_HEADER,
        )?;
        let up_mix_q = MetalKernel::new(
            stream,
            &format!("apxinf_hyper_up_mix_q_{tag}"),
            &["a", "w_q", "w_s", "w_b", "normed"],
            &["mixed"],
            include_str!("../native/hyper_up_mix_q.metal"),
            HC_UP_HEADER,
        )?;
        Ok(Rc::new(Self {
            norm,
            norm_write,
            down_act,
            up_mix,
            down_act_q,
            up_mix_q,
            groups,
            width,
            down_rows,
        }))
    }

    /// `written -> (mixed, injection)`.
    ///
    /// `written` is the residual stream, `[1, 1, groups * width]` BF16 at decode.
    /// `mixed` comes back `[1, 1, width]` BF16 and the gate, when present,
    /// `[1, 1, groups]` BF16.
    pub fn call(
        &self,
        written: &Array,
        weights: &HyperReadWeights<'_>,
    ) -> Result<(Array, Option<Array>)> {
        let stream_for = self.groups * self.width;
        if written.shape() != [1, 1, stream_for]
            || written.dtype() != MlxDType::BF16
            || weights.norm.shape() != [stream_for]
            || weights.norm.dtype() != MlxDType::F32
            || weights.down.shape() != [self.down_rows, stream_for]
            || weights.down.dtype() != MlxDType::BF16
            || weights.up.shape() != [stream_for, self.down_rows]
            || weights.up.dtype() != MlxDType::BF16
            || weights.inject.is_some_and(|i| {
                i.shape() != [self.groups, stream_for] || i.dtype() != MlxDType::BF16
            })
        {
            return Err(Error::Contract(
                "hyper read inputs or weights do not match kernel geometry/dtypes",
            ));
        }

        // SAFETY: `hyper_norm.metal` dispatches `groups` threadgroups of 512
        // threads, reading `N_READS = 4` contiguous elements per thread from
        // `x` and `scale` (both length `groups * width = 8192`) and writing
        // `normed` of the same length. Guards above enforce all shapes/dtypes.
        let normed = unsafe {
            self.norm.call(
                &[written.clone(), weights.norm.clone()],
                &[(&[1, 1, stream_for], MlxDType::BF16)],
                [self.groups * 512, 1, 1],
                [512, 1, 1],
                &[("T", TemplateArg::DType(MlxDType::BF16))],
            )?
        };
        let normed = normed.into_iter().next().unwrap();

        let inject_bound = weights.inject.unwrap_or(weights.down);
        let rows = self.down_rows + if weights.inject.is_some() { self.groups } else { 0 };
        let down_tgs = rows / 4; // TM = 4; down_rows == 256, groups == 4.
        // SAFETY: `hyper_down_act.metal` dispatches `down_tgs` threadgroups of
        // 256 threads (BN=8, SN=32, TN=4, TM=4). Threadgroups 0..64 read `down`
        // rows 0..256 and write `a[0..256]`; when `inject` is present,
        // threadgroup 64 reads `inject` rows 0..4 and writes `gate[0..4]`.
        // When `inject` is absent, `rows == 256` so `inject_bound` is never
        // dereferenced. Guards above enforce all shapes/dtypes.
        let mut out = unsafe {
            self.down_act.call(
                &[normed.clone(), weights.down.clone(), inject_bound.clone()],
                &[
                    (&[1, 1, self.down_rows], MlxDType::BF16),
                    (&[1, 1, self.groups], MlxDType::BF16),
                ],
                [down_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("DOWN_ROWS", TemplateArg::Int(self.down_rows as i32)),
                    ("OUT_N", TemplateArg::Int(rows as i32)),
                ],
            )?
        };
        let gate = out.pop().unwrap();
        let a = out.pop().unwrap();

        let up_tgs = self.width / (8 * 2); // BM = 8, TM = 2 -> 16 cols/TG, 128 TGs.
        // SAFETY: `hyper_up_mix.metal` dispatches `up_tgs` threadgroups of 256
        // threads (BM=8 simdgroups, TM=2 cols/simdgroup), cooperatively staging
        // `a[0..256]` into threadgroup memory, reading `up` `[8192, 256]` and
        // `normed` `[8192]` inside bounds, and writing `mixed[0..2048]`. Guards
        // above enforce all shapes/dtypes.
        let mixed = unsafe {
            self.up_mix.call(
                &[a, weights.up.clone(), normed],
                &[(&[1, 1, self.width], MlxDType::BF16)],
                [up_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("WIDTH", TemplateArg::Int(self.width as i32)),
                    ("LOWRANK", TemplateArg::Int(self.down_rows as i32)),
                ],
            )?
        };
        Ok((mixed.into_iter().next().unwrap(), weights.inject.map(|_| gate)))
    }

    /// Fused deferred residual write + hyper-connection read:
    /// `(hidden, branch, gate) -> (written, mixed, injection)`.
    ///
    /// Eliminates the separate `hyper_write` dispatch and its `[1, 4, 2048]`
    /// round-trip by folding `written = hidden + branch * gate` into the
    /// grouped RMSNorm launch with exact BF16 rounding.
    pub fn call_write(
        &self,
        hidden: &Array,
        branch: &Array,
        gate_in: &Array,
        weights: &HyperReadWeights<'_>,
    ) -> Result<(Array, Array, Option<Array>)> {
        let stream_for = self.groups * self.width;
        if hidden.shape() != [1, 1, stream_for]
            || hidden.dtype() != MlxDType::BF16
            || branch.shape() != [1, 1, self.width]
            || branch.dtype() != MlxDType::BF16
            || gate_in.shape() != [1, 1, self.groups]
            || gate_in.dtype() != MlxDType::BF16
            || weights.norm.shape() != [stream_for]
            || weights.norm.dtype() != MlxDType::F32
            || weights.down.shape() != [self.down_rows, stream_for]
            || weights.down.dtype() != MlxDType::BF16
            || weights.up.shape() != [stream_for, self.down_rows]
            || weights.up.dtype() != MlxDType::BF16
            || weights.inject.is_some_and(|i| {
                i.shape() != [self.groups, stream_for] || i.dtype() != MlxDType::BF16
            })
        {
            return Err(Error::Contract(
                "hyper write+read inputs or weights do not match kernel geometry/dtypes",
            ));
        }

        // SAFETY: `hyper_norm_write.metal` dispatches `groups` threadgroups of
        // 512 threads, reading `N_READS = 4` elements per thread from `x`
        // (`[8192]`), `branch` (`[2048]`), `gate` (`[4]`), and `scale` (`[8192]`),
        // and writing `written` and `normed` (`[8192]` each). Guards above enforce
        // all shapes/dtypes.
        let mut nw = unsafe {
            self.norm_write.call(
                &[
                    hidden.clone(),
                    branch.clone(),
                    gate_in.clone(),
                    weights.norm.clone(),
                ],
                &[
                    (&[1, 1, stream_for], MlxDType::BF16),
                    (&[1, 1, stream_for], MlxDType::BF16),
                ],
                [self.groups * 512, 1, 1],
                [512, 1, 1],
                &[("T", TemplateArg::DType(MlxDType::BF16))],
            )?
        };
        let normed = nw.pop().unwrap();
        let written = nw.pop().unwrap();

        let (mixed, inj) = self.call_body_bf16(&normed, weights)?;
        Ok((written, mixed, inj))
    }

    fn call_body_bf16(
        &self,
        normed: &Array,
        weights: &HyperReadWeights<'_>,
    ) -> Result<(Array, Option<Array>)> {
        let inject_bound = weights.inject.unwrap_or(weights.down);
        let rows = self.down_rows + if weights.inject.is_some() { self.groups } else { 0 };
        let down_tgs = rows / 4;
        // SAFETY: same bounds as `call`.
        let mut out = unsafe {
            self.down_act.call(
                &[normed.clone(), weights.down.clone(), inject_bound.clone()],
                &[
                    (&[1, 1, self.down_rows], MlxDType::BF16),
                    (&[1, 1, self.groups], MlxDType::BF16),
                ],
                [down_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("DOWN_ROWS", TemplateArg::Int(self.down_rows as i32)),
                    ("OUT_N", TemplateArg::Int(rows as i32)),
                ],
            )?
        };
        let gate = out.pop().unwrap();
        let a = out.pop().unwrap();

        let up_tgs = self.width / (8 * 2);
        // SAFETY: same bounds as `call`.
        let mixed = unsafe {
            self.up_mix.call(
                &[a, weights.up.clone(), normed.clone()],
                &[(&[1, 1, self.width], MlxDType::BF16)],
                [up_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("WIDTH", TemplateArg::Int(self.width as i32)),
                    ("LOWRANK", TemplateArg::Int(self.down_rows as i32)),
                ],
            )?
        };
        Ok((mixed.into_iter().next().unwrap(), weights.inject.map(|_| gate)))
    }

    /// Quantized-weight hyper-connection read (`written -> (mixed, injection)`).
    ///
    /// Supports affine `bits in {4, 8}` and `group_size in {32, 64, 128}`.
    pub fn call_quant(
        &self,
        written: &Array,
        weights: &HyperReadQuantWeights<'_>,
    ) -> Result<(Array, Option<Array>)> {
        let stream_for = self.groups * self.width;
        let bits = weights.bits;
        let gs = weights.group_size;
        if (bits != 4 && bits != 8) || (gs != 32 && gs != 64 && gs != 128) {
            return Err(Error::Contract(
                "quantized hyper read requires bits in {4, 8} and group_size in {32, 64, 128}",
            ));
        }
        let nper = (32 / bits) as usize;
        let gs_u = gs as usize;
        let rows = self.down_rows + if weights.has_inject { self.groups } else { 0 };
        if written.shape() != [1, 1, stream_for]
            || written.dtype() != MlxDType::BF16
            || weights.norm.shape() != [stream_for]
            || weights.norm.dtype() != MlxDType::F32
            || weights.down_q.shape() != [rows, stream_for / nper]
            || weights.down_q.dtype() != MlxDType::U32
            || weights.down_s.shape() != [rows, stream_for / gs_u]
            || weights.down_s.dtype() != MlxDType::BF16
            || weights.down_b.shape() != [rows, stream_for / gs_u]
            || weights.down_b.dtype() != MlxDType::BF16
            || weights.up_q.shape() != [stream_for, self.down_rows / nper]
            || weights.up_q.dtype() != MlxDType::U32
            || weights.up_s.shape() != [stream_for, self.down_rows / gs_u]
            || weights.up_s.dtype() != MlxDType::BF16
            || weights.up_b.shape() != [stream_for, self.down_rows / gs_u]
            || weights.up_b.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract(
                "quantized hyper read inputs or weights do not match kernel geometry/dtypes",
            ));
        }

        // SAFETY: same norm kernel bounds as `call`.
        let normed = unsafe {
            self.norm.call(
                &[written.clone(), weights.norm.clone()],
                &[(&[1, 1, stream_for], MlxDType::BF16)],
                [self.groups * 512, 1, 1],
                [512, 1, 1],
                &[("T", TemplateArg::DType(MlxDType::BF16))],
            )?
        };
        let normed = normed.into_iter().next().unwrap();

        let down_tgs = rows / 4;
        // SAFETY: `hyper_down_act_q.metal` reads packed `w_q/w_s/w_b` in bounds for `0..rows`
        // with `NPER in {4, 8}` and `GS_Q in {32, 64, 128}` dividing `IN_K = 8192`.
        let mut out = unsafe {
            self.down_act_q.call(
                &[
                    normed.clone(),
                    weights.down_q.clone(),
                    weights.down_s.clone(),
                    weights.down_b.clone(),
                ],
                &[
                    (&[1, 1, self.down_rows], MlxDType::BF16),
                    (&[1, 1, self.groups], MlxDType::BF16),
                ],
                [down_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("DOWN_ROWS", TemplateArg::Int(self.down_rows as i32)),
                    ("OUT_N", TemplateArg::Int(rows as i32)),
                    ("BITS_Q", TemplateArg::Int(bits)),
                    ("GS_Q", TemplateArg::Int(gs)),
                ],
            )?
        };
        let gate = out.pop().unwrap();
        let a = out.pop().unwrap();

        let up_tgs = self.width / (8 * 2);
        // SAFETY: `hyper_up_mix_q.metal` stages `a[0..256]` and reads packed `up` `[8192, 256]`
        // and `normed[0..8192]` inside bounds.
        let mixed = unsafe {
            self.up_mix_q.call(
                &[
                    a,
                    weights.up_q.clone(),
                    weights.up_s.clone(),
                    weights.up_b.clone(),
                    normed,
                ],
                &[(&[1, 1, self.width], MlxDType::BF16)],
                [up_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("WIDTH", TemplateArg::Int(self.width as i32)),
                    ("LOWRANK", TemplateArg::Int(self.down_rows as i32)),
                    ("BITS_Q", TemplateArg::Int(bits)),
                    ("GS_Q", TemplateArg::Int(gs)),
                ],
            )?
        };
        Ok((
            mixed.into_iter().next().unwrap(),
            if weights.has_inject { Some(gate) } else { None },
        ))
    }

    /// Fused deferred residual write + quantized-weight hyper-connection read:
    /// `(hidden, branch, gate) -> (written, mixed, injection)`.
    pub fn call_write_quant(
        &self,
        hidden: &Array,
        branch: &Array,
        gate_in: &Array,
        weights: &HyperReadQuantWeights<'_>,
    ) -> Result<(Array, Array, Option<Array>)> {
        let stream_for = self.groups * self.width;
        let bits = weights.bits;
        let gs = weights.group_size;
        if (bits != 4 && bits != 8) || (gs != 32 && gs != 64 && gs != 128) {
            return Err(Error::Contract(
                "quantized hyper write+read requires bits in {4, 8} and group_size in {32, 64, 128}",
            ));
        }
        let nper = (32 / bits) as usize;
        let gs_u = gs as usize;
        let rows = self.down_rows + if weights.has_inject { self.groups } else { 0 };
        if hidden.shape() != [1, 1, stream_for]
            || hidden.dtype() != MlxDType::BF16
            || branch.shape() != [1, 1, self.width]
            || branch.dtype() != MlxDType::BF16
            || gate_in.shape() != [1, 1, self.groups]
            || gate_in.dtype() != MlxDType::BF16
            || weights.norm.shape() != [stream_for]
            || weights.norm.dtype() != MlxDType::F32
            || weights.down_q.shape() != [rows, stream_for / nper]
            || weights.down_q.dtype() != MlxDType::U32
            || weights.down_s.shape() != [rows, stream_for / gs_u]
            || weights.down_s.dtype() != MlxDType::BF16
            || weights.down_b.shape() != [rows, stream_for / gs_u]
            || weights.down_b.dtype() != MlxDType::BF16
            || weights.up_q.shape() != [stream_for, self.down_rows / nper]
            || weights.up_q.dtype() != MlxDType::U32
            || weights.up_s.shape() != [stream_for, self.down_rows / gs_u]
            || weights.up_s.dtype() != MlxDType::BF16
            || weights.up_b.shape() != [stream_for, self.down_rows / gs_u]
            || weights.up_b.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract(
                "quantized hyper write+read inputs or weights do not match kernel geometry/dtypes",
            ));
        }

        // SAFETY: same bounds as `call_write`.
        let mut nw = unsafe {
            self.norm_write.call(
                &[
                    hidden.clone(),
                    branch.clone(),
                    gate_in.clone(),
                    weights.norm.clone(),
                ],
                &[
                    (&[1, 1, stream_for], MlxDType::BF16),
                    (&[1, 1, stream_for], MlxDType::BF16),
                ],
                [self.groups * 512, 1, 1],
                [512, 1, 1],
                &[("T", TemplateArg::DType(MlxDType::BF16))],
            )?
        };
        let normed = nw.pop().unwrap();
        let written = nw.pop().unwrap();

        let down_tgs = rows / 4;
        // SAFETY: same bounds as `call_quant`.
        let mut out = unsafe {
            self.down_act_q.call(
                &[
                    normed.clone(),
                    weights.down_q.clone(),
                    weights.down_s.clone(),
                    weights.down_b.clone(),
                ],
                &[
                    (&[1, 1, self.down_rows], MlxDType::BF16),
                    (&[1, 1, self.groups], MlxDType::BF16),
                ],
                [down_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("DOWN_ROWS", TemplateArg::Int(self.down_rows as i32)),
                    ("OUT_N", TemplateArg::Int(rows as i32)),
                    ("BITS_Q", TemplateArg::Int(bits)),
                    ("GS_Q", TemplateArg::Int(gs)),
                ],
            )?
        };
        let gate = out.pop().unwrap();
        let a = out.pop().unwrap();

        let up_tgs = self.width / (8 * 2);
        // SAFETY: same bounds as `call_quant`.
        let mixed = unsafe {
            self.up_mix_q.call(
                &[
                    a,
                    weights.up_q.clone(),
                    weights.up_s.clone(),
                    weights.up_b.clone(),
                    normed,
                ],
                &[(&[1, 1, self.width], MlxDType::BF16)],
                [up_tgs * 256, 1, 1],
                [256, 1, 1],
                &[
                    ("GROUPS", TemplateArg::Int(self.groups as i32)),
                    ("WIDTH", TemplateArg::Int(self.width as i32)),
                    ("LOWRANK", TemplateArg::Int(self.down_rows as i32)),
                    ("BITS_Q", TemplateArg::Int(bits)),
                    ("GS_Q", TemplateArg::Int(gs)),
                ],
            )?
        };
        Ok((
            written,
            mixed.into_iter().next().unwrap(),
            if weights.has_inject { Some(gate) } else { None },
        ))
    }
}
