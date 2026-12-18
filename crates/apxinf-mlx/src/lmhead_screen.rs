//! Mathematically certified q8 g64 screen for exact greedy BF16 `lm_head` argmax.
//!
//! 1. Prepare time: quantizes the `[V, H]` BF16 head to affine q8 g64 `(wq, sc, bi)`
//!    and computes a rigorous per-(row, group) BF16-rounded-up error bound `err`
//!    plus FP32 accumulation allowance `ca` and BF16 predecessor threshold table `ptab`.
//! 2. Runtime (greedy `T=0` only):
//!    - Pass 1 (`q8`): computes upper bound `a + B` and per-TG max lower bound `a - B`.
//!    - Pass 2 (`lstar`): reduces global max lower bound `L*` and maps through `ptab`.
//!    - Pass 3 (`select`): atomically collects all rows with `upper > thr` into `cand[..CAP]`.
//!    - Pass 4 (`gather`): recomputes exact BF16 logits of survivors using MLX 0.32.4's
//!      exact single-row GEMV reduction (`BM=8, BN=1, SM=1, SN=32, TM=4, TN=4`).
//!    - Pass 5 (`final`): takes exact first-index argmax matching MLX's NaN/tie rules,
//!      emitting `-1` if `count == 0 || count > CAP || isnan(thr)`.
//! 3. Non-greedy (`T > 0`, `top_k`, `top_p`, `logprobs`) callers bypass this screen
//!    completely and run the full BF16 `x @ W.T` projection.

use crate::{Array, MetalKernel, MlxDType, QuantMode, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::rc::Rc;

const SCREEN_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

static inline bool apxinf_argmax_better(float v, uint i, float bv, uint bi) {
  if (metal::isnan(bv)) return metal::isnan(v) && i < bi;
  if (metal::isnan(v)) return true;
  return v > bv || (v == bv && i < bi);
}
"#;

const SCREEN_TM: usize = 2;
const SCREEN_BM: usize = 8;
const SCREEN_CAP_Q8: usize = 256;
const SCREEN_CAP_Q6: usize = 1024;
const GROUP_SIZE_DEFAULT: usize = 64;

/// Build `ptab[65536]`: for every BF16 bit pattern `v`, the largest BF16 value
/// strictly below `v` (and `-inf` for NaN or the minimum finite/infinite value).
fn build_threshold_table() -> Vec<f32> {
    let mut f = Vec::with_capacity(65536);
    for u in 0u32..65536 {
        f.push(f32::from_bits(u << 16));
    }
    let mut order: Vec<usize> = (0..65536).filter(|&i| !f[i].is_nan()).collect();
    order.sort_by(|&a, &b| f[a].partial_cmp(&f[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut ptab = vec![f32::NEG_INFINITY; 65536];
    // For each distinct finite/inf value, map all indices with that value (including
    // both -0.0 and +0.0) to the strictly smaller value immediately preceding the group.
    let mut i = 0usize;
    while i < order.len() {
        let val = f[order[i]];
        let pred = if i == 0 { f32::NEG_INFINITY } else { f[order[i - 1]] };
        let mut j = i;
        while j < order.len() && f[order[j]] == val {
            ptab[order[j]] = pred;
            j += 1;
        }
        i = j;
    }
    ptab
}

/// Prepared certified argmax screen (default q6 g64 Cauchy-Schwarz L2; optional q8 g64)
/// for one `[V, H]` BF16 `lm_head`.
pub struct CertifiedLmHead {
    weight: Array,
    wq: Array,
    sc: Array,
    bi: Array,
    err: Array,
    ca: Array,
    ptab: Array,
    vocab: usize,
    hidden: usize,
    bits: i32,
    group_size: usize,
    cap: usize,
    screen_bytes: usize,
    k_q8: MetalKernel,
    k_xstats: MetalKernel,
    k_q6: MetalKernel,
    k_lstar: MetalKernel,
    k_select: MetalKernel,
    k_gather: MetalKernel,
    k_final: MetalKernel,
}

impl CertifiedLmHead {
    pub fn prepare(stream: &Stream, weight: &Array) -> Result<Rc<Self>> {
        let mode = std::env::var("QWEN4_LMHEAD_SCREEN_MODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match mode.as_str() {
            "q8" | "q8_g64" => Self::prepare_with_mode(stream, weight, 8, GROUP_SIZE_DEFAULT),
            "q6_g32" => Self::prepare_with_mode(stream, weight, 6, 32),
            _ => Self::prepare_with_mode(stream, weight, 6, GROUP_SIZE_DEFAULT),
        }
    }

    pub fn prepare_with_mode(
        stream: &Stream,
        weight: &Array,
        bits: i32,
        group_size: usize,
    ) -> Result<Rc<Self>> {
        if weight.shape().len() != 2 || weight.dtype() != MlxDType::BF16 {
            return Err(Error::Contract(
                "CertifiedLmHead requires a 2D [V, H] BF16 weight matrix",
            ));
        }
        let vocab = weight.shape()[0];
        let hidden = weight.shape()[1];
        if vocab == 0 || hidden == 0 || hidden % 256 != 0 {
            return Err(Error::Contract(
                "CertifiedLmHead requires non-empty V and H divisible by 256",
            ));
        }
        if !((bits == 8 && group_size == 64)
            || (bits == 6 && (group_size == 32 || group_size == 64)))
        {
            return Err(Error::Contract(
                "CertifiedLmHead supports (6, 64), (6, 32), or (8, 64)",
            ));
        }
        let cap = if bits == 6 { SCREEN_CAP_Q6 } else { SCREEN_CAP_Q8 };

        let [wq, sc, bi] = weight.quantize_mode(group_size as i32, bits, QuantMode::Affine)?;
        stream.eval(&[wq.clone(), sc.clone(), bi.clone()])?;

        let qmax = ((1u32 << bits) - 1) as f32;
        let s_qmax = Array::scalar(stream, qmax, MlxDType::F32)?;
        let s_1_p_m18 = Array::scalar(stream, 1.0 + 2f32.powi(-18), MlxDType::F32)?;
        let s_1_p_m20 = Array::scalar(stream, 1.0 + 2f32.powi(-20), MlxDType::F32)?;
        let s_p_m20 = Array::scalar(stream, 2f32.powi(-20), MlxDType::F32)?;
        let s_p_m19_gs = Array::scalar(stream, 2f32.powi(-19) * (group_size as f32).sqrt(), MlxDType::F32)?;
        let s_1_p_m6 = Array::scalar(stream, 1.0 + 2f32.powi(-6), MlxDType::F32)?;

        let groups = hidden / group_size;
        let mut errs = Vec::new();
        let mut mmax = 0.0f32;
        let mut wmax = 0.0f32;
        let chunk = 16384usize;
        let mut r0 = 0usize;
        while r0 < vocab {
            let r1 = (r0 + chunk).min(vocab);
            let rows = r1 - r0;
            let w32 = weight.slice_axis(0, r0, r1)?.cast(MlxDType::F32)?;
            let s32 = sc.slice_axis(0, r0, r1)?.cast(MlxDType::F32)?;
            let b32 = bi.slice_axis(0, r0, r1)?.cast(MlxDType::F32)?;
            let deq = wq
                .slice_axis(0, r0, r1)?
                .dequantize(&s32, &b32, group_size as i32, bits)?;
            let diff = w32.sub(&deq)?;
            let m_g = s32.abs()?.mul(&s_qmax)?.add(&b32.abs()?)?;
            let e_marg = if bits < 8 {
                // Per-group Cauchy-Schwarz L2 bound: ||e_g||_2 with upward FP32 rounding slack.
                let e_l2 = diff
                    .square()?
                    .reshape(&[rows, groups, group_size])?
                    .sum(&[-1], false)?
                    .sqrt()?
                    .reshape(&[rows, groups])?;
                e_l2.mul(&s_1_p_m18)?.add(&m_g.mul(&s_p_m19_gs)?)?
            } else {
                let e = diff
                    .abs()?
                    .reshape(&[rows, groups, group_size])?
                    .max(-1)?
                    .reshape(&[rows, groups])?;
                e.mul(&s_1_p_m20)?.add(&m_g.mul(&s_p_m20)?)?
            };
            let eb = e_marg.mul(&s_1_p_m6)?.cast(MlxDType::BF16)?;

            // Rigorous certificate check: every rounded BF16 bound must be >= e_marg.
            let bad = eb
                .cast(MlxDType::F32)?
                .less(&e_marg)?
                .cast(MlxDType::F32)?
                .sum(&[0, 1], false)?;
            let cm = m_g.reshape(&[rows * groups])?.max(0)?;
            let cw = w32.abs()?.reshape(&[rows * hidden])?.max(0)?;
            stream.eval(&[eb.clone(), bad.clone(), cm.clone(), cw.clone()])?;
            if bad.to_f32_vec()?[0] != 0.0 {
                return Err(Error::Other(
                    "CertifiedLmHead error bound failed upward BF16 rounding check".into(),
                ));
            }
            mmax = mmax.max(cm.to_f32_vec()?[0]);
            wmax = wmax.max(cw.to_f32_vec()?[0]);
            errs.push(eb);
            r0 = r1;
        }
        let err = if errs.len() == 1 {
            errs.pop().unwrap()
        } else {
            Array::concat(&errs.iter().collect::<Vec<_>>(), 0)?
        };
        let ca_val = 2.0 * 2f32.powi(-24) * (77.0 * wmax + 25.0 * mmax) * 2.0;
        let ca = Array::from_f32(stream, &[1], &[ca_val])?;
        let ptab = Array::from_f32(stream, &[65536], &build_threshold_table())?;
        stream.eval(&[err.clone(), ca.clone(), ptab.clone()])?;

        let screen_bytes = wq.numel() * wq.dtype().size_in_bytes()
            + sc.numel() * sc.dtype().size_in_bytes()
            + bi.numel() * bi.dtype().size_in_bytes()
            + err.numel() * err.dtype().size_in_bytes();

        let k_q8 = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_q8",
            &["wq", "sc", "bi", "err", "x", "ca"],
            &["upper", "tgmax"],
            include_str!("../native/lmhead_screen_q8.metal"),
            SCREEN_HEADER,
            true,
            false,
        )?;
        let k_xstats = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_xstats",
            &["x"],
            &["xgsum", "xgl2", "xl1"],
            include_str!("../native/lmhead_screen_xstats.metal"),
            SCREEN_HEADER,
            true,
            false,
        )?;
        let k_q6 = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_q6",
            &["wq", "sc", "bi", "err", "x", "ca", "xgsum", "xgl2", "xl1"],
            &["upper", "tgmax"],
            include_str!("../native/lmhead_screen_q6.metal"),
            SCREEN_HEADER,
            true,
            false,
        )?;
        let k_lstar = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_lstar",
            &["tgmax", "ptab"],
            &["thr"],
            include_str!("../native/lmhead_screen_lstar.metal"),
            SCREEN_HEADER,
            true,
            false,
        )?;
        let k_select = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_select",
            &["upper", "thr"],
            &["count", "cand"],
            include_str!("../native/lmhead_screen_select.metal"),
            SCREEN_HEADER,
            true,
            true,
        )?;
        let k_gather = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_gather",
            &["mat", "vec", "cand", "count"],
            &["out"],
            include_str!("../native/lmhead_screen_gather.metal"),
            SCREEN_HEADER,
            true,
            false,
        )?;
        let k_final = MetalKernel::with_options(
            stream,
            "apxinf_lmhead_screen_final",
            &["rech", "cand", "count", "thr"],
            &["out"],
            include_str!("../native/lmhead_screen_final.metal"),
            SCREEN_HEADER,
            true,
            false,
        )?;

        let prepared = Rc::new(Self {
            weight: weight.clone(),
            wq,
            sc,
            bi,
            err,
            ca,
            ptab,
            vocab,
            hidden,
            bits,
            group_size,
            cap,
            screen_bytes,
            k_q8,
            k_xstats,
            k_q6,
            k_lstar,
            k_select,
            k_gather,
            k_final,
        });
        // Warm Metal JIT pipelines once at load time on a zero row.
        let dummy = Array::zeros(stream, &[1, hidden], MlxDType::BF16)?;
        let w = prepared.argmax_certified(&dummy)?;
        stream.eval(std::slice::from_ref(&w))?;
        Ok(prepared)
    }

    pub fn screen_bytes(&self) -> usize {
        self.screen_bytes
    }

    /// Full BF16 logits `x @ W.T` for non-greedy sampling (`T > 0`, `top_k`,
    /// `top_p`, `logprobs`) and certificate-failure fallback.
    pub fn full_logits(&self, x: &Array) -> Result<Array> {
        x.matmul(&self.weight.transpose(&[1, 0])?)
    }

    /// Quantized logits via the pre-packed Q6/Q8 affine screen tables `[wq, sc, bi]`
    /// (zero extra weight allocation; useful for speculative drafters).
    pub fn quantized_logits(&self, x: &Array) -> Result<Array> {
        x.quantized_matmul(
            &self.wq,
            &self.sc,
            &self.bi,
            true,
            self.group_size as i32,
            self.bits,
        )
    }

    /// Certified exact greedy argmax for one `[1, H]` or `[1, 1, H]` BF16 row.
    ///
    /// Returns `[1]` I32: `>= 0` is the provably exact argmax token id; `-1`
    /// means the certificate did not hold and the caller must run `full_logits`.
    pub fn argmax_certified(&self, x: &Array) -> Result<Array> {
        self.argmax_certified_rows(x)
    }

    /// Certified exact greedy argmax for `R in 1..=16` rows (`[R, H]` or `[1, R, H]`).
    ///
    /// Returns `[R]` I32: `>= 0` is the provably exact argmax token id for that row;
    /// `-1` means the certificate did not hold and the caller must run `full_logits`.
    pub fn argmax_certified_rows(&self, x: &Array) -> Result<Array> {
        let (rows, x2) = match x.shape() {
            [r, h] if *r >= 1 && *r <= 16 && *h == self.hidden => (*r, x.clone()),
            [1, r, h] if *r >= 1 && *r <= 16 && *h == self.hidden => {
                (*r, x.reshape(&[*r, self.hidden])?)
            }
            _ => {
                return Err(Error::Contract(
                    "CertifiedLmHead::argmax_certified_rows requires [R, H] or [1, R, H] with 1 <= R <= 16",
                ))
            }
        };
        let x2 = if x2.dtype() == MlxDType::BF16 {
            x2
        } else {
            x2.cast(MlxDType::BF16)?
        };

        let tm = if rows > 1 { 1usize } else { SCREEN_TM };
        let per_tg = tm * SCREEN_BM;
        let ntg = self.vocab.div_ceil(per_tg);
        let mut q8_out = if self.bits == 6 {
            let n_groups = self.hidden / self.group_size;
            let nsg_stats = self.hidden / 256;
            let mut xstats = unsafe {
                self.k_xstats.call(
                    &[x2.clone()],
                    &[
                        (&[rows, n_groups], MlxDType::F32),
                        (&[rows, n_groups], MlxDType::F32),
                        (&[rows], MlxDType::F32),
                    ],
                    [rows * nsg_stats * 32, 1, 1],
                    [nsg_stats * 32, 1, 1],
                    &[
                        ("R", TemplateArg::Int(rows as i32)),
                        ("H", TemplateArg::Int(self.hidden as i32)),
                        ("GS", TemplateArg::Int(self.group_size as i32)),
                    ],
                )?
            };
            let xl1 = xstats.pop().unwrap();
            let xgl2 = xstats.pop().unwrap();
            let xgsum = xstats.pop().unwrap();
            unsafe {
                self.k_q6.call(
                    &[
                        self.wq.clone(),
                        self.sc.clone(),
                        self.bi.clone(),
                        self.err.clone(),
                        x2.clone(),
                        self.ca.clone(),
                        xgsum,
                        xgl2,
                        xl1,
                    ],
                    &[
                        (&[rows, self.vocab], MlxDType::F32),
                        (&[rows, ntg], MlxDType::F32),
                    ],
                    [ntg * 32 * SCREEN_BM, 1, 1],
                    [32 * SCREEN_BM, 1, 1],
                    &[
                        ("R", TemplateArg::Int(rows as i32)),
                        ("H", TemplateArg::Int(self.hidden as i32)),
                        ("V", TemplateArg::Int(self.vocab as i32)),
                        ("VU", TemplateArg::Int(self.vocab as i32)),
                        ("TM", TemplateArg::Int(tm as i32)),
                        ("BM", TemplateArg::Int(SCREEN_BM as i32)),
                        ("NTG", TemplateArg::Int(ntg as i32)),
                        ("GS", TemplateArg::Int(self.group_size as i32)),
                    ],
                )?
            }
        } else {
            unsafe {
                self.k_q8.call(
                    &[
                        self.wq.clone(),
                        self.sc.clone(),
                        self.bi.clone(),
                        self.err.clone(),
                        x2.clone(),
                        self.ca.clone(),
                    ],
                    &[
                        (&[rows, self.vocab], MlxDType::F32),
                        (&[rows, ntg], MlxDType::F32),
                    ],
                    [ntg * 32 * SCREEN_BM, 1, 1],
                    [32 * SCREEN_BM, 1, 1],
                    &[
                        ("R", TemplateArg::Int(rows as i32)),
                        ("H", TemplateArg::Int(self.hidden as i32)),
                        ("V", TemplateArg::Int(self.vocab as i32)),
                        ("VU", TemplateArg::Int(self.vocab as i32)),
                        ("TM", TemplateArg::Int(tm as i32)),
                        ("BM", TemplateArg::Int(SCREEN_BM as i32)),
                        ("NTG", TemplateArg::Int(ntg as i32)),
                    ],
                )?
            }
        };
        let tgmax = q8_out.pop().unwrap();
        let upper = q8_out.pop().unwrap();

        // SAFETY: `lmhead_screen_lstar.metal` reduces `tgmax[0..ntg]` and indexes `ptab[0..65536]`.
        let thr = unsafe {
            self.k_lstar.call(
                &[tgmax, self.ptab.clone()],
                &[(&[rows], MlxDType::F32)],
                [1024, rows, 1],
                [1024, 1, 1],
                &[
                    ("NTG", TemplateArg::Int(ntg as i32)),
                    ("TG", TemplateArg::Int(1024)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        let cap = self.cap;
        // SAFETY: `lmhead_screen_select.metal` bounds-checks `r < V` and `slot < CAP`
        // with zero-initialized atomic `count` and `cand`.
        let mut sel_out = unsafe {
            self.k_select.call_with_init(
                &[upper, thr.clone()],
                &[(&[1], MlxDType::U32), (&[cap], MlxDType::U32)],
                [self.vocab, 1, 1],
                [256, 1, 1],
                &[
                    ("R", TemplateArg::Int(rows as i32)),
                    ("V", TemplateArg::Int(self.vocab as i32)),
                    ("CAP", TemplateArg::Int(cap as i32)),
                ],
                Some(0.0),
            )?
        };
        let cand = sel_out.pop().unwrap();
        let count = sel_out.pop().unwrap();

        // MLX 0.32.4 exact single-row BF16 GEMV reduction parameters for [V, 2048].
        let (bm_g, bn_g, sm_g, sn_g, tm_g, tn_g) = (8usize, 1usize, 1usize, 32usize, 4usize, 4usize);
        let gather_tgs = cap.div_ceil(bm_g * sm_g * tm_g);
        // SAFETY: `lmhead_screen_gather.metal` clamps `n_cand = min(count[0], CAP)`
        // and reads only valid vocab rows `cand[slot] < V` with `CAP % TM == 0`.
        let rech = unsafe {
            self.k_gather.call(
                &[self.weight.clone(), x2, cand.clone(), count.clone()],
                &[(&[rows, cap], MlxDType::BF16)],
                [gather_tgs * 32 * bn_g * bm_g, 1, 1],
                [32 * bn_g * bm_g, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("R", TemplateArg::Int(rows as i32)),
                    ("IN", TemplateArg::Int(self.hidden as i32)),
                    ("OUT", TemplateArg::Int(cap as i32)),
                    ("BM", TemplateArg::Int(bm_g as i32)),
                    ("BN", TemplateArg::Int(bn_g as i32)),
                    ("SM", TemplateArg::Int(sm_g as i32)),
                    ("SN", TemplateArg::Int(sn_g as i32)),
                    ("TM", TemplateArg::Int(tm_g as i32)),
                    ("TN", TemplateArg::Int(tn_g as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        // SAFETY: `lmhead_screen_final.metal` reduces `0..n` when `1 <= n <= CAP`
        // and emits `-1` otherwise.
        let out = unsafe {
            self.k_final.call(
                &[rech, cand, count, thr],
                &[(&[rows], MlxDType::I32)],
                [256, rows, 1],
                [256, 1, 1],
                &[
                    ("CAP", TemplateArg::Int(cap as i32)),
                    ("TG", TemplateArg::Int(256)),
                    ("R", TemplateArg::Int(rows as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();
        Ok(out)
    }
}
