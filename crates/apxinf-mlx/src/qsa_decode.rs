//! Bit-exact single-token QSA decode kernels:
//!   1. `prep_qk`: fused Q/K RMSNorm + HalfSplitRope + transpose.
//!   2. `decode_index_score_and_mask`: fused indexer Q RMSNorm + HalfSplitRope +
//!      BF16->FP32 block scoring + 4-pass radix top-k mask with tail fill.
//!   3. `dense_decode_sdpa_gate` & `masked_decode_sdpa_gate`: 2-pass decode SDPA
//!      (4-key-prefetch dense chains or ballot-skipping masked chains) fused with
//!      exact BF16 `sigmoid(gate) * output` epilogue returning `[1, 1, H*D]`.

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::rc::Rc;

const INDEX_SCORE_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline uint apxinf_qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
"#;

const DENSE_CHAIN_HEADER: &str = r#"#define LOAD_K(slot, idx)                                                   \
    if ((idx) < N) {                                                        \
        const device T* kq = kp + ((idx) - first) / STRIDE * k_inner;        \
        for (int e = 0; e < PT; e++) {                                      \
            ks##slot[e] = kq[e];                                            \
        }                                                                   \
    }
#define LOAD_V(slot, idx)                                                   \
    if ((idx) < N) {                                                        \
        const device T* vq = vp + ((idx) - first) / STRIDE * v_inner;        \
        for (int e = 0; e < PT; e++) {                                      \
            vs##slot[e] = vq[e];                                            \
        }                                                                   \
    }
#define SCORE(slot)                                                         \
    for (int j = 0; j < HPT; j++) {                                         \
        U score = 0;                                                        \
        for (int e = 0; e < PT; e++) {                                      \
            score += q[j][e] * static_cast<U>(ks##slot[e]);                 \
        }                                                                   \
        scores[j][slot] = simd_sum(score);                                  \
    }
#define UPDATE(slot)                                                        \
    for (int j = 0; j < HPT; j++) {                                         \
        U score = scores[j][slot];                                          \
        U new_max = max(max_score[j], score);                               \
        U factor = fast::exp(max_score[j] - new_max);                       \
        U exp_score = fast::exp(score - new_max);                           \
        max_score[j] = new_max;                                             \
        sum_exp_score[j] = sum_exp_score[j] * factor + exp_score;           \
        for (int e = 0; e < PT; e++) {                                      \
            o[j][e] = o[j][e] * factor + exp_score * static_cast<U>(vs##slot[e]); \
        }                                                                   \
    }
#define CHAIN(first_key)                                                    \
    T ks0[PT], vs0[PT], ks1[PT], vs1[PT], ks2[PT], vs2[PT], ks3[PT], vs3[PT]; \
    LOAD_K(0, first_key) LOAD_V(0, first_key)                               \
    LOAD_K(1, first_key + STRIDE) LOAD_V(1, first_key + STRIDE)             \
    LOAD_K(2, first_key + 2 * STRIDE) LOAD_V(2, first_key + 2 * STRIDE)     \
    LOAD_K(3, first_key + 3 * STRIDE) LOAD_V(3, first_key + 3 * STRIDE)     \
    for (int i = first_key; i < N; i += 4 * STRIDE) {                       \
        U scores[HPT][4];                                                   \
        SCORE(0)                                                            \
        if (i + STRIDE < N) { SCORE(1) }                                    \
        if (i + 2 * STRIDE < N) { SCORE(2) }                                \
        if (i + 3 * STRIDE < N) { SCORE(3) }                                \
        LOAD_K(0, i + 4 * STRIDE)                                           \
        LOAD_K(1, i + 5 * STRIDE)                                           \
        LOAD_K(2, i + 6 * STRIDE)                                           \
        LOAD_K(3, i + 7 * STRIDE)                                           \
        UPDATE(0)                                                           \
        LOAD_V(0, i + 4 * STRIDE)                                           \
        if (i + STRIDE >= N) break;                                         \
        UPDATE(1)                                                           \
        LOAD_V(1, i + 5 * STRIDE)                                           \
        if (i + 2 * STRIDE >= N) break;                                     \
        UPDATE(2)                                                           \
        LOAD_V(2, i + 6 * STRIDE)                                           \
        if (i + 3 * STRIDE >= N) break;                                     \
        UPDATE(3)                                                           \
        LOAD_V(3, i + 7 * STRIDE)                                           \
    }
"#;

const PASS2_GATE_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#pragma clang fp contract(off)
inline bfloat16_t apxinf_qsa_exact_sigmoid_bf16(bfloat16_t x) {
    bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
    return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}
#pragma clang fp contract(on)
"#;

const SELECT_THREADS: usize = 1024;
const SELECT_MAX_PER_THREAD: usize = 32;

/// Shared fused Metal kernels for single-token QSA decode.
pub struct FusedQsaDecode {
    stream: Stream,
    gpu_class_d: bool,
    k_prep_qk: MetalKernel,
    k_idx_score: MetalKernel,
    k_idx_select: MetalKernel,
    k_dense_p1: MetalKernel,
    k_masked_p1: MetalKernel,
    k_pass2_gate: MetalKernel,
    eps_arr: Array,
    idx_divisor: Array,
    sdpa_scale: Array,
    tail_arrays: [Array; 4],
}

impl FusedQsaDecode {
    pub fn new(stream: &Stream, eps: f32, index_dim: usize, head_dim: usize) -> Result<Rc<Self>> {
        let gpu_class_d = stream
            .metal_caps()
            .is_some_and(|c| c.architecture.ends_with('d'));
        let k_prep_qk = MetalKernel::new(
            stream,
            "apxinf_qsa_prep_qk",
            &[
                "q_proj",
                "k_proj",
                "q_scale",
                "k_scale",
                "eps",
                "position_ids",
                "inv_freq",
            ],
            &["queries", "keys"],
            include_str!("../native/qsa_prep_qk.metal"),
            "",
        )?;
        let k_idx_score = MetalKernel::new(
            stream,
            "apxinf_qsa_decode_index_score",
            &[
                "qk_raw",
                "q_scale",
                "eps",
                "pos_id",
                "inv_freq",
                "pooled_keys",
                "divisor",
            ],
            &["order_keys"],
            include_str!("../native/qsa_decode_index_score.metal"),
            INDEX_SCORE_HEADER,
        )?;
        let k_idx_select = MetalKernel::new(
            stream,
            "apxinf_qsa_decode_select_mask",
            &["order_keys", "tail_arr"],
            &["mask"],
            include_str!("../native/qsa_decode_select_mask.metal"),
            "",
        )?;
        let k_dense_p1 = MetalKernel::with_options(
            stream,
            "apxinf_qsa_dense_sdpa_pass1",
            &["queries", "keys", "values", "n_keys", "scale"],
            &["partials", "sums", "maxs"],
            include_str!("../native/qsa_dense_sdpa_pass1.metal"),
            DENSE_CHAIN_HEADER,
            false,
            false,
        )?;
        let k_masked_p1 = MetalKernel::with_options(
            stream,
            "apxinf_qsa_masked_sdpa_pass1",
            &["queries", "keys", "values", "mask", "scale"],
            &["partials", "sums", "maxs"],
            include_str!("../native/qsa_masked_sdpa_pass1.metal"),
            "",
            false,
            false,
        )?;
        let k_pass2_gate = MetalKernel::new(
            stream,
            "apxinf_qsa_sdpa_pass2_gate",
            &["partials", "sums", "maxs", "q_proj"],
            &["out"],
            include_str!("../native/qsa_sdpa_pass2_gate.metal"),
            PASS2_GATE_HEADER,
        )?;
        let eps_arr = Array::from_f32(stream, &[1], &[eps])?;
        let idx_divisor = Array::from_f32(stream, &[1], &[(index_dim as f64).sqrt() as f32])?;
        let sdpa_scale = Array::from_f32(stream, &[1], &[(head_dim as f64).powf(-0.5) as f32])?;
        let tail_arrays = [
            Array::from_i32(stream, &[1], &[0])?,
            Array::from_i32(stream, &[1], &[1])?,
            Array::from_i32(stream, &[1], &[2])?,
            Array::from_i32(stream, &[1], &[3])?,
        ];
        stream.eval(&[
            eps_arr.clone(),
            idx_divisor.clone(),
            sdpa_scale.clone(),
            tail_arrays[0].clone(),
            tail_arrays[1].clone(),
            tail_arrays[2].clone(),
            tail_arrays[3].clone(),
        ])?;
        Ok(Rc::new(Self {
            stream: stream.clone(),
            gpu_class_d,
            k_prep_qk,
            k_idx_score,
            k_idx_select,
            k_dense_p1,
            k_masked_p1,
            k_pass2_gate,
            eps_arr,
            idx_divisor,
            sdpa_scale,
            tail_arrays,
        }))
    }

    fn two_pass_blocks(&self, gqa: usize, key_len: usize) -> Option<usize> {
        if self.gpu_class_d && gqa >= 6 && key_len >= 1024 {
            if key_len < 16384 {
                Some(128)
            } else if key_len < 65536 {
                Some(512)
            } else {
                Some(1024)
            }
        } else {
            None
        }
    }

    /// Fused Q/K RMSNorm + HalfSplitRope + transpose for 1..=16 token decode/verify.
    ///
    /// Returns `(queries [1, QH, M, D], keys [1, KH, M, D])` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn prep_qk(
        &self,
        q_proj: &Array,
        k_proj: &Array,
        q_scale: &Array,
        k_scale: &Array,
        pos_id: &Array,
        inv_freq: &Array,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
    ) -> Result<(Array, Array)> {
        let rows = pos_id.numel();
        if head_dim != 256
            || !(1..=16).contains(&rows)
            || q_proj.dtype() != MlxDType::BF16
            || k_proj.dtype() != MlxDType::BF16
            || q_scale.shape() != [head_dim]
            || k_scale.shape() != [head_dim]
            || q_scale.dtype() != MlxDType::F32
            || k_scale.dtype() != MlxDType::F32
            || inv_freq.shape() != [rotary_dim / 2]
            || inv_freq.dtype() != MlxDType::F32
            || pos_id.dtype() != MlxDType::I32
        {
            return Err(Error::Contract("prep_qk operands violate QSA decode contract"));
        }
        let q_flat = q_proj.contiguous()?.reshape(&[rows, heads * 2 * head_dim])?;
        let k_flat = k_proj.contiguous()?.reshape(&[rows, kv_heads * head_dim])?;
        let pos_flat = pos_id.reshape(&[rows])?;
        // SAFETY: `(heads + kv_heads) * rows` threadgroups of 64 threads each process one
        // 256-dim head (`N_READS = 4`), writing contiguous `[1, QH, rows, 256]` and
        // `[1, KH, rows, 256]` outputs.
        let mut out = unsafe {
            self.k_prep_qk.call(
                &[
                    q_flat,
                    k_flat,
                    q_scale.clone(),
                    k_scale.clone(),
                    self.eps_arr.clone(),
                    pos_flat,
                    inv_freq.clone(),
                ],
                &[
                    (&[1, heads, rows, head_dim], MlxDType::BF16),
                    (&[1, kv_heads, rows, head_dim], MlxDType::BF16),
                ],
                [(heads + kv_heads) * 64, rows, 1],
                [64, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("QH", TemplateArg::Int(heads as i32)),
                    ("KH", TemplateArg::Int(kv_heads as i32)),
                    ("D", TemplateArg::Int(head_dim as i32)),
                    ("ROT", TemplateArg::Int(rotary_dim as i32)),
                ],
            )?
        };
        let keys = out.pop().unwrap();
        let queries = out.pop().unwrap();
        Ok((queries, keys))
    }

    /// Fused decode indexer Q norm + RoPE + BF16->FP32 block score + 4-pass radix
    /// top-k mask with tail fill. Returns `Some([1, 1, 1, key_len] Bool)` when
    /// eligible, else `None` for caller fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_index_score_and_mask(
        &self,
        qk_raw: &Array,
        pooled_keys: &Array,
        q_scale: &Array,
        pos_id: &Array,
        inv_freq: &Array,
        key_len: usize,
        compress_ratio: usize,
        block_topk: usize,
    ) -> Result<Option<Array>> {
        if qk_raw.dtype() != MlxDType::BF16
            || pooled_keys.dtype() != MlxDType::BF16
            || pooled_keys.shape().len() != 3
            || pooled_keys.shape()[0] != 1
            || pooled_keys.shape()[2] != 128
            || q_scale.shape() != [128]
            || q_scale.dtype() != MlxDType::F32
            || inv_freq.shape() != [32]
            || inv_freq.dtype() != MlxDType::F32
            || pos_id.numel() != 1
            || pos_id.dtype() != MlxDType::I32
            || compress_ratio != 4
        {
            return Ok(None);
        }
        let blocks = pooled_keys.shape()[1];
        if key_len < blocks * compress_ratio {
            return Ok(None);
        }
        let tail = key_len - blocks * compress_ratio;
        if tail >= compress_ratio || block_topk == 0 || block_topk >= blocks {
            return Ok(None);
        }
        let per_thread = blocks.div_ceil(SELECT_THREADS);
        if per_thread > SELECT_MAX_PER_THREAD {
            return Ok(None);
        }
        let n_tg = blocks.div_ceil(4);
        let qk_flat = qk_raw.reshape(&[qk_raw.numel()])?;
        let pk_2d = pooled_keys.reshape(&[blocks, 128])?;
        let pos_flat = pos_id.reshape(&[1])?;
        // SAFETY: `n_tg` threadgroups of 128 threads (4 simdgroups) each score 4
        // pooled blocks with `b < n_blocks` guard and write `order_keys[blocks]`.
        let order_keys = unsafe {
            self.k_idx_score.call(
                &[
                    qk_flat,
                    q_scale.clone(),
                    self.eps_arr.clone(),
                    pos_flat,
                    inv_freq.clone(),
                    pk_2d,
                    self.idx_divisor.clone(),
                ],
                &[(&[blocks], MlxDType::U32)],
                [n_tg * 128, 1, 1],
                [128, 1, 1],
                &[],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        // SAFETY: 1024-thread radix select writes `blocks * compress_ratio + tail == key_len`
        // booleans into `mask[1, 1, 1, key_len]`.
        let mask = unsafe {
            self.k_idx_select.call(
                &[order_keys, self.tail_arrays[tail].clone()],
                &[(&[1, 1, 1, key_len], MlxDType::Bool)],
                [SELECT_THREADS, 1, 1],
                [SELECT_THREADS, 1, 1],
                &[
                    ("K", TemplateArg::Int(block_topk as i32)),
                    ("R", TemplateArg::Int(compress_ratio as i32)),
                    ("PER", TemplateArg::Int(per_thread as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();
        Ok(Some(mask))
    }

    /// Exact 2-pass causal dense decode/verify SDPA + fused BF16
    /// `sigmoid(gate) * out` for `1 <= rows <= 16` and `1024 <= key_len < 16384`.
    /// Returns `Some([1, rows, H*D] BF16)` when eligible.
    pub fn dense_decode_sdpa_gate(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        q_proj: &Array,
    ) -> Result<Option<Array>> {
        let [1, qh, rows, d] = *queries.shape() else {
            return Ok(None);
        };
        let [1, kh, key_len, kd] = *keys.shape() else {
            return Ok(None);
        };
        if !(1..=16).contains(&rows)
            || d != 256
            || kd != 256
            || values.shape() != keys.shape()
            || queries.dtype() != MlxDType::BF16
            || keys.dtype() != MlxDType::BF16
            || values.dtype() != MlxDType::BF16
            || q_proj.dtype() != MlxDType::BF16
            || qh % kh != 0
            || key_len < 1024
            || key_len >= 16384
        {
            return Ok(None);
        }
        let gqa = qh / kh;
        let Some(blocks) = self.two_pass_blocks(gqa, key_len) else {
            return Ok(None);
        };
        if blocks != 128 {
            return Ok(None);
        }
        let n_keys = Array::from_i32(&self.stream, &[1], &[key_len as i32])?;
        // SAFETY: `ensure_row_contiguous = false` reads sliced `keys`/`values` via
        // MLX-provided strides within causal `N_r = key_len - rows + row + 1`,
        // writing `rows * qh * blocks` partials.
        let mut p1 = unsafe {
            self.k_dense_p1.call(
                &[
                    queries.clone(),
                    keys.clone(),
                    values.clone(),
                    n_keys,
                    self.sdpa_scale.clone(),
                ],
                &[
                    (&[rows * qh, blocks, d], MlxDType::BF16),
                    (&[rows * qh, blocks], MlxDType::F32),
                    (&[rows * qh, blocks], MlxDType::F32),
                ],
                [32 * kh, gqa, blocks * rows],
                [32, gqa, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("D", TemplateArg::Int(d as i32)),
                    ("GQA", TemplateArg::Int(gqa as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                ],
            )?
        };
        let maxs = p1.pop().unwrap();
        let sums = p1.pop().unwrap();
        let partials = p1.pop().unwrap();
        let q_flat = q_proj.contiguous()?.reshape(&[rows * qh * 2 * d])?;
        // SAFETY: `rows * qh` threadgroups of 1024 threads reduce `blocks` partitions and
        // multiply by `sigmoid(gate)` from `q_proj`.
        let out = unsafe {
            self.k_pass2_gate.call(
                &[partials, sums, maxs, q_flat],
                &[(&[1, rows, qh * d], MlxDType::BF16)],
                [rows * qh * 1024, 1, 1],
                [1024, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("D", TemplateArg::Int(d as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();
        Ok(Some(out))
    }

    /// Exact 2-pass masked decode SDPA (ballot-skipping) + fused BF16
    /// `sigmoid(gate) * out`. Returns `Some([1, 1, H*D] BF16)` when eligible.
    pub fn masked_decode_sdpa_gate(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        mask: &Array,
        q_proj: &Array,
    ) -> Result<Option<Array>> {
        let [1, qh, 1, d] = *queries.shape() else {
            return Ok(None);
        };
        let [1, kh, key_len, kd] = *keys.shape() else {
            return Ok(None);
        };
        if d != 256
            || kd != 256
            || values.shape() != keys.shape()
            || mask.shape() != [1, 1, 1, key_len]
            || mask.dtype() != MlxDType::Bool
            || queries.dtype() != MlxDType::BF16
            || keys.dtype() != MlxDType::BF16
            || values.dtype() != MlxDType::BF16
            || q_proj.dtype() != MlxDType::BF16
            || qh % kh != 0
        {
            return Ok(None);
        }
        let gqa = qh / kh;
        let Some(blocks) = self.two_pass_blocks(gqa, key_len) else {
            return Ok(None);
        };
        // SAFETY: `ensure_row_contiguous = false` reads sliced `keys`/`values` and
        // `mask` via MLX strides within `N = key_len`, writing `qh * blocks` partials.
        let mut p1 = unsafe {
            self.k_masked_p1.call(
                &[
                    queries.clone(),
                    keys.clone(),
                    values.clone(),
                    mask.clone(),
                    self.sdpa_scale.clone(),
                ],
                &[
                    (&[qh, blocks, d], MlxDType::BF16),
                    (&[qh, blocks], MlxDType::F32),
                    (&[qh, blocks], MlxDType::F32),
                ],
                [32 * kh, gqa, blocks],
                [32, gqa, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("D", TemplateArg::Int(d as i32)),
                    ("V", TemplateArg::Int(d as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                ],
            )?
        };
        let maxs = p1.pop().unwrap();
        let sums = p1.pop().unwrap();
        let partials = p1.pop().unwrap();
        let q_flat = q_proj.reshape(&[qh * 2 * d])?;
        let out = unsafe {
            self.k_pass2_gate.call(
                &[partials, sums, maxs, q_flat],
                &[(&[1, 1, qh * d], MlxDType::BF16)],
                [qh * 1024, 1, 1],
                [1024, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("D", TemplateArg::Int(d as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();
        Ok(Some(out))
    }
}
