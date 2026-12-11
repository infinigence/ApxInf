//! Fused bit-exact top-K block select for the QSA prefill indexer.
//!
//! Replaces the portable `argpartition -> slice -> argsort -> take_along_axis ->
//! where_select` chain with one 1024-thread threadgroup per query row: a 4-pass
//! 8-bit radix histogram over the unsigned-ordered score keys with `simd_ballot`
//! tie-breaking, a bitmap compaction into ascending block ids, and the direct
//! emission of the selected token indices and their validity mask.
//!
//! The portable chain's tie-breaking is reproduced exactly: MLX routes
//! `argpartition` through its stable merge sort, so equal scores keep ascending
//! index order and the top-K window keeps the highest indices among ties.

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

const SELECT_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Order-preserving float -> uint key: negative floats invert, positives set the
// top bit, and signed zeros canonicalize to one key so that float-equal scores
// stay key-equal (the portable path compares floats, not bit patterns).
inline uint apxinf_qsa_select_order_key(float score) {
    uint u = as_type<uint>(score);
    if ((u & 0x7FFFFFFFu) == 0u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
"#;

const SELECT_THREADS: usize = 1024;
const SELECT_MAX_PER_THREAD: usize = 32;
const SELECT_MAX_WORDS: usize = 1024;
const SELECT_MAX_TOPK: usize = 1024;

/// Fused per-row top-K block select for the QSA prefill indexer.
pub struct QsaIndexerSelect {
    kernel: MetalKernel,
    stream: Stream,
}

impl QsaIndexerSelect {
    pub fn new(stream: &Stream) -> Result<Self> {
        let kernel = MetalKernel::new(
            stream,
            "apxinf_qsa_indexer_select_2pass",
            &["scores", "params"],
            &["safe_indices", "sel_valid"],
            include_str!("../native/qsa_indexer_select.metal"),
            SELECT_HEADER,
        )?;
        Ok(Self {
            kernel,
            stream: stream.clone(),
        })
    }

    /// Select the `block_topk` highest-scoring complete blocks for every query
    /// row of `masked_scores` `[1, rows, blocks]` FP32.
    ///
    /// Returns `(safe_indices, sel_valid)`, both `[1, rows, block_topk * ratio + ratio - 1]`
    /// (I32 and Bool), or `None` when a shape predicate does not hold so the
    /// caller keeps the portable path.
    pub fn call(
        &self,
        masked_scores: &Array,
        ratio: usize,
        q_offset: usize,
        block_topk: usize,
    ) -> Result<Option<(Array, Array)>> {
        let shape = masked_scores.shape();
        if shape.len() != 3
            || shape[0] != 1
            || masked_scores.dtype() != MlxDType::F32
            || ratio == 0
            || block_topk == 0
            || shape[2] <= block_topk
        {
            return Ok(None);
        }
        let rows = shape[1];
        let blocks = shape[2];
        let per_thread = blocks.div_ceil(SELECT_THREADS);
        let n_words = blocks.div_ceil(32);
        if rows == 0
            || per_thread > SELECT_MAX_PER_THREAD
            || n_words > SELECT_MAX_WORDS
            || block_topk > SELECT_MAX_TOPK
            || i32::try_from(blocks).is_err()
            || i32::try_from(rows).is_err()
            || i32::try_from(q_offset).is_err()
        {
            return Ok(None);
        }
        let slots = block_topk * ratio + ratio - 1;
        let params = Array::from_i32(
            &self.stream,
            &[3],
            &[blocks as i32, ratio as i32, q_offset as i32],
        )?;
        // SAFETY: `masked_scores` is row-contiguous `[1, rows, blocks]` FP32 and
        // the kernel reads `row * blocks + e` only for `e < blocks`. One
        // 1024-thread threadgroup per row writes exactly `slots` I32 and `slots`
        // Bool entries of its own row; `per_thread`, `n_words` and `block_topk`
        // are template constants bounded by the checked maxima, so every
        // threadgroup array and every index fits the kernel's static extents.
        let outs = unsafe {
            self.kernel.call(
                &[masked_scores.clone(), params],
                &[
                    (&[1, rows, slots], MlxDType::I32),
                    (&[1, rows, slots], MlxDType::Bool),
                ],
                [SELECT_THREADS, rows, 1],
                [SELECT_THREADS, 1, 1],
                &[
                    ("K", TemplateArg::Int(block_topk as i32)),
                    ("PER", TemplateArg::Int(per_thread as i32)),
                    ("NW", TemplateArg::Int(n_words as i32)),
                ],
            )?
        };
        let mut it = outs.into_iter();
        let safe_indices = it.next().ok_or_else(|| {
            Error::Other("QsaIndexerSelect produced no safe_indices".into())
        })?;
        let sel_valid = it.next().ok_or_else(|| {
            Error::Other("QsaIndexerSelect produced no sel_valid".into())
        })?;
        Ok(Some((safe_indices, sel_valid)))
    }
}
