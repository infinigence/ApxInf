//! Fused FP32 QSA block-indexer score kernel (`simdgroup_bfloat8x8` -> FP32 MMA).
//!
//! Computes `sum_h(max(q_h . k, 0)) / sqrt(128)` with pooled-causal masking
//! (`col >= (q_offset + row + 1) / ratio` receives `-FLT_MAX`). Using
//! `simdgroup_bfloat8x8` -> `simdgroup_float8x8` MMA preserves the exact FP32
//! K-accumulation order of the reference prefill indexer, avoiding 1-4 ULP
//! score flips at tight top-k boundaries.

use crate::{Array, MetalKernel, MlxDType, Stream};
use apxinf_core::{Error, Result};

const QSA_INDEXER_HEADER: &str = "#include <metal_simdgroup_matrix>\n";

/// Fused 4-head, dim-128 BF16 -> FP32 QSA block-indexer scorer.
pub struct QsaIndexerScores {
    kernel: MetalKernel,
    stream: Stream,
}

impl QsaIndexerScores {
    pub fn new(stream: &Stream) -> Result<Self> {
        let kernel = MetalKernel::new(
            stream,
            "apxinf_qsa_indexer_scores_h4_d128_bf16",
            &["q", "k", "params"],
            &["out"],
            include_str!("../native/qsa_indexer_scores.metal"),
            QSA_INDEXER_HEADER,
        )?;
        Ok(Self {
            kernel,
            stream: stream.clone(),
        })
    }

    /// Score `[1, 4, M, 128]` BF16 queries against `[1, N, 128]` BF16 pooled keys.
    ///
    /// Returns `[1, M, N]` FP32 scores with invalid causal blocks set to `-f32::MAX`.
    pub fn call(
        &self,
        queries: &Array,
        pooled_keys: &Array,
        compress_ratio: usize,
        q_offset: usize,
    ) -> Result<Array> {
        let q_shape = queries.shape();
        let k_shape = pooled_keys.shape();
        if q_shape.len() != 4
            || q_shape[0] != 1
            || q_shape[1] != 4
            || q_shape[3] != 128
            || queries.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract(
                "QsaIndexerScores requires [1, 4, M, 128] BF16 queries",
            ));
        }
        if k_shape.len() != 3
            || k_shape[0] != 1
            || k_shape[2] != 128
            || pooled_keys.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract(
                "QsaIndexerScores requires [1, N, 128] BF16 pooled keys",
            ));
        }
        let m = q_shape[2];
        let n = k_shape[1];
        if m == 0 || n == 0 || compress_ratio == 0 {
            return Err(Error::Contract(
                "QsaIndexerScores requires positive M, N, and compress_ratio",
            ));
        }
        let params = Array::from_i32(
            &self.stream,
            &[4],
            &[m as i32, n as i32, compress_ratio as i32, q_offset as i32],
        )?;
        let grid_x = n.div_ceil(8) * 32;
        let grid_y = m.div_ceil(2);
        // SAFETY: `qsa_indexer_scores.metal` launches `ceil(N/8) x ceil(M/2)`
        // 32-thread simdgroups, bounds-checking `q_row < M` and `c < N` on both
        // loads and stores. Shape and dtype guards above enforce `[1,4,M,128]`
        // and `[1,N,128]` BF16 inputs and `params[4]` I32.
        let out = unsafe {
            self.kernel.call(
                &[queries.clone(), pooled_keys.clone(), params],
                &[(&[1, m, n], MlxDType::F32)],
                [grid_x, grid_y, 1],
                [32, 1, 1],
                &[],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}
