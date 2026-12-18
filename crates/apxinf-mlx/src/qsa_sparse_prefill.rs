//! Fused bit-exact sparse-GQA prefill gather + FP32 QK + softmax + PV.
//!
//! Replaces the portable rank-5 `take_along_axis` gather
//! (`[1, kv_heads, chunk_len, S, head_dim]`), its FP32 cast and the two matmuls
//! with three Metal kernels that load the selected K/V rows directly into a
//! `matmul2d` operand tile through MLX-provided strides, so no gathered buffer
//! is materialized.
//!
//! Bit-exactness rests on reproducing MLX 0.32.4's own reduction order for
//! these shapes: the NAX `steel_gemm_fused_nax` loop accumulates over K in
//! sixteen-wide `matmul2d(16, 32, 16, ...)` steps in increasing k, and
//! `softmax_single_row<float, float, 4>` reduces a row in that threadgroup
//! layout. The dtypes match the portable chain element for element: QK is
//! FP32 x FP32 -> FP32, the scale is `/ 16.0f`, invalid selections become
//! `f32::MIN`, the softmax is FP32 and casts to BF16, and PV is
//! BF16 x BF16 -> FP32 rounded once to BF16.
//!
//! Supported predicate set (every other call returns `Ok(None)` so the caller
//! keeps the portable path):
//!   1. Metal 4 / Apple GPU generation >= 17 (the `matmul2d` hardware path).
//!   2. Multi-token prefill shape: `q` `[1, 16, tokens, 256]` BF16 with
//!      `q0 < q1 <= tokens`.
//!   3. `live_keys` / `live_values` `[1, 2, key_len, 256]` BF16, `key_len >= 1`
//!      (any non-contiguous head/token strides are read through MLX strides).
//!   4. `safe_indices` `[1, chunk_len, S]` I32 and `sel_valid` `[1, chunk_len, S]` Bool.
//!   5. `1 <= S <= 4096` (one `softmax_single_row` threadgroup per row).
//!   6. Fixed GQA geometry: `heads = 16`, `kv_heads = 2` (`G = 8`), `head_dim = 256`.

use crate::{Array, MetalKernel, MlxDType, Stream};
use apxinf_core::Result;

const HEADER_MPP: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"#;

const HEADER_SOFTMAX: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"#;

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const GROUP: usize = HEADS / KV_HEADS;
const MAX_SELECTED: usize = 4096;

/// Fused bit-exact sparse-GQA prefill gather + FP32 scores + softmax + PV.
pub struct FusedQsaSparsePrefill {
    k_qk: MetalKernel,
    k_softmax: MetalKernel,
    k_pv: MetalKernel,
    stream: Stream,
    mpp_supported: bool,
}

impl FusedQsaSparsePrefill {
    pub fn new(stream: &Stream) -> Result<Self> {
        let mpp_supported = stream
            .metal_caps()
            .and_then(|c| c.generation)
            .is_some_and(|g| g >= 17);
        let k_qk = MetalKernel::with_options(
            stream,
            "apxinf_qsa_sparse_prefill_qk_h16_kv2_d256",
            &["q_in", "live_keys", "safe_indices", "sel_valid", "params"],
            &["scores_out"],
            include_str!("../native/qsa_sparse_prefill_qk.metal"),
            HEADER_MPP,
            false,
            false,
        )?;
        let k_softmax = MetalKernel::with_options(
            stream,
            "apxinf_qsa_sparse_prefill_softmax_f32_to_bf16",
            &["scores_in", "params"],
            &["probs_out"],
            include_str!("../native/qsa_sparse_prefill_softmax.metal"),
            HEADER_SOFTMAX,
            true,
            false,
        )?;
        let k_pv = MetalKernel::with_options(
            stream,
            "apxinf_qsa_sparse_prefill_pv_h16_kv2_d256",
            &["probs_in", "live_values", "safe_indices", "params"],
            &["out_arr"],
            include_str!("../native/qsa_sparse_prefill_pv.metal"),
            HEADER_MPP,
            false,
            false,
        )?;
        Ok(Self {
            k_qk,
            k_softmax,
            k_pv,
            stream: stream.clone(),
            mpp_supported,
        })
    }

    /// Fused sparse attention for query rows `q0..q1` of `q` `[1, 16, tokens, 256]`.
    ///
    /// Returns `Ok(Some([1, 16, chunk_len, 256] BF16))` when every enumerated
    /// shape, dtype and device predicate holds, and `Ok(None)` otherwise so the
    /// caller routes to the portable gather + reduce chain.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        q: &Array,
        q0: usize,
        q1: usize,
        live_keys: &Array,
        live_values: &Array,
        safe_indices: &Array,
        sel_valid: &Array,
    ) -> Result<Option<Array>> {
        if !self.mpp_supported {
            return Ok(None);
        }
        let q_shape = q.shape();
        let k_shape = live_keys.shape();
        let v_shape = live_values.shape();
        let idx_shape = safe_indices.shape();
        let val_shape = sel_valid.shape();

        if q_shape.len() != 4
            || k_shape.len() != 4
            || v_shape.len() != 4
            || idx_shape.len() != 3
            || val_shape.len() != 3
        {
            return Ok(None);
        }
        let tokens = q_shape[2];
        if q0 >= q1 || q1 > tokens {
            return Ok(None);
        }
        let chunk_len = q1 - q0;
        let key_len = k_shape[2];
        let selected = idx_shape[2];

        if q_shape[0] != 1
            || q_shape[1] != HEADS
            || q_shape[3] != HEAD_DIM
            || k_shape[0] != 1
            || k_shape[1] != KV_HEADS
            || k_shape[3] != HEAD_DIM
            || v_shape != k_shape
            || idx_shape[0] != 1
            || idx_shape[1] != chunk_len
            || val_shape != idx_shape
            || key_len == 0
            || selected == 0
            || selected > MAX_SELECTED
            || q.dtype() != MlxDType::BF16
            || live_keys.dtype() != MlxDType::BF16
            || live_values.dtype() != MlxDType::BF16
            || safe_indices.dtype() != MlxDType::I32
            || sel_valid.dtype() != MlxDType::Bool
            || i32::try_from(selected).is_err()
            || i32::try_from(key_len).is_err()
            || i32::try_from(chunk_len).is_err()
            || i32::try_from(q0).is_err()
        {
            return Ok(None);
        }

        let qk_params = Array::from_i32(
            &self.stream,
            &[4],
            &[selected as i32, key_len as i32, chunk_len as i32, q0 as i32],
        )?;
        let sm_params = Array::from_i32(&self.stream, &[1], &[selected as i32])?;
        let pv_params = Array::from_i32(
            &self.stream,
            &[3],
            &[selected as i32, key_len as i32, chunk_len as i32],
        )?;

        // 1. QK^T + /sqrt(256) + validity mask -> [1, chunk_len, 2, 8, S] F32
        let qk_grid_x = selected.div_ceil(128) * 128;
        let qk_grid_y = chunk_len * KV_HEADS;
        // SAFETY: the predicates above enforce `[1,16,tokens,256]` BF16,
        // `[1,2,key_len,256]` BF16, `[1,chunk_len,S]` I32/Bool and
        // `q0 < q1 <= tokens`. The kernel bounds-checks `tg_s0 < S`,
        // `s0 + sr < S`, `t < chunk_len` and `g < 8`, and reads every
        // non-contiguous input through MLX-supplied strides.
        let scores = unsafe {
            self.k_qk.call(
                &[
                    q.clone(),
                    live_keys.clone(),
                    safe_indices.clone(),
                    sel_valid.clone(),
                    qk_params,
                ],
                &[(&[1, chunk_len, KV_HEADS, GROUP, selected], MlxDType::F32)],
                [qk_grid_x, qk_grid_y, 1],
                [128, 1, 1],
                &[],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        // 2. softmax_single_row<float, float, 4> + BF16 cast -> [1, chunk_len, 2, 8, S] BF16
        let sm_rows = chunk_len * HEADS;
        let sm_tg = selected.div_ceil(4).div_ceil(32) * 32;
        // SAFETY: `1 <= selected <= 4096` gives `32 <= sm_tg <= 1024`, and
        // `scores` is contiguous `[1, chunk_len, 2, 8, selected]` F32 with
        // `sm_rows` rows of length `selected`.
        let probs = unsafe {
            self.k_softmax.call(
                &[scores, sm_params],
                &[(&[1, chunk_len, KV_HEADS, GROUP, selected], MlxDType::BF16)],
                [sm_rows * sm_tg, 1, 1],
                [sm_tg, 1, 1],
                &[],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        // 3. PV with the value gather fused -> [1, 16, chunk_len, 256] BF16
        let pv_grid_x = 2 * 128;
        let pv_grid_y = chunk_len * KV_HEADS;
        // SAFETY: `probs` is contiguous `[1, chunk_len, 2, 8, selected]` BF16,
        // `live_values` is `[1, 2, key_len, 256]` BF16 read through MLX
        // strides, and `safe_indices` is `[1, chunk_len, S]` I32. Every
        // threadgroup traverses `s_blk` and the barriers uniformly, and the
        // stores are bounds-checked to `g < 8` inside the 256-wide head dim.
        let out = unsafe {
            self.k_pv.call(
                &[probs, live_values.clone(), safe_indices.clone(), pv_params],
                &[(&[1, HEADS, chunk_len, HEAD_DIM], MlxDType::BF16)],
                [pv_grid_x, pv_grid_y, 1],
                [128, 1, 1],
                &[],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        Ok(Some(out))
    }
}
