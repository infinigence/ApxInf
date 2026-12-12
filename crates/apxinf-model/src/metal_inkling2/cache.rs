//! Per-visit KV and short-conv caches with chunked preallocation, SWA ring
//! compaction, and exact MTP / prefix-cache rollback.

use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, Stream};

/// Step size for KVCache allocation (matches the 256-token cache allocation grain).
pub const KV_STEP: usize = 256;

/// Extra retained tokens beyond `window` on SWA compaction so MTP partial
/// rollback (up to 16 rejected draft tokens) never exposes an evicted window slot.
const SWA_ROLLBACK_SLACK: usize = 32;

/// Default SWA buffer ceiling (4096 tokens = 16 MiB per visit, 0.67 GB across all 40 SWA visits).
const SWA_DEFAULT_CAP: usize = 8192;

/// Snapshot of the active sliding-window KV slices across all SWA visits at a
/// prompt boundary (`~168 MB` total for 40 visits x 1056 tokens), enabling exact
/// prefix reuse even after >3,000 decoded tokens compact the live SWA buffer.
#[derive(Clone)]
pub struct SwaKvSnapshot {
    pub visits: Vec<Option<(usize, usize, Array, Array)>>,
}

/// Preallocated grow-by-step KV cache for a single layer visit.
///
/// For global visits (`window == 0`), KV grows linearly (`base_pos == 0`, `buf_len == offset`).
/// For sliding-window visits (`window > 0`), KV is bounded to `swa_cap(length)` tokens and
/// compacts in place on overflow while retaining at least `window + SWA_ROLLBACK_SLACK`
/// contiguous tail tokens, keeping every Metal attention kernel 100% bit-exact with
/// 6x lower total KV memory footprint (`192 -> 32 KiB/tok` marginal).
pub struct KvVisitCache {
    pub keys: Option<Array>,
    pub values: Option<Array>,
    /// Optional per-(head, token) F16 scales `[1, n_kv, cap]` when `quant_q8 == true`.
    pub k_scales: Option<Array>,
    pub v_scales: Option<Array>,
    /// Logical token count appended so far (matches total sequence position).
    pub offset: usize,
    /// Logical token index of slot 0 inside `keys`/`values` (always 0 for global visits).
    pub base_pos: usize,
    /// Number of valid contiguous tokens currently stored in `keys[.., 0..buf_len, ..]`.
    pub buf_len: usize,
    /// Allocated capacity along the sequence axis.
    pub capacity: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    /// Sliding window size (`0` = global full-context visit, `>0` = bounded SWA visit).
    pub window: usize,
    /// True when this global visit stores symmetric INT8 (`U8` bit-pattern) KV + F16 scales.
    pub quant_q8: bool,
}

impl KvVisitCache {
    pub fn new(n_kv: usize, head_dim: usize, window: usize) -> Self {
        Self::new_with_quant(n_kv, head_dim, window, false)
    }

    pub fn new_with_quant(n_kv: usize, head_dim: usize, window: usize, quant_q8: bool) -> Self {
        Self {
            keys: None,
            values: None,
            k_scales: None,
            v_scales: None,
            offset: 0,
            base_pos: 0,
            buf_len: 0,
            capacity: 0,
            n_kv,
            head_dim,
            window,
            quant_q8: quant_q8 && window == 0,
        }
    }

    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.k_scales = None;
        self.v_scales = None;
        self.offset = 0;
        self.base_pos = 0;
        self.buf_len = 0;
        self.capacity = 0;
    }

    #[inline]
    fn swa_cap(&self, chunk_len: usize) -> usize {
        let min_need = self.window + SWA_ROLLBACK_SLACK + chunk_len;
        min_need.max(SWA_DEFAULT_CAP).div_ceil(KV_STEP) * KV_STEP
    }

    /// Preallocate the KV buffer for `tokens` (rounded up to `KV_STEP`; capped for SWA visits).
    pub fn reserve_capacity(&mut self, stream: &Stream, tokens: usize, dtype: MlxDType) -> Result<()> {
        let target = if self.window > 0 {
            tokens.min(self.swa_cap(2048))
        } else {
            tokens
        };
        let want = target.div_ceil(KV_STEP) * KV_STEP;
        if self.keys.is_some() && self.capacity >= want {
            return Ok(());
        }
        let kv_dt = if self.quant_q8 { MlxDType::U8 } else { dtype };
        if self.buf_len == 0 {
            self.keys = Some(Array::zeros(stream, &[1, self.n_kv, want, self.head_dim], kv_dt)?);
            self.values = Some(Array::zeros(stream, &[1, self.n_kv, want, self.head_dim], kv_dt)?);
            if self.quant_q8 {
                self.k_scales = Some(Array::zeros(stream, &[1, self.n_kv, want], MlxDType::F16)?);
                self.v_scales = Some(Array::zeros(stream, &[1, self.n_kv, want], MlxDType::F16)?);
            }
            self.capacity = want;
            return Ok(());
        }
        self.grow_to(stream, want, dtype)
    }

    fn grow_to(&mut self, stream: &Stream, want: usize, dtype: MlxDType) -> Result<()> {
        let kv_dt = if self.quant_q8 { MlxDType::U8 } else { dtype };
        let new_k = Array::zeros(stream, &[1, self.n_kv, want, self.head_dim], kv_dt)?;
        let new_v = Array::zeros(stream, &[1, self.n_kv, want, self.head_dim], kv_dt)?;
        if let (Some(old_k), Some(old_v)) = (&self.keys, &self.values) {
            if self.buf_len > 0 {
                let prev_k = old_k.slice_axis(2, 0, self.buf_len)?;
                let prev_v = old_v.slice_axis(2, 0, self.buf_len)?;
                self.keys = Some(new_k.slice_update_static(
                    &prev_k,
                    &[0, 0, 0, 0],
                    &[1, self.n_kv, self.buf_len, self.head_dim],
                )?);
                self.values = Some(new_v.slice_update_static(
                    &prev_v,
                    &[0, 0, 0, 0],
                    &[1, self.n_kv, self.buf_len, self.head_dim],
                )?);
            } else {
                self.keys = Some(new_k);
                self.values = Some(new_v);
            }
        } else {
            self.keys = Some(new_k);
            self.values = Some(new_v);
        }
        if self.quant_q8 {
            let new_ks = Array::zeros(stream, &[1, self.n_kv, want], MlxDType::F16)?;
            let new_vs = Array::zeros(stream, &[1, self.n_kv, want], MlxDType::F16)?;
            if let (Some(oks), Some(ovs)) = (&self.k_scales, &self.v_scales) {
                if self.buf_len > 0 {
                    let pks = oks.slice_axis(2, 0, self.buf_len)?;
                    let pvs = ovs.slice_axis(2, 0, self.buf_len)?;
                    self.k_scales = Some(new_ks.slice_update_static(&pks, &[0, 0, 0], &[1, self.n_kv, self.buf_len])?);
                    self.v_scales = Some(new_vs.slice_update_static(&pvs, &[0, 0, 0], &[1, self.n_kv, self.buf_len])?);
                } else {
                    self.k_scales = Some(new_ks);
                    self.v_scales = Some(new_vs);
                }
            } else {
                self.k_scales = Some(new_ks);
                self.v_scales = Some(new_vs);
            }
        }
        self.capacity = want;
        Ok(())
    }

    /// Append quantized Q8 `k_q8/v_q8` (`[1, n_kv, L, D]` U8) + `k_sc/v_sc` (`[1, n_kv, L]` F16)
    /// and return views up to `buf_len`.
    pub fn update_and_fetch_q8(
        &mut self,
        k_q8: &Array,
        k_sc: &Array,
        v_q8: &Array,
        v_sc: &Array,
    ) -> Result<(Array, Array, Array, Array)> {
        let n_kv = k_q8.shape()[1];
        let length = k_q8.shape()[2];
        let d = k_q8.shape()[3];
        let next_buf = self.buf_len + length;
        if self.keys.is_none() || next_buf > self.capacity {
            let want = next_buf.div_ceil(KV_STEP) * KV_STEP;
            self.grow_to(k_q8.stream(), want, MlxDType::U8)?;
        }
        let prev_buf = self.buf_len;
        let keys_buf = self.keys.take().unwrap();
        let vals_buf = self.values.take().unwrap();
        let ks_buf = self.k_scales.take().unwrap();
        let vs_buf = self.v_scales.take().unwrap();
        let keys_buf = keys_buf.slice_update_static(k_q8, &[0, 0, prev_buf, 0], &[1, n_kv, next_buf, d])?;
        let vals_buf = vals_buf.slice_update_static(v_q8, &[0, 0, prev_buf, 0], &[1, n_kv, next_buf, d])?;
        let ks_buf = ks_buf.slice_update_static(k_sc, &[0, 0, prev_buf], &[1, n_kv, next_buf])?;
        let vs_buf = vs_buf.slice_update_static(v_sc, &[0, 0, prev_buf], &[1, n_kv, next_buf])?;
        let k_view = keys_buf.slice_axis(2, 0, next_buf)?;
        let v_view = vals_buf.slice_axis(2, 0, next_buf)?;
        let ks_view = ks_buf.slice_axis(2, 0, next_buf)?;
        let vs_view = vs_buf.slice_axis(2, 0, next_buf)?;
        self.keys = Some(keys_buf);
        self.values = Some(vals_buf);
        self.k_scales = Some(ks_buf);
        self.v_scales = Some(vs_buf);
        self.buf_len = next_buf;
        self.offset += length;
        Ok((k_view, ks_view, v_view, vs_view))
    }

    /// Append `k`, `v` (`[1, n_kv, L, D]`) in place and return views `[1, n_kv, buf_len, D]`.
    pub fn update_and_fetch(&mut self, k: &Array, v: &Array) -> Result<(Array, Array)> {
        let b = k.shape()[0];
        let n_kv = k.shape()[1];
        let length = k.shape()[2];
        let d = k.shape()[3];
        if b != 1 || n_kv != self.n_kv || d != self.head_dim {
            return Err(Error::Contract("KV update shape mismatch"));
        }

        if self.window > 0 {
            let retain = self.window + SWA_ROLLBACK_SLACK;
            let cap_limit = self.swa_cap(length);
            if self.keys.is_none() {
                let want = length.min(cap_limit).max(length).div_ceil(KV_STEP) * KV_STEP;
                self.grow_to(k.stream(), want, k.dtype())?;
            } else if self.buf_len + length > self.capacity {
                if self.capacity < cap_limit {
                    let want = (self.buf_len + length).min(cap_limit).max(retain + length).div_ceil(KV_STEP) * KV_STEP;
                    self.grow_to(k.stream(), want, k.dtype())?;
                }
                if self.buf_len + length > self.capacity {
                    // Compact live SWA window into [0..keep) using a fresh pooled buffer
                    // (zero aliasing risk, O(1) MLX pool reuse, ~0.2 ms across 40 visits).
                    let keep = retain.min(self.buf_len);
                    let shift = self.buf_len - keep;
                    let old_k = self.keys.take().unwrap();
                    let old_v = self.values.take().unwrap();
                    let new_k = Array::zeros(k.stream(), &[1, n_kv, self.capacity, d], k.dtype())?;
                    let new_v = Array::zeros(k.stream(), &[1, n_kv, self.capacity, d], v.dtype())?;
                    if keep > 0 {
                        let tail_k = old_k.slice_axis(2, shift, self.buf_len)?;
                        let tail_v = old_v.slice_axis(2, shift, self.buf_len)?;
                        self.keys = Some(new_k.slice_update_static(
                            &tail_k,
                            &[0, 0, 0, 0],
                            &[1, n_kv, keep, d],
                        )?);
                        self.values = Some(new_v.slice_update_static(
                            &tail_v,
                            &[0, 0, 0, 0],
                            &[1, n_kv, keep, d],
                        )?);
                    } else {
                        self.keys = Some(new_k);
                        self.values = Some(new_v);
                    }
                    self.base_pos += shift;
                    self.buf_len = keep;
                }
            }
        } else {
            let next_buf = self.buf_len + length;
            if self.keys.is_none() || next_buf > self.capacity {
                let want = next_buf.div_ceil(KV_STEP) * KV_STEP;
                self.grow_to(k.stream(), want, k.dtype())?;
            }
        }

        let prev_buf = self.buf_len;
        let next_buf = prev_buf + length;
        let keys_buf = self.keys.take().unwrap();
        let vals_buf = self.values.take().unwrap();
        let keys_buf = keys_buf.slice_update_static(k, &[0, 0, prev_buf, 0], &[1, n_kv, next_buf, d])?;
        let vals_buf = vals_buf.slice_update_static(v, &[0, 0, prev_buf, 0], &[1, n_kv, next_buf, d])?;
        let k_view = keys_buf.slice_axis(2, 0, next_buf)?;
        let v_view = vals_buf.slice_axis(2, 0, next_buf)?;
        self.keys = Some(keys_buf);
        self.values = Some(vals_buf);
        self.buf_len = next_buf;
        self.offset += length;
        Ok((k_view, v_view))
    }

    pub fn trim(&mut self, rejected: usize) -> usize {
        let trimmed = rejected.min(self.buf_len);
        self.buf_len -= trimmed;
        self.offset -= trimmed;
        trimmed
    }

    /// True if trimming back to `target_pos` preserves the complete required KV window.
    pub fn can_trim_to(&self, target_pos: usize) -> bool {
        if target_pos > self.offset {
            return false;
        }
        if self.window == 0 {
            return true;
        }
        target_pos.saturating_sub(self.window) >= self.base_pos
    }

    /// Snapshot the active SWA tail (`<= window + slack` tokens) for exact prefix-cache restore.
    pub fn snapshot_swa_slice(&self) -> Result<Option<(usize, usize, Array, Array)>> {
        if self.window == 0 {
            return Ok(None);
        }
        let (Some(k), Some(v)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        let keep = (self.window + SWA_ROLLBACK_SLACK).min(self.buf_len);
        if keep == 0 {
            return Ok(None);
        }
        let start = self.buf_len - keep;
        let base_pos = self.offset - keep;
        let k_slice = k.slice_axis(2, start, self.buf_len)?;
        let v_slice = v.slice_axis(2, start, self.buf_len)?;
        Ok(Some((base_pos, keep, k_slice, v_slice)))
    }

    /// Restore a previously snapshotted SWA tail into `[0..len)`.
    pub fn restore_swa_slice(
        &mut self,
        stream: &Stream,
        base_pos: usize,
        len: usize,
        k_slice: &Array,
        v_slice: &Array,
    ) -> Result<()> {
        let cap = self.capacity.max(self.swa_cap(2048));
        let new_k = Array::zeros(stream, &[1, self.n_kv, cap, self.head_dim], k_slice.dtype())?;
        let new_v = Array::zeros(stream, &[1, self.n_kv, cap, self.head_dim], v_slice.dtype())?;
        self.keys = Some(new_k.slice_update_static(
            k_slice,
            &[0, 0, 0, 0],
            &[1, self.n_kv, len, self.head_dim],
        )?);
        self.values = Some(new_v.slice_update_static(
            v_slice,
            &[0, 0, 0, 0],
            &[1, self.n_kv, len, self.head_dim],
        )?);
        self.capacity = cap;
        self.base_pos = base_pos;
        self.buf_len = len;
        self.offset = base_pos + len;
        Ok(())
    }

    pub fn is_allocated(&self) -> bool {
        self.keys.is_some()
    }
}

/// Short-conv state for one of the 4 conv slots (`k`, `v`, `attn`, `mlp`).
///
/// Prefill stores a single `[1, K-1, C]` FP32 array; single-token decode and
/// exact MTP verify store `[Array; 3]` row views (`[1, 1, C]` FP32 each) to avoid
/// per-step concatenation and copy launches.
#[derive(Clone)]
pub enum ConvSlotState {
    Empty,
    Array(Array),
    Rows([Array; 3]),
}

impl ConvSlotState {
    /// Materialize as `[1, K-1, C]` FP32 array (for prefill chunks).
    pub fn as_array(&self, stream: &Stream, keep: usize, width: usize) -> Result<Array> {
        match self {
            Self::Empty => Array::zeros(stream, &[1, keep, width], MlxDType::F32),
            Self::Array(a) => Ok(a.clone()),
            Self::Rows(rows) => Array::concat(&[&rows[0], &rows[1], &rows[2]], 1),
        }
    }

    /// Materialize as 3 `[1, 1, C]` FP32 row views (for decode and exact verify).
    pub fn as_rows(&self, stream: &Stream, width: usize) -> Result<[Array; 3]> {
        match self {
            Self::Empty => {
                let z = Array::zeros(stream, &[1, 3, width], MlxDType::F32)?;
                Ok([
                    z.slice_axis(1, 0, 1)?,
                    z.slice_axis(1, 1, 2)?,
                    z.slice_axis(1, 2, 3)?,
                ])
            }
            Self::Array(a) => Ok([
                a.slice_axis(1, 0, 1)?,
                a.slice_axis(1, 1, 2)?,
                a.slice_axis(1, 2, 3)?,
            ]),
            Self::Rows(rows) => Ok(rows.clone()),
        }
    }

    pub fn push_eval_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::Empty => {}
            Self::Array(a) => out.push(a.clone()),
            Self::Rows(rows) => {
                out.push(rows[0].clone());
                out.push(rows[1].clone());
                out.push(rows[2].clone());
            }
        }
    }
}

/// Complete state for a single layer visit (one of 48 visits).
pub struct VisitCache {
    pub kv: KvVisitCache,
    pub conv: [ConvSlotState; 4],
    /// Saved `[1, 3 + L, C]` FP32 conv windows from the most recent verify step for rollback.
    pub verify_windows: Option<[Array; 4]>,
}

impl VisitCache {
    pub fn new(n_kv: usize, head_dim: usize, window: usize) -> Self {
        Self::new_with_quant(n_kv, head_dim, window, false)
    }

    pub fn new_with_quant(n_kv: usize, head_dim: usize, window: usize, quant_q8: bool) -> Self {
        Self {
            kv: KvVisitCache::new_with_quant(n_kv, head_dim, window, quant_q8),
            conv: [
                ConvSlotState::Empty,
                ConvSlotState::Empty,
                ConvSlotState::Empty,
                ConvSlotState::Empty,
            ],
            verify_windows: None,
        }
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.conv = [
            ConvSlotState::Empty,
            ConvSlotState::Empty,
            ConvSlotState::Empty,
            ConvSlotState::Empty,
        ];
        self.verify_windows = None;
    }
}

/// Request-owned cache across all layer visits (48 visits for Inkling-2-Mini).
pub struct ModelCache {
    pub visits: Vec<VisitCache>,
}

impl ModelCache {
    pub fn new(
        schedule: &[(usize, usize)],
        n_kv_per_layer: &[usize],
        head_dim_per_layer: &[usize],
        window_per_layer: &[usize],
    ) -> Self {
        Self::new_with_quant(schedule, n_kv_per_layer, head_dim_per_layer, window_per_layer, false)
    }

    pub fn new_with_quant(
        schedule: &[(usize, usize)],
        n_kv_per_layer: &[usize],
        head_dim_per_layer: &[usize],
        window_per_layer: &[usize],
        quant_global_q8: bool,
    ) -> Self {
        let visits = schedule
            .iter()
            .map(|&(layer_idx, _)| {
                VisitCache::new_with_quant(
                    n_kv_per_layer[layer_idx],
                    head_dim_per_layer[layer_idx],
                    window_per_layer[layer_idx],
                    quant_global_q8,
                )
            })
            .collect();
        Self { visits }
    }

    pub fn reset(&mut self) {
        for v in &mut self.visits {
            v.reset();
        }
    }

    pub fn offset(&self) -> usize {
        self.visits.first().map_or(0, |v| v.kv.offset)
    }

    /// Global KV capacity (minimum across global visits; falls back to visit 0 if all SWA).
    pub fn capacity(&self) -> usize {
        self.visits
            .iter()
            .filter(|v| v.kv.window == 0)
            .map(|v| v.kv.capacity)
            .min()
            .unwrap_or_else(|| self.visits.first().map_or(0, |v| v.kv.capacity))
    }

    /// True if every visit can rewind cleanly to `tokens` without losing required SWA history.
    pub fn can_trim_to(&self, tokens: usize) -> bool {
        self.visits.iter().all(|v| v.kv.can_trim_to(tokens))
    }

    /// Trim all KV caches back to `tokens` total offset, discarding any
    /// decode tokens appended after the prompt.
    pub fn trim_to(&mut self, tokens: usize) {
        for v in &mut self.visits {
            let excess = v.kv.offset.saturating_sub(tokens);
            if excess > 0 {
                v.kv.trim(excess);
            }
            v.verify_windows = None;
        }
    }

    /// Snapshot all 48-visit x 4-slot short-conv states (zero-copy MLX Array clones).
    pub fn snapshot_conv(&self) -> Vec<[ConvSlotState; 4]> {
        self.visits.iter().map(|v| v.conv.clone()).collect()
    }

    /// Restore all 48-visit x 4-slot short-conv states from a checkpoint snapshot.
    pub fn restore_conv(&mut self, snapshot: &[[ConvSlotState; 4]]) {
        debug_assert_eq!(self.visits.len(), snapshot.len());
        for (v, saved) in self.visits.iter_mut().zip(snapshot.iter()) {
            v.conv = saved.clone();
            v.verify_windows = None;
        }
    }

    /// Snapshot active SWA KV windows across all SWA visits (for exact multi-turn restore).
    pub fn snapshot_swa_kv(&self) -> Result<SwaKvSnapshot> {
        let mut visits = Vec::with_capacity(self.visits.len());
        for v in &self.visits {
            visits.push(v.kv.snapshot_swa_slice()?);
        }
        Ok(SwaKvSnapshot { visits })
    }

    /// Restore snapshotted SWA KV windows across all SWA visits.
    pub fn restore_swa_kv(&mut self, stream: &Stream, snap: &SwaKvSnapshot) -> Result<()> {
        debug_assert_eq!(self.visits.len(), snap.visits.len());
        let mut to_eval = Vec::new();
        for (v, saved) in self.visits.iter_mut().zip(snap.visits.iter()) {
            if let Some((base_pos, len, k, val)) = saved {
                v.kv.restore_swa_slice(stream, *base_pos, *len, k, val)?;
                if let Some(kb) = &v.kv.keys {
                    to_eval.push(kb.clone());
                }
                if let Some(vb) = &v.kv.values {
                    to_eval.push(vb.clone());
                }
            }
        }
        if !to_eval.is_empty() {
            stream.eval(&to_eval)?;
        }
        Ok(())
    }

    /// Preallocate all 48 KV caches to `tokens` (rounded to `KV_STEP`; capped for SWA) and evaluate once.
    pub fn reserve_capacity(&mut self, stream: &Stream, tokens: usize, dtype: MlxDType) -> Result<()> {
        let mut to_eval = Vec::with_capacity(self.visits.len() * 2);
        for v in &mut self.visits {
            let had = v.kv.is_allocated();
            let prev_cap = v.kv.capacity;
            v.kv.reserve_capacity(stream, tokens, dtype)?;
            if !had || v.kv.capacity != prev_cap {
                if let Some(k) = &v.kv.keys {
                    to_eval.push(k.clone());
                }
                if let Some(val) = &v.kv.values {
                    to_eval.push(val.clone());
                }
                if let Some(ks) = &v.kv.k_scales {
                    to_eval.push(ks.clone());
                }
                if let Some(vs) = &v.kv.v_scales {
                    to_eval.push(vs.clone());
                }
            }
        }
        if !to_eval.is_empty() {
            stream.eval(&to_eval)?;
        }
        Ok(())
    }

    /// Collect all live KV and conv state arrays (for chunk-boundary `stream.eval`).
    pub fn state_arrays(&self) -> Vec<Array> {
        let mut out = Vec::with_capacity(self.visits.len() * 6);
        for v in &self.visits {
            if let Some(k) = &v.kv.keys {
                out.push(k.clone());
            }
            if let Some(val) = &v.kv.values {
                out.push(val.clone());
            }
            if let Some(ks) = &v.kv.k_scales {
                out.push(ks.clone());
            }
            if let Some(vs) = &v.kv.v_scales {
                out.push(vs.clone());
            }
            for slot in &v.conv {
                slot.push_eval_arrays(&mut out);
            }
        }
        out
    }

    /// Roll back `rejected = num_drafts - accepted` tokens after an MTP verify forward.
    pub fn mtp_partial_rollback(&mut self, accepted: usize, num_drafts: usize) -> Result<bool> {
        let rejected = num_drafts.saturating_sub(accepted);
        if rejected == 0 {
            for v in &mut self.visits {
                v.verify_windows = None;
            }
            return Ok(true);
        }
        let keep = accepted + 1;
        for v in &mut self.visits {
            let Some(windows) = v.verify_windows.take() else {
                return Ok(false);
            };
            if v.kv.trim(rejected) != rejected {
                return Ok(false);
            }
            for (slot, window) in windows.into_iter().enumerate() {
                v.conv[slot] = ConvSlotState::Rows([
                    window.slice_axis(1, keep, keep + 1)?,
                    window.slice_axis(1, keep + 1, keep + 2)?,
                    window.slice_axis(1, keep + 2, keep + 3)?,
                ]);
            }
        }
        Ok(true)
    }

    /// Commit a star-extended tree alt hit (`a == 0 && target[0] == alt_tok`) at row
    /// `alt_row` (`< num_drafts + 1`): copies KV slot `base + alt_row` into `base + 1`,
    /// trims remaining `num_drafts - 1` slots, and sets all 4 conv states to
    /// `[s2, x_0, x_{alt_row}]`.
    pub fn mtp_tree_alt_commit(&mut self, alt_row: usize, num_drafts: usize) -> Result<bool> {
        let total_rows = num_drafts + 1;
        let trim_after = num_drafts.saturating_sub(1);
        for v in &mut self.visits {
            let Some(windows) = v.verify_windows.take() else {
                return Ok(false);
            };
            if v.kv.buf_len < total_rows {
                return Ok(false);
            }
            let base_buf = v.kv.buf_len - total_rows;
            let src_idx = base_buf + alt_row;
            let dst_idx = base_buf + 1;
            if src_idx != dst_idx {
                let keys_buf = v.kv.keys.take().unwrap();
                let vals_buf = v.kv.values.take().unwrap();
                let alt_k = keys_buf.slice_axis(2, src_idx, src_idx + 1)?;
                let alt_v = vals_buf.slice_axis(2, src_idx, src_idx + 1)?;
                let n_kv = v.kv.n_kv;
                let d = v.kv.head_dim;
                v.kv.keys = Some(keys_buf.slice_update_static(
                    &alt_k,
                    &[0, 0, dst_idx, 0],
                    &[1, n_kv, dst_idx + 1, d],
                )?);
                v.kv.values = Some(vals_buf.slice_update_static(
                    &alt_v,
                    &[0, 0, dst_idx, 0],
                    &[1, n_kv, dst_idx + 1, d],
                )?);
                if v.kv.quant_q8 {
                    let ks_buf = v.kv.k_scales.take().unwrap();
                    let vs_buf = v.kv.v_scales.take().unwrap();
                    let alt_ks = ks_buf.slice_axis(2, src_idx, src_idx + 1)?;
                    let alt_vs = vs_buf.slice_axis(2, src_idx, src_idx + 1)?;
                    v.kv.k_scales = Some(ks_buf.slice_update_static(&alt_ks, &[0, 0, dst_idx], &[1, n_kv, dst_idx + 1])?);
                    v.kv.v_scales = Some(vs_buf.slice_update_static(&alt_vs, &[0, 0, dst_idx], &[1, n_kv, dst_idx + 1])?);
                }
            }
            if v.kv.trim(trim_after) != trim_after {
                return Ok(false);
            }
            for (slot, window) in windows.into_iter().enumerate() {
                v.conv[slot] = ConvSlotState::Rows([
                    window.slice_axis(1, 2, 3)?,
                    window.slice_axis(1, 3, 4)?,
                    window.slice_axis(1, 3 + alt_row, 4 + alt_row)?,
                ]);
            }
        }
        Ok(true)
    }
}
