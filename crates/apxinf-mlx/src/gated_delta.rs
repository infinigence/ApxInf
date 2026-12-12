//! Gated delta-rule recurrence over a whole prompt, four value rows per SIMD
//! group, or eight in the eight-lane layout. Portions adapted from EngineTailor
//! (MIT); both layouts adapt the MLX-VLM 0.7.4 kernel (MIT); see NOTICE.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

fn check_index_extents(
    length: usize,
    key_heads: usize,
    value_heads: usize,
    key_width: usize,
    value_width: usize,
) -> Result<()> {
    for (dimensions, what) in [
        (
            [length, key_heads, key_width],
            "gated delta q/k index exceeds u32",
        ),
        (
            [length, value_heads, 1],
            "gated delta g/beta index exceeds u32",
        ),
        (
            [length, value_heads, value_width],
            "gated delta v/y index exceeds u32",
        ),
        (
            [value_heads, value_width, key_width],
            "gated delta state index exceeds u32",
        ),
    ] {
        dimensions
            .into_iter()
            .try_fold(1usize, |extent, dimension| extent.checked_mul(dimension))
            .and_then(|extent| extent.checked_sub(1))
            .filter(|&last| last <= u32::MAX as usize)
            .ok_or(Error::Contract(what))?;
    }
    Ok(())
}

/// For each value head and time step `t`, with `S` the `[Dv, Dk]` state:
/// `S = g_t S`, `S += k_t (beta_t (v_t - S k_t))^T`, `y_t = S q_t`.
/// Reductions over `Dk` use the selected layout's FP32 order.
///
/// Inputs: BF16 `q`, `k` `[1, L, Hk, Dk]`, `v` `[1, L, Hv, Dv]`, `beta`
/// `[1, L, Hv]`; FP32 `g` `[1, L, Hv]` and `state` `[1, Hv, Dv, Dk]`.
/// Returns BF16 `y` `[1, L, Hv, Dv]` and the FP32 final state.
/// Both layouts require nonempty flattened extents with a last element index
/// representable as `u32`, including q/k offsets before packed-word division.
pub struct GatedDeltaRecurrence {
    kernel: MetalKernel,
    layout: GatedDeltaLayout,
}

/// Gated delta-rule recurrence that also returns the state after every row.
///
/// Same arithmetic, grid and lane mapping as [`GatedDeltaRecurrence`] in the
/// four-values layout; each row's state is written to `row_states[t]` so a
/// partial speculative acceptance can select row `keep_rows - 1` in O(1)
/// instead of re-running kept rows.
pub struct GatedDeltaRowStates {
    kernel: MetalKernel,
}

/// How a SIMD group splits the key reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedDeltaLayout {
    /// Four value rows per group; each of 32 lanes holds `Dk / 32` keys and
    /// the reduction is one `simd_sum`, as in MLX-VLM.
    FourValues,
    /// Eight value rows per group, each lane holding two rows of `Dk / 8`
    /// keys, reduced over eight lanes by `simd_shuffle_xor`, with the next
    /// step's operands loaded ahead. Requires `Dv` a multiple of 32.
    EightLanes,
    /// Sixteen value rows per 128-thread threadgroup (8 lanes per row, each
    /// lane holding strided `float4` channels `4*(seg + 8*i)` for `Dk == 128`)
    /// with `float2` FMA accumulation and `simd_shuffle_xor(4, 2, 1)` reduction.
    Pipelined16,
}

impl GatedDeltaRowStates {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_gated_delta_row_states",
                &["q", "k", "v", "g", "beta", "state", "length"],
                &["y", "next_state", "row_states"],
                include_str!("../native/gated_delta_row_states.metal"),
                "",
            )?,
        })
    }

    /// Returns `(y, final_state, row_states)` where `row_states` is FP32 `[L, Hv, Dv, Dk]`.
    pub fn call(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state: &Array,
    ) -> Result<(Array, Array, Array)> {
        let [1, length, hk, dk] = *q.shape() else {
            return Err(Error::Contract("gated delta q must be [1, L, Hk, Dk]"));
        };
        let [1, vl, hv, dv] = *v.shape() else {
            return Err(Error::Contract("gated delta v must be [1, L, Hv, Dv]"));
        };
        if length == 0
            || k.shape() != q.shape()
            || vl != length
            || g.shape() != [1, length, hv]
            || beta.shape() != g.shape()
            || state.shape() != [1, hv, dv, dk]
            || [q, k, v, beta].iter().any(|a| a.dtype() != MlxDType::BF16)
            || [g, state].iter().any(|a| a.dtype() != MlxDType::F32)
            || dk == 0
            || dk % 32 != 0
            || dv == 0
            || dv % 16 != 0
            || hk == 0
            || hv % hk != 0
            || [length, dk, dv, hk, hv]
                .iter()
                .any(|&n| i32::try_from(n).is_err())
        {
            return Err(Error::Contract(
                "gated delta row states require BF16 q/k/v/beta, FP32 g/state, one batch, \
                 Dk a multiple of 32, Dv a multiple of 16 and Hv a multiple of Hk",
            ));
        }
        check_index_extents(length, hk, hv, dk, dv)?;
        [length, hv, dv, dk]
            .into_iter()
            .try_fold(1usize, |acc, d| acc.checked_mul(d))
            .and_then(|n| n.checked_sub(1))
            .filter(|&last| last <= u32::MAX as usize)
            .ok_or(Error::Contract("gated delta row_states index exceeds u32"))?;

        let steps = Array::from_i32(q.stream(), &[], &[length as i32])?;
        let grid = [32, dv / 4, hv];
        let threadgroup = [32, 4, 1];
        let row_states_shape = [length, hv, dv, dk];
        // SAFETY: grid, threadgroup, and u32 extents match the guarded shapes.
        let mut out = unsafe {
            self.kernel.call(
                &[
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    g.clone(),
                    beta.clone(),
                    state.clone(),
                    steps,
                ],
                &[
                    (v.shape(), MlxDType::BF16),
                    (state.shape(), MlxDType::F32),
                    (&row_states_shape, MlxDType::F32),
                ],
                grid,
                threadgroup,
                &[
                    ("InT", TemplateArg::DType(MlxDType::BF16)),
                    ("Dk", TemplateArg::Int(dk as i32)),
                    ("Dv", TemplateArg::Int(dv as i32)),
                    ("Hk", TemplateArg::Int(hk as i32)),
                    ("Hv", TemplateArg::Int(hv as i32)),
                ],
            )?
        };
        let row_states = out.pop().unwrap();
        let next_state = out.pop().unwrap();
        let y = out.pop().unwrap();
        Ok((y, next_state, row_states))
    }
}

impl GatedDeltaRecurrence {
    pub fn new(stream: &Stream) -> Result<Self> {
        Self::with_layout(stream, GatedDeltaLayout::FourValues)
    }

    pub fn with_layout(stream: &Stream, layout: GatedDeltaLayout) -> Result<Self> {
        let (name, source) = match layout {
            GatedDeltaLayout::FourValues => (
                "apxinf_gated_delta_four_values",
                include_str!("../native/gated_delta_four_values.metal"),
            ),
            GatedDeltaLayout::EightLanes => (
                "apxinf_gated_delta_eight_lanes",
                include_str!("../native/gated_delta_eight_lanes.metal"),
            ),
            GatedDeltaLayout::Pipelined16 => (
                "apxinf_gated_delta_pipelined_16",
                include_str!("../native/gated_delta_pipelined_16.metal"),
            ),
        };
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                name,
                &["q", "k", "v", "g", "beta", "state", "length"],
                &["y", "next_state"],
                source,
                "",
            )?,
            layout,
        })
    }

    pub fn call(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state: &Array,
    ) -> Result<(Array, Array)> {
        let [1, length, hk, dk] = *q.shape() else {
            return Err(Error::Contract("gated delta q must be [1, L, Hk, Dk]"));
        };
        let [1, vl, hv, dv] = *v.shape() else {
            return Err(Error::Contract("gated delta v must be [1, L, Hv, Dv]"));
        };
        if length == 0
            || k.shape() != q.shape()
            || vl != length
            || g.shape() != [1, length, hv]
            || beta.shape() != g.shape()
            || state.shape() != [1, hv, dv, dk]
            || [q, k, v, beta].iter().any(|a| a.dtype() != MlxDType::BF16)
            || [g, state].iter().any(|a| a.dtype() != MlxDType::F32)
            || dk == 0
            || dk % 32 != 0
            || (self.layout == GatedDeltaLayout::Pipelined16 && dk != 128)
            || dv == 0
            || dv % self.value_rows_per_threadgroup() != 0
            || hk == 0
            || hv % hk != 0
            || [length, dk, dv, hk, hv]
                .iter()
                .any(|&n| i32::try_from(n).is_err())
        {
            return Err(Error::Contract(
                "gated delta requires BF16 q/k/v/beta, FP32 g/state, one batch, \
                 Dk a multiple of 32 (128 for pipelined), Dv a multiple of 16 (32 for eight lanes) \
                 and Hv a multiple of Hk",
            ));
        }
        check_index_extents(length, hk, hv, dk, dv)?;
        let steps = Array::from_i32(q.stream(), &[], &[length as i32])?;
        let rows = self.value_rows_per_group();
        let (grid, threadgroup) = match self.layout {
            GatedDeltaLayout::Pipelined16 => ([128 * (dv / 16), hv, 1], [128, 1, 1]),
            _ => ([32, dv / rows, hv], [32, 4, 1]),
        };
        // SAFETY: grid and threadgroup bounds match the guarded shapes.
        let mut out = unsafe {
            self.kernel.call(
                &[
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    g.clone(),
                    beta.clone(),
                    state.clone(),
                    steps,
                ],
                &[(v.shape(), MlxDType::BF16), (state.shape(), MlxDType::F32)],
                grid,
                threadgroup,
                &[
                    ("InT", TemplateArg::DType(MlxDType::BF16)),
                    ("Dk", TemplateArg::Int(dk as i32)),
                    ("Dv", TemplateArg::Int(dv as i32)),
                    ("Hk", TemplateArg::Int(hk as i32)),
                    ("Hv", TemplateArg::Int(hv as i32)),
                ],
            )?
        };
        let state = out.pop().unwrap();
        Ok((out.pop().unwrap(), state))
    }

    fn value_rows_per_group(&self) -> usize {
        match self.layout {
            GatedDeltaLayout::FourValues => 4,
            GatedDeltaLayout::EightLanes => 8,
            GatedDeltaLayout::Pipelined16 => 4,
        }
    }

    /// Four SIMD groups per threadgroup along `Dv`.
    fn value_rows_per_threadgroup(&self) -> usize {
        4 * self.value_rows_per_group()
    }
}

#[cfg(test)]
mod tests {
    use super::check_index_extents;
    use apxinf_core::Error;

    #[test]
    fn rejects_each_wrapping_address_family() {
        for (dimensions, message) in [
            (
                [65_537, 1, 1, 65_536, 32],
                "gated delta q/k index exceeds u32",
            ),
            (
                [65_537, 1, 65_536, 32, 32],
                "gated delta g/beta index exceeds u32",
            ),
            (
                [65_537, 1, 1, 32, 65_536],
                "gated delta v/y index exceeds u32",
            ),
            (
                [1, 1, 65_537, 32, 2_048],
                "gated delta state index exceeds u32",
            ),
        ] {
            let [length, key_heads, value_heads, key_width, value_width] = dimensions;
            assert!(matches!(
                check_index_extents(length, key_heads, value_heads, key_width, value_width),
                Err(Error::Contract(actual)) if actual == message
            ));
        }
    }

    #[test]
    fn accepts_inclusive_last_u32_index() {
        assert!(check_index_extents(65_536, 1, 1, 65_536, 32).is_ok());
        assert!(check_index_extents(65_536, 1, 1, 32, 65_536).is_ok());
        assert!(check_index_extents(1, 1, 65_536, 32, 2_048).is_ok());
        assert!(check_index_extents(65_536, 1, 65_536, 1, 1).is_ok());
    }

    #[test]
    fn rejects_empty_and_host_overflow_extents() {
        for dimensions in [
            [0, 1, 1, 32, 32],
            [1, 0, 1, 32, 32],
            [1, 1, 0, 32, 32],
            [1, 1, 1, 0, 32],
            [1, 1, 1, 32, 0],
            [usize::MAX, 2, 2, 32, 32],
            [1, 1, usize::MAX, 32, 32],
        ] {
            let [length, key_heads, value_heads, key_width, value_width] = dimensions;
            assert!(
                check_index_extents(length, key_heads, value_heads, key_width, value_width)
                    .is_err()
            );
        }
    }

    #[test]
    fn accepts_small_and_clef_profiles() {
        for length in [1, 5, 37, 4_096] {
            assert!(check_index_extents(length, 2, 4, 32, 16).is_ok());
            assert!(check_index_extents(length, 2, 4, 32, 32).is_ok());
            assert!(check_index_extents(length, 16, 32, 128, 128).is_ok());
        }
    }
}
