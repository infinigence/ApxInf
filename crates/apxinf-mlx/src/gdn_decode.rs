//! Single-launch bit-exact Gated DeltaNet decode step (conv1d + SiLU + L2 Q/K
//! norm + q_scale + beta/g + FourValues delta recurrence + RMSNorm + sigmoid gate).
//!
//! Replaces ~22 MLX ops per GDN layer with one Metal dispatch while matching
//! the reference `FourValues` FP32 state and BF16 output bit-for-bit.

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::rc::Rc;

const GDN_DECODE_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline float apxinf_gdn_log1p(float x) {
    float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::max()) {
        return metal::numeric_limits<float>::max();
    }
    if (xp1 == 1.0f) {
        return x;
    }
    return x * (metal::log(xp1) / (xp1 - 1.0f));
}

template <typename T>
inline T apxinf_gdn_softplus(T x) {
    const T neg_abs = -metal::abs(x);
    const T positive = metal::max(x, T(0));
    if constexpr (metal::is_same_v<T, half>) {
        return T(float(positive) + apxinf_gdn_log1p(float(metal::exp(neg_abs))));
    } else {
        const T exp_term = T(metal::precise::exp(float(neg_abs)));
        const T log_term = T(apxinf_gdn_log1p(float(exp_term)));
        return T(float(positive) + float(log_term));
    }
}

template <typename T>
inline float apxinf_gdn_l2_row_sum(T partial) {
    if constexpr (metal::is_same_v<T, half>) {
        return float(simd_sum(partial));
    } else {
        float tv = float(partial);
        tv += simd_shuffle_xor(tv, short(16));
        tv += simd_shuffle_xor(tv, short(8));
        tv += simd_shuffle_xor(tv, short(4));
        tv += simd_shuffle_xor(tv, short(2));
        tv += simd_shuffle_xor(tv, short(1));
        return tv;
    }
}
"#;

/// Single-launch bit-exact GDN decode kernel for `dk == 128, dv == 128, kernel == 4`.
pub struct GdnDecodeStep {
    kernel: MetalKernel,
    kernel_rows: MetalKernel,
    q_scale: Array,
    eps: Array,
}

impl GdnDecodeStep {
    pub fn new(stream: &Stream, dk: usize, eps: f32) -> Result<Rc<Self>> {
        if dk != 128 {
            return Err(Error::Contract("GdnDecodeStep requires dk == 128"));
        }
        let kernel = MetalKernel::new(
            stream,
            "apxinf_gdn_decode_step",
            &[
                "qkv",
                "z",
                "b_in",
                "a_in",
                "conv_state",
                "conv_w",
                "q_scale",
                "A_log",
                "dt_bias",
                "state_in",
                "norm_w",
                "eps",
            ],
            &["conv_out", "state_out", "out"],
            include_str!("../native/gdn_decode_step.metal"),
            GDN_DECODE_HEADER,
        )?;
        let kernel_rows = MetalKernel::new(
            stream,
            "apxinf_gdn_decode_step_rows",
            &[
                "qkv_z",
                "b_in",
                "a_in",
                "conv_state",
                "conv_w",
                "q_scale",
                "A_log",
                "dt_bias",
                "state_in",
                "norm_w",
                "eps",
            ],
            &["conv_out", "conv_input", "state_out", "row_states", "out"],
            include_str!("../native/gdn_decode_step_rows.metal"),
            GDN_DECODE_HEADER,
        )?;
        let q_scale = Array::scalar(stream, (dk as f64).powf(-0.5) as f32, MlxDType::BF16)?;
        let eps_arr = Array::scalar(stream, eps, MlxDType::F32)?;
        stream.eval(&[q_scale.clone(), eps_arr.clone()])?;
        Ok(Rc::new(Self {
            kernel,
            kernel_rows,
            q_scale,
            eps: eps_arr,
        }))
    }

    /// Run one B=1, T=1 GDN decode step.
    ///
    /// Returns `(next_conv [1, 3, C] BF16, next_state [1, HV, 128, 128] F32,
    /// gated_out [1, 1, HV*128] BF16)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        qkv: &Array,
        z: &Array,
        b: &Array,
        a: &Array,
        conv_state: &Array,
        conv_w: &Array,
        a_log: &Array,
        dt_bias: &Array,
        state: &Array,
        norm_w: &Array,
        hk: usize,
        hv: usize,
    ) -> Result<(Array, Array, Array)> {
        let dk = 128usize;
        let dv = 128usize;
        let c_dim = 2 * hk * dk + hv * dv;
        if qkv.shape() != [1, 1, c_dim]
            || z.shape() != [1, 1, hv * dv]
            || b.shape() != [1, 1, hv]
            || a.shape() != [1, 1, hv]
            || conv_state.shape() != [1, 3, c_dim]
            || conv_w.shape() != [c_dim, 4, 1]
            || a_log.shape() != [hv]
            || dt_bias.shape() != [hv]
            || state.shape() != [1, hv, dv, dk]
            || norm_w.shape() != [dv]
            || [qkv, z, b, a, conv_state, conv_w, a_log, dt_bias, norm_w]
                .iter()
                .any(|arr| arr.dtype() != MlxDType::BF16)
            || state.dtype() != MlxDType::F32
            || hk == 0
            || hv % hk != 0
        {
            return Err(Error::Contract(
                "GdnDecodeStep operands do not match B=1 T=1 Dk=128 Dv=128 kernel=4 BF16/F32 layout",
            ));
        }
        let rows = dv / 8; // 16 simdgroups per value head
        // SAFETY: `grid = [32, 16, hv]`, `threadgroup = [32, 16, 1]` launches one
        // 512-thread threadgroup per value head; all bounds match the guarded shapes.
        let mut out = unsafe {
            self.kernel.call(
                &[
                    qkv.clone(),
                    z.clone(),
                    b.clone(),
                    a.clone(),
                    conv_state.clone(),
                    conv_w.clone(),
                    self.q_scale.clone(),
                    a_log.clone(),
                    dt_bias.clone(),
                    state.clone(),
                    norm_w.clone(),
                    self.eps.clone(),
                ],
                &[
                    (&[1, 3, c_dim], MlxDType::BF16),
                    (&[1, hv, dv, dk], MlxDType::F32),
                    (&[1, 1, hv * dv], MlxDType::BF16),
                ],
                [32, rows, hv],
                [32, rows, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("HK", TemplateArg::Int(hk as i32)),
                    ("HV", TemplateArg::Int(hv as i32)),
                    ("DK", TemplateArg::Int(dk as i32)),
                    ("DV", TemplateArg::Int(dv as i32)),
                    ("C", TemplateArg::Int(c_dim as i32)),
                ],
            )?
        };
        let gated = out.pop().unwrap();
        let next_state = out.pop().unwrap();
        let next_conv = out.pop().unwrap();
        Ok((next_conv, next_state, gated))
    }

    /// Run one B=1, M in 1..=16 GDN verify step in a single Metal launch.
    ///
    /// `qkv_z` has shape `[1, M, QKV_Z_STRIDE]` where `[0..C)` is `qkv` and
    /// `[C..C+HV*128)` is `z` (`QKV_Z_STRIDE >= C + HV*128`).
    ///
    /// Returns `(next_conv [1, 3, C] BF16, conv_input [1, 3+M, C] BF16,
    /// next_state [1, HV, 128, 128] F32, row_states [M, HV, 128, 128] F32,
    /// gated_out [1, M, HV*128] BF16)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_rows(
        &self,
        qkv_z: &Array,
        b: &Array,
        a: &Array,
        conv_state: &Array,
        conv_w: &Array,
        a_log: &Array,
        dt_bias: &Array,
        state: &Array,
        norm_w: &Array,
        hk: usize,
        hv: usize,
    ) -> Result<(Array, Array, Array, Array, Array)> {
        let dk = 128usize;
        let dv = 128usize;
        let c_dim = 2 * hk * dk + hv * dv;
        let shape = qkv_z.shape();
        if shape.len() != 3 || shape[0] != 1 || !(1..=16).contains(&shape[1]) {
            return Err(Error::Contract(
                "GdnDecodeStep::call_rows requires [1, M, stride] with 1 <= M <= 16",
            ));
        }
        let m = shape[1];
        let qkv_z_stride = shape[2];
        if qkv_z_stride < c_dim + hv * dv
            || b.shape() != [1, m, hv]
            || a.shape() != [1, m, hv]
            || conv_state.shape() != [1, 3, c_dim]
            || conv_w.shape() != [c_dim, 4, 1]
            || a_log.shape() != [hv]
            || dt_bias.shape() != [hv]
            || state.shape() != [1, hv, dv, dk]
            || norm_w.shape() != [dv]
            || [qkv_z, b, a, conv_state, conv_w, a_log, dt_bias, norm_w]
                .iter()
                .any(|arr| arr.dtype() != MlxDType::BF16)
            || state.dtype() != MlxDType::F32
            || hk == 0
            || hv % hk != 0
        {
            return Err(Error::Contract(
                "GdnDecodeStep::call_rows operands do not match B=1 Dk=128 Dv=128 kernel=4 BF16/F32 layout",
            ));
        }
        let qkv_z_c = qkv_z.contiguous()?;
        let b_c = b.contiguous()?;
        let a_c = a.contiguous()?;
        let conv_c = conv_state.contiguous()?;
        let state_c = state.contiguous()?;
        let rows = dv / 8; // 16 simdgroups per value head
        let mut out = unsafe {
            self.kernel_rows.call(
                &[
                    qkv_z_c,
                    b_c,
                    a_c,
                    conv_c,
                    conv_w.clone(),
                    self.q_scale.clone(),
                    a_log.clone(),
                    dt_bias.clone(),
                    state_c,
                    norm_w.clone(),
                    self.eps.clone(),
                ],
                &[
                    (&[1, 3, c_dim], MlxDType::BF16),
                    (&[1, 3 + m, c_dim], MlxDType::BF16),
                    (&[1, hv, dv, dk], MlxDType::F32),
                    (&[m, hv, dv, dk], MlxDType::F32),
                    (&[1, m, hv * dv], MlxDType::BF16),
                ],
                [32, rows, hv],
                [32, rows, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("HK", TemplateArg::Int(hk as i32)),
                    ("HV", TemplateArg::Int(hv as i32)),
                    ("DK", TemplateArg::Int(dk as i32)),
                    ("DV", TemplateArg::Int(dv as i32)),
                    ("C", TemplateArg::Int(c_dim as i32)),
                    ("M", TemplateArg::Int(m as i32)),
                    ("QKV_Z_STRIDE", TemplateArg::Int(qkv_z_stride as i32)),
                ],
            )?
        };
        let gated = out.pop().unwrap();
        let row_states = out.pop().unwrap();
        let next_state = out.pop().unwrap();
        let conv_input = out.pop().unwrap();
        let next_conv = out.pop().unwrap();
        Ok((next_conv, conv_input, next_state, row_states, gated))
    }
}
