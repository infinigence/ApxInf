//! Bit-exact single-token MoE decode kernels:
//!   1. `router_softmax_topk`: fused precise FP32 softmax + descending top-k +
//!      FP32 renormalization over one BF16 router logit row.
//!   2. `gather_gate_up_swiglu`: fused MXFP8 gate+up routed gather with exact
//!      BF16 SwiGLU epilogue, accepting separate gate/up expert tensors (zero
//!      weight duplication) and verified offset-0 one-expert views.
//!   3. `down_shared_combine`: fused MXFP8 down_proj gather + shared-expert
//!      SwiGLU + BF16 shared down_proj GEMV + left-to-right BF16 weighted
//!      combine + gated shared residual.
//!
//! The routed experts also have an opt-in 4-bit shared-exponent layout
//! (MXFP4: two weights per byte, one e8m0 exponent per 32 weights). Kernels 2
//! and 3 have a 4-bit twin of the same launch geometry; both twins are
//! numerically different from the 8-bit kernels by construction (different
//! weight bytes), so they are reachable only when the caller passes 4-bit
//! weights.

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::rc::Rc;

const ROUTER_TOPK_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

template <typename T, int NE>
METAL_FUNC void apxinf_router_softmax_row(
    const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
    }
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; s++) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; i++) {
      m = (m < ld[s][i]) ? ld[s][i] : m;
    }
    m = simd_max(m);
    lane_max = int(lane) == s ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0;
  for (int s = 0; s < S; s++) {
    float n = 0;
    for (int i = 0; i < 4; i++) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = int(lane) == s ? n : lane_sum;
  }
  const float normalizer = 1 / simd_sum(lane_sum);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
    }
  }
}

template <typename T, int K>
METAL_FUNC void apxinf_router_topk_store(
    thread const float* sel_p, thread const uint* sel_i, uint lane,
    device uint32_t* indices, device T* scores) {
  if (lane == 0) {
    float total = 0.0f;
    for (uint j = 0; j < K; ++j) {
      total += sel_p[j];
    }
    for (uint j = 0; j < K; ++j) {
      indices[j] = sel_i[j];
      scores[j] = T(metal::precise::divide(sel_p[j], total));
    }
  }
}

template <typename T, int NE>
struct apxinf_router_topk;

template <int NE>
struct apxinf_router_topk<bfloat16_t, NE> {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
    float vals[PER];
    apxinf_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    for (uint k = 0; k < PER; ++k) {
      const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
  }

  static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
    uint a = 0u, b = 0u, c = 0u;
    for (uint k = 0; k < PER; ++k) {
      const uint v = key[k] < below ? key[k] : 0u;
      const bool ga = v > a, gb = v > b, gc = v > c;
      c = gb ? b : (gc ? v : c);
      b = ga ? a : (gb ? v : b);
      a = ga ? v : a;
    }
    head[0] = a;
    head[1] = b;
    head[2] = c;
  }

  static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
    const uint sel = simd_max(head[0]);
    if (sel != 0u && head[0] == sel) {
      head[0] = head[1];
      head[1] = head[2];
      head[2] = 0u;
      if (--left == 0) {
        top3(key, sel, head);
        left = 3;
      }
    }
    return sel;
  }

  template <int K>
  static METAL_FUNC void write(
      const device bfloat16_t* logits, uint lane, device uint32_t* indices,
      device bfloat16_t* scores) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    apxinf_router_topk_store<bfloat16_t, K>(sel_p, sel_i, lane, indices, scores);
  }

  template <int K>
  static METAL_FUNC void write_fused(
      const device bfloat16_t* logits, uint lane, threadgroup uint* tg_rhs,
      device uint32_t* indices, device bfloat16_t* scores, bool write_global) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    if (lane == 0u) {
      for (uint j = 0; j < K; ++j) {
        tg_rhs[j] = sel_i[j];
      }
      if (write_global) {
        float total = 0.0f;
        for (uint j = 0; j < K; ++j) {
          total += sel_p[j];
        }
        for (uint j = 0; j < K; ++j) {
          indices[j] = sel_i[j];
          scores[j] = bfloat16_t(metal::precise::divide(sel_p[j], total));
        }
      }
    }
  }
};
"#;

const MXFP8_MOE_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct fp8_e4m3 {
  operator float16_t() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }

  operator float() thread {
    return static_cast<float>(this->operator float16_t());
  }

  uint8_t bits;
};

struct fp8_e8m0 {
  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint32_t>(bits) << 23));
    return as_type<float>(out);
  }

  uint8_t bits;
};

inline float dequantize_e8m0(uint8_t s) {
  return float(*(thread fp8_e8m0*)(&s));
}

inline float dequantize_e4m3(uint8_t x) {
  return float(*(thread fp8_e4m3*)(&x));
}

inline float dequantize_e4m3_raw(uint8_t bits) {
  const uint16_t v = bits & 127u;
  const uint16_t u = (v << 7) | (((v + 1u) >> 7) << 14) | (uint16_t(bits & 0x80u) << 8);
  return float(as_type<half>(u));
}

inline float mxfp8_qdot8(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale) {
  float accum = 0.0f;
  for (int i = 0; i < 8; i++) {
    accum += x_thread[i] * dequantize_e4m3(w[i]);
  }
  return scale * accum;
}

inline float mxfp8_qdot8_fast(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale_x256) {
  const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
  const uint w0 = w2.x;
  const uint w1 = w2.y;
  float accum = 0.0f;
  accum += x_thread[0] * dequantize_e4m3_raw(uint8_t(w0));
  accum += x_thread[1] * dequantize_e4m3_raw(uint8_t(w0 >> 8));
  accum += x_thread[2] * dequantize_e4m3_raw(uint8_t(w0 >> 16));
  accum += x_thread[3] * dequantize_e4m3_raw(uint8_t(w0 >> 24));
  accum += x_thread[4] * dequantize_e4m3_raw(uint8_t(w1));
  accum += x_thread[5] * dequantize_e4m3_raw(uint8_t(w1 >> 8));
  accum += x_thread[6] * dequantize_e4m3_raw(uint8_t(w1 >> 16));
  accum += x_thread[7] * dequantize_e4m3_raw(uint8_t(w1 >> 24));
  return scale_x256 * accum;
}

// E2M1 magnitudes, indexed by the low three bits of the nibble; bit 3 is the sign.
constant float mxfp4_e2m1_magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float mxfp4_qdot8(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale) {
  // Eight weights per lane: four bytes, low nibble first within each byte.
  const uint w0 = *reinterpret_cast<const device uint*>(w);
  float accum = 0.0f;
  accum += x_thread[0] * mxfp4_e2m1_magnitudes[w0 & 7u]
      * ((w0 & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[1] * mxfp4_e2m1_magnitudes[(w0 >> 4) & 7u]
      * (((w0 >> 4) & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[2] * mxfp4_e2m1_magnitudes[(w0 >> 8) & 7u]
      * (((w0 >> 8) & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[3] * mxfp4_e2m1_magnitudes[(w0 >> 12) & 7u]
      * (((w0 >> 12) & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[4] * mxfp4_e2m1_magnitudes[(w0 >> 16) & 7u]
      * (((w0 >> 16) & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[5] * mxfp4_e2m1_magnitudes[(w0 >> 20) & 7u]
      * (((w0 >> 20) & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[6] * mxfp4_e2m1_magnitudes[(w0 >> 24) & 7u]
      * (((w0 >> 24) & 8u) != 0u ? -1.0f : 1.0f);
  accum += x_thread[7] * mxfp4_e2m1_magnitudes[(w0 >> 28) & 7u]
      * (((w0 >> 28) & 8u) != 0u ? -1.0f : 1.0f);
  return scale * accum;
}

#pragma clang fp contract(off)
inline bfloat16_t mxfp8_exact_sigmoid_bf16(bfloat16_t x) {
  bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
  return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}

inline bfloat16_t mxfp8_exact_swiglu_bf16(bfloat16_t g, bfloat16_t u) {
  bfloat16_t silu_g = g * mxfp8_exact_sigmoid_bf16(g);
  return silu_g * u;
}

inline bfloat16_t moe_exact_combine_gate_bf16(bfloat16_t gate_val) {
  const float g = float(gate_val);
  const bfloat16_t e = bfloat16_t(1.0f + float(bfloat16_t(metal::precise::exp(metal::abs(g)))));
  const bfloat16_t y = bfloat16_t(metal::precise::divide(1.0f, float(e)));
  return g < 0.0f ? y : bfloat16_t(1.0f - float(y));
}

inline bfloat16_t moe_exact_combine_row_bf16(
    const threadgroup bfloat16_t* part,
    int row_offset,
    int rps,
    int top_k,
    const device bfloat16_t* scores,
    bfloat16_t shared_val,
    bfloat16_t gate_val) {
  bfloat16_t lane[8];
  for (int l = 0; l < 8; ++l) {
    lane[l] = bfloat16_t(0.0f);
  }
  for (int j = 0; j < top_k; ++j) {
    const bfloat16_t p = bfloat16_t(float(part[j * rps + row_offset]) * float(scores[j]));
    lane[j % 8] = bfloat16_t(float(p) + float(lane[j % 8]));
  }
  bfloat16_t acc = lane[0];
  for (int l = 1; l < 8; ++l) {
    acc = bfloat16_t(float(lane[l]) + float(acc));
  }
  const bfloat16_t s = moe_exact_combine_gate_bf16(gate_val);
  const bfloat16_t sh = bfloat16_t(float(s) * float(shared_val));
  return bfloat16_t(float(acc) + float(sh));
}
inline bfloat16_t moe_exact_combine_m_bf16(
    const device bfloat16_t* part_h,
    int stride_n,
    int top_k,
    const device bfloat16_t* scores,
    bfloat16_t shared_val,
    bfloat16_t gate_val) {
  bfloat16_t lane[8];
  for (int l = 0; l < 8; ++l) {
    lane[l] = bfloat16_t(0.0f);
  }
  for (int j = 0; j < top_k; ++j) {
    const bfloat16_t p = bfloat16_t(float(part_h[size_t(j) * size_t(stride_n)]) * float(scores[j]));
    lane[j % 8] = bfloat16_t(float(p) + float(lane[j % 8]));
  }
  bfloat16_t acc = lane[0];
  for (int l = 1; l < 8; ++l) {
    acc = bfloat16_t(float(lane[l]) + float(acc));
  }
  const bfloat16_t s = moe_exact_combine_gate_bf16(gate_val);
  const bfloat16_t sh = bfloat16_t(float(s) * float(shared_val));
  return bfloat16_t(float(acc) + float(sh));
}
#pragma clang fp contract(on)
"#;

/// Shared fused Metal kernels for single-token MXFP8 MoE decode.
pub struct FusedMoeDecode {
    router_topk: MetalKernel,
    gate_up_swiglu: MetalKernel,
    router_gate_up_swiglu: MetalKernel,
    down_shared_combine: MetalKernel,
    down_shared_w8_combine: MetalKernel,
    gate_up_swiglu_q4: MetalKernel,
    router_gate_up_swiglu_q4: MetalKernel,
    down_shared_w8_combine_q4: MetalKernel,
    route_plan_m: MetalKernel,
    slot_m4_gate_up_swiglu: MetalKernel,
    slot_m4_down: MetalKernel,
    shared_combine_m: MetalKernel,
}

impl FusedMoeDecode {
    pub fn new(stream: &Stream) -> Result<Rc<Self>> {
        let router_topk = MetalKernel::new(
            stream,
            "apxinf_moe_router_softmax_topk_row",
            &["logits"],
            &["indices", "scores"],
            include_str!("../native/moe_router_softmax_topk.metal"),
            ROUTER_TOPK_HEADER,
        )?;
        let gate_up_swiglu = MetalKernel::new(
            stream,
            "apxinf_mxfp8_gather_gate_up_swiglu",
            &["x", "w_gate", "s_gate", "w_up", "s_up", "rhs"],
            &["y"],
            include_str!("../native/mxfp8_gather_gate_up_swiglu.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let router_moe_header = format!("{ROUTER_TOPK_HEADER}\n{MXFP8_MOE_HEADER}");
        let router_gate_up_swiglu = MetalKernel::new(
            stream,
            "apxinf_mxfp8_router_gather_gate_up_swiglu",
            &["x", "w_gate", "s_gate", "w_up", "s_up", "logits"],
            &["y", "indices", "scores"],
            include_str!("../native/mxfp8_router_gather_gate_up_swiglu.metal"),
            &router_moe_header,
        )?;
        let down_shared_combine = MetalKernel::new(
            stream,
            "apxinf_mxfp8_down_shared_combine",
            &["x_act", "w", "scales", "rhs", "scores", "proj", "gate", "w_sdown"],
            &["out"],
            include_str!("../native/mxfp8_down_shared_combine.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let down_shared_w8_combine = MetalKernel::new(
            stream,
            "apxinf_mxfp8_down_shared_w8_combine",
            &[
                "x_act", "w", "scales", "rhs", "scores", "sgu_buf", "gate_buf", "w_sq", "w_ss",
                "w_sb",
            ],
            &["out"],
            include_str!("../native/mxfp8_down_shared_w8_combine.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let gate_up_swiglu_q4 = MetalKernel::new(
            stream,
            "apxinf_mxfp4_gather_gate_up_swiglu",
            &["x", "w_gate", "s_gate", "w_up", "s_up", "rhs"],
            &["y"],
            include_str!("../native/mxfp4_gather_gate_up_swiglu.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let router_gate_up_swiglu_q4 = MetalKernel::new(
            stream,
            "apxinf_mxfp4_router_gather_gate_up_swiglu",
            &["x", "w_gate", "s_gate", "w_up", "s_up", "logits"],
            &["y", "indices", "scores"],
            include_str!("../native/mxfp4_router_gather_gate_up_swiglu.metal"),
            &router_moe_header,
        )?;
        let down_shared_w8_combine_q4 = MetalKernel::new(
            stream,
            "apxinf_mxfp4_down_shared_w8_combine",
            &[
                "x_act", "w", "scales", "rhs", "scores", "sgu_buf", "gate_buf", "w_sq", "w_ss",
                "w_sb",
            ],
            &["out"],
            include_str!("../native/mxfp4_down_shared_w8_combine.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let route_plan_m = MetalKernel::new(
            stream,
            "apxinf_moe_route_plan_m",
            &["proj"],
            &[
                "indices",
                "scores",
                "b_expert",
                "b_count",
                "b_rows",
                "b_slots",
                "num_buckets",
            ],
            include_str!("../native/moe_route_plan_m.metal"),
            ROUTER_TOPK_HEADER,
        )?;
        let slot_m4_gate_up_swiglu = MetalKernel::new(
            stream,
            "apxinf_mxfp8_slot_m4_gate_up_swiglu",
            &[
                "x",
                "w_gate",
                "s_gate",
                "w_up",
                "s_up",
                "b_expert",
                "b_count",
                "b_rows",
                "b_slots",
                "num_buckets",
            ],
            &["y"],
            include_str!("../native/mxfp8_slot_m4_gate_up_swiglu.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let slot_m4_down = MetalKernel::new(
            stream,
            "apxinf_mxfp8_slot_m4_down",
            &[
                "x_act",
                "w",
                "scales",
                "b_expert",
                "b_count",
                "b_rows",
                "b_slots",
                "num_buckets",
            ],
            &["part"],
            include_str!("../native/mxfp8_slot_m4_down.metal"),
            MXFP8_MOE_HEADER,
        )?;
        let shared_combine_m = MetalKernel::new(
            stream,
            "apxinf_mxfp8_shared_combine_m",
            &["part", "scores", "proj", "w_sdown"],
            &["out"],
            include_str!("../native/mxfp8_shared_combine_m.metal"),
            MXFP8_MOE_HEADER,
        )?;
        Ok(Rc::new(Self {
            router_topk,
            gate_up_swiglu,
            router_gate_up_swiglu,
            down_shared_combine,
            down_shared_w8_combine,
            gate_up_swiglu_q4,
            router_gate_up_swiglu_q4,
            down_shared_w8_combine_q4,
            route_plan_m,
            slot_m4_gate_up_swiglu,
            slot_m4_down,
            shared_combine_m,
        }))
    }

    /// Fused precise FP32 softmax + descending top-k + FP32 renormalize for one
    /// `[1, 1, NE]` BF16 router logit row. Returns `(indices [1, 1, K] U32,
    /// scores [1, 1, K] BF16)`.
    pub fn router_softmax_topk(&self, logits: &Array, top_k: usize) -> Result<(Array, Array)> {
        let shape = logits.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[1] != 1 || logits.dtype() != MlxDType::BF16 {
            return Err(Error::Contract(
                "router_softmax_topk requires [1, 1, NE] BF16 logits",
            ));
        }
        let ne = shape[2];
        if ne == 0 || ne % 128 != 0 || ne > 4096 || top_k == 0 || top_k > ne {
            return Err(Error::Contract(
                "router_softmax_topk requires NE % 128 == 0, NE <= 4096, 0 < top_k <= NE",
            ));
        }
        // SAFETY: one 32-thread simdgroup reads `NE` contiguous BF16 logits and
        // writes `top_k` U32 indices and `top_k` BF16 scores.
        let mut out = unsafe {
            self.router_topk.call(
                std::slice::from_ref(logits),
                &[(&[1, 1, top_k], MlxDType::U32), (&[1, 1, top_k], MlxDType::BF16)],
                [32, 1, 1],
                [32, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::BF16)),
                    ("NE", TemplateArg::Int(ne as i32)),
                    ("K", TemplateArg::Int(top_k as i32)),
                ],
            )?
        };
        let scores = out.pop().unwrap();
        let indices = out.pop().unwrap();
        Ok((indices, scores))
    }

    /// Fused MXFP8 routed gate+up gather + exact BF16 SwiGLU epilogue (`nsg2_rps1`).
    ///
    /// `w_gate`/`s_gate`/`w_up`/`s_up` may be verified offset-0 one-expert views
    /// whose parent stacked `[E, NI, K/4]` / `[E, NI, K/32]` arrays remain alive.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_gate_up_swiglu(
        &self,
        x: &Array,
        w_gate: &Array,
        s_gate: &Array,
        w_up: &Array,
        s_up: &Array,
        rhs: &Array,
        k: usize,
        ni: usize,
    ) -> Result<Array> {
        let top_k = rhs.shape().last().copied().unwrap_or(0);
        if x.shape() != [1, 1, k]
            || x.dtype() != MlxDType::BF16
            || w_gate.dtype() != MlxDType::U32
            || s_gate.dtype() != MlxDType::U8
            || w_up.dtype() != MlxDType::U32
            || s_up.dtype() != MlxDType::U8
            || rhs.dtype() != MlxDType::U32
            || k % 256 != 0
            || ni % 16 != 0
            || top_k == 0
        {
            return Err(Error::Contract(
                "gather_gate_up_swiglu operands violate MXFP8 kernel geometry",
            ));
        }
        let nsg = 2usize;
        let rps = 1usize;
        let n_y_tgs = ni / (nsg * rps);
        // SAFETY: `rhs` holds valid expert indices in `0..E`; caller retains parent
        // stacked weights/scales alive for offset-0 views. `K % 256 == 0` and
        // `NI % (NSG*RPS) == 0` ensure exact in-bounds reads and writes.
        let out = unsafe {
            self.gate_up_swiglu.call(
                &[
                    x.clone(),
                    w_gate.clone(),
                    s_gate.clone(),
                    w_up.clone(),
                    s_up.clone(),
                    rhs.clone(),
                ],
                &[(&[1, 1, top_k, 1, ni], MlxDType::BF16)],
                [32, n_y_tgs * nsg, top_k],
                [32, nsg, 1],
                &[
                    ("K", TemplateArg::Int(k as i32)),
                    ("NI", TemplateArg::Int(ni as i32)),
                    ("NSG", TemplateArg::Int(nsg as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }

    /// MXFP4 twin of [`gather_gate_up_swiglu`]. Same launch geometry; the
    /// routed weights are 4-bit shared-exponent (two weights per byte).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_gate_up_swiglu_q4(
        &self,
        x: &Array,
        w_gate: &Array,
        s_gate: &Array,
        w_up: &Array,
        s_up: &Array,
        rhs: &Array,
        k: usize,
        ni: usize,
    ) -> Result<Array> {
        let top_k = rhs.shape().last().copied().unwrap_or(0);
        if x.shape() != [1, 1, k]
            || x.dtype() != MlxDType::BF16
            || w_gate.dtype() != MlxDType::U32
            || s_gate.dtype() != MlxDType::U8
            || w_up.dtype() != MlxDType::U32
            || s_up.dtype() != MlxDType::U8
            || rhs.dtype() != MlxDType::U32
            || k % 256 != 0
            || ni % 16 != 0
            || top_k == 0
        {
            return Err(Error::Contract(
                "gather_gate_up_swiglu_q4 operands violate MXFP4 kernel geometry",
            ));
        }
        let nsg = 2usize;
        let rps = 1usize;
        let n_y_tgs = ni / (nsg * rps);
        // SAFETY: identical to `gather_gate_up_swiglu`; every row reads K / 2
        // bytes of 4-bit weights and K / 32 exponent bytes.
        let out = unsafe {
            self.gate_up_swiglu_q4.call(
                &[
                    x.clone(),
                    w_gate.clone(),
                    s_gate.clone(),
                    w_up.clone(),
                    s_up.clone(),
                    rhs.clone(),
                ],
                &[(&[1, 1, top_k, 1, ni], MlxDType::BF16)],
                [32, n_y_tgs * nsg, top_k],
                [32, nsg, 1],
                &[
                    ("K", TemplateArg::Int(k as i32)),
                    ("NI", TemplateArg::Int(ni as i32)),
                    ("NSG", TemplateArg::Int(nsg as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }

    /// Fused router FP32 softmax + descending top-k + MXFP8 routed gate+up gather
    /// + exact BF16 SwiGLU epilogue. Eliminates the separate 1-simdgroup
    /// `router_softmax_topk` launch and returns `(y, indices, scores)`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_gather_gate_up_swiglu(
        &self,
        x: &Array,
        w_gate: &Array,
        s_gate: &Array,
        w_up: &Array,
        s_up: &Array,
        logits: &Array,
        k: usize,
        ni: usize,
        top_k: usize,
        nsg: usize,
        rps: usize,
    ) -> Result<(Array, Array, Array)> {
        let shape = logits.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[1] != 1 || logits.dtype() != MlxDType::BF16 {
            return Err(Error::Contract(
                "router_gather_gate_up_swiglu requires [1, 1, NE] BF16 logits",
            ));
        }
        let ne = shape[2];
        if x.shape() != [1, 1, k]
            || x.dtype() != MlxDType::BF16
            || w_gate.dtype() != MlxDType::U32
            || s_gate.dtype() != MlxDType::U8
            || w_up.dtype() != MlxDType::U32
            || s_up.dtype() != MlxDType::U8
            || k % 256 != 0
            || nsg == 0
            || rps == 0
            || ni % (nsg * rps) != 0
            || ne == 0
            || ne % 128 != 0
            || ne > 4096
            || top_k == 0
            || top_k > ne
        {
            return Err(Error::Contract(
                "router_gather_gate_up_swiglu operands violate MXFP8 kernel geometry",
            ));
        }
        let n_y_tgs = ni / (nsg * rps);
        // SAFETY: `logits` holds `NE` BF16 logits; `simd_gid == 0` computes exact top-k
        // into `tg_rhs` (and `(tg_y == 0 && slot == 0)` writes `indices`/`scores`).
        // Caller retains parent stacked weights/scales alive for offset-0 views.
        let mut out = unsafe {
            self.router_gate_up_swiglu.call(
                &[
                    x.clone(),
                    w_gate.clone(),
                    s_gate.clone(),
                    w_up.clone(),
                    s_up.clone(),
                    logits.clone(),
                ],
                &[
                    (&[1, 1, top_k, 1, ni], MlxDType::BF16),
                    (&[1, 1, top_k], MlxDType::U32),
                    (&[1, 1, top_k], MlxDType::BF16),
                ],
                [32, n_y_tgs * nsg, top_k],
                [32, nsg, 1],
                &[
                    ("K", TemplateArg::Int(k as i32)),
                    ("NI", TemplateArg::Int(ni as i32)),
                    ("NSG", TemplateArg::Int(nsg as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                    ("NE", TemplateArg::Int(ne as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                ],
            )?
        };
        let scores = out.pop().unwrap();
        let indices = out.pop().unwrap();
        let y = out.pop().unwrap();
        Ok((y, indices, scores))
    }

    /// Fused router FP32 softmax + descending top-k + MXFP4 routed gate+up gather
    /// + exact BF16 SwiGLU epilogue. Eliminates the separate 1-simdgroup
    /// `router_softmax_topk` launch and returns `(y, indices, scores)`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_gather_gate_up_swiglu_q4(
        &self,
        x: &Array,
        w_gate: &Array,
        s_gate: &Array,
        w_up: &Array,
        s_up: &Array,
        logits: &Array,
        k: usize,
        ni: usize,
        top_k: usize,
        nsg: usize,
        rps: usize,
    ) -> Result<(Array, Array, Array)> {
        let shape = logits.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[1] != 1 || logits.dtype() != MlxDType::BF16 {
            return Err(Error::Contract(
                "router_gather_gate_up_swiglu_q4 requires [1, 1, NE] BF16 logits",
            ));
        }
        let ne = shape[2];
        if x.shape() != [1, 1, k]
            || x.dtype() != MlxDType::BF16
            || w_gate.dtype() != MlxDType::U32
            || s_gate.dtype() != MlxDType::U8
            || w_up.dtype() != MlxDType::U32
            || s_up.dtype() != MlxDType::U8
            || k % 256 != 0
            || nsg == 0
            || rps == 0
            || ni % (nsg * rps) != 0
            || ne == 0
            || ne % 128 != 0
            || ne > 4096
            || top_k == 0
            || top_k > ne
        {
            return Err(Error::Contract(
                "router_gather_gate_up_swiglu_q4 operands violate MXFP4 kernel geometry",
            ));
        }
        let n_y_tgs = ni / (nsg * rps);
        // SAFETY: `logits` holds `NE` BF16 logits; `simd_gid == 0` computes exact top-k
        // into `tg_rhs` (and `(tg_y == 0 && slot == 0)` writes `indices`/`scores`).
        // Caller retains parent stacked weights/scales alive for offset-0 views.
        let mut out = unsafe {
            self.router_gate_up_swiglu_q4.call(
                &[
                    x.clone(),
                    w_gate.clone(),
                    s_gate.clone(),
                    w_up.clone(),
                    s_up.clone(),
                    logits.clone(),
                ],
                &[
                    (&[1, 1, top_k, 1, ni], MlxDType::BF16),
                    (&[1, 1, top_k], MlxDType::U32),
                    (&[1, 1, top_k], MlxDType::BF16),
                ],
                [32, n_y_tgs * nsg, top_k],
                [32, nsg, 1],
                &[
                    ("K", TemplateArg::Int(k as i32)),
                    ("NI", TemplateArg::Int(ni as i32)),
                    ("NSG", TemplateArg::Int(nsg as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                    ("NE", TemplateArg::Int(ne as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                ],
            )?
        };
        let scores = out.pop().unwrap();
        let indices = out.pop().unwrap();
        let y = out.pop().unwrap();
        Ok((y, indices, scores))
    }

    /// Fused MXFP8 routed down_proj + shared SwiGLU + BF16 shared down_proj +
    /// left-to-right BF16 weighted combine + gated shared residual (`rps2`).
    #[allow(clippy::too_many_arguments)]
    pub fn down_shared_combine(
        &self,
        x_act: &Array,
        w_down: &Array,
        s_down: &Array,
        rhs: &Array,
        scores: &Array,
        proj: &Array,
        gate: &Array,
        w_sdown: &Array,
        ni: usize,
        ks: usize,
        n_out: usize,
        s1: usize,
        s2: usize,
    ) -> Result<Array> {
        self.down_shared_combine_rps(
            x_act, w_down, s_down, rhs, scores, proj, gate, w_sdown, ni, ks, n_out, s1, s2, 2,
        )
    }

    /// Configurable `rps` variant of `down_shared_combine` (`rps in 1..=32`, `n_out % rps == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn down_shared_combine_rps(
        &self,
        x_act: &Array,
        w_down: &Array,
        s_down: &Array,
        rhs: &Array,
        scores: &Array,
        proj: &Array,
        gate: &Array,
        w_sdown: &Array,
        ni: usize,
        ks: usize,
        n_out: usize,
        s1: usize,
        s2: usize,
        rps: usize,
    ) -> Result<Array> {
        let top_k = rhs.shape().last().copied().unwrap_or(0);
        if x_act.shape() != [1, 1, top_k, 1, ni]
            || x_act.dtype() != MlxDType::BF16
            || w_down.dtype() != MlxDType::U32
            || s_down.dtype() != MlxDType::U8
            || rhs.dtype() != MlxDType::U32
            || scores.shape() != [1, 1, top_k]
            || scores.dtype() != MlxDType::BF16
            || proj.dtype() != MlxDType::BF16
            || proj.numel() < s2 + ks
            || gate.dtype() != MlxDType::BF16
            || gate.numel() != 1
            || w_sdown.shape() != [n_out, ks]
            || w_sdown.dtype() != MlxDType::BF16
            || (top_k != 8 && top_k != 10)
            || ni % 256 != 0
            || ks % 128 != 0
            || rps == 0
            || rps > 32
            || n_out % rps != 0
        {
            return Err(Error::Contract(
                "down_shared_combine operands violate MXFP8 combine geometry",
            ));
        }
        let npart = top_k + 1;
        let n_y_tgs = n_out / rps;
        // SAFETY: `TOPK` simdgroups read `w_down`/`s_down` for valid expert ids
        // in `rhs` (parent arrays retained alive by caller); simdgroup `TOPK`
        // reads `proj[S1..S1+KS]`, `proj[S2..S2+KS]`, and `w_sdown[out_row..+RPS, 0..KS]`;
        // lane `0..RPS` of simdgroup 0 writes `out[out_row..+RPS]`.
        let out = unsafe {
            self.down_shared_combine.call(
                &[
                    x_act.clone(),
                    w_down.clone(),
                    s_down.clone(),
                    rhs.clone(),
                    scores.clone(),
                    proj.clone(),
                    gate.clone(),
                    w_sdown.clone(),
                ],
                &[(&[1, 1, n_out], MlxDType::BF16)],
                [32, n_y_tgs * npart, 1],
                [32, npart, 1],
                &[
                    ("K", TemplateArg::Int(ni as i32)),
                    ("KS", TemplateArg::Int(ks as i32)),
                    ("N", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                    ("S1", TemplateArg::Int(s1 as i32)),
                    ("S2", TemplateArg::Int(s2 as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }

    /// Fused MXFP8 routed down_proj + shared SwiGLU + affine W8 shared down_proj +
    /// left-to-right BF16 weighted combine + gated shared residual (`rps2`).
    #[allow(clippy::too_many_arguments)]
    pub fn down_shared_w8_combine(
        &self,
        x_act: &Array,
        w_down: &Array,
        s_down: &Array,
        rhs: &Array,
        scores: &Array,
        sgu_buf: &Array,
        gate_buf: &Array,
        w_sq: &Array,
        w_ss: &Array,
        w_sb: &Array,
        ni: usize,
        ks: usize,
        gs: usize,
        n_out: usize,
        sg_off: usize,
        su_off: usize,
        gate_off: usize,
    ) -> Result<Array> {
        self.down_shared_w8_combine_rps(
            x_act, w_down, s_down, rhs, scores, sgu_buf, gate_buf, w_sq, w_ss, w_sb, ni, ks, gs,
            n_out, sg_off, su_off, gate_off, 2,
        )
    }

    /// MXFP4 twin of [`down_shared_w8_combine`]. Same launch geometry; the
    /// routed down-projection weights are 4-bit shared-exponent.
    #[allow(clippy::too_many_arguments)]
    pub fn down_shared_w8_combine_q4(
        &self,
        x_act: &Array,
        w_down: &Array,
        s_down: &Array,
        rhs: &Array,
        scores: &Array,
        sgu_buf: &Array,
        gate_buf: &Array,
        w_sq: &Array,
        w_ss: &Array,
        w_sb: &Array,
        ni: usize,
        ks: usize,
        gs: usize,
        n_out: usize,
        sg_off: usize,
        su_off: usize,
        gate_off: usize,
    ) -> Result<Array> {
        let top_k = rhs.shape().last().copied().unwrap_or(0);
        if x_act.shape() != [1, 1, top_k, 1, ni]
            || x_act.dtype() != MlxDType::BF16
            || w_down.dtype() != MlxDType::U32
            || s_down.dtype() != MlxDType::U8
            || rhs.dtype() != MlxDType::U32
            || scores.shape() != [1, 1, top_k]
            || scores.dtype() != MlxDType::BF16
            || sgu_buf.dtype() != MlxDType::BF16
            || sgu_buf.numel() < (sg_off + ks).max(su_off + ks)
            || gate_buf.dtype() != MlxDType::BF16
            || gate_buf.numel() <= gate_off
            || (gs != 32 && gs != 64 && gs != 128)
            || ks % gs != 0
            || w_sq.shape() != [n_out, ks / 4]
            || w_sq.dtype() != MlxDType::U32
            || w_ss.shape() != [n_out, ks / gs]
            || w_ss.dtype() != MlxDType::BF16
            || w_sb.shape() != [n_out, ks / gs]
            || w_sb.dtype() != MlxDType::BF16
            || (top_k != 8 && top_k != 10)
            || ni % 256 != 0
            || ks % 128 != 0
            || n_out % 2 != 0
        {
            return Err(Error::Contract(
                "down_shared_w8_combine_q4 operands violate MXFP4+W8 combine geometry",
            ));
        }
        let rps = 2usize;
        let npart = top_k + 1;
        let n_y_tgs = n_out / rps;
        // SAFETY: identical to `down_shared_w8_combine`; every routed row reads
        // K / 2 bytes of 4-bit weights and K / 32 exponent bytes.
        let out = unsafe {
            self.down_shared_w8_combine_q4.call(
                &[
                    x_act.clone(),
                    w_down.clone(),
                    s_down.clone(),
                    rhs.clone(),
                    scores.clone(),
                    sgu_buf.clone(),
                    gate_buf.clone(),
                    w_sq.clone(),
                    w_ss.clone(),
                    w_sb.clone(),
                ],
                &[(&[1, 1, n_out], MlxDType::BF16)],
                [32, n_y_tgs * npart, 1],
                [32, npart, 1],
                &[
                    ("K", TemplateArg::Int(ni as i32)),
                    ("KS", TemplateArg::Int(ks as i32)),
                    ("GS", TemplateArg::Int(gs as i32)),
                    ("N", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                    ("SG_OFF", TemplateArg::Int(sg_off as i32)),
                    ("SU_OFF", TemplateArg::Int(su_off as i32)),
                    ("GATE_OFF", TemplateArg::Int(gate_off as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }

    /// Configurable `rps` variant of `down_shared_w8_combine` (`rps in 1..=32`, `n_out % rps == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn down_shared_w8_combine_rps(
        &self,
        x_act: &Array,
        w_down: &Array,
        s_down: &Array,
        rhs: &Array,
        scores: &Array,
        sgu_buf: &Array,
        gate_buf: &Array,
        w_sq: &Array,
        w_ss: &Array,
        w_sb: &Array,
        ni: usize,
        ks: usize,
        gs: usize,
        n_out: usize,
        sg_off: usize,
        su_off: usize,
        gate_off: usize,
        rps: usize,
    ) -> Result<Array> {
        let top_k = rhs.shape().last().copied().unwrap_or(0);
        if x_act.shape() != [1, 1, top_k, 1, ni]
            || x_act.dtype() != MlxDType::BF16
            || w_down.dtype() != MlxDType::U32
            || s_down.dtype() != MlxDType::U8
            || rhs.dtype() != MlxDType::U32
            || scores.shape() != [1, 1, top_k]
            || scores.dtype() != MlxDType::BF16
            || sgu_buf.dtype() != MlxDType::BF16
            || sgu_buf.numel() < (sg_off + ks).max(su_off + ks)
            || gate_buf.dtype() != MlxDType::BF16
            || gate_buf.numel() <= gate_off
            || (gs != 32 && gs != 64 && gs != 128)
            || ks % gs != 0
            || w_sq.shape() != [n_out, ks / 4]
            || w_sq.dtype() != MlxDType::U32
            || w_ss.shape() != [n_out, ks / gs]
            || w_ss.dtype() != MlxDType::BF16
            || w_sb.shape() != [n_out, ks / gs]
            || w_sb.dtype() != MlxDType::BF16
            || (top_k != 8 && top_k != 10)
            || ni % 256 != 0
            || ks % 128 != 0
            || rps == 0
            || rps > 32
            || n_out % rps != 0
        {
            return Err(Error::Contract(
                "down_shared_w8_combine operands violate MXFP8+W8 combine geometry",
            ));
        }
        let npart = top_k + 1;
        let n_y_tgs = n_out / rps;
        // SAFETY: `TOPK` simdgroups read `w_down`/`s_down` for valid expert ids
        // in `rhs` (parent arrays retained alive by caller); simdgroup `TOPK`
        // reads `sgu_buf[SG_OFF..+KS]`, `sgu_buf[SU_OFF..+KS]`, and affine W8
        // `(w_sq, w_ss, w_sb)` rows `out_row..+RPS`; lane `0..RPS` of simdgroup 0
        // reads `gate_buf[GATE_OFF]` and writes `out[out_row..+RPS]`.
        let out = unsafe {
            self.down_shared_w8_combine.call(
                &[
                    x_act.clone(),
                    w_down.clone(),
                    s_down.clone(),
                    rhs.clone(),
                    scores.clone(),
                    sgu_buf.clone(),
                    gate_buf.clone(),
                    w_sq.clone(),
                    w_ss.clone(),
                    w_sb.clone(),
                ],
                &[(&[1, 1, n_out], MlxDType::BF16)],
                [32, n_y_tgs * npart, 1],
                [32, npart, 1],
                &[
                    ("K", TemplateArg::Int(ni as i32)),
                    ("KS", TemplateArg::Int(ks as i32)),
                    ("GS", TemplateArg::Int(gs as i32)),
                    ("N", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                    ("SG_OFF", TemplateArg::Int(sg_off as i32)),
                    ("SU_OFF", TemplateArg::Int(su_off as i32)),
                    ("GATE_OFF", TemplateArg::Int(gate_off as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }

    /// Multi-row (`M in 1..=8`) bit-exact deduplicated MXFP8 MoE + BF16 shared expert combine.
    ///
    /// Executes 4 fused Metal launches:
    ///   1. `route_plan_m`: bit-exact FP32 softmax + top-k + SIMD prefix-sum unique-expert buckets.
    ///   2. `slot_m4_gate_up_swiglu`: loads each unique expert's gate+up MXFP8 weights ONCE.
    ///   3. `slot_m4_down`: loads each unique expert's down MXFP8 weights ONCE.
    ///   4. `shared_combine_m`: loads BF16 shared `down_proj` ONCE across `M_TILE` rows + exact combine.
    #[allow(clippy::too_many_arguments)]
    pub fn slot_m4_moe_bf16(
        &self,
        x: &Array,
        logits: &Array,
        proj: &Array,
        w_gate: &Array,
        s_gate: &Array,
        w_up: &Array,
        s_up: &Array,
        w_down: &Array,
        s_down: &Array,
        w_sdown: &Array,
        k: usize,
        ni: usize,
        ks: usize,
        ne: usize,
        top_k: usize,
        s1: usize,
        s2: usize,
        gate_off: usize,
    ) -> Result<Array> {
        let shape = x.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[1] == 0 || shape[1] > 8 || shape[2] != k {
            return Err(Error::Contract(
                "slot_m4_moe_bf16 requires [1, M, K] BF16 input with 1 <= M <= 8",
            ));
        }
        let m = shape[1];
        let proj_stride = proj.shape().last().copied().unwrap_or(0);
        if x.dtype() != MlxDType::BF16
            || logits.dtype() != MlxDType::BF16
            || proj.dtype() != MlxDType::BF16
            || w_sdown.shape() != [k, ks]
            || w_sdown.dtype() != MlxDType::BF16
            || ne != 256
            || top_k != 8
            || k % 256 != 0
            || ni % 16 != 0
            || ks % 128 != 0
        {
            return Err(Error::Contract(
                "slot_m4_moe_bf16 operands violate kernel geometry",
            ));
        }

        let proj_c = proj.contiguous()?;
        let max_b = m * top_k;

        let mut plan = unsafe {
            self.route_plan_m.call(
                &[proj_c.clone()],
                &[
                    (&[m, top_k], MlxDType::U32),
                    (&[m, top_k], MlxDType::BF16),
                    (&[max_b], MlxDType::U32),
                    (&[max_b], MlxDType::U32),
                    (&[max_b, 4], MlxDType::U32),
                    (&[max_b, 4], MlxDType::U32),
                    (&[1], MlxDType::U32),
                ],
                [256, 1, 1],
                [256, 1, 1],
                &[
                    ("M", TemplateArg::Int(m as i32)),
                    ("NE", TemplateArg::Int(ne as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("PROJ_STRIDE", TemplateArg::Int(proj_stride as i32)),
                ],
            )?
        };
        let num_buckets = plan.pop().unwrap();
        let b_slots = plan.pop().unwrap();
        let b_rows = plan.pop().unwrap();
        let b_count = plan.pop().unwrap();
        let b_expert = plan.pop().unwrap();
        let scores = plan.pop().unwrap();
        let _indices = plan.pop().unwrap();

        let nsg_gu = 4usize;
        let rps_gu = 2usize;
        let y_tgs_gu = ni / (nsg_gu * rps_gu);
        let x_act = unsafe {
            self.slot_m4_gate_up_swiglu.call(
                &[
                    x.clone(),
                    w_gate.clone(),
                    s_gate.clone(),
                    w_up.clone(),
                    s_up.clone(),
                    b_expert.clone(),
                    b_count.clone(),
                    b_rows.clone(),
                    b_slots.clone(),
                    num_buckets.clone(),
                ],
                &[(&[m, top_k, ni], MlxDType::BF16)],
                [32, y_tgs_gu * nsg_gu, max_b],
                [32, nsg_gu, 1],
                &[
                    ("K", TemplateArg::Int(k as i32)),
                    ("NI", TemplateArg::Int(ni as i32)),
                    ("NSG", TemplateArg::Int(nsg_gu as i32)),
                    ("RPS", TemplateArg::Int(rps_gu as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        let nsg_dn = 4usize;
        let rps_dn = 2usize;
        let y_tgs_dn = k / (nsg_dn * rps_dn);
        let part = unsafe {
            self.slot_m4_down.call(
                &[
                    x_act,
                    w_down.clone(),
                    s_down.clone(),
                    b_expert,
                    b_count,
                    b_rows,
                    b_slots,
                    num_buckets,
                ],
                &[(&[m, top_k, k], MlxDType::BF16)],
                [32, y_tgs_dn * nsg_dn, max_b],
                [32, nsg_dn, 1],
                &[
                    ("K", TemplateArg::Int(ni as i32)),
                    ("N", TemplateArg::Int(k as i32)),
                    ("NSG", TemplateArg::Int(nsg_dn as i32)),
                    ("RPS", TemplateArg::Int(rps_dn as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();

        let nsg_sc = 4usize;
        let rps_sc = 4usize;
        let y_tgs_sc = k / (nsg_sc * rps_sc);
        let m_tile = m.min(4);
        let z_tiles = m.div_ceil(m_tile);
        let out = unsafe {
            self.shared_combine_m.call(
                &[part, scores, proj_c, w_sdown.clone()],
                &[(&[1, m, k], MlxDType::BF16)],
                [32, y_tgs_sc * nsg_sc, z_tiles],
                [32, nsg_sc, 1],
                &[
                    ("N", TemplateArg::Int(k as i32)),
                    ("KS", TemplateArg::Int(ks as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("NSG", TemplateArg::Int(nsg_sc as i32)),
                    ("RPS", TemplateArg::Int(rps_sc as i32)),
                    ("M_TOTAL", TemplateArg::Int(m as i32)),
                    ("M_TILE", TemplateArg::Int(m_tile as i32)),
                    ("S1", TemplateArg::Int(s1 as i32)),
                    ("S2", TemplateArg::Int(s2 as i32)),
                    ("GATE_OFF", TemplateArg::Int(gate_off as i32)),
                    ("PROJ_STRIDE", TemplateArg::Int(proj_stride as i32)),
                ],
            )?
        }
        .into_iter()
        .next()
        .unwrap();
        Ok(out)
    }
}
