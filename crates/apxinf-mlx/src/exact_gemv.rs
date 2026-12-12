//! Exact decode-bit-equal multi-row GEMVs, permuted loop-controller GEMV_T,
//! wide GEMV, parallel first-index argmax, and certified q8 g64 LM-head screen.
//!
//! Ported from EngineTailor's Inkling-2 MLX kernels (Apache-2.0) and
//! Apple MLX 0.32.4's `gemv.h` (MIT).

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::Result;
use std::cell::OnceCell;

/// Deterministic per-(seed, pos, token) Gumbel(0, 1) noise via SplitMix64.
/// Matches `et_gumbel` in `GUMBEL_HEADER` so GPU and host paths draw the exact
/// same noise for every `(seed, pos, token)`.
#[inline]
pub fn gumbel_noise_f32(seed: u64, pos: u32, token: u32) -> f32 {
    let mut x = seed
        ^ u64::from(pos).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(token).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = (((x >> 40) & 0x00FF_FFFF) as f32 + 0.5) * (1.0 / 16_777_216.0);
    -(-u.ln()).ln()
}

const GUMBEL_HEADER: &str = r#"
static inline float et_gumbel(uint seed_lo, uint seed_hi, uint pos, uint token) {
  ulong x = (ulong(seed_hi) << 32) | ulong(seed_lo);
  x ^= ulong(pos) * 0x9E3779B97F4A7C15ULL;
  x ^= ulong(token) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= x >> 31;
  const float u = (float((x >> 40) & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
  return -metal::precise::log(-metal::precise::log(u));
}
"#;

const LOOPMIX_U: usize = 8;
const LOOPMIX_TN: usize = 1;
const LOOPMIX_PERM_U: usize = 6;
const LOOPMIX_PERM_SGS: usize = 2;
const WIDE_GEMV_SGS: usize = 4;
const WIDE_GEMV_RPS: usize = 1;
const ARGMAX_TG: usize = 256;
const ARGMAX_CH: usize = 2048;
const SCREEN_TM: usize = 2;
const SCREEN_BM: usize = 8;
const SCREEN_CAP_Q8: usize = 256;
const SCREEN_CAP_Q6: usize = 1024;

const MULTIROW_GEMV_SOURCE: &str = r#"
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr int tgp_mem_size = BN > 1 ? BN * (blockM + TM) : 1;
    constexpr bool needs_tgp_reduction = BN > 1;
    threadgroup float tgp_memory[R][tgp_mem_size];

    const int in_vec_size = IN;
    const int out_vec_size = OUT;
    const int matrix_ld = IN;
    uint3 tid = threadgroup_position_in_grid;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    thread float result[R][TM];
    for (int r = 0; r < R; r++) for (int tm = 0; tm < TM; tm++) result[r][tm] = 0;
    thread T inter[TN];
    thread float v_coeff[R][TN];

    const int thrM = SN != 32 ? simd_lid / SN : 0;
    const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);
    const int sgN = BN != 1 ? (simd_gid % BN) : 0;
    const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
    const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;
    int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;
    int out_row = tid.x * blockM + bm;
    if (out_row >= out_vec_size) return;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;
    const device T* matp = mat + size_t(out_row) * matrix_ld;

    const int n_iter = in_vec_size / blockN;
    const int last_iter = blockN * n_iter;
    const int leftover = in_vec_size - last_iter;

    for (int i = 0; i < n_iter; ++i) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = static_cast<float>(vec[r * in_vec_size + bn + tn]);
        }
      }
      int mat_offset = 0;
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = matp[mat_offset + bn + tn];
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
        mat_offset += matrix_ld;
      }
      bn += blockN;
    }
    if (leftover > 0) {
      for (int r = 0; r < R; r++) {
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = bn + tn < in_vec_size
              ? static_cast<float>(vec[r * in_vec_size + bn + tn]) : 0.0f;
        }
      }
      for (int tm = 0; tm < TM; tm++) {
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);
        }
        for (int r = 0; r < R; r++) {
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
    }
    for (int r = 0; r < R; r++) {
      for (int tm = 0; tm < TM; tm++) {
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
          result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        }
      }
    }
    if (needs_tgp_reduction) {
      if (thrN == 0) {
        for (int r = 0; r < R; r++) {
          for (int tm = 0; tm < TM; tm++) {
            tgp_memory[r][sgN * (blockM + TM) + bm + tm] = result[r][tm];
          }
        }
        threadgroup_barrier(mem_flags::mem_none);
        if (sgN == 0) {
          for (int sgn = 1; sgn < BN; sgn++) {
            for (int r = 0; r < R; r++) {
              for (int tm = 0; tm < TM; tm++) {
                result[r][tm] += tgp_memory[r][sgn * (blockM + TM) + bm + tm];
              }
            }
          }
        }
      }
    }
    if (simdN == 0 && thrN == 0) {
      for (int r = 0; r < R; r++) {
        for (int tm = 0; tm < TM; tm++) {
          out[r * out_vec_size + out_row + tm] = static_cast<T>(result[r][tm]);
        }
      }
    }
"#;

const LOOPMIX_GEMV_T_SOURCE: &str = r#"
    constexpr int SM = 8;
    constexpr int SN = 4;
    constexpr int TM = 4;
    constexpr int blockM = SM * TM;
    constexpr int n_iter = K / blockM;
    const uint simd_lid = thread_index_in_simdgroup;
    const int thrM = int(simd_lid) / SN;
    const int thrN = int(simd_lid) % SN;
    const int sg = int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup);
    const int row = int(threadgroup_position_in_grid.y);
    const int b = row / R;
    const int out_col = sg * (SN * TN) + thrN * TN;
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;
    const device float* vecp = vec + size_t(row) * K;
    device float* outp = out + size_t(row) * N + out_col;

    thread float result[TN];
    for (int tn = 0; tn < TN; tn++) {
      result[tn] = 0;
    }
    int bm = thrM * TM;
    for (int i0 = 0; i0 < n_iter; i0 += U) {
      thread bfloat w[U][TM][TN];
      thread float vc[U][TM];
      for (int u = 0; u < U; u++) {
        for (int tm = 0; tm < TM; tm++) {
          const device bfloat* src = matp + size_t(bm + u * blockM + tm) * N;
          for (int tn = 0; tn < TN; tn++) {
            w[u][tm][tn] = src[tn];
          }
          vc[u][tm] = vecp[bm + u * blockM + tm];
        }
      }
      for (int u = 0; u < U; u++) {
        for (int tm = 0; tm < TM; tm++) {
          thread float inter[TN];
          for (int tn = 0; tn < TN; tn++) {
            inter[tn] = static_cast<float>(w[u][tm][tn]);
          }
          for (int tn = 0; tn < TN; tn++) {
            result[tn] += vc[u][tm] * inter[tn];
          }
        }
      }
      bm += U * blockM;
    }
    for (int tn = 0; tn < TN; tn++) {
      for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
        result[tn] += simd_shuffle_down(result[tn], SN * sm);
      }
    }
    if (thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        outp[tn] = result[tn];
      }
    }
"#;

const LOOPMIX_PAIR_HEAD: &str = r#"
    constexpr int SM = 8;
    constexpr int SN = 4;
    constexpr int TM = 4;
    constexpr int blockM = SM * TM;
    constexpr int n_iter = K / blockM;
    threadgroup float partner[SGS * SN * TN];
    const uint simd_lid = thread_index_in_simdgroup;
    const int thrM = int(simd_lid) / SN;
    const int thrN = int(simd_lid) % SN;
    const int sgi = int(simdgroup_index_in_threadgroup);
    const int half_ = sgi / SGS;
    const int lsg = sgi - half_ * SGS;
    const int sg = int(threadgroup_position_in_grid.x) * SGS + lsg;
    const int prow = int(threadgroup_position_in_grid.y);
    const int lcol = lsg * (SN * TN) + thrN * TN;
"#;

const LOOPMIX_PAIR_SWAP: &str = r#"
    if (half_ == 1 && thrM == 0) {
      for (int tn = 0; tn < TN; tn++) {
        partner[lcol + tn] = result[tn];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"#;

const LOOPMIX_ACC_PERM: &str = r#"
    thread float result[TN];
    for (int tn = 0; tn < TN; tn++) {
      result[tn] = 0;
    }
    constexpr int NJ = n_iter / 2;
    for (int j0 = 0; j0 < NJ; j0 += U) {
      thread uint4 wv[U];
      thread float vc[U][8];
      for (int u = 0; u < U; u++) {
        wv[u] = pp[(j0 + u) * 32];
        for (int v = 0; v < 8; v++) {
          vc[u][v] = vecp[thrM * TM + (2 * (j0 + u) + v / 4) * blockM + (v % 4)];
        }
      }
      for (int u = 0; u < U; u++) {
        for (int v = 0; v < 8; v++) {
          const uint wd = wv[u][v / 2];
          thread float inter[TN];
          inter[0] = (v % 2 == 0) ? as_type<float>(wd << 16) : as_type<float>(wd & 0xFFFF0000u);
          for (int tn = 0; tn < TN; tn++) {
            result[tn] += vc[u][v] * inter[tn];
          }
        }
      }
    }
    for (int tn = 0; tn < TN; tn++) {
      for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
        result[tn] += simd_shuffle_down(result[tn], SN * sm);
      }
    }
"#;

const WIDE_GEMV_SOURCE: &str = r#"
    constexpr int KL = 32;
    constexpr int UNR = 8;
    constexpr int n_v4 = K / 4;
    constexpr int n_main = n_v4 - n_v4 % (KL * UNR);
    const int k_lane = int(thread_index_in_simdgroup);
    const int row0 = (int(threadgroup_position_in_grid.x) * SGS
                      + int(simdgroup_index_in_threadgroup)) * RPS;
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)xv;
    const device vec<T, 4>* w4[RPS];
    for (int r = 0; r < RPS; r++) {
      const int row = min(row0 + r, N - 1);
      w4[r] = (const device vec<T, 4>*)(mat + size_t(row) * K);
    }
    float result[RPS][V];
    for (int r = 0; r < RPS; r++) {
      for (int v = 0; v < V; v++) {
        result[r][v] = 0;
      }
    }
    for (int base = 0; base < n_main; base += KL * UNR) {
      vec<float, 4> wf[RPS][UNR];
      for (int r = 0; r < RPS; r++) {
        for (int i = 0; i < UNR; i++) {
          wf[r][i] = vec<float, 4>(w4[r][base + i * KL + k_lane]);
        }
      }
      for (int v = 0; v < V; v++) {
        float acc[RPS];
        for (int r = 0; r < RPS; r++) {
          acc[r] = 0;
        }
        for (int i = 0; i < UNR; i++) {
          const vec<float, 4> xf = vec<float, 4>(x4[v * n_v4 + base + i * KL + k_lane]);
          for (int r = 0; r < RPS; r++) {
            acc[r] += dot(wf[r][i], xf);
          }
        }
        for (int r = 0; r < RPS; r++) {
          result[r][v] += acc[r];
        }
      }
    }
    for (int idx = n_main + k_lane; idx < n_v4; idx += KL) {
      vec<float, 4> wf[RPS];
      for (int r = 0; r < RPS; r++) {
        wf[r] = vec<float, 4>(w4[r][idx]);
      }
      for (int v = 0; v < V; v++) {
        const vec<float, 4> xf = vec<float, 4>(x4[v * n_v4 + idx]);
        for (int r = 0; r < RPS; r++) {
          result[r][v] += dot(wf[r], xf);
        }
      }
    }
    for (int r = 0; r < RPS; r++) {
      for (int v = 0; v < V; v++) {
        for (ushort off = KL / 2; off >= 1; off >>= 1) {
          result[r][v] += simd_shuffle_down(result[r][v], off);
        }
      }
    }
    if (k_lane == 0) {
      for (int r = 0; r < RPS; r++) {
        if (row0 + r < N) {
          for (int v = 0; v < V; v++) {
            out[size_t(v) * N + row0 + r] = static_cast<T>(result[r][v]);
          }
        }
      }
    }
"#;

const ARGMAX_BETTER: &str = r#"
static inline bool et_argmax_better(float v, uint i, float bv, uint bi) {
  if (metal::isnan(bv)) return metal::isnan(v) && i < bi;
  if (metal::isnan(v)) return true;
  return v > bv || (v == bv && i < bi);
}
"#;

const ARGMAX_COMBINE: &str = r#"
    for (ushort off = 16; off >= 1; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (et_argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
"#;

const Q8_SCREEN_SOURCE: &str = r#"
    constexpr int G = H / 64;
    constexpr int NIT = H / 256;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int base = (int(tg) * BM + int(sg)) * TM;
    threadgroup float tmax[BM][R];
    float acc[R][TM];
    float bnd[R][TM];
    float l1[R];
    for (int j = 0; j < R; j++) { l1[j] = 0; for (int m = 0; m < TM; m++) { acc[j][m] = 0; bnd[j][m] = 0; } }
    if constexpr (TM == 1) {
      const int row = min(base, V - 1);
      for (int it = 0; it < NIT; it++) {
        const int k0 = it * 256 + int(lane) * 8;
        const int g = k0 / 64;
        const uint2 q = *((const device uint2*)(wq + size_t(row) * (H / 4) + k0 / 4));
        const float s = static_cast<float>(sc[row * G + g]);
        const float b = static_cast<float>(bi[row * G + g]);
        const float e = static_cast<float>(err[row * G + g]);
        float qf[8];
        for (int t = 0; t < 4; t++) { qf[t] = float((q.x >> (8 * t)) & 0xffu); qf[4 + t] = float((q.y >> (8 * t)) & 0xffu); }
        for (int j = 0; j < R; j++) {
          const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + j * H + k0);
          const float4 x0 = float4(xp[0]);
          const float4 x1 = float4(xp[1]);
          const float xs = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
          const float xa = (metal::abs(x0.x) + metal::abs(x0.y)) + (metal::abs(x0.z) + metal::abs(x0.w))
                         + (metal::abs(x1.x) + metal::abs(x1.y)) + (metal::abs(x1.z) + metal::abs(x1.w));
          l1[j] += xa;
          const float d = qf[0]*x0.x + qf[1]*x0.y + qf[2]*x0.z + qf[3]*x0.w
                        + qf[4]*x1.x + qf[5]*x1.y + qf[6]*x1.z + qf[7]*x1.w;
          acc[j][0] += s * d + b * xs;
          bnd[j][0] += e * xa;
        }
      }
    } else {
      for (int it = 0; it < NIT; it++) {
        const int k0 = it * 256 + int(lane) * 8;
        const int g = k0 / 64;
        float xv[R][8];
        float xs[R];
        float xa[R];
        for (int j = 0; j < R; j++) {
          xs[j] = 0; xa[j] = 0;
          for (int t = 0; t < 8; t++) {
            float v = static_cast<float>(x[j * H + k0 + t]);
            xv[j][t] = v; xs[j] += v; xa[j] += metal::abs(v);
          }
          l1[j] += xa[j];
        }
        for (int m = 0; m < TM; m++) {
          const int row = min(base + m, V - 1);
          const uint2 q = *((const device uint2*)(wq + size_t(row) * (H / 4) + k0 / 4));
          const float s = static_cast<float>(sc[row * G + g]);
          const float b = static_cast<float>(bi[row * G + g]);
          const float e = static_cast<float>(err[row * G + g]);
          float qf[8];
          for (int t = 0; t < 4; t++) { qf[t] = float((q.x >> (8 * t)) & 0xffu); qf[4 + t] = float((q.y >> (8 * t)) & 0xffu); }
          for (int j = 0; j < R; j++) {
            float d = 0;
            for (int t = 0; t < 8; t++) d += qf[t] * xv[j][t];
            acc[j][m] += s * d + b * xs[j];
            bnd[j][m] += e * xa[j];
          }
        }
      }
    }
    float lmax[R];
    for (int j = 0; j < R; j++) {
      const float tl1 = simd_sum(l1[j]);
      lmax[j] = -INFINITY;
      for (int m = 0; m < TM; m++) {
        const float a = simd_sum(acc[j][m]);
        const float B = simd_sum(bnd[j][m]) * (1.0f + 0x1p-14f) + ca[0] * tl1;
        const int row = base + m;
        const bool ok = row < VU;
        const float up = ok ? a + B : -INFINITY;
        const float lo = ok ? a - B : -INFINITY;
        if (lane == 0 && row < V) { upper[j * V + row] = up; }
        lmax[j] = metal::max(lmax[j], lo);
      }
    }
    if (lane == 0) { for (int j = 0; j < R; j++) tmax[sg][j] = lmax[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < R) {
      float mx_ = -INFINITY;
      for (int s2 = 0; s2 < BM; s2++) mx_ = metal::max(mx_, tmax[s2][lane]);
      tgmax[lane * NTG + tg] = mx_;
    }
"#;

const SCREEN_XSTATS_SOURCE: &str = r#"
    // Precompute per-(row, group) sum, L2 norm, and per-row L1 norm of x [R, H]
    // once before scanning 201K vocabulary rows, eliminating all abs/sq/shuffle/sqrt
    // from the inner Q6 screen loop.
    // Grid: [R * 32, 1, 1], TG: [32, 1, 1], templates: R, H, GS, G.
    const uint j = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    if (j >= uint(R)) return;
    float row_l1 = 0.0f;
    for (int g = 0; g < G; g++) {
      const int base = j * H + g * GS;
      float s_loc = 0.0f;
      float a_loc = 0.0f;
      float q2_loc = 0.0f;
      for (int off = int(lane) * 2; off < GS; off += 64) {
        const float v0 = static_cast<float>(x[base + off]);
        const float v1 = static_cast<float>(x[base + off + 1]);
        s_loc += v0 + v1;
        a_loc += metal::abs(v0) + metal::abs(v1);
        q2_loc += v0 * v0 + v1 * v1;
      }
      const float gs_sum = simd_sum(s_loc);
      const float gs_l1  = simd_sum(a_loc);
      const float gs_q2  = simd_sum(q2_loc);
      row_l1 += gs_l1;
      if (lane == 0) {
        xgsum[j * G + g] = gs_sum;
        xgl2[j * G + g]  = metal::sqrt(gs_q2);
      }
    }
    if (lane == 0) {
      xl1[j] = row_l1;
    }
"#;

const Q6_SCREEN_SOURCE: &str = r#"
    constexpr int G = H / GS;
    constexpr int NIT = H / 256;
    constexpr int LPG = GS / 8;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int base = (int(tg) * BM + int(sg)) * TM;
    const bool is_grp_leader = ((lane & uint(LPG - 1)) == 0u);
    const device ushort* wq16 = reinterpret_cast<const device ushort*>(wq);
    constexpr size_t ROW_U16 = size_t(H / 8) * 3;
    threadgroup float tmax[BM][R];
    float acc[R][TM];
    float bnd[R][TM];
    for (int j = 0; j < R; j++) { for (int m = 0; m < TM; m++) { acc[j][m] = 0; bnd[j][m] = 0; } }
    if constexpr (TM == 1) {
      const int row = min(base, V - 1);
      for (int it = 0; it < NIT; it++) {
        const int k0 = it * 256 + int(lane) * 8;
        const int g = k0 / GS;
        const size_t col_u16 = size_t(k0 / 8) * 3;
        const device ushort* wp = wq16 + size_t(row) * ROW_U16 + col_u16;
        const uint u0 = uint(wp[0]);
        const uint u1 = uint(wp[1]);
        const uint u2 = uint(wp[2]);
        const size_t goff = size_t(row) * size_t(G) + size_t(g);
        const float s = static_cast<float>(sc[goff]);
        const float b = is_grp_leader ? static_cast<float>(bi[goff]) : 0.0f;
        const float e = is_grp_leader ? static_cast<float>(err[goff]) : 0.0f;
        const float q0 = float(u0 & 0x3fu);
        const float q1 = float((u0 >> 6) & 0x3fu);
        const float q2 = float(((u0 >> 12) | ((u1 & 0x3u) << 4)) & 0x3fu);
        const float q3 = float((u1 >> 2) & 0x3fu);
        const float q4 = float((u1 >> 8) & 0x3fu);
        const float q5 = float(((u1 >> 14) | ((u2 & 0xfu) << 2)) & 0x3fu);
        const float q6 = float((u2 >> 4) & 0x3fu);
        const float q7 = float((u2 >> 10) & 0x3fu);
        for (int j = 0; j < R; j++) {
          const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + j * H + k0);
          const float4 x0 = float4(xp[0]);
          const float4 x1 = float4(xp[1]);
          const float d = q0 * x0.x + q1 * x0.y + q2 * x0.z + q3 * x0.w
                        + q4 * x1.x + q5 * x1.y + q6 * x1.z + q7 * x1.w;
          acc[j][0] += s * d;
          if (is_grp_leader) {
            acc[j][0] += b * xgsum[j * G + g];
            bnd[j][0] += e * xgl2[j * G + g];
          }
        }
      }
    } else {
      for (int it = 0; it < NIT; it++) {
        const int k0 = it * 256 + int(lane) * 8;
        const int g = k0 / GS;
        const size_t col_u16 = size_t(k0 / 8) * 3;
        float4 x0v[R];
        float4 x1v[R];
        for (int j = 0; j < R; j++) {
          const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + j * H + k0);
          x0v[j] = float4(xp[0]);
          x1v[j] = float4(xp[1]);
        }
        for (int m = 0; m < TM; m++) {
          const int row = min(base + m, V - 1);
          const device ushort* wp = wq16 + size_t(row) * ROW_U16 + col_u16;
          const uint u0 = uint(wp[0]);
          const uint u1 = uint(wp[1]);
          const uint u2 = uint(wp[2]);
          const size_t goff = size_t(row) * size_t(G) + size_t(g);
          const float s = static_cast<float>(sc[goff]);
          const float b = is_grp_leader ? static_cast<float>(bi[goff]) : 0.0f;
          const float e = is_grp_leader ? static_cast<float>(err[goff]) : 0.0f;
          const float q0 = float(u0 & 0x3fu);
          const float q1 = float((u0 >> 6) & 0x3fu);
          const float q2 = float(((u0 >> 12) | ((u1 & 0x3u) << 4)) & 0x3fu);
          const float q3 = float((u1 >> 2) & 0x3fu);
          const float q4 = float((u1 >> 8) & 0x3fu);
          const float q5 = float(((u1 >> 14) | ((u2 & 0xfu) << 2)) & 0x3fu);
          const float q6 = float((u2 >> 4) & 0x3fu);
          const float q7 = float((u2 >> 10) & 0x3fu);
          for (int j = 0; j < R; j++) {
            const float d = q0 * x0v[j].x + q1 * x0v[j].y + q2 * x0v[j].z + q3 * x0v[j].w
                          + q4 * x1v[j].x + q5 * x1v[j].y + q6 * x1v[j].z + q7 * x1v[j].w;
            acc[j][m] += s * d;
            if (is_grp_leader) {
              acc[j][m] += b * xgsum[j * G + g];
              bnd[j][m] += e * xgl2[j * G + g];
            }
          }
        }
      }
    }
    float lmax[R];
    for (int j = 0; j < R; j++) {
      const float tl1 = xl1[j];
      lmax[j] = -INFINITY;
      for (int m = 0; m < TM; m++) {
        const float a = simd_sum(acc[j][m]);
        const float B = simd_sum(bnd[j][m]) * (1.0f + 0x1p-14f) + ca[0] * tl1;
        const int row = base + m;
        const bool ok = row < VU;
        const float up = ok ? a + B : -INFINITY;
        const float lo = ok ? a - B : -INFINITY;
        if (lane == 0 && row < V) { upper[j * V + row] = up; }
        lmax[j] = metal::max(lmax[j], lo);
      }
    }
    if (lane == 0) { for (int j = 0; j < R; j++) tmax[sg][j] = lmax[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < R) {
      float mx_ = -INFINITY;
      for (int s2 = 0; s2 < BM; s2++) mx_ = metal::max(mx_, tmax[s2][lane]);
      tgmax[lane * NTG + tg] = mx_;
    }
"#;

const SCREEN_LSTAR_SOURCE: &str = r#"
    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    float m = -INFINITY;
    for (uint i = t; i < NTG; i += TG) m = metal::max(m, tgmax[j * NTG + i]);
    m = simd_max(m);
    if (lane == 0) sv[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      m = lane < TG / 32 ? sv[lane] : -INFINITY;
      m = simd_max(m);
      if (lane == 0) {
        float th = NAN;
        if (metal::isfinite(m)) {
          uint u = as_type<uint>(m);
          uint hi = u >> 16;
          if ((u & 0xffffu) != 0u && (u >> 31) != 0u) hi += 1u;
          th = ptab[hi & 0xffffu];
        }
        thr[j] = th;
      }
    }
"#;

const SCREEN_SELECT_SOURCE: &str = r#"
    const uint r = thread_position_in_grid.x;
    if (r >= V) return;
    bool keep = false;
    for (int j = 0; j < R; j++) keep = keep || (upper[j * V + r] > thr[j]);
    if (keep) {
      uint slot = atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
      if (slot < CAP) atomic_store_explicit(&cand[slot], r, memory_order_relaxed);
    }
"#;

fn gemv_params(n_out: usize, k: usize) -> (usize, usize, usize, usize, usize, usize) {
    let (mut tm, tn, mut sm, mut sn, mut bn) = (4usize, 4usize, 1usize, 32usize, 1usize);
    let mut bm = if n_out >= 4096 { 8 } else { 4 };
    if k <= 64 {
        bm = 1;
        sm = 8;
        sn = 4;
    } else if k >= 16 * n_out {
        bm = 1;
        bn = 8;
    }
    if n_out < tm {
        tm = 1;
    }
    (bm, bn, sm, sn, tm, tn)
}

fn loopmix_acc_slice() -> &'static str {
    let start = LOOPMIX_GEMV_T_SOURCE.find("    thread float result[TN];").unwrap();
    let end = LOOPMIX_GEMV_T_SOURCE.find("    if (thrM == 0) {").unwrap();
    &LOOPMIX_GEMV_T_SOURCE[start..end]
}

fn loopmix_down_pair_source() -> String {
    format!(
        "{LOOPMIX_PAIR_HEAD}\
    const int p = prow / R;\n\
    const int r_ = prow - p * R;\n\
    const int b = 2 * p + half_;\n\
    const int out_col = sg * (SN * TN) + thrN * TN;\n\
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n\
    const device float* vecp = vec + size_t(b * R + r_) * K;\n\
{}{LOOPMIX_PAIR_SWAP}\
    if (half_ == 0 && thrM == 0) {{\n\
      device float* outp = out + size_t(prow) * N + out_col;\n\
      for (int tn = 0; tn < TN; tn++) {{\n\
        float s = 0.0f;\n\
        s = s + result[tn];\n\
        s = s + partner[lcol + tn];\n\
        outp[tn] = static_cast<float>(static_cast<bfloat>(s));\n\
      }}\n\
    }}\n",
        loopmix_acc_slice()
    )
}

fn loopmix_down_perm_source() -> String {
    let base = loopmix_down_pair_source();
    let old_matp = "const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n";
    let new_matp = "    const device uint4* pp = (const device uint4*)(mat) + (size_t(b) * (N / 4) + sg) * (K / 64) * 32 + simd_lid;\n";
    debug_assert!(base.contains(old_matp));
    base.replace(old_matp, new_matp)
        .replace(loopmix_acc_slice(), LOOPMIX_ACC_PERM)
}

fn loopmix_gates_mix_source() -> String {
    format!(
        "{LOOPMIX_PAIR_HEAD}\
    const int b = prow / R;\n\
    const int jcol = sg * (SN * TN) + thrN * TN;\n\
    const int out_col = half_ * HH + jcol;\n\
    const device bfloat* matp = mat + size_t(b) * K * N + out_col;\n\
    const device float* vecp = vec + size_t(prow) * K;\n\
{}{LOOPMIX_PAIR_SWAP}\
    if (half_ == 0 && thrM == 0) {{\n\
#pragma clang fp contract(off)\n\
      const int L = int(x_shape[2]);\n\
      const int ri = prow - b * R;\n\
      const int bi = ri / L;\n\
      const int li = ri - bi * L;\n\
      for (int tn = 0; tn < TN; tn++) {{\n\
        const int ji = jcol + tn;\n\
        const float gain = metal::precise::tanh(result[tn]);\n\
        const float forget = metal::precise::tanh(partner[lcol + tn]);\n\
        const float xv = x[b * int(x_strides[0]) + bi * int(x_strides[1]) + li * int(x_strides[2]) + ji * int(x_strides[3])];\n\
        const float mv = msg[b * int(msg_strides[0]) + bi * int(msg_strides[1]) + li * int(msg_strides[2]) + ji * int(msg_strides[3])];\n\
        const float a = 1.0f - forget;\n\
        const float bx = a * xv;\n\
        const float c = gain * mv;\n\
        out[size_t(prow) * HH + ji] = bx + c;\n\
      }}\n\
    }}\n",
        loopmix_acc_slice()
    )
}

fn loopmix_launch(k: usize, n_cols: usize) -> (usize, usize, usize, usize) {
    let mut u = LOOPMIX_U;
    while (k / 32) % u != 0 {
        u /= 2;
    }
    let tn = LOOPMIX_TN;
    let sgs_total = n_cols / (4 * tn);
    let sgs = if sgs_total % 4 == 0 {
        4
    } else if sgs_total % 2 == 0 {
        2
    } else {
        1
    };
    (u, tn, sgs, sgs_total)
}

fn gather_gemv_source() -> String {
    MULTIROW_GEMV_SOURCE
        .replace(
            "    if (out_row >= out_vec_size) return;\n    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;\n    const device T* matp = mat + size_t(out_row) * matrix_ld;\n",
            "    const uint n_cand = min(count[0], uint(out_vec_size));\n    if (out_row >= int(n_cand)) return;\n    const device T* rowp[TM];\n    for (int tm = 0; tm < TM; tm++) {\n      const int slot = min(out_row + tm, int(n_cand) - 1);\n      rowp[tm] = mat + size_t(cand[slot]) * matrix_ld;\n    }\n",
        )
        .replace(
            "      int mat_offset = 0;\n      for (int tm = 0; tm < TM; tm++) {\n        for (int tn = 0; tn < TN; tn++) {\n          inter[tn] = matp[mat_offset + bn + tn];\n        }",
            "      for (int tm = 0; tm < TM; tm++) {\n        for (int tn = 0; tn < TN; tn++) {\n          inter[tn] = rowp[tm][bn + tn];\n        }",
        )
        .replace(
            "        mat_offset += matrix_ld;\n      }\n      bn += blockN;",
            "      }\n      bn += blockN;",
        )
        .replace(
            "          inter[tn] = bn + tn < in_vec_size ? matp[tm * matrix_ld + bn + tn] : T(0);",
            "          inter[tn] = bn + tn < in_vec_size ? rowp[tm][bn + tn] : T(0);",
        )
}

fn argmax_p1_source(value_expr: &str) -> String {
    format!(
        r#"
    const uint c = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0;
    const uint base = c * CH;
    for (uint k = 0; k < CH / TG; k++) {{
      const uint i = base + k * TG + t;
      if (i < N) {{
        float v = {value_expr};
        if (et_argmax_better(v, i, bv, bi)) {{ bv = v; bi = i; }}
      }}
    }}
{ARGMAX_COMBINE}
    if (lane == 0) {{ sv[sg] = bv; si[sg] = bi; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0;
{ARGMAX_COMBINE}
      if (lane == 0) {{ pv[r * NC + c] = bv; pi[r * NC + c] = bi; }}
    }}
"#
    )
}

fn argmax_p2_source() -> String {
    format!(
        r#"
    const uint r = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0;
    for (uint c = t; c < NC; c += TG) {{
      float v = pv[r * NC + c];
      uint i = pi[r * NC + c];
      if (et_argmax_better(v, i, bv, bi)) {{ bv = v; bi = i; }}
    }}
{ARGMAX_COMBINE}
    if (lane == 0) {{ sv[sg] = bv; si[sg] = bi; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0;
{ARGMAX_COMBINE}
      if (lane == 0) {{ out[r] = bi; }}
    }}
"#
    )
}

fn screen_final_source() -> String {
    format!(
        r#"
    const uint j = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint n = count[0];
    bool cert = n >= 1u && n <= CAP;
    for (int jj = 0; jj < R; jj++) cert = cert && !metal::isnan(thr[jj]);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    if (cert) {{
      for (uint s = t; s < n; s += TG) {{
        const uint i = cand[s];
        const float v = ttab[as_type<ushort>(rech[j * CAP + s])] + bias[i];
        if (et_argmax_better(v, i, bv, bi)) {{ bv = v; bi = i; }}
      }}
    }}
{ARGMAX_COMBINE}
    if (lane == 0) {{ sv[sg] = bv; si[sg] = bi; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
      bv = lane < TG / 32 ? sv[lane] : -INFINITY;
      bi = lane < TG / 32 ? si[lane] : 0xffffffffu;
{ARGMAX_COMBINE}
      if (lane == 0) {{ out[j] = (cert && bi != 0xffffffffu) ? int(bi) : -1; }}
    }}
"#
    )
}

/// Precomputed certified q6/q8 g64 screen tables for a BF16 LM head.
pub struct VerifyHeadScreen {
    pub wq: Array,
    pub sc: Array,
    pub bi: Array,
    pub err: Array,
    pub ca: Array,
    pub ttab: Array,
    pub ptab: Array,
    pub bias: Array,
    pub unpadded: usize,
    pub bits: i32,
    pub group_size: usize,
}

/// Cached Metal kernels for exact multi-row GEMV, loop-mix GEMV_T, argmax, and LM-head screen.
pub struct ExactGemvKernels {
    stream: Stream,
    multirow: OnceCell<MetalKernel>,
    multirow_qkv3: OnceCell<MetalKernel>,
    multirow_w16: OnceCell<MetalKernel>,
    wide: OnceCell<MetalKernel>,
    loopmix_gemv_t: OnceCell<MetalKernel>,
    loopmix_down: OnceCell<MetalKernel>,
    loopmix_down_perm: OnceCell<MetalKernel>,
    loopmix_gates: OnceCell<MetalKernel>,
    argmax_p1_table: OnceCell<MetalKernel>,
    argmax_p1_plain: OnceCell<MetalKernel>,
    argmax_p2: OnceCell<MetalKernel>,
    screen_q8: OnceCell<MetalKernel>,
    screen_xstats: OnceCell<MetalKernel>,
    screen_q6: OnceCell<MetalKernel>,
    screen_lstar: OnceCell<MetalKernel>,
    screen_select: OnceCell<MetalKernel>,
    screen_gather: OnceCell<MetalKernel>,
    screen_final: OnceCell<MetalKernel>,
    markov_argmax_p1: OnceCell<MetalKernel>,
    markov_argmax_p2: OnceCell<MetalKernel>,
    markov_top2_p1: OnceCell<MetalKernel>,
    markov_top2_p2: OnceCell<MetalKernel>,
    markov_sample_p1: OnceCell<MetalKernel>,
    markov_sample_p2: OnceCell<MetalKernel>,
    sample_gumbel_p1: OnceCell<MetalKernel>,
    sample_topkp_stats: OnceCell<MetalKernel>,
    sample_topkp_collect: OnceCell<MetalKernel>,
    accept_len: OnceCell<MetalKernel>,
}

impl ExactGemvKernels {
    pub fn new(stream: Stream) -> Self {
        Self {
            stream,
            multirow: OnceCell::new(),
            multirow_qkv3: OnceCell::new(),
            multirow_w16: OnceCell::new(),
            wide: OnceCell::new(),
            loopmix_gemv_t: OnceCell::new(),
            loopmix_down: OnceCell::new(),
            loopmix_down_perm: OnceCell::new(),
            loopmix_gates: OnceCell::new(),
            argmax_p1_table: OnceCell::new(),
            argmax_p1_plain: OnceCell::new(),
            argmax_p2: OnceCell::new(),
            screen_q8: OnceCell::new(),
            screen_xstats: OnceCell::new(),
            screen_q6: OnceCell::new(),
            screen_lstar: OnceCell::new(),
            screen_select: OnceCell::new(),
            screen_gather: OnceCell::new(),
            screen_final: OnceCell::new(),
            markov_argmax_p1: OnceCell::new(),
            markov_argmax_p2: OnceCell::new(),
            markov_top2_p1: OnceCell::new(),
            markov_top2_p2: OnceCell::new(),
            markov_sample_p1: OnceCell::new(),
            markov_sample_p2: OnceCell::new(),
            sample_gumbel_p1: OnceCell::new(),
            sample_topkp_stats: OnceCell::new(),
            sample_topkp_collect: OnceCell::new(),
            accept_len: OnceCell::new(),
        }
    }

    /// `x @ w.T` for `x` `[R, K]` and `w` `[N, K]`, bit-equal row-by-row to 1-row MLX GEMV.
    pub fn multirow_gemv(&self, w: &Array, x: &Array, widen: bool) -> Result<Array> {
        let (n_out, k) = (w.shape()[0], w.shape()[1]);
        let rows = x.shape()[0];
        let (bm, bn, sm, sn, tm, tn) = gemv_params(n_out, k);
        let per_tgp = bm * sm * tm;
        let threads = 32 * bn * bm;
        let n_tgp = n_out.div_ceil(per_tgp);
        let xin = if widen && x.dtype() != w.dtype() && w.dtype() == MlxDType::F32 {
            x.clone()
        } else if x.dtype() == w.dtype() {
            x.clone()
        } else {
            x.cast(w.dtype())?
        };
        let kernel = self.multirow.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_multirow_gemv",
                &["mat", "vec"],
                &["out"],
                MULTIROW_GEMV_SOURCE,
                "",
            )
            .expect("multirow_gemv kernel creation failed")
        });
        let out_shape = [rows, n_out];
        let mut outs = unsafe {
            kernel.call(
                &[w.clone(), xin],
                &[(&out_shape[..], w.dtype())],
                [n_tgp * threads, 1, 1],
                [threads, 1, 1],
                &[
                    ("T", TemplateArg::DType(w.dtype())),
                    ("R", TemplateArg::Int(rows as i32)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("BM", TemplateArg::Int(bm as i32)),
                    ("BN", TemplateArg::Int(bn as i32)),
                    ("SM", TemplateArg::Int(sm as i32)),
                    ("SN", TemplateArg::Int(sn as i32)),
                    ("TM", TemplateArg::Int(tm as i32)),
                    ("TN", TemplateArg::Int(tn as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// 3-way routed `multirow_gemv` for core sliding `in_proj`: `x3` has shape `[3, R, K]`
    /// (`[xq, xk, xv]`), and each output row block selects `xk` for `[c0, c1)`, `xv` for
    /// `[c1, c2)`, and `xq` otherwise, returning `[R, N]` directly (3x less compute and
    /// output bandwidth than `wide_gemv` on `[3*R, K]`, bit-equal to `multirow_gemv`).
    pub fn multirow_gemv_qkv3(
        &self,
        w: &Array,
        x3: &Array,
        c0: usize,
        c1: usize,
        c2: usize,
    ) -> Result<Array> {
        let (n_out, k) = (w.shape()[0], w.shape()[1]);
        let rows = x3.shape()[1];
        let (bm, bn, sm, sn, tm, tn) = gemv_params(n_out, k);
        debug_assert!(c0 % tm == 0 && c1 % tm == 0 && c2 % tm == 0);
        let per_tgp = bm * sm * tm;
        let threads = 32 * bn * bm;
        let n_tgp = n_out.div_ceil(per_tgp);
        let xin = if x3.dtype() == w.dtype() {
            x3.clone()
        } else {
            x3.cast(w.dtype())?
        };
        let kernel = self.multirow_qkv3.get_or_init(|| {
            let src = MULTIROW_GEMV_SOURCE
                .replace(
                    "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n",
                    "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n    const int sel = (out_row >= C0 && out_row < C1) ? 1 : ((out_row >= C1 && out_row < C2) ? 2 : 0);\n    const device T* vecp = vec + size_t(sel) * R * in_vec_size;\n",
                )
                .replace("vec[r * in_vec_size + bn + tn]", "vecp[r * in_vec_size + bn + tn]");
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_multirow_gemv_qkv3",
                &["mat", "vec"],
                &["out"],
                &src,
                "",
            )
            .expect("multirow_gemv_qkv3 kernel creation failed")
        });
        let out_shape = [rows, n_out];
        let mut outs = unsafe {
            kernel.call(
                &[w.clone(), xin],
                &[(&out_shape[..], w.dtype())],
                [n_tgp * threads, 1, 1],
                [threads, 1, 1],
                &[
                    ("T", TemplateArg::DType(w.dtype())),
                    ("R", TemplateArg::Int(rows as i32)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("C0", TemplateArg::Int(c0 as i32)),
                    ("C1", TemplateArg::Int(c1 as i32)),
                    ("C2", TemplateArg::Int(c2 as i32)),
                    ("BM", TemplateArg::Int(bm as i32)),
                    ("BN", TemplateArg::Int(bn as i32)),
                    ("SM", TemplateArg::Int(sm as i32)),
                    ("SN", TemplateArg::Int(sn as i32)),
                    ("TM", TemplateArg::Int(tm as i32)),
                    ("TN", TemplateArg::Int(tn as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// F32 router `multirow_gemv` reading from its exact BF16 weight copy `w16` with `TM=1`.
    pub fn multirow_gemv_router16(&self, w16: &Array, x: &Array) -> Result<Array> {
        let (n_out, k) = (w16.shape()[0], w16.shape()[1]);
        let rows = x.shape()[0];
        let (bm, bn, sm, sn, _, tn) = gemv_params(n_out, k);
        let tm = 1usize;
        let per_tgp = bm * sm * tm;
        let threads = 32 * bn * bm;
        let n_tgp = n_out.div_ceil(per_tgp);
        let kernel = self.multirow_w16.get_or_init(|| {
            let src = MULTIROW_GEMV_SOURCE.replace(
                "    const device T* matp = mat + size_t(out_row) * matrix_ld;\n",
                "    const device bfloat* matp = mat + size_t(out_row) * matrix_ld;\n",
            );
            MetalKernel::new(
                &self.stream,
                "et_inkling2_multirow_gemv_w16",
                &["mat", "vec"],
                &["out"],
                &src,
                "",
            )
            .expect("multirow_gemv_w16 kernel creation failed")
        });
        let out_shape = [rows, n_out];
        let mut outs = unsafe {
            kernel.call(
                &[w16.clone(), x.clone()],
                &[(&out_shape[..], MlxDType::F32)],
                [n_tgp * threads, 1, 1],
                [threads, 1, 1],
                &[
                    ("T", TemplateArg::DType(MlxDType::F32)),
                    ("R", TemplateArg::Int(rows as i32)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("BM", TemplateArg::Int(bm as i32)),
                    ("BN", TemplateArg::Int(bn as i32)),
                    ("SM", TemplateArg::Int(sm as i32)),
                    ("SN", TemplateArg::Int(sn as i32)),
                    ("TM", TemplateArg::Int(tm as i32)),
                    ("TN", TemplateArg::Int(tn as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Exact `gemv_wide` for looped-pass BF16 `in_proj` (`w: [N, K]`, `x: [V, K]`).
    pub fn wide_gemv(&self, w: &Array, x: &Array) -> Result<Array> {
        let (n, k) = (w.shape()[0], w.shape()[1]);
        let v = x.shape()[0];
        let sgs = WIDE_GEMV_SGS;
        let rps = WIDE_GEMV_RPS;
        let per_tg = sgs * rps;
        let n_tg = n.div_ceil(per_tg);
        let kernel = self.wide.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_wide_gemv",
                &["mat", "xv"],
                &["out"],
                WIDE_GEMV_SOURCE,
                "",
            )
            .expect("wide_gemv kernel creation failed")
        });
        let out_shape = [v, n];
        let mut outs = unsafe {
            kernel.call(
                &[w.clone(), x.clone()],
                &[(&out_shape[..], w.dtype())],
                [n_tg * 32 * sgs, 1, 1],
                [32 * sgs, 1, 1],
                &[
                    ("T", TemplateArg::DType(w.dtype())),
                    ("V", TemplateArg::Int(v as i32)),
                    ("K", TemplateArg::Int(k as i32)),
                    ("N", TemplateArg::Int(n as i32)),
                    ("SGS", TemplateArg::Int(sgs as i32)),
                    ("RPS", TemplateArg::Int(rps as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Permutes `[B, K, N]` BF16 weight into `[B, N/4, K/64, 32, 4]` U32 for `loopmix_down_pair_perm`.
    pub fn loopmix_perm_weight(w16: &Array) -> Result<Array> {
        let (b, k, n) = (w16.shape()[0], w16.shape()[1], w16.shape()[2]);
        let ni = k / 32;
        w16.reshape(&[b, ni / 2, 2, 8, 4, n / 4, 4])?
            .transpose(&[0, 5, 1, 3, 6, 2, 4])?
            .contiguous()?
            .reshape(&[b, n / 4, ni / 2, 32, 8])?
            .view(MlxDType::U32)
    }

    pub fn loopmix_perm_supported(w16: &Array) -> bool {
        if w16.shape().len() != 3 {
            return false;
        }
        let (k, n_cols) = (w16.shape()[1], w16.shape()[2]);
        k % 64 == 0
            && (k / 64) % LOOPMIX_PERM_U == 0
            && n_cols % 4 == 0
            && (n_cols / 4) % LOOPMIX_PERM_SGS == 0
    }

    /// Batched `x @ w16` for `[B, R, K]` F32 and `[B, K, N]` BF16.
    pub fn loopmix_gemv_t(&self, x: &Array, w16: &Array) -> Result<Array> {
        let (b, rows, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = w16.shape()[2];
        let (u, tn, sgs, sgs_total) = loopmix_launch(k, n);
        let kernel = self.loopmix_gemv_t.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_loopmix_gemv_t",
                &["mat", "vec"],
                &["out"],
                LOOPMIX_GEMV_T_SOURCE,
                "",
            )
            .expect("loopmix_gemv_t kernel creation failed")
        });
        let out_shape = [b, rows, n];
        let mut outs = unsafe {
            kernel.call(
                &[w16.clone(), x.clone()],
                &[(&out_shape[..], MlxDType::F32)],
                [sgs_total * 32, b * rows, 1],
                [32 * sgs, 1, 1],
                &[
                    ("R", TemplateArg::Int(rows as i32)),
                    ("K", TemplateArg::Int(k as i32)),
                    ("N", TemplateArg::Int(n as i32)),
                    ("U", TemplateArg::Int(u as i32)),
                    ("TN", TemplateArg::Int(tn as i32)),
                    ("SGS", TemplateArg::Int(sgs as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Fused `loopmix_down_pair` using pre-permuted `perm = loopmix_perm_weight(w16)`.
    pub fn loopmix_down_pair_perm(&self, z: &Array, w16: &Array, perm: &Array) -> Result<Array> {
        let (b2, rows, k) = (z.shape()[0], z.shape()[1], z.shape()[2]);
        let n_cols = w16.shape()[2];
        let sgs_total = n_cols / 4;
        let sgs = LOOPMIX_PERM_SGS;
        let kernel = self.loopmix_down_perm.get_or_init(|| {
            let src = loopmix_down_perm_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_loopmix_down_perm",
                &["mat", "vec"],
                &["out"],
                &src,
                "",
            )
            .expect("loopmix_down_perm kernel creation failed")
        });
        let out_shape = [b2 / 2, rows, n_cols];
        let mut outs = unsafe {
            kernel.call(
                &[perm.clone(), z.clone()],
                &[(&out_shape[..], MlxDType::F32)],
                [sgs_total * 64, (b2 / 2) * rows, 1],
                [64 * sgs, 1, 1],
                &[
                    ("R", TemplateArg::Int(rows as i32)),
                    ("K", TemplateArg::Int(k as i32)),
                    ("N", TemplateArg::Int(n_cols as i32)),
                    ("U", TemplateArg::Int(LOOPMIX_PERM_U as i32)),
                    ("TN", TemplateArg::Int(1)),
                    ("SGS", TemplateArg::Int(sgs as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Fused `loopmix_down_pair` reading unpermuted BF16 `w16`.
    pub fn loopmix_down_pair(&self, z: &Array, w16: &Array) -> Result<Array> {
        let (b2, rows, k) = (z.shape()[0], z.shape()[1], z.shape()[2]);
        let n_cols = w16.shape()[2];
        let (u, tn, sgs, sgs_total) = loopmix_launch(k, n_cols);
        let kernel = self.loopmix_down.get_or_init(|| {
            let src = loopmix_down_pair_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_loopmix_down",
                &["mat", "vec"],
                &["out"],
                &src,
                "",
            )
            .expect("loopmix_down kernel creation failed")
        });
        let out_shape = [b2 / 2, rows, n_cols];
        let mut outs = unsafe {
            kernel.call(
                &[w16.clone(), z.clone()],
                &[(&out_shape[..], MlxDType::F32)],
                [sgs_total * 64, (b2 / 2) * rows, 1],
                [64 * sgs, 1, 1],
                &[
                    ("R", TemplateArg::Int(rows as i32)),
                    ("K", TemplateArg::Int(k as i32)),
                    ("N", TemplateArg::Int(n_cols as i32)),
                    ("U", TemplateArg::Int(u as i32)),
                    ("TN", TemplateArg::Int(tn as i32)),
                    ("SGS", TemplateArg::Int(sgs as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Fused `loopmix_gates_mix`: gain/forget GEMV_T + `(1 - tanh(forget)) * x + tanh(gain) * msg`.
    pub fn loopmix_gates_mix(
        &self,
        low: &Array,
        w16: &Array,
        x: &Array,
        message: &Array,
    ) -> Result<Array> {
        let (n, rows, k) = (low.shape()[0], low.shape()[1], low.shape()[2]);
        let h = x.shape()[3];
        let (u, tn, sgs, sgs_half) = loopmix_launch(k, h);
        let kernel = self.loopmix_gates.get_or_init(|| {
            let src = loopmix_gates_mix_source();
            MetalKernel::new_strided(
                &self.stream,
                "et_inkling2_loopmix_gates",
                &["mat", "vec", "x", "msg"],
                &["out"],
                &src,
                "",
            )
            .expect("loopmix_gates kernel creation failed")
        });
        let out_shape = x.shape().to_vec();
        let mut outs = unsafe {
            kernel.call(
                &[w16.clone(), low.clone(), x.clone(), message.clone()],
                &[(&out_shape[..], MlxDType::F32)],
                [sgs_half * 64, n * rows, 1],
                [64 * sgs, 1, 1],
                &[
                    ("R", TemplateArg::Int(rows as i32)),
                    ("K", TemplateArg::Int(k as i32)),
                    ("N", TemplateArg::Int((2 * h) as i32)),
                    ("HH", TemplateArg::Int(h as i32)),
                    ("U", TemplateArg::Int(u as i32)),
                    ("TN", TemplateArg::Int(tn as i32)),
                    ("SGS", TemplateArg::Int(sgs as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Two-pass parallel first-index argmax over 2-D `vals` `[R, N]`, matching `mx.argmax`.
    /// When `ttab` and `bias` are provided (`vals` BF16), compares `ttab[bits(v)] + bias[i]`.
    pub fn argmax_rows(
        &self,
        vals: &Array,
        ttab: Option<&Array>,
        bias: Option<&Array>,
    ) -> Result<Array> {
        let (rows, n) = (vals.shape()[0], vals.shape()[1]);
        let nc = n.div_ceil(ARGMAX_CH);
        let (p1, inputs) = if let (Some(tt), Some(bi)) = (ttab, bias) {
            let k = self.argmax_p1_table.get_or_init(|| {
                let src = argmax_p1_source("ttab[as_type<ushort>(vals[r * N + i])] + bias[i]");
                MetalKernel::new(
                    &self.stream,
                    "et_inkling2_argmax_p1_table",
                    &["vals", "ttab", "bias"],
                    &["pv", "pi"],
                    &src,
                    ARGMAX_BETTER,
                )
                .expect("argmax p1_table kernel creation failed")
            });
            (k, vec![vals.clone(), tt.clone(), bi.clone()])
        } else {
            let k = self.argmax_p1_plain.get_or_init(|| {
                let src = argmax_p1_source("static_cast<float>(vals[r * N + i])");
                MetalKernel::new(
                    &self.stream,
                    "et_inkling2_argmax_p1_plain",
                    &["vals"],
                    &["pv", "pi"],
                    &src,
                    ARGMAX_BETTER,
                )
                .expect("argmax p1_plain kernel creation failed")
            });
            (k, vec![vals.clone()])
        };
        let p_shape = [rows, nc];
        let mut p1_outs = unsafe {
            p1.call(
                &inputs,
                &[(&p_shape[..], MlxDType::F32), (&p_shape[..], MlxDType::U32)],
                [nc * ARGMAX_TG, rows, 1],
                [ARGMAX_TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("CH", TemplateArg::Int(ARGMAX_CH as i32)),
                    ("TG", TemplateArg::Int(ARGMAX_TG as i32)),
                ],
            )?
        };
        let pi = p1_outs.pop().unwrap();
        let pv = p1_outs.pop().unwrap();

        let p2 = self.argmax_p2.get_or_init(|| {
            let src = argmax_p2_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_argmax_p2",
                &["pv", "pi"],
                &["out"],
                &src,
                ARGMAX_BETTER,
            )
            .expect("argmax p2 kernel creation failed")
        });
        let out_shape = [rows];
        let mut outs = unsafe {
            p2.call(
                &[pv, pi],
                &[(&out_shape[..], MlxDType::U32)],
                [ARGMAX_TG, rows, 1],
                [ARGMAX_TG, 1, 1],
                &[
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("TG", TemplateArg::Int(ARGMAX_TG as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Fused draft Markov epilogue: computes
    /// `z[i] = softcap(float(base[i]) + float(delta[i]) + float(fbias[i])) + vb[i]`
    /// in a single DRAM read pass with zero logit materialization, returning a
    /// `[2]` U32 array `[argmax_id, f32_bits(top1_prob)]`.

    /// Fused draft Markov top-2 epilogue: single DRAM pass returning `[4]` U32:
    /// `[top1_id, f32_bits(top1_prob), top2_id, f32_bits(top2_prob)]`.
    pub fn markov_top2_prob(
        &self,
        base: &Array,
        delta: &Array,
        fbias: &Array,
        vb: Option<&Array>,
        softcap: f32,
    ) -> Result<Array> {
        const TG: usize = 256;
        const CH: usize = 2048;
        let n = base.numel();
        let nc = n.div_ceil(CH);
        let has_vb = vb.is_some();
        let cap_arr = Array::from_f32(&self.stream, &[1], &[softcap])?;
        let vb_in = vb.cloned().unwrap_or_else(|| cap_arr.clone());

        let p1 = self.markov_top2_p1.get_or_init(|| {
            const SRC: &str = r#"
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint start = tg * CH;
    const float cap = cap_arr[0];
    const bool use_cap = cap > 0.0f;

    float zs[8];
    float b1v = -INFINITY, b2v = -INFINITY;
    uint b1i = 0xFFFFFFFFu, b2i = 0xFFFFFFFFu;
    for (uint t = 0; t < 8; ++t) {
      const uint idx = start + tid + t * TG;
      if (idx < N) {
        float v = static_cast<float>(base[idx]) + static_cast<float>(delta[idx]) + static_cast<float>(fbias[idx]);
        if (use_cap) {
          v = cap * metal::precise::tanh(v / cap);
        }
        if (HAS_VB) {
          v += static_cast<float>(vb[idx]);
        }
        zs[t] = v;
        if (v > b1v || (v == b1v && idx < b1i)) {
          b2v = b1v; b2i = b1i;
          b1v = v; b1i = idx;
        } else if (v > b2v || (v == b2v && idx < b2i)) {
          b2v = v; b2i = idx;
        }
      } else {
        zs[t] = -INFINITY;
      }
    }

    threadgroup float tg_v1[8], tg_v2[8], tg_m[1], tg_s[8];
    threadgroup uint tg_i1[8], tg_i2[8];

    // Simdgroup top-1 then top-2
    float sm1 = simd_max(b1v);
    uint si1 = simd_min((b1v == sm1) ? b1i : 0xFFFFFFFFu);
    float cand2v = (b1i == si1) ? b2v : b1v;
    uint cand2i = (b1i == si1) ? b2i : b1i;
    float sm2 = simd_max(cand2v);
    uint si2 = simd_min((cand2v == sm2) ? cand2i : 0xFFFFFFFFu);
    if (lane == 0) {
      tg_v1[sg] = sm1; tg_i1[sg] = si1;
      tg_v2[sg] = sm2; tg_i2[sg] = si2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
      float v1 = (lane < 8) ? tg_v1[lane] : -INFINITY;
      uint i1 = (lane < 8) ? tg_i1[lane] : 0xFFFFFFFFu;
      float v2 = (lane < 8) ? tg_v2[lane] : -INFINITY;
      uint i2 = (lane < 8) ? tg_i2[lane] : 0xFFFFFFFFu;
      float gm1 = simd_max(v1);
      uint gi1 = simd_min((v1 == gm1) ? i1 : 0xFFFFFFFFu);
      float c2v = (i1 == gi1) ? v2 : v1;
      uint c2i = (i1 == gi1) ? i2 : i1;
      float gm2 = simd_max(c2v);
      uint gi2 = simd_min((c2v == gm2) ? c2i : 0xFFFFFFFFu);
      if (lane == 0) {
        tg_m[0] = gm1;
        chunks[tg * 5u + 0u] = as_type<uint>(gm1);
        chunks[tg * 5u + 1u] = gi1;
        chunks[tg * 5u + 2u] = as_type<uint>(gm2);
        chunks[tg * 5u + 3u] = gi2;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = tg_m[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint t = 0; t < 8; ++t) {
        const uint idx = start + tid + t * TG;
        if (idx < N && metal::isfinite(zs[t])) {
          ls += metal::fast::exp(zs[t] - gm);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_s[lane] : 0.0f;
      float gs = simd_sum(s);
      if (lane == 0) {
        chunks[tg * 5u + 4u] = as_type<uint>(gs);
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_markov_top2_p1",
                &["base", "delta", "fbias", "vb", "cap_arr"],
                &["chunks"],
                SRC,
                "",
            )
            .expect("markov_top2_p1 kernel creation failed")
        });

        let chunks_shape = [nc * 5];
        let chunks = unsafe {
            p1.call(
                &[base.clone(), delta.clone(), fbias.clone(), vb_in, cap_arr],
                &[(&chunks_shape[..], MlxDType::U32)],
                [nc * TG, 1, 1],
                [TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("CH", TemplateArg::Int(CH as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                    ("HAS_VB", TemplateArg::Bool(has_vb)),
                ],
            )?
        }
        .remove(0);

        let p2 = self.markov_top2_p2.get_or_init(|| {
            const SRC: &str = r#"
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    float b1v = -INFINITY, b2v = -INFINITY;
    uint b1i = 0xFFFFFFFFu, b2i = 0xFFFFFFFFu;
    for (uint c = tid; c < NC; c += TG) {
      float v1 = as_type<float>(chunks[c * 5u + 0u]);
      uint i1 = chunks[c * 5u + 1u];
      float v2 = as_type<float>(chunks[c * 5u + 2u]);
      uint i2 = chunks[c * 5u + 3u];
      if (v1 > b1v || (v1 == b1v && i1 < b1i)) {
        b2v = b1v; b2i = b1i;
        b1v = v1; b1i = i1;
      } else if (v1 > b2v || (v1 == b2v && i1 < b2i)) {
        b2v = v1; b2i = i1;
      }
      if (i2 != 0xFFFFFFFFu && i2 != b1i && (v2 > b2v || (v2 == b2v && i2 < b2i))) {
        b2v = v2; b2i = i2;
      }
    }

    threadgroup float tg_v1[8], tg_v2[8], tg_m1[1], tg_m2[1], tg_s[8];
    threadgroup uint tg_i1[8], tg_i2[8], tg_bi1[1], tg_bi2[1];

    float sm1 = simd_max(b1v);
    uint si1 = simd_min((b1v == sm1) ? b1i : 0xFFFFFFFFu);
    float c2v = (b1i == si1) ? b2v : b1v;
    uint c2i = (b1i == si1) ? b2i : b1i;
    float sm2 = simd_max(c2v);
    uint si2 = simd_min((c2v == sm2) ? c2i : 0xFFFFFFFFu);
    if (lane == 0) {
      tg_v1[sg] = sm1; tg_i1[sg] = si1;
      tg_v2[sg] = sm2; tg_i2[sg] = si2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
      float v1 = (lane < 8) ? tg_v1[lane] : -INFINITY;
      uint i1 = (lane < 8) ? tg_i1[lane] : 0xFFFFFFFFu;
      float v2 = (lane < 8) ? tg_v2[lane] : -INFINITY;
      uint i2 = (lane < 8) ? tg_i2[lane] : 0xFFFFFFFFu;
      float gm1 = simd_max(v1);
      uint gi1 = simd_min((v1 == gm1) ? i1 : 0xFFFFFFFFu);
      float k2v = (i1 == gi1) ? v2 : v1;
      uint k2i = (i1 == gi1) ? i2 : i1;
      float gm2 = simd_max(k2v);
      uint gi2 = simd_min((k2v == gm2) ? k2i : 0xFFFFFFFFu);
      if (lane == 0) {
        tg_m1[0] = gm1; tg_bi1[0] = gi1;
        tg_m2[0] = gm2; tg_bi2[0] = gi2;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = tg_m1[0];
    float ls = 0.0f;
    for (uint c = tid; c < NC; c += TG) {
      float cm = as_type<float>(chunks[c * 5u + 0u]);
      float cs = as_type<float>(chunks[c * 5u + 4u]);
      if (metal::isfinite(cm) && cs > 0.0f) {
        ls += cs * metal::fast::exp(cm - gm);
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_s[lane] : 0.0f;
      float gs = simd_sum(s);
      if (lane == 0) {
        float p1 = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        float p2 = (gs > 0.0f && metal::isfinite(tg_m2[0])) ? (metal::fast::exp(tg_m2[0] - gm) / gs) : 0.0f;
        out[0] = tg_bi1[0];
        out[1] = as_type<uint>(p1);
        out[2] = tg_bi2[0];
        out[3] = as_type<uint>(p2);
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_markov_top2_p2",
                &["chunks"],
                &["out"],
                SRC,
                "",
            )
            .expect("markov_top2_p2 kernel creation failed")
        });

        let out_shape = [4];
        let mut outs = unsafe {
            p2.call(
                &[chunks],
                &[(&out_shape[..], MlxDType::U32)],
                [TG, 1, 1],
                [TG, 1, 1],
                &[
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    pub fn markov_argmax_prob(
        &self,
        base: &Array,
        delta: &Array,
        fbias: &Array,
        vb: Option<&Array>,
        softcap: f32,
    ) -> Result<Array> {
        const TG: usize = 256;
        const CH: usize = 2048;
        let n = base.numel();
        let nc = n.div_ceil(CH);
        let has_vb = vb.is_some();
        let cap_arr = Array::from_f32(&self.stream, &[1], &[softcap])?;
        let vb_in = vb.cloned().unwrap_or_else(|| cap_arr.clone());

        let p1 = self.markov_argmax_p1.get_or_init(|| {
            const SRC: &str = r#"
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint start = tg * CH;
    const float cap = cap_arr[0];
    const bool use_cap = cap > 0.0f;

    float zs[8];
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint t = 0; t < 8; ++t) {
      const uint idx = start + tid + t * TG;
      if (idx < N) {
        float v = static_cast<float>(base[idx]) + static_cast<float>(delta[idx]) + static_cast<float>(fbias[idx]);
        if (use_cap) {
          v = cap * metal::precise::tanh(v / cap);
        }
        if (HAS_VB) {
          v += static_cast<float>(vb[idx]);
        }
        zs[t] = v;
        if (v > bv || (v == bv && idx < bi)) {
          bv = v;
          bi = idx;
        }
      } else {
        zs[t] = -INFINITY;
      }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup float tg_m[1];
    threadgroup float tg_s[8];

    float sm = simd_max(bv);
    uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
    if (lane == 0) {
      tg_v[sg] = sm;
      tg_i[sg] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? tg_v[lane] : -INFINITY;
      uint i = (lane < 8) ? tg_i[lane] : 0xFFFFFFFFu;
      float gm = simd_max(v);
      uint gi = simd_min((v == gm) ? i : 0xFFFFFFFFu);
      if (lane == 0) {
        tg_m[0] = gm;
        chunks[tg * 3u + 0u] = as_type<uint>(gm);
        chunks[tg * 3u + 1u] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = tg_m[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint t = 0; t < 8; ++t) {
        const uint idx = start + tid + t * TG;
        if (idx < N && metal::isfinite(zs[t])) {
          ls += metal::fast::exp(zs[t] - gm);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_s[lane] : 0.0f;
      float gs = simd_sum(s);
      if (lane == 0) {
        chunks[tg * 3u + 2u] = as_type<uint>(gs);
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_markov_argmax_p1",
                &["base", "delta", "fbias", "vb", "cap_arr"],
                &["chunks"],
                SRC,
                "",
            )
            .expect("markov_argmax_p1 kernel creation failed")
        });

        let chunks_shape = [nc * 3];
        let chunks = unsafe {
            p1.call(
                &[
                    base.clone(),
                    delta.clone(),
                    fbias.clone(),
                    vb_in,
                    cap_arr,
                ],
                &[(&chunks_shape[..], MlxDType::U32)],
                [nc * TG, 1, 1],
                [TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("CH", TemplateArg::Int(CH as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                    ("HAS_VB", TemplateArg::Bool(has_vb)),
                ],
            )?
        }
        .remove(0);

        let p2 = self.markov_argmax_p2.get_or_init(|| {
            const SRC: &str = r#"
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint c = tid; c < NC; c += TG) {
      float v = as_type<float>(chunks[c * 3u + 0u]);
      uint i = chunks[c * 3u + 1u];
      if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
      }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup float tg_m[1];
    threadgroup uint tg_bi[1];
    threadgroup float tg_s[8];

    float sm = simd_max(bv);
    uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
    if (lane == 0) {
      tg_v[sg] = sm;
      tg_i[sg] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? tg_v[lane] : -INFINITY;
      uint i = (lane < 8) ? tg_i[lane] : 0xFFFFFFFFu;
      float gm = simd_max(v);
      uint gi = simd_min((v == gm) ? i : 0xFFFFFFFFu);
      if (lane == 0) {
        tg_m[0] = gm;
        tg_bi[0] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gm = tg_m[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint c = tid; c < NC; c += TG) {
        float cv = as_type<float>(chunks[c * 3u + 0u]);
        float cs = as_type<float>(chunks[c * 3u + 2u]);
        if (metal::isfinite(cv)) {
          ls += cs * metal::fast::exp(cv - gm);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_s[lane] : 0.0f;
      float gs = simd_sum(s);
      if (lane == 0) {
        out[0] = tg_bi[0];
        out[1] = as_type<uint>(gs > 0.0f ? (1.0f / gs) : 0.0f);
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_markov_argmax_p2",
                &["chunks"],
                &["out"],
                SRC,
                "",
            )
            .expect("markov_argmax_p2 kernel creation failed")
        });

        let out_shape = [2usize];
        let mut outs = unsafe {
            p2.call(
                std::slice::from_ref(&chunks),
                &[(&out_shape[..], MlxDType::U32)],
                [TG, 1, 1],
                [TG, 1, 1],
                &[
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Gumbel-Max coupled draft Markov epilogue: draws the deterministic
    /// Gumbel-perturbed argmax `argmax_i (z[i] * inv_temp + et_gumbel(seed, pos[0], i))`
    /// in one DRAM pass over vocab and returns `[2]` U32 `[tok_id, f32_bits(prob_of_tok)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_argmax_prob_sampled(
        &self,
        base: &Array,
        delta: &Array,
        fbias: &Array,
        vb: Option<&Array>,
        softcap: f32,
        pos_arr: &Array,
        seed: u64,
        inv_temp: f32,
    ) -> Result<Array> {
        const TG: usize = 256;
        const CH: usize = 2048;
        let n = base.numel();
        let nc = n.div_ceil(CH);
        let has_vb = vb.is_some();
        let params_f = Array::from_f32(&self.stream, &[2], &[softcap, inv_temp])?;
        let seed_u = Array::from_u32(
            &self.stream,
            &[2],
            &[seed as u32, (seed >> 32) as u32],
        )?;
        let vb_in = vb.cloned().unwrap_or_else(|| params_f.clone());
        let pos_u32 = if pos_arr.dtype() == MlxDType::U32 {
            pos_arr.clone()
        } else {
            pos_arr.cast(MlxDType::U32)?
        };

        let p1 = self.markov_sample_p1.get_or_init(|| {
            const SRC: &str = r#"
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint start = tg * CH;
    const float cap = params_f[0];
    const float inv_t = params_f[1];
    const bool use_cap = cap > 0.0f;
    const uint seed_lo = seed_u[0];
    const uint seed_hi = seed_u[1];
    const uint pos = pos_u[0];

    float zs[8];
    float bs = -INFINITY;
    float bz = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float max_z = -INFINITY;
    for (uint t = 0; t < 8; ++t) {
      const uint idx = start + tid + t * TG;
      if (idx < N) {
        float v = static_cast<float>(base[idx]) + static_cast<float>(delta[idx]) + static_cast<float>(fbias[idx]);
        if (use_cap) {
          v = cap * metal::precise::tanh(v / cap);
        }
        if (HAS_VB) {
          v += static_cast<float>(vb[idx]);
        }
        zs[t] = v;
        if (metal::isfinite(v)) {
          max_z = metal::max(max_z, v);
          const float sc = v * inv_t + et_gumbel(seed_lo, seed_hi, pos, idx);
          if (sc > bs || (sc == bs && idx < bi)) {
            bs = sc;
            bz = v;
            bi = idx;
          }
        }
      } else {
        zs[t] = -INFINITY;
      }
    }

    threadgroup float tg_bs[8];
    threadgroup float tg_bz[8];
    threadgroup uint tg_bi[8];
    threadgroup float tg_mz[8];
    threadgroup float tg_gmz[1];
    threadgroup float tg_sum[8];

    float sms = simd_max(bs);
    uint smi = simd_min((bs == sms) ? bi : 0xFFFFFFFFu);
    float smz = simd_max((bi == smi && bs == sms) ? bz : -INFINITY);
    float sm_maxz = simd_max(max_z);
    if (lane == 0) {
      tg_bs[sg] = sms;
      tg_bz[sg] = smz;
      tg_bi[sg] = smi;
      tg_mz[sg] = sm_maxz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_bs[lane] : -INFINITY;
      uint i = (lane < 8) ? tg_bi[lane] : 0xFFFFFFFFu;
      float z = (lane < 8) ? tg_bz[lane] : -INFINITY;
      float mz = (lane < 8) ? tg_mz[lane] : -INFINITY;
      float gs = simd_max(s);
      uint gi = simd_min((s == gs) ? i : 0xFFFFFFFFu);
      float gz = simd_max((i == gi && s == gs) ? z : -INFINITY);
      float gmz = simd_max(mz);
      if (lane == 0) {
        tg_gmz[0] = gmz;
        chunks[tg * 5u + 0u] = as_type<uint>(gs);
        chunks[tg * 5u + 1u] = gi;
        chunks[tg * 5u + 2u] = as_type<uint>(gz);
        chunks[tg * 5u + 3u] = as_type<uint>(gmz);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmz = tg_gmz[0];
    float ls = 0.0f;
    if (metal::isfinite(gmz)) {
      for (uint t = 0; t < 8; ++t) {
        const uint idx = start + tid + t * TG;
        if (idx < N && metal::isfinite(zs[t])) {
          ls += metal::fast::exp((zs[t] - gmz) * inv_t);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_sum[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_sum[lane] : 0.0f;
      float tot = simd_sum(s);
      if (lane == 0) {
        chunks[tg * 5u + 4u] = as_type<uint>(tot);
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_markov_sample_p1",
                &["base", "delta", "fbias", "vb", "params_f", "seed_u", "pos_u"],
                &["chunks"],
                SRC,
                GUMBEL_HEADER,
            )
            .expect("markov_sample_p1 kernel creation failed")
        });

        let chunks_shape = [nc * 5];
        let chunks = unsafe {
            p1.call(
                &[
                    base.clone(),
                    delta.clone(),
                    fbias.clone(),
                    vb_in,
                    params_f.clone(),
                    seed_u,
                    pos_u32,
                ],
                &[(&chunks_shape[..], MlxDType::U32)],
                [nc * TG, 1, 1],
                [TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("CH", TemplateArg::Int(CH as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                    ("HAS_VB", TemplateArg::Bool(has_vb)),
                ],
            )?
        }
        .remove(0);

        let p2 = self.markov_sample_p2.get_or_init(|| {
            const SRC: &str = r#"
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float inv_t = params_f[1];

    float bs = -INFINITY;
    float bz = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float max_z = -INFINITY;
    for (uint c = tid; c < NC; c += TG) {
      float s = as_type<float>(chunks[c * 5u + 0u]);
      uint i = chunks[c * 5u + 1u];
      float z = as_type<float>(chunks[c * 5u + 2u]);
      float mz = as_type<float>(chunks[c * 5u + 3u]);
      if (metal::isfinite(mz)) {
        max_z = metal::max(max_z, mz);
      }
      if (s > bs || (s == bs && i < bi)) {
        bs = s;
        bz = z;
        bi = i;
      }
    }

    threadgroup float tg_bs[8];
    threadgroup float tg_bz[8];
    threadgroup uint tg_bi[8];
    threadgroup float tg_mz[8];
    threadgroup float tg_gmz[1];
    threadgroup float tg_gbz[1];
    threadgroup uint tg_gbi[1];
    threadgroup float tg_sum[8];

    float sms = simd_max(bs);
    uint smi = simd_min((bs == sms) ? bi : 0xFFFFFFFFu);
    float smz = simd_max((bi == smi && bs == sms) ? bz : -INFINITY);
    float sm_maxz = simd_max(max_z);
    if (lane == 0) {
      tg_bs[sg] = sms;
      tg_bz[sg] = smz;
      tg_bi[sg] = smi;
      tg_mz[sg] = sm_maxz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_bs[lane] : -INFINITY;
      uint i = (lane < 8) ? tg_bi[lane] : 0xFFFFFFFFu;
      float z = (lane < 8) ? tg_bz[lane] : -INFINITY;
      float mz = (lane < 8) ? tg_mz[lane] : -INFINITY;
      float gs = simd_max(s);
      uint gi = simd_min((s == gs) ? i : 0xFFFFFFFFu);
      float gz = simd_max((i == gi && s == gs) ? z : -INFINITY);
      float gmz = simd_max(mz);
      if (lane == 0) {
        tg_gmz[0] = gmz;
        tg_gbz[0] = gz;
        tg_gbi[0] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmz = tg_gmz[0];
    float ls = 0.0f;
    if (metal::isfinite(gmz)) {
      for (uint c = tid; c < NC; c += TG) {
        float mz = as_type<float>(chunks[c * 5u + 3u]);
        float cs = as_type<float>(chunks[c * 5u + 4u]);
        if (metal::isfinite(mz)) {
          ls += cs * metal::fast::exp((mz - gmz) * inv_t);
        }
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) {
      tg_sum[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float s = (lane < 8) ? tg_sum[lane] : 0.0f;
      float tot = simd_sum(s);
      if (lane == 0) {
        float p = (tot > 0.0f && metal::isfinite(tg_gbz[0]) && metal::isfinite(gmz))
            ? (metal::fast::exp((tg_gbz[0] - gmz) * inv_t) / tot)
            : 0.0f;
        out[0] = tg_gbi[0];
        out[1] = as_type<uint>(p);
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_markov_sample_p2",
                &["chunks", "params_f"],
                &["out"],
                SRC,
                "",
            )
            .expect("markov_sample_p2 kernel creation failed")
        });

        let out_shape = [2usize];
        let mut outs = unsafe {
            p2.call(
                &[chunks, params_f],
                &[(&out_shape[..], MlxDType::U32)],
                [TG, 1, 1],
                [TG, 1, 1],
                &[
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Exact pure-temperature GPU Gumbel-Max sampling for `[R, V]` F32 logits:
    /// row `r` draws `argmax_v (logits[r, v] * inv_temp + et_gumbel(seed, base_pos + r, v))`,
    /// returning `[R]` I32 lazily on GPU (chains cleanly behind verify with zero host sync).
    pub fn sample_gumbel_gpu(
        &self,
        logits: &Array,
        seed: u64,
        base_pos: u32,
        inv_temp: f32,
    ) -> Result<Array> {
        let rows = logits.shape()[0];
        let n = logits.shape()[1];
        let nc = n.div_ceil(ARGMAX_CH);
        let l32 = if logits.dtype() == MlxDType::F32 {
            logits.contiguous()?
        } else {
            logits.cast(MlxDType::F32)?.contiguous()?
        };
        let meta_u = Array::from_u32(
            &self.stream,
            &[3],
            &[seed as u32, (seed >> 32) as u32, base_pos],
        )?;
        let inv_t_arr = Array::from_f32(&self.stream, &[1], &[inv_temp])?;

        let p1 = self.sample_gumbel_p1.get_or_init(|| {
            let src = argmax_p1_source(
                "({ const float _z = x[r * N + i]; metal::isfinite(_z) ? (_z * inv_t[0] + et_gumbel(meta_u[0], meta_u[1], meta_u[2] + r, i)) : -INFINITY; })",
            );
            let hdr = format!("{ARGMAX_BETTER}\n{GUMBEL_HEADER}");
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_sample_gumbel_p1",
                &["x", "meta_u", "inv_t"],
                &["pv", "pi"],
                &src,
                &hdr,
            )
            .expect("sample_gumbel_p1 kernel creation failed")
        });
        let p_shape = [rows, nc];
        let mut p1_outs = unsafe {
            p1.call(
                &[l32, meta_u, inv_t_arr],
                &[
                    (&p_shape[..], MlxDType::F32),
                    (&p_shape[..], MlxDType::U32),
                ],
                [nc * ARGMAX_TG, rows, 1],
                [ARGMAX_TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("CH", TemplateArg::Int(ARGMAX_CH as i32)),
                    ("TG", TemplateArg::Int(ARGMAX_TG as i32)),
                ],
            )?
        };
        let pi = p1_outs.pop().unwrap();
        let pv = p1_outs.pop().unwrap();

        let p2 = self.argmax_p2.get_or_init(|| {
            let src = argmax_p2_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_argmax_p2",
                &["pv", "pi"],
                &["out"],
                &src,
                ARGMAX_BETTER,
            )
            .expect("argmax_p2 kernel creation failed")
        });
        let out_shape = [rows];
        let out = unsafe {
            p2.call(
                &[pv, pi],
                &[(&out_shape[..], MlxDType::U32)],
                [ARGMAX_TG, rows, 1],
                [ARGMAX_TG, 1, 1],
                &[
                    ("NC", TemplateArg::Int(nc as i32)),
                    ("TG", TemplateArg::Int(ARGMAX_TG as i32)),
                ],
            )?
        }
        .remove(0);
        out.cast(MlxDType::I32)
    }

    /// Exact multi-row Gumbel-Max sampling with arbitrary `temperature`, `top_k`, and `top_p`.
    /// Uses GPU sparse nucleus compaction to pull only tokens within `14 * temperature` of
    /// each row's max, then applies exact `top_k`/`top_p` filtering and deterministic
    /// `gumbel_noise_f32(seed, base_pos + r, token)`, with full-row fallback for ultra-flat rows.
    pub fn sample_gumbel_rows(
        &self,
        logits: &Array,
        seed: u64,
        base_pos: u32,
        temperature: f32,
        top_k: Option<usize>,
        top_p: f32,
    ) -> Result<Vec<i32>> {
        let rows = logits.shape()[0];
        let n = logits.shape()[1];
        let inv_temp = 1.0 / temperature;
        if top_k.is_none() && top_p >= 1.0 {
            return self
                .sample_gumbel_gpu(logits, seed, base_pos, inv_temp)?
                .to_i32_vec();
        }
        const CAP: usize = 512;
        const TG: usize = 256;
        let l32 = if logits.dtype() == MlxDType::F32 {
            logits.contiguous()?
        } else {
            logits.cast(MlxDType::F32)?.contiguous()?
        };
        let inv_t_arr = Array::from_f32(&self.stream, &[2], &[inv_temp, 14.0 * temperature])?;

        let k_stats = self.sample_topkp_stats.get_or_init(|| {
            const SRC: &str = r#"
    const uint r = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float inv_t = params_f[0];
    const device float* rowp = x + size_t(r) * N;

    float lm = -INFINITY;
    for (uint i = tid; i < N; i += TG) {
      float v = rowp[i];
      if (metal::isfinite(v)) lm = metal::max(lm, v);
    }
    threadgroup float tg_m[8];
    threadgroup float tg_gm[1];
    threadgroup float tg_s[8];
    float sm = simd_max(lm);
    if (lane == 0) tg_m[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float m = simd_max((lane < 8) ? tg_m[lane] : -INFINITY);
      if (lane == 0) tg_gm[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gm = tg_gm[0];
    float ls = 0.0f;
    if (metal::isfinite(gm)) {
      for (uint i = tid; i < N; i += TG) {
        float v = rowp[i];
        if (metal::isfinite(v)) ls += metal::fast::exp((v - gm) * inv_t);
      }
    }
    float ss = simd_sum(ls);
    if (lane == 0) tg_s[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float tot = simd_sum((lane < 8) ? tg_s[lane] : 0.0f);
      if (lane == 0) {
        stats[r * 2u + 0u] = gm;
        stats[r * 2u + 1u] = tot;
      }
    }
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_sample_topkp_stats",
                &["x", "params_f"],
                &["stats"],
                SRC,
                "",
            )
            .expect("sample_topkp_stats kernel creation failed")
        });
        let stats_shape = [rows * 2];
        let stats = unsafe {
            k_stats.call(
                &[l32.clone(), inv_t_arr.clone()],
                &[(&stats_shape[..], MlxDType::F32)],
                [TG, rows, 1],
                [TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("TG", TemplateArg::Int(TG as i32)),
                ],
            )?
        }
        .remove(0);

        let k_col = self.sample_topkp_collect.get_or_init(|| {
            const SRC: &str = r#"
    const uint i = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (i >= N) return;
    const float gm = stats[r * 2u + 0u];
    const float v = x[size_t(r) * N + i];
    if (metal::isfinite(gm) && metal::isfinite(v) && v >= gm - params_f[1]) {
      uint slot = atomic_fetch_add_explicit(&counts[r], 1u, memory_order_relaxed);
      if (slot < CAP) {
        atomic_store_explicit(&c_ids[r * CAP + slot], i, memory_order_relaxed);
        atomic_store_explicit(&c_vals[r * CAP + slot], as_type<uint>(v), memory_order_relaxed);
      }
    }
"#;
            MetalKernel::new_with_options(
                &self.stream,
                "apx_inkling2_sample_topkp_collect",
                &["x", "stats", "params_f"],
                &["counts", "c_ids", "c_vals"],
                SRC,
                "",
                true,
                true,
            )
            .expect("sample_topkp_collect kernel creation failed")
        });
        let counts_shape = [rows];
        let c_shape = [rows, CAP];
        let mut col_outs = unsafe {
            k_col.call_with_init(
                &[l32.clone(), stats.clone(), inv_t_arr],
                &[
                    (&counts_shape[..], MlxDType::U32),
                    (&c_shape[..], MlxDType::U32),
                    (&c_shape[..], MlxDType::U32),
                ],
                [n.div_ceil(TG) * TG, rows, 1],
                [TG, 1, 1],
                &[
                    ("N", TemplateArg::Int(n as i32)),
                    ("CAP", TemplateArg::Int(CAP as i32)),
                ],
                Some(0.0),
            )?
        };
        let c_vals_arr = col_outs.pop().unwrap();
        let c_ids_arr = col_outs.pop().unwrap();
        let counts_arr = col_outs.pop().unwrap();

        let stats_host = stats.to_f32_vec()?;
        let counts_host = counts_arr.to_u32_vec()?;
        let ids_host = c_ids_arr.to_u32_vec()?;
        let vals_host = c_vals_arr.to_u32_vec()?;

        let mut out = Vec::with_capacity(rows);
        let mut full_host: Option<Vec<f32>> = None;
        for r in 0..rows {
            let gm = stats_host[r * 2];
            let tot = stats_host[r * 2 + 1];
            let cnt = counts_host[r] as usize;
            let pos = base_pos + r as u32;
            let used_sparse = cnt > 0 && cnt <= CAP;
            let mut cands: Vec<(u32, f32)> = if used_sparse {
                (0..cnt)
                    .map(|j| (ids_host[r * CAP + j], f32::from_bits(vals_host[r * CAP + j])))
                    .collect()
            } else {
                if full_host.is_none() {
                    full_host = Some(l32.to_f32_vec()?);
                }
                let row_slice = &full_host.as_ref().unwrap()[r * n..(r + 1) * n];
                row_slice
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v.is_finite())
                    .map(|(idx, &v)| (idx as u32, v))
                    .collect()
            };
            if cands.is_empty() {
                out.push(0);
                continue;
            }
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if let Some(k) = top_k {
                if cands.len() > k {
                    cands.truncate(k);
                }
            }
            if top_p < 1.0 && tot > 0.0 {
                let mut cum = 0.0f32;
                let mut keep = 1usize;
                for (i, &(_, z)) in cands.iter().enumerate() {
                    cum += ((z - gm) * inv_temp).exp() / tot;
                    keep = i + 1;
                    if cum >= top_p {
                        break;
                    }
                }
                if used_sparse && cum < top_p && top_k.is_none_or(|k| cands.len() < k) {
                    if full_host.is_none() {
                        full_host = Some(l32.to_f32_vec()?);
                    }
                    let row_slice = &full_host.as_ref().unwrap()[r * n..(r + 1) * n];
                    cands = row_slice
                        .iter()
                        .enumerate()
                        .filter(|(_, &v)| v.is_finite())
                        .map(|(idx, &v)| (idx as u32, v))
                        .collect();
                    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    if let Some(k) = top_k {
                        if cands.len() > k {
                            cands.truncate(k);
                        }
                    }
                    cum = 0.0;
                    keep = 1;
                    for (i, &(_, z)) in cands.iter().enumerate() {
                        cum += ((z - gm) * inv_temp).exp() / tot;
                        keep = i + 1;
                        if cum >= top_p {
                            break;
                        }
                    }
                }
                cands.truncate(keep);
            }
            let mut best_sc = f32::NEG_INFINITY;
            let mut best_tok = cands[0].0;
            for &(tok, z) in &cands {
                let sc = z * inv_temp + gumbel_noise_f32(seed, pos, tok);
                if sc > best_sc || (sc == best_sc && tok < best_tok) {
                    best_sc = sc;
                    best_tok = tok;
                }
            }
            out.push(best_tok as i32);
        }
        Ok(out)
    }

    /// Tiny GPU-side acceptance prefix length: counts longest prefix `a in 0..=K`
    /// where `target[i] == props[i]`, returning `[1]` I32 so the next draft cycle
    /// can chain directly behind verify without a host round-trip.
    pub fn accept_len(&self, target: &Array, props: &Array, k: usize) -> Result<Array> {
        let kernel = self.accept_len.get_or_init(|| {
            const SRC: &str = r#"
    uint a = 0;
    while (a < K && target[a] == props[a]) {
      a += 1u;
    }
    out[0] = int(a);
"#;
            MetalKernel::new(
                &self.stream,
                "apx_inkling2_accept_len",
                &["target", "props"],
                &["out"],
                SRC,
                "",
            )
            .expect("accept_len kernel creation failed")
        });
        let out_shape = [1usize];
        let mut outs = unsafe {
            kernel.call(
                &[target.clone(), props.clone()],
                &[(&out_shape[..], MlxDType::I32)],
                [1, 1, 1],
                [1, 1, 1],
                &[("K", TemplateArg::Int(k as i32))],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Certified q6/q8 g64 LM-head screen argmax for BF16 `w` `[V, H]` and `x` `[R, H]`.
    /// Returns `[R]` I32 token IDs, or `-1` everywhere if the certificate fails.
    pub fn screen_argmax(&self, w: &Array, x: &Array, screen: &VerifyHeadScreen) -> Result<Array> {
        let (n_out, k) = (w.shape()[0], w.shape()[1]);
        let rows = x.shape()[0];
        let xw = if x.dtype() == w.dtype() {
            x.clone()
        } else {
            x.cast(w.dtype())?
        };
        let tm = if rows > 4 { 1 } else { SCREEN_TM };
        let per_tg = tm * SCREEN_BM;
        let ntg = n_out.div_ceil(per_tg);
        let screen_cap = if screen.bits == 6 {
            SCREEN_CAP_Q6
        } else {
            SCREEN_CAP_Q8
        };

        let upper_shape = [rows, n_out];
        let tgmax_shape = [rows, ntg];
        let mut q8_outs = if screen.bits == 6 {
            let n_groups = k / screen.group_size;
            let k_xs = self.screen_xstats.get_or_init(|| {
                MetalKernel::new(
                    &self.stream,
                    "et_inkling2_screen_xstats",
                    &["x"],
                    &["xgsum", "xgl2", "xl1"],
                    SCREEN_XSTATS_SOURCE,
                    "",
                )
                .expect("screen_xstats kernel creation failed")
            });
            let g_shape = [rows, n_groups];
            let r_shape = [rows];
            let mut xs_outs = unsafe {
                k_xs.call(
                    &[xw.clone()],
                    &[
                        (&g_shape[..], MlxDType::F32),
                        (&g_shape[..], MlxDType::F32),
                        (&r_shape[..], MlxDType::F32),
                    ],
                    [rows * 32, 1, 1],
                    [32, 1, 1],
                    &[
                        ("R", TemplateArg::Int(rows as i32)),
                        ("H", TemplateArg::Int(k as i32)),
                        ("GS", TemplateArg::Int(screen.group_size as i32)),
                        ("G", TemplateArg::Int(n_groups as i32)),
                    ],
                )?
            };
            let xl1 = xs_outs.pop().unwrap();
            let xgl2 = xs_outs.pop().unwrap();
            let xgsum = xs_outs.pop().unwrap();

            let k_q6 = self.screen_q6.get_or_init(|| {
                MetalKernel::new(
                    &self.stream,
                    "et_inkling2_screen_q6",
                    &["wq", "sc", "bi", "err", "x", "ca", "xgsum", "xgl2", "xl1"],
                    &["upper", "tgmax"],
                    Q6_SCREEN_SOURCE,
                    "",
                )
                .expect("screen_q6 kernel creation failed")
            });
            unsafe {
                k_q6.call(
                    &[
                        screen.wq.clone(),
                        screen.sc.clone(),
                        screen.bi.clone(),
                        screen.err.clone(),
                        xw.clone(),
                        screen.ca.clone(),
                        xgsum,
                        xgl2,
                        xl1,
                    ],
                    &[
                        (&upper_shape[..], MlxDType::F32),
                        (&tgmax_shape[..], MlxDType::F32),
                    ],
                    [ntg * 32 * SCREEN_BM, 1, 1],
                    [32 * SCREEN_BM, 1, 1],
                    &[
                        ("T", TemplateArg::DType(w.dtype())),
                        ("R", TemplateArg::Int(rows as i32)),
                        ("H", TemplateArg::Int(k as i32)),
                        ("V", TemplateArg::Int(n_out as i32)),
                        ("VU", TemplateArg::Int(screen.unpadded as i32)),
                        ("TM", TemplateArg::Int(tm as i32)),
                        ("BM", TemplateArg::Int(SCREEN_BM as i32)),
                        ("NTG", TemplateArg::Int(ntg as i32)),
                        ("GS", TemplateArg::Int(screen.group_size as i32)),
                    ],
                )?
            }
        } else {
            let k_q8 = self.screen_q8.get_or_init(|| {
                MetalKernel::new(
                    &self.stream,
                    "et_inkling2_screen_q8",
                    &["wq", "sc", "bi", "err", "x", "ca"],
                    &["upper", "tgmax"],
                    Q8_SCREEN_SOURCE,
                    "",
                )
                .expect("screen_q8 kernel creation failed")
            });
            unsafe {
                k_q8.call(
                    &[
                        screen.wq.clone(),
                        screen.sc.clone(),
                        screen.bi.clone(),
                        screen.err.clone(),
                        xw.clone(),
                        screen.ca.clone(),
                    ],
                    &[
                        (&upper_shape[..], MlxDType::F32),
                        (&tgmax_shape[..], MlxDType::F32),
                    ],
                    [ntg * 32 * SCREEN_BM, 1, 1],
                    [32 * SCREEN_BM, 1, 1],
                    &[
                        ("T", TemplateArg::DType(w.dtype())),
                        ("R", TemplateArg::Int(rows as i32)),
                        ("H", TemplateArg::Int(k as i32)),
                        ("V", TemplateArg::Int(n_out as i32)),
                        ("VU", TemplateArg::Int(screen.unpadded as i32)),
                        ("TM", TemplateArg::Int(tm as i32)),
                        ("BM", TemplateArg::Int(SCREEN_BM as i32)),
                        ("NTG", TemplateArg::Int(ntg as i32)),
                    ],
                )?
            }
        };
        let tgmax = q8_outs.pop().unwrap();
        let upper = q8_outs.pop().unwrap();

        let k_lstar = self.screen_lstar.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_screen_lstar",
                &["tgmax", "ptab"],
                &["thr"],
                SCREEN_LSTAR_SOURCE,
                "",
            )
            .expect("screen_lstar kernel creation failed")
        });
        let thr_shape = [rows];
        let thr = unsafe {
            k_lstar.call(
                &[tgmax, screen.ptab.clone()],
                &[(&thr_shape[..], MlxDType::F32)],
                [1024, rows, 1],
                [1024, 1, 1],
                &[
                    ("NTG", TemplateArg::Int(ntg as i32)),
                    ("TG", TemplateArg::Int(1024)),
                ],
            )?
        }
        .remove(0);

        let k_select = self.screen_select.get_or_init(|| {
            MetalKernel::new_with_options(
                &self.stream,
                "et_inkling2_screen_select",
                &["upper", "thr"],
                &["count", "cand"],
                SCREEN_SELECT_SOURCE,
                "",
                true,
                true,
            )
            .expect("screen_select kernel creation failed")
        });
        let count_shape = [1usize];
        let cand_shape = [screen_cap];
        let mut sel_outs = unsafe {
            k_select.call_with_init(
                &[upper, thr.clone()],
                &[
                    (&count_shape[..], MlxDType::U32),
                    (&cand_shape[..], MlxDType::U32),
                ],
                [n_out, 1, 1],
                [256, 1, 1],
                &[
                    ("R", TemplateArg::Int(rows as i32)),
                    ("V", TemplateArg::Int(n_out as i32)),
                    ("CAP", TemplateArg::Int(screen_cap as i32)),
                ],
                Some(0.0),
            )?
        };
        let cand = sel_outs.pop().unwrap();
        let count = sel_outs.pop().unwrap();

        let (bm_g, bn_g, sm_g, sn_g, tm_g, tn_g) = gemv_params(n_out, k);
        let k_gather = self.screen_gather.get_or_init(|| {
            let src = gather_gemv_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_screen_gather",
                &["mat", "vec", "cand", "count"],
                &["out"],
                &src,
                "",
            )
            .expect("screen_gather kernel creation failed")
        });
        let rech_shape = [rows, screen_cap];
        let g_per_tgp = bm_g * sm_g * tm_g;
        let g_ntgp = screen_cap.div_ceil(g_per_tgp);
        let rech = unsafe {
            k_gather.call(
                &[w.clone(), xw, cand.clone(), count.clone()],
                &[(&rech_shape[..], w.dtype())],
                [g_ntgp * 32 * bn_g * bm_g, 1, 1],
                [32 * bn_g * bm_g, 1, 1],
                &[
                    ("T", TemplateArg::DType(w.dtype())),
                    ("R", TemplateArg::Int(rows as i32)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(screen_cap as i32)),
                    ("BM", TemplateArg::Int(bm_g as i32)),
                    ("BN", TemplateArg::Int(bn_g as i32)),
                    ("SM", TemplateArg::Int(sm_g as i32)),
                    ("SN", TemplateArg::Int(sn_g as i32)),
                    ("TM", TemplateArg::Int(tm_g as i32)),
                    ("TN", TemplateArg::Int(tn_g as i32)),
                ],
            )?
        }
        .remove(0);

        let k_final = self.screen_final.get_or_init(|| {
            let src = screen_final_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_screen_final",
                &["rech", "cand", "count", "ttab", "bias", "thr"],
                &["out"],
                &src,
                ARGMAX_BETTER,
            )
            .expect("screen_final kernel creation failed")
        });
        let out_shape = [rows];
        let mut outs = unsafe {
            k_final.call(
                &[
                    rech,
                    cand,
                    count,
                    screen.ttab.clone(),
                    screen.bias.clone(),
                    thr,
                ],
                &[(&out_shape[..], MlxDType::I32)],
                [256, rows, 1],
                [256, 1, 1],
                &[
                    ("CAP", TemplateArg::Int(screen_cap as i32)),
                    ("TG", TemplateArg::Int(256)),
                    ("R", TemplateArg::Int(rows as i32)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }
}
