//! The host tape encoder mirrors the versioned ABI in native/graph.h.
use apxinf_core::{Error, Result};

pub const MAX_BATCH: usize = 64;
/// Widest single-request batch for last-row prefill requests: one graph pass
/// over 512 tokens lets each projection read and dequantize its weights once
/// for sixteen 32-token HMX tiles. Full-logits `forward` keeps `MAX_BATCH`.
pub const WIDE_BATCH: usize = 512;
pub(crate) const ABI: u32 = 2;
pub(crate) const NO_LOGITS: u32 = 3;
pub(crate) const ARGMAX_LOGITS: u32 = 4;
pub(crate) const PROF_READ: u32 = 5;
pub(crate) const SET_POS: u32 = 7;
pub(crate) const KV_BIND_BATCH: u32 = 9;
pub(crate) const SHARD_DETACH_BATCH: u32 = 10;
pub(crate) const SET_KV_CAP: u32 = 11;
pub(crate) const CACHE_MAGIC: &[u8; 8] = b"APXHTP01";
pub(crate) const CACHE_VERSION: u32 = 3;
pub(crate) const CACHE_HEADER_BYTES: usize = 4096;
pub(crate) const CACHE_MAX_SHARDS: usize = 64;
const CACHE_LAYOUT_HASH_OFFSET: usize = 56 + 4 * CACHE_MAX_SHARDS;

pub(crate) fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Deterministic identity hash of the repacked weight layout and offline
/// W8A8 metadata produced for a `Graph`.
pub(crate) fn graph_layout_hash(graph: &Graph) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a_update(h, &ABI.to_le_bytes());
    h = fnv1a_update(h, &(graph.weights.len() as u64).to_le_bytes());
    for span in &graph.weights {
        h = fnv1a_update(h, &span.offset.to_le_bytes());
        h = fnv1a_update(h, &span.cols.to_le_bytes());
        h = fnv1a_update(h, &span.rows.to_le_bytes());
        h = fnv1a_update(h, &(span.kind as u32).to_le_bytes());
        h = fnv1a_update(h, &span.bytes.to_le_bytes());
        let flags = u8::from(span.q4k_c1)
            | (u8::from(span.q4k_hdr) << 1)
            | (u8::from(span.tile) << 2)
            | (u8::from(span.compact) << 3);
        h = fnv1a_update(h, &[flags]);
        let meta = w8a8_meta_bytes(span.kind, span.cols, span.rows) as u64;
        h = fnv1a_update(h, &meta.to_le_bytes());
    }
    h
}

pub(crate) fn encode_cache_header(
    gguf_size: u64,
    gguf_hash: u64,
    layout_hash: u64,
    total_resident: u64,
    total_decode: u64,
    shard_sizes: &[u32],
) -> [u8; CACHE_HEADER_BYTES] {
    debug_assert!(shard_sizes.len() <= CACHE_MAX_SHARDS);
    let mut hdr = [0u8; CACHE_HEADER_BYTES];
    hdr[0..8].copy_from_slice(CACHE_MAGIC);
    hdr[8..12].copy_from_slice(&CACHE_VERSION.to_le_bytes());
    hdr[16..24].copy_from_slice(&gguf_size.to_le_bytes());
    hdr[24..32].copy_from_slice(&gguf_hash.to_le_bytes());
    hdr[32..36].copy_from_slice(&(shard_sizes.len() as u32).to_le_bytes());
    hdr[40..48].copy_from_slice(&total_resident.to_le_bytes());
    hdr[48..56].copy_from_slice(&total_decode.to_le_bytes());
    for (i, &s) in shard_sizes.iter().enumerate() {
        hdr[56 + 4 * i..60 + 4 * i].copy_from_slice(&s.to_le_bytes());
    }
    hdr[CACHE_LAYOUT_HASH_OFFSET..CACHE_LAYOUT_HASH_OFFSET + 8]
        .copy_from_slice(&layout_hash.to_le_bytes());
    hdr
}

pub(crate) fn validate_cache_header(
    hdr: &[u8; CACHE_HEADER_BYTES],
    actual_file_len: u64,
    gguf_size: u64,
    gguf_hash: u64,
    layout_hash: u64,
    expected_shards: &[u32],
) -> bool {
    if expected_shards.len() > CACHE_MAX_SHARDS || &hdr[0..8] != CACHE_MAGIC {
        return false;
    }
    let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let sz = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    let h = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let ns = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
    let lh = u64::from_le_bytes(
        hdr[CACHE_LAYOUT_HASH_OFFSET..CACHE_LAYOUT_HASH_OFFSET + 8]
            .try_into()
            .unwrap(),
    );
    if ver != CACHE_VERSION
        || sz != gguf_size
        || h != gguf_hash
        || lh != layout_hash
        || ns != expected_shards.len()
    {
        return false;
    }
    let mut expected_file_len = CACHE_HEADER_BYTES as u64;
    for (i, &want) in expected_shards.iter().enumerate() {
        let got = u32::from_le_bytes(hdr[56 + 4 * i..60 + 4 * i].try_into().unwrap());
        if got != want {
            return false;
        }
        expected_file_len = match expected_file_len.checked_add(u64::from(want)) {
            Some(v) => v,
            None => return false,
        };
    }
    actual_file_len == expected_file_len
}
pub(crate) const MAX_SHARD: usize = 256;
pub(crate) const KV_SHARD_BASE: usize = 64;
pub(crate) const MAX_CTX: u32 = 131_072;
pub(crate) const MAX_HVX_WORKERS: u32 = 6;
pub(crate) const WORKER_SHIFT: u32 = 8;
pub(crate) const HMX_DISABLE_SHIFT: u32 = 16;
pub(crate) const GQA_DISABLE_SHIFT: u32 = 17;
pub(crate) const FUSE_UP_ENABLE_SHIFT: u32 = 19;
pub(crate) const FUSE_GATE_UP_ENABLE_SHIFT: u32 = 20;
pub(crate) const W8A8_DISABLE_SHIFT: u32 = 21;
pub(crate) const WINDOW_SHIFT: u32 = 22;
pub(crate) const PROF_SHIFT: u32 = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WeightKind {
    F32 = 0,
    Q4K = 12,
    Q6K = 14,
}

/// A row-major weight segment in an already opened checkpoint file.
#[derive(Clone, Copy, Debug)]
pub struct WeightSpan {
    pub offset: u64,
    pub cols: u32,
    pub rows: u32,
    pub kind: WeightKind,
    pub bytes: u32,
    /// Q4_K rows stored code-first (all 128-byte code blocks, then all
    /// 16-byte headers) for the HVX C1 kernel; same byte size as GGUF rows.
    pub q4k_c1: bool,
    /// Q4_K rows stored with aligned 128-byte code blocks followed by
    /// 24-byte decoded headers (fp32 d/m + u8 s/n), row stride padded to 128
    /// bytes, for the quantized-activation HVX kernel.
    pub q4k_hdr: bool,
    /// Q4_K/Q6_K rows stored as compact 32-row tiles for the HVX VTCM/UDMA
    /// kernel (layout 4). The stored size differs from the GGUF byte size.
    pub tile: bool,
    /// Q4_K/Q6_K rows stored in zero-bloat HTP-native layout 5 (with pre-
    /// transposed Q6 qh and optional offline W8A8 metadata trailer).
    pub compact: bool,
}

/// Activation references index `slots`; weight references index `weights`.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Gather(u32, u32),
    Rms(u32, u32, u32, u32),
    Linear(u32, u32, u32),
    /// Packed-weight linear whose output rows can be split across HVX workers.
    LinearRows(u32, u32, u32),
    /// Q4_K linear rows in the code-first layout used by the HVX C1 kernel;
    /// the referenced weight span must also set `q4k_c1`.
    LinearRowsC1(u32, u32, u32),
    /// Q4_K linear rows in the code-first layout with per-32 int8 activation
    /// quantization on decode; same stored weights as `LinearRowsC1`.
    LinearRowsQ8C1(u32, u32, u32),
    /// Q4_K linear rows with the decoded-header layout and int8 activation
    /// quantization; the referenced weight span must set `q4k_hdr`.
    LinearRowsQ8(u32, u32, u32),
    /// Compact 32-row tile rows in VTCM+UDMA double-buffered layout; the
    /// referenced weight span must set `tile`.
    LinearRowsTile(u32, u32, u32),
    /// Zero-bloat HTP-native layout 5 tile rows (+ optional W8A8 metadata
    /// trailer); the referenced weight span must set `compact`.
    LinearRowsCompact(u32, u32, u32),
    RopeCache {
        q: u32,
        k: u32,
        v: u32,
        layer: u32,
        q_heads: u32,
        kv_heads: u32,
        dim: u32,
    },
    Gqa {
        dst: u32,
        q: u32,
        layer: u32,
        q_heads: u32,
        kv_heads: u32,
        dim: u32,
    },
    Add(u32, u32, u32),
    SwiGlu(u32, u32, u32),
}

pub(crate) const TILE_ROWS: u32 = 32;
pub(crate) const TILE_Q4_GROUP_BYTES: usize = 640;
pub(crate) const TILE_Q6_GROUP_BYTES: usize = 896;
pub(crate) const COMPACT_Q4_SB_BYTES: usize = 4608;
pub(crate) const COMPACT_Q6_PAIR_BYTES: usize = 13440;
pub(crate) const COMPACT_Q6_SB_BYTES: usize = 6656;
pub(crate) const W8A8_META_PAIR_BYTES: usize = 1536;

pub(crate) fn compact_tile_bytes(kind: WeightKind, cols: u32) -> Option<usize> {
    if cols == 0 {
        return None;
    }
    match kind {
        WeightKind::Q4K if cols % 256 == 0 => Some((cols / 256) as usize * COMPACT_Q4_SB_BYTES),
        WeightKind::Q6K if cols % 512 == 0 => Some((cols / 512) as usize * COMPACT_Q6_PAIR_BYTES),
        _ => None,
    }
}

pub(crate) fn compact_span_bytes(kind: WeightKind, cols: u32, rows: u32) -> Option<usize> {
    if rows == 0 || rows % TILE_ROWS != 0 {
        return None;
    }
    compact_tile_bytes(kind, cols)?.checked_mul((rows / TILE_ROWS) as usize)
}

pub(crate) fn w8a8_has_meta(cols: u32, rows: u32) -> bool {
    (cols == 2048 || cols == 6144) && rows > 0 && rows % 64 == 0 && rows <= 6144
}

pub(crate) fn w8a8_meta_bytes(kind: WeightKind, cols: u32, rows: u32) -> usize {
    if !matches!(kind, WeightKind::Q4K | WeightKind::Q6K) || !w8a8_has_meta(cols, rows) {
        return 0;
    }
    (rows / 64) as usize * (cols / 2048) as usize * W8A8_META_PAIR_BYTES
}

pub(crate) fn compact_total_bytes(kind: WeightKind, cols: u32, rows: u32) -> Option<usize> {
    compact_span_bytes(kind, cols, rows)?.checked_add(w8a8_meta_bytes(kind, cols, rows))
}

#[inline]
fn compact_q6_transpose_high(mut x: u32) -> u32 {
    let mut t = (x ^ (x >> 6)) & 0x00cc_00cc;
    x ^= t ^ (t << 6);
    t = (x ^ (x >> 12)) & 0x0000_f0f0;
    x ^ t ^ (t << 12)
}

/// Convert 32 raw GGUF rows into one zero-bloat HTP-native layout 5 tile.
pub(crate) fn compact_convert_chunk(kind: WeightKind, cols: u32, src: &[u8], dst: &mut [u8]) {
    const TT_K: [usize; 4] = [0, 2, 1, 3];
    let nb = (cols / 256) as usize;
    match kind {
        WeightKind::F32 => {}
        WeightKind::Q4K => {
            let raw_rb = nb * 144;
            debug_assert_eq!(src.len(), 32 * raw_rb);
            debug_assert_eq!(dst.len(), nb * COMPACT_Q4_SB_BYTES);
            for b in 0..nb {
                let sb = &mut dst[b * COMPACT_Q4_SB_BYTES..(b + 1) * COMPACT_Q4_SB_BYTES];
                for r in 0..32 {
                    let blk = &src[r * raw_rb + b * 144..r * raw_rb + (b + 1) * 144];
                    sb[4 * r..4 * r + 4].copy_from_slice(&blk[0..4]);
                    sb[128 + 4 * r..128 + 4 * r + 4].copy_from_slice(&blk[4..8]);
                    sb[256 + 4 * r..256 + 4 * r + 4].copy_from_slice(&blk[8..12]);
                    sb[384 + 4 * r..384 + 4 * r + 4].copy_from_slice(&blk[12..16]);
                    for gb in 0..8 {
                        let code_base = 16 + (gb >> 1) * 32;
                        let shift = 4 * (gb & 1);
                        let gdst = &mut sb[512 + gb * 512..512 + (gb + 1) * 512];
                        for j in 0..4 {
                            let mut word = 0u32;
                            for tt in 0..4 {
                                let i = 8 * j + 2 * TT_K[tt];
                                let q0 = u32::from((blk[code_base + i] >> shift) & 15);
                                let q1 = u32::from((blk[code_base + i + 1] >> shift) & 15);
                                word |= (q0 | (q1 << 4)) << (8 * tt);
                            }
                            gdst[j * 128 + 4 * r..j * 128 + 4 * r + 4]
                                .copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
            }
        }
        WeightKind::Q6K => {
            let np = (cols / 512) as usize;
            let raw_rb = nb * 210;
            debug_assert_eq!(src.len(), 32 * raw_rb);
            debug_assert_eq!(dst.len(), np * COMPACT_Q6_PAIR_BYTES);
            for pr in 0..np {
                let pd = &mut dst[pr * COMPACT_Q6_PAIR_BYTES..(pr + 1) * COMPACT_Q6_PAIR_BYTES];
                for r in 0..32 {
                    let blk0 = &src[r * raw_rb + (2 * pr) * 210..r * raw_rb + (2 * pr + 1) * 210];
                    let blk1 =
                        &src[r * raw_rb + (2 * pr + 1) * 210..r * raw_rb + (2 * pr + 2) * 210];
                    pd[4 * r..4 * r + 2].copy_from_slice(&blk0[208..210]);
                    pd[4 * r + 2..4 * r + 4].copy_from_slice(&blk1[208..210]);
                }
                for s in 0..2 {
                    let b = 2 * pr + s;
                    let sd =
                        &mut pd[128 + s * COMPACT_Q6_SB_BYTES..128 + (s + 1) * COMPACT_Q6_SB_BYTES];
                    for r in 0..32 {
                        let blk = &src[r * raw_rb + b * 210..r * raw_rb + (b + 1) * 210];
                        for k in 0..4 {
                            sd[k * 128 + 4 * r..k * 128 + 4 * r + 4]
                                .copy_from_slice(&blk[192 + 4 * k..192 + 4 * k + 4]);
                        }
                        for gb in 0..8 {
                            for h in 0..2 {
                                let sbase = 512 + (2 * gb + h) * 384;
                                let mut hb = [0u8; 4];
                                for cj in 0..2 {
                                    let j = 2 * h + cj;
                                    let mut lowword = 0u32;
                                    let mut be = 0u8;
                                    let mut bo = 0u8;
                                    for tt in 0..4 {
                                        let i0 = 8 * j + 2 * TT_K[tt];
                                        let u0 = q6_orig_u(blk, gb, i0);
                                        let u1 = q6_orig_u(blk, gb, i0 + 1);
                                        let low = (u0 & 15) | ((u1 & 15) << 4);
                                        lowword |= u32::from(low) << (8 * tt);
                                        be |= ((u0 >> 4) & 3) << (2 * tt);
                                        bo |= ((u1 >> 4) & 3) << (2 * tt);
                                    }
                                    let off = sbase + cj * 128 + 4 * r;
                                    sd[off..off + 4].copy_from_slice(&lowword.to_le_bytes());
                                    hb[2 * cj] = be;
                                    hb[2 * cj + 1] = bo;
                                }
                                let hword = compact_q6_transpose_high(u32::from_le_bytes(hb));
                                let off = sbase + 256 + 4 * r;
                                sd[off..off + 4].copy_from_slice(&hword.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Precompute offline W8A8 metadata (`sc`, `dw`, 4-bank `bias`) for one 64-row
/// pair across all `ng = cols / 2048` K-groups, matching DSP `w8_qf_to_i32_rnd`
/// ties-to-even rounding and shift/bias construction.
pub(crate) fn compute_w8a8_meta_pair(kind: WeightKind, cols: u32, src64: &[u8], dst: &mut [u8]) {
    let ng = (cols / 2048) as usize;
    let nb = (cols / 256) as usize;
    debug_assert_eq!(dst.len(), ng * W8A8_META_PAIR_BYTES);
    match kind {
        WeightKind::Q4K => {
            let raw_rb = nb * 144;
            for g in 0..ng {
                let mp = &mut dst[g * W8A8_META_PAIR_BYTES..(g + 1) * W8A8_META_PAIR_BYTES];
                for side in 0..2 {
                    for r in 0..32 {
                        let row_base = (side * 32 + r) * raw_rb;
                        let mut wmax = 0.0f32;
                        for b_local in 0..8 {
                            let blk = &src64[row_base + (g * 8 + b_local) * 144
                                ..row_base + (g * 8 + b_local + 1) * 144];
                            let d = f16_value(u16::from_le_bytes([blk[0], blk[1]]));
                            let dm = f16_value(u16::from_le_bytes([blk[2], blk[3]]));
                            let sbytes = &blk[4..16];
                            for gb in 0..8 {
                                let sf = d * f32::from(q4_scale(sbytes, gb));
                                let mn = dm * f32::from(q4_min(sbytes, gb));
                                let e0 = mn.abs();
                                let e1 = (15.0f32 * sf - mn).abs();
                                if e0 > wmax {
                                    wmax = e0;
                                }
                                if e1 > wmax {
                                    wmax = e1;
                                }
                            }
                        }
                        let sc = if wmax > 1e-30f32 {
                            8128.0f32 / wmax
                        } else {
                            0.0f32
                        };
                        let mut sum_w = 0i32;
                        let mut l1_w = 0i32;
                        for b_local in 0..8 {
                            let blk = &src64[row_base + (g * 8 + b_local) * 144
                                ..row_base + (g * 8 + b_local + 1) * 144];
                            let d = f16_value(u16::from_le_bytes([blk[0], blk[1]]));
                            let dm = f16_value(u16::from_le_bytes([blk[2], blk[3]]));
                            let d_sc = d * sc;
                            let neg_m_sc = (-dm) * sc;
                            let sbytes = &blk[4..16];
                            for gb in 0..8 {
                                let alpha = (d_sc * f32::from(q4_scale(sbytes, gb)))
                                    .round_ties_even()
                                    as i32;
                                let beta = (neg_m_sc * f32::from(q4_min(sbytes, gb)))
                                    .round_ties_even()
                                    as i32;
                                let code_base = 16 + (gb >> 1) * 32;
                                let shift = 4 * (gb & 1);
                                for i in 0..32 {
                                    let q = i32::from((blk[code_base + i] >> shift) & 15);
                                    let w = ((beta + alpha * q + 32) >> 6).clamp(-128, 127);
                                    sum_w += w;
                                    l1_w += w.abs();
                                }
                            }
                        }
                        let max_mag = (l1_w as u32) << 7;
                        let p = if max_mag != 0 {
                            (17 - max_mag.leading_zeros() as i32).max(0)
                        } else {
                            0
                        };
                        let rnd = (1i32 << p) >> 1;
                        let ib = (32768i32 << p) + rnd - (sum_w << 7);
                        let dw = wmax * (1.0f32 / 127.0f32) * ((1u32 << p) as f32);
                        let exp_hi = ((16 - p) << 10) as u32;
                        let exp_lo = ((24 - p) << 10) as u32;
                        let r4 = 4 * r;
                        mp[side * 128 + r4..side * 128 + r4 + 4].copy_from_slice(&sc.to_le_bytes());
                        mp[256 + side * 128 + r4..256 + side * 128 + r4 + 4]
                            .copy_from_slice(&dw.to_le_bytes());
                        let b0 = 512 + side * 512;
                        mp[b0 + r4..b0 + r4 + 4].copy_from_slice(&exp_hi.to_le_bytes());
                        mp[b0 + 128 + r4..b0 + 128 + r4 + 4].copy_from_slice(&ib.to_le_bytes());
                        mp[b0 + 256 + r4..b0 + 256 + r4 + 4].copy_from_slice(&exp_lo.to_le_bytes());
                        mp[b0 + 384 + r4..b0 + 384 + r4 + 4].copy_from_slice(&ib.to_le_bytes());
                    }
                }
            }
        }
        WeightKind::Q6K => {
            let raw_rb = nb * 210;
            for g in 0..ng {
                let mp = &mut dst[g * W8A8_META_PAIR_BYTES..(g + 1) * W8A8_META_PAIR_BYTES];
                for side in 0..2 {
                    for r in 0..32 {
                        let row_base = (side * 32 + r) * raw_rb;
                        let mut wmax = 0.0f32;
                        for b_local in 0..8 {
                            let blk = &src64[row_base + (g * 8 + b_local) * 210
                                ..row_base + (g * 8 + b_local + 1) * 210];
                            let d = f16_value(u16::from_le_bytes([blk[208], blk[209]]));
                            for idx in 0..16 {
                                let sf = (d * f32::from(blk[192 + idx] as i8)).abs();
                                if sf > wmax {
                                    wmax = sf;
                                }
                            }
                        }
                        let sc_q = if wmax > 1e-30f32 {
                            1016.0f32 / wmax
                        } else {
                            0.0f32
                        };
                        let mut sum_w = 0i32;
                        let mut l1_w = 0i32;
                        for b_local in 0..8 {
                            let blk = &src64[row_base + (g * 8 + b_local) * 210
                                ..row_base + (g * 8 + b_local + 1) * 210];
                            let d = f16_value(u16::from_le_bytes([blk[208], blk[209]]));
                            let d_sc = d * sc_q;
                            for gb in 0..8 {
                                for h in 0..2 {
                                    let mh = (d_sc * f32::from(blk[192 + 2 * gb + h] as i8))
                                        .round_ties_even()
                                        as i32;
                                    for tt in 0..16 {
                                        let u = i32::from(q6_orig_u(blk, gb, 16 * h + tt)) - 32;
                                        let w = ((mh * u + 128) >> 8).clamp(-128, 127);
                                        sum_w += w;
                                        l1_w += w.abs();
                                    }
                                }
                            }
                        }
                        let max_mag = (l1_w as u32) << 7;
                        let p = if max_mag != 0 {
                            (17 - max_mag.leading_zeros() as i32).max(0)
                        } else {
                            0
                        };
                        let rnd = (1i32 << p) >> 1;
                        let ib = (32768i32 << p) + rnd - (sum_w << 7);
                        let dw = wmax * (32.0f32 / 127.0f32) * ((1u32 << p) as f32);
                        let exp_hi = ((16 - p) << 10) as u32;
                        let exp_lo = ((24 - p) << 10) as u32;
                        let r4 = 4 * r;
                        mp[side * 128 + r4..side * 128 + r4 + 4]
                            .copy_from_slice(&sc_q.to_le_bytes());
                        mp[256 + side * 128 + r4..256 + side * 128 + r4 + 4]
                            .copy_from_slice(&dw.to_le_bytes());
                        let b0 = 512 + side * 512;
                        mp[b0 + r4..b0 + r4 + 4].copy_from_slice(&exp_hi.to_le_bytes());
                        mp[b0 + 128 + r4..b0 + 128 + r4 + 4].copy_from_slice(&ib.to_le_bytes());
                        mp[b0 + 256 + r4..b0 + 256 + r4 + 4].copy_from_slice(&exp_lo.to_le_bytes());
                        mp[b0 + 384 + r4..b0 + 384 + r4 + 4].copy_from_slice(&ib.to_le_bytes());
                    }
                }
            }
        }
        WeightKind::F32 => {}
    }
}

pub(crate) fn tile_bytes(kind: WeightKind, cols: u32) -> Option<usize> {
    if cols == 0 || cols % 256 != 0 {
        return None;
    }
    let groups = (cols / 32) as usize;
    match kind {
        WeightKind::Q4K => Some(groups * TILE_Q4_GROUP_BYTES),
        WeightKind::Q6K => Some(groups * TILE_Q6_GROUP_BYTES),
        WeightKind::F32 => None,
    }
}

pub(crate) fn tile_span_bytes(kind: WeightKind, cols: u32, rows: u32) -> Option<usize> {
    if rows == 0 || rows % TILE_ROWS != 0 {
        return None;
    }
    tile_bytes(kind, cols)?.checked_mul((rows / TILE_ROWS) as usize)
}

pub(crate) fn f16_value(h: u16) -> f32 {
    let e = u32::from((h >> 10) & 31);
    let f = u32::from(h & 1023);
    let mut bits = u32::from(h & 0x8000) << 16;
    if e == 31 {
        bits |= 0x7f80_0000 | (f << 13);
    } else if e != 0 {
        bits |= ((e + 112) << 23) | (f << 13);
    } else if f != 0 {
        let shift = f.leading_zeros() - 21;
        bits |= ((113 - shift) << 23) | (((f << shift) & 1023) << 13);
    }
    f32::from_bits(bits)
}

pub(crate) fn f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 16) & 0x8000;
    let abs = x & 0x7fff_ffff;
    if abs >= 0x7f80_0000 {
        return (sign | if abs > 0x7f80_0000 { 0x7e00 } else { 0x7c00 }) as u16;
    }
    let exp = (abs >> 23) as i32 - 127;
    let mant = abs & 0x7f_ffff;
    if exp >= -14 {
        if exp > 15 {
            return (sign | 0x7c00) as u16;
        }
        let mut m = mant + 0xfff + ((mant >> 13) & 1);
        let mut ne = exp;
        if m & 0x80_0000 != 0 {
            m = 0;
            ne += 1;
            if ne > 15 {
                return (sign | 0x7c00) as u16;
            }
        }
        return (sign | ((ne + 15) as u32) << 10 | (m >> 13)) as u16;
    }
    let drop = -(exp + 1);
    if drop >= 32 {
        return sign as u16;
    }
    let sig = 0x80_0000 | mant;
    let half = 1u32 << (drop - 1);
    let base = sig & ((1u32 << drop) - 1);
    let mut q = sig >> drop;
    if base > half || (base == half && (q & 1) != 0) {
        q += 1;
    }
    (sign | q) as u16
}

pub(crate) fn q4_scale(s: &[u8], i: usize) -> u8 {
    if i < 4 {
        s[i] & 63
    } else {
        (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4)
    }
}
pub(crate) fn q4_min(s: &[u8], i: usize) -> u8 {
    if i < 4 {
        s[i + 4] & 63
    } else {
        (s[i + 4] >> 4) | ((s[i] >> 6) << 4)
    }
}

fn q6_orig_u(blk: &[u8], gb: usize, i: usize) -> u8 {
    let low = blk[64 * (gb / 4) + 32 * (gb % 2) + i];
    let high = blk[128 + 32 * (gb / 4) + i];
    (((low >> (4 * ((gb % 4) / 2))) & 15) | (((high >> (2 * (gb % 4))) & 3) << 4)) & 63
}

/// Convert one 32-row chunk of raw GGUF rows (`src` has 32 raw rows) into a
/// compact tile (`dst` has `tile_bytes(kind, cols)` bytes). This is the exact
/// host-side mirror of `apx_tile_convert_rows` in native/ops.c.
pub(crate) fn tile_convert_chunk(kind: WeightKind, cols: u32, src: &[u8], dst: &mut [u8]) {
    let nb = (cols / 256) as usize;
    let groups = (cols / 32) as usize;
    match kind {
        WeightKind::F32 => {}
        WeightKind::Q4K => {
            let raw_rb = nb * 144;
            debug_assert_eq!(src.len(), 32 * raw_rb);
            debug_assert_eq!(dst.len(), groups * TILE_Q4_GROUP_BYTES);
            for g in 0..groups {
                let b = g / 8;
                let gb = g % 8;
                let grp = &mut dst[g * TILE_Q4_GROUP_BYTES..(g + 1) * TILE_Q4_GROUP_BYTES];
                let code_base = 16 + (gb >> 1) * 32;
                let shift = 4 * (gb & 1);
                for r in 0..32 {
                    let blk = &src[r * raw_rb + b * 144..r * raw_rb + (b + 1) * 144];
                    let d = f16_value(u16::from_le_bytes([blk[0], blk[1]]));
                    let m = f16_value(u16::from_le_bytes([blk[2], blk[3]]));
                    let s = u32::from(q4_scale(&blk[4..16], gb));
                    let n = u32::from(q4_min(&blk[4..16], gb));
                    let sf = f16_bits(d * s as f32);
                    let mn = f16_bits(m * n as f32);
                    grp[4 * r..4 * r + 2].copy_from_slice(&sf.to_le_bytes());
                    grp[4 * r + 2..4 * r + 4].copy_from_slice(&mn.to_le_bytes());
                    for j in 0..4 {
                        let mut word = 0u32;
                        for tt in 0..4 {
                            let i = 8 * j + 2 * tt;
                            let q0 = u32::from((blk[code_base + i] >> shift) & 15);
                            let q1 = u32::from((blk[code_base + i + 1] >> shift) & 15);
                            word |= (q0 | (q1 << 4)) << (8 * tt);
                        }
                        let off = 128 + j * 128 + 4 * r;
                        grp[off..off + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
        WeightKind::Q6K => {
            let raw_rb = nb * 210;
            debug_assert_eq!(src.len(), 32 * raw_rb);
            debug_assert_eq!(dst.len(), groups * TILE_Q6_GROUP_BYTES);
            for g in 0..groups {
                let b = g / 8;
                let gb = g % 8;
                let grp = &mut dst[g * TILE_Q6_GROUP_BYTES..(g + 1) * TILE_Q6_GROUP_BYTES];
                for r in 0..32 {
                    let blk = &src[r * raw_rb + b * 210..r * raw_rb + (b + 1) * 210];
                    let d = f16_value(u16::from_le_bytes([blk[208], blk[209]]));
                    for h in 0..2 {
                        let sc = blk[192 + 2 * gb + h] as i8 as f32;
                        let sf = f16_bits(d * sc);
                        let off = 4 * r + 2 * h;
                        grp[off..off + 2].copy_from_slice(&sf.to_le_bytes());
                    }
                    for h in 0..2 {
                        let mut hb = [0u8; 4];
                        for cj in 0..2 {
                            let j = 2 * h + cj;
                            let mut lowword = 0u32;
                            let mut be = 0u8;
                            let mut bo = 0u8;
                            for tt in 0..4 {
                                let i0 = 8 * j + 2 * tt;
                                let u0 = q6_orig_u(blk, gb, i0);
                                let u1 = q6_orig_u(blk, gb, i0 + 1);
                                let low = (u0 & 15) | ((u1 & 15) << 4);
                                lowword |= u32::from(low) << (8 * tt);
                                be |= ((u0 >> 4) & 3) << (2 * tt);
                                bo |= ((u1 >> 4) & 3) << (2 * tt);
                            }
                            let sbase = 128 + h * 384;
                            let off = sbase + cj * 128 + 4 * r;
                            grp[off..off + 4].copy_from_slice(&lowword.to_le_bytes());
                            hb[2 * cj] = be;
                            hb[2 * cj + 1] = bo;
                        }
                        let off = 128 + h * 384 + 256 + 4 * r;
                        grp[off..off + 4].copy_from_slice(&hb);
                    }
                }
            }
        }
    }
}

pub struct Graph {
    pub slots: Vec<u32>,
    pub weights: Vec<WeightSpan>,
    pub ops: Vec<Op>,
    pub output_suffix: usize,
    pub output: u32,
    pub vocab: u32,
    pub capacity: u32,
    pub caches: u32,
    pub kv_width: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl Graph {
    /// Serialize for FastRPC. The device validates all references, shapes and
    /// per-token dataflow before allocating graph state.
    pub fn encode(&self, file_len: u64) -> Result<Vec<u8>> {
        let invalid = Error::Contract("HTP graph exceeds the tape ABI bounds");
        let (na, nw, no) = (self.slots.len(), self.weights.len(), self.ops.len());
        if !(1..=32).contains(&na)
            || !(1..=512).contains(&nw)
            || !(1..=1024).contains(&no)
            || self.output_suffix >= no
            || self.slots.get(self.output as usize) != Some(&self.vocab)
            || !(1..=262144).contains(&self.vocab)
            || !(1..=MAX_CTX).contains(&self.capacity)
            || !(1..=64).contains(&self.caches)
            || !(1..=1024).contains(&self.kv_width)
            || !(2..=256).contains(&self.head_dim)
            || self.head_dim % 2 != 0
            || !self.rms_eps.is_finite()
            || self.rms_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta < 1.0
        {
            return Err(invalid);
        }
        let Some(activation_bytes) = self.slots.iter().try_fold(0u32, |n, &x| {
            (1..=262144).contains(&x).then(|| n + ((x + 31) & !31))
        }) else {
            return Err(invalid);
        };
        if activation_bytes > 524288 {
            return Err(invalid);
        }
        let mut words = vec![
            0x41505850,
            ABI,
            na as u32,
            nw as u32,
            no as u32,
            self.output_suffix as u32,
            self.output,
            self.vocab,
            self.capacity,
            self.caches,
            self.kv_width,
            self.head_dim,
            self.rms_eps.to_bits(),
            self.rope_theta.to_bits(),
        ];
        words.extend_from_slice(&self.slots);
        for w in &self.weights {
            let row = match w.kind {
                WeightKind::F32 => u64::from(w.cols) * 4,
                WeightKind::Q4K if w.cols % 256 == 0 => u64::from(w.cols / 256) * 144,
                WeightKind::Q6K if w.cols % 256 == 0 => u64::from(w.cols / 256) * 210,
                _ => return Err(invalid),
            };
            let hdr_row = (u64::from(w.cols / 256) * 152 + 127) & !127u64;
            let stored = if w.compact {
                let n = compact_total_bytes(w.kind, w.cols, w.rows)
                    .filter(|&n| n <= i32::MAX as usize - 16383)
                    .ok_or(Error::Contract("HTP graph exceeds the tape ABI bounds"))?;
                n as u32
            } else if w.tile {
                let n = tile_span_bytes(w.kind, w.cols, w.rows)
                    .filter(|&n| n <= i32::MAX as usize - 16383)
                    .ok_or(Error::Contract("HTP graph exceeds the tape ABI bounds"))?;
                n as u32
            } else if w.q4k_hdr {
                hdr_row
                    .checked_mul(u64::from(w.rows))
                    .filter(|&n| n <= u64::from(i32::MAX as u32 - 16383))
                    .ok_or(Error::Contract("HTP graph exceeds the tape ABI bounds"))?
                    as u32
            } else {
                w.bytes
            };
            if !(1..=32768).contains(&w.cols)
                || !(1..=262144).contains(&w.rows)
                || ((w.tile || w.compact) && w.cols > 6144)
                || ((w.q4k_c1 || w.q4k_hdr) && (w.kind != WeightKind::Q4K || w.cols % 256 != 0))
                || (w.q4k_c1 && w.q4k_hdr)
                || (w.tile && (w.q4k_c1 || w.q4k_hdr || w.compact))
                || (w.compact && (w.q4k_c1 || w.q4k_hdr))
                || row * u64::from(w.rows) != u64::from(w.bytes)
                || w.bytes > i32::MAX as u32 - 16383
                || !w
                    .offset
                    .checked_add(u64::from(w.bytes))
                    .is_some_and(|end| end <= file_len)
            {
                return Err(invalid);
            }
            words.extend([w.cols, w.rows, w.kind as u32, stored]);
        }
        let weight = |w| {
            if w < nw as u32 {
                Ok(w + na as u32)
            } else {
                Err(Error::Contract("HTP weight index exceeds tape ABI"))
            }
        };
        for &op in &self.ops {
            use Op::*;
            words.extend(match op {
                Gather(a, w) => [1, a, weight(w)?, 0, 0, 0, 0, 0],
                Rms(a, b, w, n) => [2, a, b, weight(w)?, n, 0, 0, 0],
                Linear(a, b, w) => [3, a, b, weight(w)?, 0, 0, 0, 0],
                RopeCache {
                    q,
                    k,
                    v,
                    layer,
                    q_heads,
                    kv_heads,
                    dim,
                } => [4, q, k, v, layer, q_heads, kv_heads, dim],
                Gqa {
                    dst,
                    q,
                    layer,
                    q_heads,
                    kv_heads,
                    dim,
                } => [5, dst, q, layer, q_heads, kv_heads, dim, 0],
                Add(a, b, n) => [6, a, b, n, 0, 0, 0, 0],
                SwiGlu(a, b, n) => [7, a, b, n, 0, 0, 0, 0],
                LinearRows(a, b, w) => [8, a, b, weight(w)?, 0, 0, 0, 0],
                LinearRowsC1(a, b, w) => {
                    if self.weights.get(w as usize).is_none_or(|span| !span.q4k_c1) {
                        return Err(invalid);
                    }
                    [8, a, b, weight(w)?, 1, 0, 0, 0]
                }
                LinearRowsQ8C1(a, b, w) => {
                    if self
                        .weights
                        .get(w as usize)
                        .is_none_or(|span| !span.q4k_c1 || span.q4k_hdr)
                    {
                        return Err(invalid);
                    }
                    [8, a, b, weight(w)?, 3, 0, 0, 0]
                }
                LinearRowsQ8(a, b, w) => {
                    if self
                        .weights
                        .get(w as usize)
                        .is_none_or(|span| !span.q4k_hdr || span.q4k_c1 || span.cols > 2048)
                    {
                        return Err(invalid);
                    }
                    [8, a, b, weight(w)?, 2, 0, 0, 0]
                }
                LinearRowsTile(a, b, w) => {
                    if self.weights.get(w as usize).is_none_or(|span| {
                        !span.tile
                            || span.compact
                            || span.q4k_c1
                            || span.q4k_hdr
                            || span.cols > 6144
                    }) {
                        return Err(invalid);
                    }
                    [8, a, b, weight(w)?, 4, 0, 0, 0]
                }
                LinearRowsCompact(a, b, w) => {
                    if self.weights.get(w as usize).is_none_or(|span| {
                        !span.compact
                            || span.tile
                            || span.q4k_c1
                            || span.q4k_hdr
                            || span.cols > 6144
                    }) {
                        return Err(invalid);
                    }
                    [8, a, b, weight(w)?, 5, 0, 0, 0]
                }
            });
        }
        Ok(words.into_iter().flat_map(u32::to_le_bytes).collect())
    }
}

/// Choose the initial progressive KV allocation capacity. Avoids a one-time
/// reallocation right after a 32K prompt when `capacity` only adds modest
/// generation headroom (`<= 40,960`).
#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) fn progressive_initial_kv_cap(capacity: u32, kv_eager: bool) -> u32 {
    if !kv_eager && capacity > 40_960 {
        32_768
    } else {
        capacity
    }
}

/// Choose the next progressive KV allocation capacity when `needed` exceeds
/// `kv_alloc_cap`. Avoids stopping at 64K when `capacity` only adds modest
/// generation headroom (`<= 73,728`).
#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) fn progressive_next_kv_cap(capacity: u32, needed: u32) -> u32 {
    if needed <= 65_536 && capacity > 73_728 {
        65_536
    } else {
        capacity.min(131_072)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_q4_row(blk_seed: u32) -> Vec<u8> {
        let s = [1u8, 2, 7, 12, 25, 32, 56, 63];
        let m = [0u8, 3, 4, 15, 19, 37, 54, 62];
        let mut row = vec![0u8; 144];
        row[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        row[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
        for g in 0..4 {
            row[4 + g] = s[g] | ((s[g + 4] >> 4) << 6);
            row[8 + g] = m[g] | ((m[g + 4] >> 4) << 6);
            row[12 + g] = (s[g + 4] & 15) | ((m[g + 4] & 15) << 4);
        }
        for g in 0..8 {
            for i in 0..32 {
                let v = ((3 * g + 5 * i + blk_seed as usize) & 15) as u8;
                row[16 + 32 * (g / 2) + i] |= v << (4 * (g % 2));
            }
        }
        row
    }
    fn raw_q6_row(blk_seed: u32) -> Vec<u8> {
        let mut row = vec![0u8; 210];
        row[208..210].copy_from_slice(&0x3400u16.to_le_bytes());
        for g in 0..16 {
            row[192 + g] = (g as i8 - 9) as u8;
        }
        for g in 0..8 {
            for i in 0..32 {
                let v = ((13 * g + 5 * i + blk_seed as usize) & 63) as usize;
                row[64 * (g / 4) + 32 * (g % 2) + i] |= ((v & 15) as u8) << (4 * ((g % 4) / 2));
                row[128 + 32 * (g / 4) + i] |= ((v >> 4) as u8) << (2 * (g % 4));
            }
        }
        row
    }

    #[test]
    fn tile_sizes_match_round3_manifest() {
        assert_eq!(tile_bytes(WeightKind::Q4K, 2048), Some(40_960));
        assert_eq!(tile_bytes(WeightKind::Q6K, 2048), Some(57_344));
        assert_eq!(tile_bytes(WeightKind::Q4K, 6144), Some(122_880));
        assert_eq!(tile_bytes(WeightKind::Q6K, 6144), Some(172_032));
        assert_eq!(
            tile_span_bytes(WeightKind::Q4K, 2048, 6144),
            Some(7_864_320)
        );
        assert_eq!(
            tile_span_bytes(WeightKind::Q6K, 2048, 130_560),
            Some(233_963_520)
        );
        assert_eq!(tile_span_bytes(WeightKind::Q4K, 2048, 30), None);
        assert_eq!(tile_bytes(WeightKind::Q4K, 200), None);
    }

    #[test]
    fn tile_conversion_preserves_codes_and_dequant() {
        let cols = 512u32;
        let nb = (cols / 256) as usize;
        let groups = (cols / 32) as usize;
        let mut raw4 = Vec::new();
        for r in 0..32 {
            for b in 0..nb {
                raw4.extend_from_slice(&raw_q4_row((r * 7 + b * 3) as u32));
            }
        }
        let tb4 = tile_bytes(WeightKind::Q4K, cols).unwrap();
        let mut tile4 = vec![0u8; tb4];
        tile_convert_chunk(WeightKind::Q4K, cols, &raw4, &mut tile4);
        let hread = |p: &[u8]| f16_value(u16::from_le_bytes([p[0], p[1]]));
        for r in 0..32usize {
            for g in 0..groups {
                let b = g / 8;
                let gb = g % 8;
                let blk = &raw4[r * nb * 144 + b * 144..r * nb * 144 + (b + 1) * 144];
                let d = hread(&blk[0..2]);
                let m = hread(&blk[2..4]);
                let s = q4_scale(&blk[4..16], gb);
                let n = q4_min(&blk[4..16], gb);
                let grp = &tile4[g * TILE_Q4_GROUP_BYTES..(g + 1) * TILE_Q4_GROUP_BYTES];
                let sf = hread(&grp[4 * r..4 * r + 2]);
                let mn = hread(&grp[4 * r + 2..4 * r + 4]);
                for idx in 0..32usize {
                    let j = idx / 8;
                    let tt = (idx % 8) / 2;
                    let p = idx % 2;
                    let word = u32::from_le_bytes(
                        grp[128 + j * 128 + 4 * r..128 + j * 128 + 4 * r + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let qt = ((word >> (8 * tt + 4 * p)) & 15) as i32;
                    let qo = ((blk[16 + 32 * (gb / 2) + idx] >> (4 * (gb % 2))) & 15) as i32;
                    assert_eq!(qt, qo);
                    let ov = d * f32::from(s) * qo as f32 - m * f32::from(n);
                    let tv = sf * qt as f32 - mn;
                    let tol = 2e-3 * (sf * qt as f32).abs().max(0.0) + 2e-3 * mn.abs() + 1e-6;
                    assert!((tv - ov).abs() <= tol, "q4 mismatch r={r} g={g} i={idx}");
                }
            }
        }

        let mut raw6 = Vec::new();
        for r in 0..32 {
            for b in 0..nb {
                raw6.extend_from_slice(&raw_q6_row((r * 5 + b * 11) as u32));
            }
        }
        let tb6 = tile_bytes(WeightKind::Q6K, cols).unwrap();
        let mut tile6 = vec![0u8; tb6];
        tile_convert_chunk(WeightKind::Q6K, cols, &raw6, &mut tile6);
        for r in 0..32usize {
            for g in 0..groups {
                let b = g / 8;
                let gb = g % 8;
                let blk = &raw6[r * nb * 210 + b * 210..r * nb * 210 + (b + 1) * 210];
                let d = hread(&blk[208..210]);
                let grp = &tile6[g * TILE_Q6_GROUP_BYTES..(g + 1) * TILE_Q6_GROUP_BYTES];
                for idx in 0..32usize {
                    let j = idx / 8;
                    let tt = (idx % 8) / 2;
                    let p = idx % 2;
                    let h = j / 2;
                    let cj = j % 2;
                    let sbase = 128 + h * 384;
                    let lowword = u32::from_le_bytes(
                        grp[sbase + cj * 128 + 4 * r..sbase + cj * 128 + 4 * r + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let lowv = if p == 0 {
                        (lowword >> (8 * tt)) & 15
                    } else {
                        (lowword >> (8 * tt + 4)) & 15
                    };
                    let hp = &grp[sbase + 256 + 4 * r..sbase + 256 + 4 * r + 4];
                    let hb = if p == 0 { hp[2 * cj] } else { hp[2 * cj + 1] };
                    let ut = (lowv | (((hb >> (2 * tt)) & 3) as u32) << 4) as i32;
                    let uo = i32::from(q6_orig_u(blk, gb, idx));
                    assert_eq!(ut, uo);
                    let sf = hread(&grp[4 * r + 2 * h..4 * r + 2 * h + 2]);
                    let sc = blk[192 + 2 * gb + h] as i8 as f32;
                    let ov = d * sc * (uo - 32) as f32;
                    let tv = sf * (uo - 32) as f32;
                    let tol = 2e-3 * tv.abs() + 1e-6;
                    assert!((tv - ov).abs() <= tol, "q6 mismatch r={r} g={g} i={idx}");
                }
            }
        }
    }

    #[test]
    fn cache_header_v3_validation_rejects_stale_or_corrupt_identity() {
        let shards = [4096u32, 8192u32, 16384u32];
        let total_len =
            CACHE_HEADER_BYTES as u64 + shards.iter().map(|&s| u64::from(s)).sum::<u64>();
        let hdr = encode_cache_header(
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_dddd,
            100,
            50,
            &shards,
        );
        assert!(validate_cache_header(
            &hdr,
            total_len,
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_dddd,
            &shards,
        ));

        // Reject old v2 cache headers.
        let mut v2 = hdr;
        v2[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(!validate_cache_header(
            &v2,
            total_len,
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_dddd,
            &shards,
        ));
        // Reject layout hash mismatch.
        assert!(!validate_cache_header(
            &hdr,
            total_len,
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_ddde,
            &shards,
        ));
        // Reject GGUF hash mismatch.
        assert!(!validate_cache_header(
            &hdr,
            total_len,
            123456,
            0x1111_2222_3333_4445,
            0xaaaa_bbbb_cccc_dddd,
            &shards,
        ));
        // Reject shard size mismatch and truncated file.
        assert!(!validate_cache_header(
            &hdr,
            total_len,
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_dddd,
            &[4096, 8192, 16385],
        ));
        assert!(!validate_cache_header(
            &hdr,
            total_len - 1,
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_dddd,
            &shards,
        ));
        // Reject more than CACHE_MAX_SHARDS shards.
        let too_many = [4096u32; CACHE_MAX_SHARDS + 1];
        assert!(!validate_cache_header(
            &hdr,
            total_len,
            123456,
            0x1111_2222_3333_4444,
            0xaaaa_bbbb_cccc_dddd,
            &too_many,
        ));
    }

    #[test]
    fn graph_layout_hash_changes_with_span_layout_flags() {
        let make = |compact: bool| Graph {
            slots: vec![2048],
            weights: vec![WeightSpan {
                offset: 128,
                cols: 2048,
                rows: 64,
                kind: WeightKind::Q4K,
                bytes: 8 * 144 * 64,
                q4k_c1: !compact,
                q4k_hdr: false,
                tile: false,
                compact,
            }],
            ops: Vec::new(),
            output_suffix: 0,
            output: 0,
            vocab: 2048,
            capacity: 512,
            caches: 1,
            kv_width: 256,
            head_dim: 128,
            rms_eps: 1e-6,
            rope_theta: 5_000_000.0,
        };
        assert_ne!(
            graph_layout_hash(&make(true)),
            graph_layout_hash(&make(false))
        );
    }

    #[test]
    fn progressive_kv_cap_avoids_headroom_boundary_realloc() {
        assert_eq!(progressive_initial_kv_cap(512, false), 512);
        assert_eq!(progressive_initial_kv_cap(32_768, false), 32_768);
        assert_eq!(progressive_initial_kv_cap(32_896, false), 32_896);
        assert_eq!(progressive_initial_kv_cap(33_024, false), 33_024);
        assert_eq!(progressive_initial_kv_cap(40_960, false), 40_960);
        assert_eq!(progressive_initial_kv_cap(65_536, false), 32_768);
        assert_eq!(progressive_initial_kv_cap(65_792, false), 32_768);
        assert_eq!(progressive_initial_kv_cap(131_072, false), 32_768);
        assert_eq!(progressive_initial_kv_cap(131_072, true), 131_072);

        assert_eq!(progressive_next_kv_cap(65_536, 32_769), 65_536);
        assert_eq!(progressive_next_kv_cap(65_792, 32_769), 65_792);
        assert_eq!(progressive_next_kv_cap(73_728, 65_536), 73_728);
        assert_eq!(progressive_next_kv_cap(131_072, 32_769), 65_536);
        assert_eq!(progressive_next_kv_cap(131_072, 65_537), 131_072);
    }
}
