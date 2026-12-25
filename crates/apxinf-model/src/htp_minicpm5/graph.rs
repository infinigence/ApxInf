//! Family owns checkpoint names and graph order. Backend sees only a bounded op tape.
use super::gguf::{Checkpoint, F32, Q4_K, Q6_K};
use apxinf_htp::{Graph, Op, WeightKind, WeightSpan};
use std::{collections::BTreeSet, io, path::Path};

pub(super) const VOCAB: u32 = 130560;
pub(super) const CAP: u32 = 512;
pub(super) const MAX_CAP: u32 = 131_072;
/// Maximum prompt tokens evaluated per full-logits HTP `forward` RPC
/// (matches `apxinf_htp::MAX_BATCH` and the native service's 64-token
/// full-logits cap). Last-row `prefill` may use `apxinf_htp::WIDE_BATCH`
/// (512 tokens, native service wide cap) for wider weight passes.
pub(super) const MAX_BATCH: usize = 64;
const D: u32 = 2048;
const F: u32 = 6144;
const HEAD: u32 = 128;
const QH: u32 = 16;
const KH: u32 = 2;
const L: u32 = 42;
const KV: u32 = HEAD * KH;
const ACT: u32 = 12;
const BUFFER_SIZES: [u32; ACT as usize] = [D, D, D, KV, KV, D, D, F, F, D, D, VOCAB];

pub(super) fn load(path: &Path, capacity: u32) -> io::Result<(std::fs::File, Graph)> {
    let checkpoint = Checkpoint::open(path)?;
    checkpoint.require_text("general.architecture", "llama")?;
    for (k, v) in [
        ("llama.block_count", L),
        ("llama.embedding_length", D),
        ("llama.feed_forward_length", F),
        ("llama.context_length", 131072),
        ("llama.attention.head_count", QH),
        ("llama.attention.head_count_kv", KH),
        ("llama.rope.dimension_count", HEAD),
        ("tokenizer.ggml.bos_token_id", 0),
        ("tokenizer.ggml.eos_token_id", 1),
    ] {
        checkpoint.require_u32(k, v)?;
    }
    checkpoint.require_f32("llama.rope.freq_base", 5_000_000.)?;
    checkpoint.require_f32("llama.attention.layer_norm_rms_epsilon", 1e-6)?;
    let quant_gate = std::env::var("APXINF_HTP_QUANT_GATE").as_deref() == Ok("1");
    let use_tile = std::env::var("APXINF_HTP_TILE").as_deref() != Ok("0");
    let use_repack = use_tile && std::env::var("APXINF_HTP_REPACK").as_deref() != Ok("0");
    let tile_layout: u8 = if use_repack { 5 } else { 4 };
    let mut weights = Vec::new();
    let last_c1 = std::cell::Cell::new(false);
    let mut w = |name: &str, d, n, types: &[u32], layout: u8| -> io::Result<u32> {
        let layout = if layout == 4 && !use_tile {
            3
        } else if layout == 4 && use_repack {
            5
        } else {
            layout
        };
        let i = weights.len() as u32;
        let w = checkpoint.weight(name, d, n, types)?;
        let kind = match w.kind {
            F32 => WeightKind::F32,
            Q4_K => WeightKind::Q4K,
            Q6_K => WeightKind::Q6K,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported HTP dtype",
                ))
            }
        };
        let q4k_c1 = (layout == 1 || layout == 3) && kind == WeightKind::Q4K;
        let tile = layout == 4 && matches!(kind, WeightKind::Q4K | WeightKind::Q6K);
        let compact = layout == 5 && matches!(kind, WeightKind::Q4K | WeightKind::Q6K);
        last_c1.set(q4k_c1);
        weights.push(WeightSpan {
            offset: w.offset,
            cols: w.cols,
            rows: w.rows,
            bytes: w.bytes,
            kind,
            q4k_c1,
            q4k_hdr: layout == 2 && kind == WeightKind::Q4K,
            tile,
            compact,
        });
        Ok(i)
    };
    let emb = w("token_embd.weight", D, VOCAB, &[Q4_K], 0)?;
    let norm = w("output_norm.weight", D, 1, &[F32], 0)?;
    let head = w(
        "output.weight",
        D,
        VOCAB,
        &[Q6_K],
        if use_tile { 4 } else { 0 },
    )?;
    let mut tape = vec![Op::Gather(0, emb)];
    for layer in 0..L {
        let mut w = |name, d, n, types: &[u32], layout| {
            w(&format!("blk.{layer}.{name}.weight"), d, n, types, layout)
        };
        let an = w("attn_norm", D, 1, &[F32], 0)?;
        let q_layout = if use_tile { 4 } else { 3 };
        let q = w("attn_q", D, D, &[Q4_K], q_layout)?;
        let k = w("attn_k", D, KV, &[Q4_K], q_layout)?;
        let v = w("attn_v", D, KV, &[Q4_K, Q6_K], if use_tile { 4 } else { 0 })?;
        let o = w("attn_output", D, D, &[Q4_K], q_layout)?;
        let fnorm = w("ffn_norm", D, 1, &[F32], 0)?;
        let gate = w(
            "ffn_gate",
            D,
            F,
            &[Q4_K],
            if use_tile {
                4
            } else if quant_gate {
                2
            } else {
                3
            },
        )?;
        let up = w("ffn_up", D, F, &[Q4_K], q_layout)?;
        let down = w("ffn_down", F, D, &[Q4_K, Q6_K], q_layout)?;
        let down_c1 = last_c1.get();
        let (q_op, k_op, v_op, o_op, gate_op, up_op, down_op, head_op) = if tile_layout == 5 {
            (
                Op::LinearRowsCompact(2, 1, q),
                Op::LinearRowsCompact(3, 1, k),
                Op::LinearRowsCompact(4, 1, v),
                Op::LinearRowsCompact(6, 5, o),
                Op::LinearRowsCompact(7, 1, gate),
                Op::LinearRowsCompact(8, 1, up),
                Op::LinearRowsCompact(9, 7, down),
                Op::LinearRowsCompact(11, 10, head),
            )
        } else if use_tile {
            (
                Op::LinearRowsTile(2, 1, q),
                Op::LinearRowsTile(3, 1, k),
                Op::LinearRowsTile(4, 1, v),
                Op::LinearRowsTile(6, 5, o),
                Op::LinearRowsTile(7, 1, gate),
                Op::LinearRowsTile(8, 1, up),
                Op::LinearRowsTile(9, 7, down),
                Op::LinearRowsTile(11, 10, head),
            )
        } else {
            let gate_op = if quant_gate {
                Op::LinearRowsQ8(7, 1, gate)
            } else {
                Op::LinearRowsQ8C1(7, 1, gate)
            };
            let down_op = if down_c1 {
                Op::LinearRowsQ8C1(9, 7, down)
            } else {
                Op::LinearRows(9, 7, down)
            };
            (
                Op::LinearRowsQ8C1(2, 1, q),
                Op::LinearRowsQ8C1(3, 1, k),
                Op::Linear(4, 1, v),
                Op::LinearRowsQ8C1(6, 5, o),
                gate_op,
                Op::LinearRowsQ8C1(8, 1, up),
                down_op,
                Op::LinearRows(11, 10, head),
            )
        };
        tape.extend([
            Op::Rms(1, 0, an, D),
            q_op,
            k_op,
            v_op,
            Op::RopeCache {
                q: 2,
                k: 3,
                v: 4,
                layer,
                q_heads: QH,
                kv_heads: KH,
                dim: HEAD,
            },
            Op::Gqa {
                dst: 5,
                q: 2,
                layer,
                q_heads: QH,
                kv_heads: KH,
                dim: HEAD,
            },
            o_op,
            Op::Add(0, 6, D),
            Op::Rms(1, 0, fnorm, D),
            gate_op,
            up_op,
            Op::SwiGlu(7, 8, F),
            down_op,
            Op::Add(0, 9, D),
        ]);
    }
    // Output suffix is dispatched only for requested positions.
    let suffix = tape.len() as u32;
    let head_op = if tile_layout == 5 {
        Op::LinearRowsCompact(11, 10, head)
    } else if use_tile {
        Op::LinearRowsTile(11, 10, head)
    } else {
        Op::LinearRows(11, 10, head)
    };
    tape.extend([Op::Rms(10, 0, norm, D), head_op]);
    let known: BTreeSet<_> = weights.iter().map(|w| w.offset).collect();
    if known.len() != weights.len() || checkpoint.count() != weights.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unexpected weight directory: {:?}",
                checkpoint.find_unknown(&known)
            ),
        ));
    }
    Ok((
        checkpoint.file,
        Graph {
            slots: BUFFER_SIZES.to_vec(),
            weights,
            ops: tape,
            output_suffix: suffix as usize,
            output: 11,
            vocab: VOCAB,
            capacity,
            caches: L,
            kv_width: KV,
            head_dim: HEAD,
            rms_eps: 1e-6,
            rope_theta: 5_000_000.,
        },
    ))
}
