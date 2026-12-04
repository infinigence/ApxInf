//! Host rotary tables that depend only on the checkpoint and a row count.
use crate::cuda_minimax_h3_shared::geometry::*;

/// Rotary table of the text encoder for positions `0..rows`: FP32 `[rows, 2, TE_HEAD_DIM / 2]`, cosine then sine, plain
/// half-split rotation over all 128 channels of a head (text-only input takes ComfyUI's non-interleaved branch).
/// `inv_freq[c] = 1 / theta^(2c / head_dim)` in FP32 like `precompute_freqs_cis`.
pub(crate) fn text_rope_table(rows: usize) -> Vec<f32> {
    const HALF: usize = TE_HEAD_DIM / 2;
    let inv_freq: Vec<f32> = (0..HALF)
        .map(|c| 1.0 / TE_ROPE_THETA.powf((2 * c) as f32 / TE_HEAD_DIM as f32))
        .collect();
    let mut table = vec![0.0f32; rows * 2 * HALF];
    for row in 0..rows {
        let (cos, sin) = table[row * 2 * HALF..(row + 1) * 2 * HALF].split_at_mut(HALF);
        for c in 0..HALF {
            let angle = row as f32 * inv_freq[c];
            cos[c] = angle.cos();
            sin[c] = angle.sin();
        }
    }
    table
}

#[cfg(test)]
mod text_tests {
    use super::*;

    #[test]
    fn text_rope_table_is_the_half_split_rotation_at_theta_5e6() {
        let table = text_rope_table(5);
        assert_eq!(table.len(), 5 * 128);
        let row = |r: usize| &table[r * 128..(r + 1) * 128];
        // position 0: identity
        assert!(row(0)[..64].iter().all(|c| *c == 1.0) && row(0)[64..].iter().all(|s| *s == 0.0));
        // channel 0 has inverse frequency 1, so position 3 rotates by exactly 3 radians
        assert!((row(3)[0] - 3f32.cos()).abs() < 1e-6 && (row(3)[64] - 3f32.sin()).abs() < 1e-6);
        // the last pair's inverse frequency is theta^(-126/128), about 2e-7 rad per position, so it is nearly identity at position 4
        let last = 5_000_000f32.powf(-126.0 / 128.0);
        assert!((row(4)[63] - (4.0 * last).cos()).abs() < 1e-6 && last < 3e-7);
    }
}
