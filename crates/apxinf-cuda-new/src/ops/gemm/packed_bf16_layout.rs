//! Lossless BF16 warp records shared by fixed-geometry packed projections.
const LANES: usize = 32;
const WORDS_PER_RECORD: usize = 96;
const RAW: u32 = 1 << 31;
#[cfg(test)]
const HIGH_MASK: u32 = 0x8787_8787;

type Fragment = [[u16; 8]; LANES];

#[derive(Clone, Copy)]
pub(super) enum Layout<'a> {
    GateUp { gate: &'a [u16], up: &'a [u16] },
    Down { weight: &'a [u16] },
    Qkv { weight: &'a [u16] },
}

impl Layout<'_> {
    fn valid(self) -> bool {
        match self {
            Self::GateUp { gate, up } => gate.len() == 3072 * 768 && up.len() == gate.len(),
            Self::Down { weight } => weight.len() == 768 * 3072,
            Self::Qkv { weight } => weight.len() == 2304 * 768,
        }
    }

    fn records(self) -> usize {
        match self {
            Self::GateUp { .. } => 96 * 48 * 4,
            Self::Down { .. } => 3 * 24 * 64 * 2,
            Self::Qkv { .. } => 72 * 48 * 2,
        }
    }

    fn fragment(self, record: usize) -> Fragment {
        let (n0, k0, n_second, k_stride, weights) = match self {
            Self::GateUp { gate, up } => {
                let (tile, kt, warp) = (record / (48 * 4), record / 4 % 48, record % 4);
                (tile * 32 + warp * 8, kt * 16, 0, 768, [gate, up])
            }
            Self::Qkv { weight } => {
                // Checkpoint rows are [Q | K | V]. Each CTA owns 32 columns,
                // and each warp owns two adjacent N8 fragments.
                let (tile, kt, warp) = (record / (48 * 2), record / 2 % 48, record % 2);
                (tile * 32 + warp * 16, kt * 16, 8, 768, [weight; 2])
            }
            Self::Down { weight } => {
                let (tile, kt, warp) = (record / (64 * 2), record / 2 % 64, record % 2);
                let (split, cta) = (tile / 24, tile % 24);
                (cta * 32 + warp * 16, split * 1024 + kt * 16, 8, 3072, [weight; 2])
            }
        };
        std::array::from_fn(|lane| {
            std::array::from_fn(|i| {
                let branch = i / 4;
                let n = n0 + lane / 4 + branch * n_second;
                let k = k0 + 2 * (lane % 4) + 8 * (i / 2 % 2) + i % 2;
                weights[branch][n * k_stride + k]
            })
        })
    }
}

fn words(fragment: &Fragment) -> impl Iterator<Item = u16> + '_ {
    fragment.iter().flatten().copied()
}

/// Word stream: one header per record, then fixed 96-word slots, then dense
/// raw fragments in encounter order. The owning upload must preserve 16-byte
/// alignment at the base (both section offsets are already multiples of 16).
pub(super) fn pack(layout: Layout<'_>) -> Option<Vec<u32>> {
    if !layout.valid() {
        return None;
    }
    let records = layout.records();
    let mut stream = vec![0; records * (1 + WORDS_PER_RECORD)];
    let mut raw_index = 0;
    for rec in 0..records {
        let fragment = layout.fragment(rec);
        let (mut min, mut max) = (127, 0);
        for v in words(&fragment) {
            let high_magnitude = (v >> 8) & 0x7f;
            min = min.min(high_magnitude);
            max = max.max(high_magnitude);
        }
        if max - min > 7 {
            stream[rec] = RAW | raw_index;
            raw_index += 1;
            for lane in &fragment {
                stream.extend(lane.chunks_exact(2).map(|p| u32::from(p[0]) | (u32::from(p[1]) << 16)));
            }
        } else {
            stream[rec] = u32::from(min) * 0x0101_0101;
            let base = records + rec * WORDS_PER_RECORD;
            for (lane, &row) in fragment.iter().enumerate() {
                let low = row.map(|v| v as u8);
                let high = row.map(|v| ((v >> 8) - min) as u8);
                let word = |v: &[u8]| u32::from_le_bytes(v.try_into().unwrap());
                stream[base + 2 * lane] = word(&low[..4]);
                stream[base + 2 * lane + 1] = word(&low[4..]);
                stream[base + 64 + lane] = word(&high[..4]) | word(&high[4..]).rotate_left(4);
            }
        }
    }
    Some(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(stream: &[u32], records: usize, rec: usize, lane: usize) -> [u16; 8] {
        let header = stream[rec];
        if header & RAW != 0 {
            let raw = (header & !RAW) as usize;
            let start = records * 97 + raw * 128 + lane * 4;
            return std::array::from_fn(|i| (stream[start + i / 2] >> (16 * (i % 2))) as u16);
        }
        let start = records + rec * 96;
        let planes = stream[start + 64 + lane];
        let hi = [planes & HIGH_MASK, planes.rotate_right(4) & HIGH_MASK].map(|v| (v + header).to_le_bytes());
        let lo = [stream[start + 2 * lane], stream[start + 2 * lane + 1]].map(u32::to_le_bytes);
        std::array::from_fn(|i| u16::from_le_bytes([lo[i / 4][i % 4], hi[i / 4][i % 4]]))
    }

    fn input(n: usize, k: usize, salt: usize) -> Vec<u16> {
        // Include signed zero, subnormal, infinities and NaN payloads. Most warp
        // fragments compress; selected fragments exercise raw-tail indexing.
        (0..n * k).map(|i| {
            let (row, col) = (i / k, i % k);
            if (row / 8 + col / 16) % 53 == 0 && (row + col) % 3 == 0 {
                [0x8000, 0x0001, 0x7f80, 0xff80, 0x7fc1, 0xff8b][(i + salt) % 6]
            } else {
                let sign = ((row ^ col ^ salt) & 1) << 15;
                (sign | ((56 + (row + col + salt) % 8) << 8) | ((row * 59 + col * 17 + salt) & 255)) as u16
            }
        }).collect()
    }

    #[test]
    fn gate_up_round_trip_in_kernel_lane_order() {
        let (gate, up) = (input(3072, 768, 0), input(3072, 768, 1));
        let layout = Layout::GateUp { gate: &gate, up: &up };
        let stream = pack(layout).unwrap();
        let mut raw = 0;
        for cta in 0..96 {
            for k_tile in 0..48 {
                for warp in 0..4 {
                    let rec = (cta * 48 + k_tile) * 4 + warp;
                    check_index(&stream, rec, &mut raw);
                    for n in 0..8 {
                        for k_pair in 0..4 {
                            let n_ckpt = cta * 32 + warp * 8 + n;
                            let k_ckpt = k_tile * 16 + k_pair * 2;
                            let actual = decode(&stream, layout.records(), rec, n * 4 + k_pair);
                            for (branch, source) in [&gate, &up].into_iter().enumerate() {
                                for (fragment, k) in [k_ckpt, k_ckpt + 1, k_ckpt + 8, k_ckpt + 9].into_iter().enumerate() {
                                    assert_eq!(actual[branch * 4 + fragment], source[n_ckpt * 768 + k]);
                                }
                            }
                        }
                    }
                }
            }
        }
        check_tail(&stream, layout.records(), raw);
    }

    #[test]
    fn down_round_trip_in_split_and_kernel_lane_order() {
        let weight = input(768, 3072, 2);
        let layout = Layout::Down { weight: &weight };
        let stream = pack(layout).unwrap();
        let mut raw = 0;
        for split in 0..3 {
            for cta in 0..24 {
                for k_tile in 0..64 {
                    for warp in 0..2 {
                        let rec = ((split * 24 + cta) * 64 + k_tile) * 2 + warp;
                        check_index(&stream, rec, &mut raw);
                        for n in 0..8 {
                            for k_pair in 0..4 {
                                let n0 = cta * 32 + warp * 16 + n;
                                let stride = split * 1024 + k_tile * 16 + k_pair * 2;
                                let actual = decode(&stream, layout.records(), rec, n * 4 + k_pair);
                                for (branch, n) in [n0, n0 + 8].into_iter().enumerate() {
                                    for (fragment, k) in [stride, stride + 1, stride + 8, stride + 9].into_iter().enumerate() {
                                        assert_eq!(actual[branch * 4 + fragment], weight[n * 3072 + k]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        check_tail(&stream, layout.records(), raw);
    }

    #[test]
    fn qkv_round_trip_in_projection_and_lane_order() {
        let weight = input(2304, 768, 5);
        let layout = Layout::Qkv { weight: &weight };
        let records = layout.records();
        let stream = pack(layout).unwrap();
        let mut raw = 0;
        let mut seen = vec![false; weight.len()];
        for record in 0..records {
            check_index(&stream, record, &mut raw);
            let cta = record / 96;
            let projection = cta / 24;
            let column = (cta % 24) * 32 + (record % 2) * 16;
            let depth = (record % 96) / 2 * 16;
            for lane in 0..LANES {
                let words = decode(&stream, records, record, lane);
                for (i, value) in words.into_iter().enumerate() {
                    let n = projection * 768 + column + lane / 4 + (i / 4) * 8;
                    let k = depth + (i % 4 / 2) * 8 + (lane % 4) * 2 + i % 2;
                    let offset = n * 768 + k;
                    assert!(!std::mem::replace(&mut seen[offset], true));
                    assert_eq!(value, weight[offset]);
                }
            }
        }
        assert!(seen.into_iter().all(|address| address));
        check_tail(&stream, records, raw);
    }

    fn check_index(stream: &[u32], rec: usize, raw: &mut usize) {
        if stream[rec] & RAW != 0 {
            assert_eq!((stream[rec] & !RAW) as usize, *raw);
            *raw += 1;
        }
    }

    fn check_tail(stream: &[u32], records: usize, raw: usize) {
        assert!(0 < raw && raw < records);
        assert_eq!(stream.len(), records * 97 + raw * 128);
        assert_eq!((records * 4) % 16, 0);
        assert_eq!((records * 97 * 4) % 16, 0);
    }

    #[test]
    fn product_store_and_down_load_agree_on_all_split_offsets() {
        const M: usize = 10;
        const K: usize = 3072;
        // The gate kernel writes BF16 pairs in N8/row/K8 order. Label each
        // element with its logical row-major position to detect swaps.
        let mut product = vec![usize::MAX; M * K];
        for n in (0..K).step_by(2) {
            for row in 0..M {
                let start = ((n / 8) * M + row) * 8 + n % 8;
                assert_eq!(product[start], usize::MAX);
                assert_eq!(product[start + 1], usize::MAX);
                product[start..start + 2].copy_from_slice(&[row * K + n, row * K + n + 1]);
            }
        }
        // R220 copies one contiguous split into [64 K16][2 halves][10 rows][8 K].
        for (split, slab) in product.chunks_exact(M * 1024).enumerate() {
            for (k8, tile) in slab.chunks_exact(M * 8).enumerate() {
                let k = split * 1024 + k8 * 8;
                for (row, vector) in tile.chunks_exact(8).enumerate() {
                    for (offset, position) in vector.iter().enumerate() {
                        assert_eq!(*position, row * K + k + offset);
                    }
                }
            }
        }
    }

    #[test]
    fn reject_invalid_checkpoint_dimensions() {
        assert!(pack(Layout::GateUp { gate: &[], up: &[] }).is_none());
        assert!(pack(Layout::Down { weight: &[0] }).is_none());
    }
}
