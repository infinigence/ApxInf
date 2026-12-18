//! Host-side n-gram copy proposals for exact verify.
//!
//! Matching policy follows the Stage-4 offline engine's `mk_draft.py:ngram`:
//! find the longest earlier occurrence of the suffix that ends at the anchor
//! and propose what followed it.

/// Propose `n` tokens copied from the sequence's own history.
///
/// `hist` is every token whose KV is in the cache plus the anchor as its last
/// element. The match is the longest earlier occurrence (at least `min_match`
/// tokens, capped at `max_match`, the most recent among equals) of the suffix
/// ending at the anchor. Its continuation is read periodically when it runs
/// into the end of the history. Returns `None` when no such match exists.
pub(crate) fn ngram_copy_proposal(
    hist: &[u32],
    n: usize,
    min_match: usize,
    max_match: usize,
) -> Option<Vec<u32>> {
    let len = hist.len();
    if len < min_match + 1 {
        return None;
    }
    let anchor = len - 1;
    let (mut best_len, mut best_pos) = (0usize, 0usize);
    for j in (0..anchor).rev() {
        if hist[j] != hist[anchor] {
            continue;
        }
        let m = 1 + (1..max_match)
            .take_while(|&d| d <= j && hist[j - d] == hist[anchor - d])
            .count();
        if m > best_len {
            (best_len, best_pos) = (m, j);
            if m >= max_match {
                break;
            }
        }
    }
    if best_len == 0 || best_len < min_match {
        return None;
    }
    let period = anchor - best_pos;
    Some((0..n).map(|i| hist[best_pos + 1 + i % period]).collect())
}

#[cfg(test)]
mod tests {
    use super::ngram_copy_proposal;

    /// Line-for-line port of `mk_draft.py:ngram`, kept as ground truth.
    fn reference(hist: &[u32], min_match: usize, n: usize, max_match: usize) -> Option<Vec<u32>> {
        let l = hist.len();
        if l < min_match + 1 {
            return None;
        }
        let cand: Vec<usize> = (0..l - 1).filter(|&j| hist[j] == hist[l - 1]).collect();
        if cand.is_empty() {
            return None;
        }
        let (mut best, mut bj) = (0usize, -1i64);
        for &j in cand.iter().rev() {
            let mut m = 1usize;
            while m < max_match && j as i64 - m as i64 >= 0 && hist[j - m] == hist[l - 1 - m] {
                m += 1;
            }
            if m > best {
                best = m;
                bj = j as i64;
                if m >= max_match {
                    break;
                }
            }
        }
        if best < min_match {
            return None;
        }
        let bj = bj as usize;
        let period = l - 1 - bj;
        Some((0..n).map(|i| hist[bj + 1 + (i % period)]).collect())
    }

    #[test]
    fn ngram_copies_continuation_of_longest_match() {
        // Suffix [1 2 3 4 5] occurs earlier at positions 0..=4, followed by 6 7 8.
        let hist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5];
        assert_eq!(ngram_copy_proposal(&hist, 3, 5, 24), Some(vec![6, 7, 8]));
    }

    #[test]
    fn ngram_wraps_periodically_at_history_end() {
        // Period-2 run: the best match sits one period back, so the copy repeats.
        let hist = [7, 8, 7, 8, 7, 8, 7, 8];
        assert_eq!(ngram_copy_proposal(&hist, 5, 5, 24), Some(vec![7, 8, 7, 8, 7]));
    }

    #[test]
    fn ngram_requires_min_match() {
        let hist = [9, 1, 2, 3, 4, 0, 1, 2, 3, 4];
        // The earlier occurrence matches 4 tokens; 5 are required.
        assert_eq!(ngram_copy_proposal(&hist, 3, 5, 24), None);
        assert_eq!(ngram_copy_proposal(&hist, 3, 4, 24), Some(vec![0, 1, 2]));
        assert_eq!(ngram_copy_proposal(&[1, 2, 3], 3, 5, 24), None);
    }

    #[test]
    fn ngram_tie_picks_most_recent() {
        // Two 5-token matches of [1 2 3 4 5]: one followed by 10, a later one by 20.
        let hist = [1, 2, 3, 4, 5, 10, 1, 2, 3, 4, 5, 20, 1, 2, 3, 4, 5];
        assert_eq!(ngram_copy_proposal(&hist, 1, 5, 24), Some(vec![20]));
    }

    #[test]
    fn ngram_matches_reference_on_random_histories() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut some = 0;
        for _ in 0..200 {
            let len = 1 + (next() % 300) as usize;
            let vocab = 2 + (next() % 6) as u32;
            let hist: Vec<u32> = (0..len).map(|_| (next() % vocab as u64) as u32).collect();
            let n = 1 + (next() % 7) as usize;
            let min_match = 1 + (next() % 8) as usize;
            let max_match = min_match + (next() % 24) as usize;
            let want = reference(&hist, min_match, n, max_match);
            some += want.is_some() as usize;
            assert_eq!(
                ngram_copy_proposal(&hist, n, min_match, max_match),
                want,
                "len={len} n={n} min={min_match} max={max_match}"
            );
        }
        assert!(some > 50, "random cases rarely matched ({some}/200)");
    }
}
