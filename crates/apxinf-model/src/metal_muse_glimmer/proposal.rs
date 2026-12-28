//! Build a bounded proposal tree and follow only edges confirmed by the target.
use super::dflash::err;
use apxinf_core::Result;

pub(super) struct ProposalTree {
    // Row zero is the incoming bonus and its own parent.
    pub(super) tokens: Vec<u32>,
    pub(super) parents: Vec<usize>,
}

struct Edge {
    parent: usize,
    token: u32,
    log_prob: f32,
}

impl ProposalTree {
    /// Keep the best linear proposal, then fill spare rows by conditional path probability.
    pub(super) fn build(
        anchor: u32,
        depth: usize,
        budget: usize,
        mut score: impl FnMut(usize, u32) -> Vec<(u32, f32)>,
    ) -> Result<Self> {
        let mut tokens = vec![anchor];
        let mut parents = vec![0];
        let mut levels = vec![0];
        let mut frontier = Vec::new();
        let mut log_prob = 0.0;
        while tokens.len() < budget {
            let parent = tokens.len() - 1;
            let level = levels[parent];
            let mut next = None;
            if level + 1 < depth {
                let choices = score(level, tokens[parent]);
                if choices.is_empty() {
                    return Err(err("empty DFlash-2 selector row"));
                }
                let mut best = 0;
                for (i, &(_, value)) in choices.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(err("nonfinite DFlash-2 selector score"));
                    }
                    // Keep the first candidate on ties.
                    if value > choices[best].1 {
                        best = i;
                    }
                }
                let max = choices[best].1;
                let log_z = choices
                    .iter()
                    .map(|&(_, s)| (s - max).exp())
                    .sum::<f32>()
                    .ln();
                for (i, (token, s)) in choices.into_iter().enumerate() {
                    let edge = Edge {
                        parent,
                        token,
                        log_prob: log_prob + (s - max) - log_z,
                    };
                    if tokens.len() < depth && i == best {
                        next = Some(edge);
                    } else {
                        frontier.push(edge);
                    }
                }
            }
            let edge = match next {
                Some(edge) => edge,
                None if frontier.is_empty() => break,
                None => {
                    // Small bounded frontier. Stable ties favor earlier insertions.
                    let mut best = 0;
                    for i in 1..frontier.len() {
                        if frontier[i].log_prob > frontier[best].log_prob {
                            best = i;
                        }
                    }
                    frontier.remove(best)
                }
            };
            tokens.push(edge.token);
            parents.push(edge.parent);
            levels.push(levels[edge.parent] + 1);
            log_prob = edge.log_prob;
        }
        Ok(Self { tokens, parents })
    }

    /// Every emitted ID is the verified parent's prediction. The last one is
    /// the correction (or clipped bonus) and is not itself committed yet.
    pub(super) fn walk(&self, predictions: &[u32], remaining: usize) -> (Vec<usize>, Vec<u32>) {
        let mut rows = vec![0];
        let mut emitted = Vec::new();
        let mut parent = 0;
        loop {
            let token = predictions[parent];
            emitted.push(token);
            if emitted.len() == remaining {
                break;
            }
            let child = (parent + 1..self.tokens.len())
                .find(|&r| self.parents[r] == parent && self.tokens[r] == token);
            match child {
                Some(r) => {
                    rows.push(r);
                    parent = r;
                }
                None => break,
            }
        }
        (rows, emitted)
    }
}

const SUFFIX_LIMIT: usize = 8;

struct Suffix {
    // Newest first, so a common prefix here is a common path suffix.
    ids: [u32; SUFFIX_LIMIT],
    len: usize,
}

impl Suffix {
    fn at(tree: &ProposalTree, mut row: usize, prompt: &[u32], generated: &[u32]) -> Self {
        let mut ids = [0; SUFFIX_LIMIT];
        let mut len = 0;
        while row != 0 && len < SUFFIX_LIMIT {
            ids[len] = tree.tokens[row];
            len += 1;
            row = tree.parents[row];
        }
        // Row zero is already the last generated token.
        let past = generated.iter().rev().chain(prompt.iter().rev());
        for &id in past.take(SUFFIX_LIMIT - len) {
            ids[len] = id;
            len += 1;
        }
        Self { ids, len }
    }

    // The query can include tentative IDs. Only earlier actual IDs with
    // observed successors count as evidence, including across the prompt seam.
    fn repeated_successor(&self, actual: &[u32]) -> Option<u32> {
        for n in (1..=self.len).rev() {
            let mut votes = actual
                .windows(n + 1)
                .filter(|w| w[..n].iter().rev().eq(&self.ids[..n]))
                .map(|w| w[n]);
            if let (Some(first), Some(second)) = (votes.next(), votes.next()) {
                return (first == second && votes.all(|id| id == first)).then_some(first);
            }
        }
        None
    }

    fn push(&mut self, id: u32) {
        self.ids.copy_within(..SUFFIX_LIMIT - 1, 1);
        self.ids[0] = id;
        self.len = (self.len + 1).min(SUFFIX_LIMIT);
    }

    fn common(&self, other: &Self) -> usize {
        self.ids[..self.len]
            .iter()
            .zip(&other.ids[..other.len])
            .take_while(|(a, b)| a == b)
            .count()
    }
}

struct Discarded {
    suffix: Suffix,
    prediction: u32,
    call: usize,
    row: usize,
}

/// Discarded predictions can suggest new branches within one request.
/// Every proposal still needs a fresh target prediction.
#[derive(Default)]
pub(super) struct BranchHistory {
    records: Vec<Discarded>,
    // Only the last completed tree needs topology. Store (parent, input ID)
    // by physical row, including the root, separately from the voting records.
    previous_call: usize,
    previous_edges: Vec<(usize, u32)>,
}

impl BranchHistory {
    fn best(&self, suffix: &Suffix, main: u32) -> Option<(usize, &Discarded)> {
        self.records
            .iter()
            .filter(|r| r.prediction != main)
            .map(|r| (suffix.common(&r.suffix), r))
            .filter(|&(n, _)| n >= 2)
            .max_by_key(|&(n, r)| (n, r.call, std::cmp::Reverse(r.row)))
    }

    // On the spine, parent is also the number of proposed tokens after
    // the root. A shorter match can be entirely speculative. In that case
    // the winner already supplies one call, so look for a different one.
    fn supported(
        &self,
        parent: usize,
        suffix: &Suffix,
        matched: usize,
        winner: &Discarded,
    ) -> bool {
        matched > parent
            || self.records.iter().any(|r| {
                r.call != winner.call
                    && r.prediction == winner.prediction
                    && suffix.common(&r.suffix) == matched
            })
    }

    /// Require distinct preceding tokens and an evaluated child in the last tree.
    fn witnessed(&self, query: &Suffix, matched: usize, winner: &Discarded, main: u32) -> bool {
        if winner.call != self.previous_call || self.previous_edges.is_empty() {
            return false;
        }
        let edges = &self.previous_edges;
        let mut first = None;
        let mut diverse = false;
        let mut child = false;
        // Records are appended in call order. Even after finding two branches
        // a later conflicting vote must still veto the exception.
        for r in self
            .records
            .iter()
            .rev()
            .take_while(|r| r.call == winner.call)
        {
            if r.prediction == main || query.common(&r.suffix) != matched {
                continue;
            }
            if r.prediction != winner.prediction {
                return false;
            }
            child |= edges[r.row + 1..].contains(&(r.row, r.prediction));
            // Suffix::at also includes committed history. Walk exactly the
            // matched length here, stopping at row zero without padding.
            let mut path = std::iter::successors(Some(r.row), |&i| (i != 0).then_some(edges[i].0));
            if let Some(before) = path.nth(matched) {
                let id = edges[before].1;
                diverse |= *first.get_or_insert(id) != id;
            }
        }
        diverse && child
    }

    pub(super) fn substitute(
        &mut self,
        tree: &mut ProposalTree,
        depth: usize,
        prompt: &[u32],
        generated: &[u32],
    ) -> Result<usize> {
        self.substitute_if(tree, depth, prompt, generated, Self::supported)
    }

    fn substitute_if(
        &mut self,
        tree: &mut ProposalTree,
        depth: usize,
        prompt: &[u32],
        generated: &[u32],
        allow: impl Fn(&Self, usize, &Suffix, usize, &Discarded) -> bool,
    ) -> Result<usize> {
        let width = tree.tokens.len();
        if width == depth || self.records.is_empty() {
            return Ok(width);
        }
        let mut leaves = Vec::new();
        for parent in 0..depth - 1 {
            let suffix = Suffix::at(tree, parent, prompt, generated);
            let Some((matched, source)) = self.best(&suffix, tree.tokens[parent + 1]) else {
                continue;
            };
            let id = source.prediction;
            // Check before truncating, including edges that will be displaced.
            // A duplicate consumes this parent's opportunity. No second choice.
            let duplicate = (1..width).any(|r| tree.parents[r] == parent && tree.tokens[r] == id);
            let installed = !duplicate
                && (allow(self, parent, &suffix, matched, source)
                    || self.witnessed(&suffix, matched, source, tree.tokens[parent + 1]));
            if installed {
                leaves.push((parent, id));
            }
        }
        if leaves.len() > width - depth {
            return Err(err("insufficient spare rows for DFlash-2 leaves"));
        }
        // Parent-first order keeps the retained prefix closed under ancestry.
        // Each replacement attaches to the spine before its last level.
        let keep = width - leaves.len();
        tree.tokens.truncate(keep);
        tree.parents.truncate(keep);
        for (parent, id) in leaves {
            tree.parents.push(parent);
            tree.tokens.push(id);
        }
        Ok(keep)
    }

    // All discarded predictions tied at the longest match must agree.
    // A longer match supersedes even a veto from shorter ones.
    fn terminal_seed(&self, query: &Suffix) -> Option<u32> {
        let mut longest = 1;
        let mut seed = None;
        for record in &self.records {
            let n = query.common(&record.suffix);
            if n > longest {
                longest = n;
                seed = Some(record.prediction);
            } else if n == longest && seed != Some(record.prediction) {
                seed = None;
            }
        }
        seed
    }

    /// Extend a leaf using spare rows without displacing the main path.
    pub(super) fn extend_terminal(
        &self,
        tree: &mut ProposalTree,
        keep: usize,
        depth: usize,
        remaining: usize,
        prompt: &[u32],
        generated: &[u32],
    ) {
        if remaining < depth + 2 || keep < depth + 2 || self.records.is_empty() {
            return;
        }
        let actual = [prompt, generated].concat();
        let mut best = Vec::new();
        let mut parent = 0;
        for row in depth - 1..keep {
            let limit = 4.min(remaining - depth).min(keep - depth.max(row + 1));
            // Limits only decrease. An equally long later chain loses.
            if limit < 2 || limit <= best.len() {
                break;
            }
            let mut ancestor = row;
            let mut level = 0;
            while ancestor != 0 {
                ancestor = tree.parents[ancestor];
                level += 1;
            }
            if level != depth - 1 {
                continue;
            }
            let mut query = Suffix::at(tree, row, prompt, generated);
            let Some(seed) = self.terminal_seed(&query) else {
                continue;
            };
            let mut chain = vec![seed];
            while chain.len() < limit {
                query.push(chain[chain.len() - 1]);
                let Some(next) = query.repeated_successor(&actual) else {
                    break;
                };
                chain.push(next);
            }
            if chain.len() >= 2 && chain.len() > best.len() {
                best = chain;
                parent = row;
            }
        }
        // Nothing retained can depend on these original tail slots. The
        // leaves at keep.. still point into the untouched spine.
        for (row, id) in (keep - best.len()..keep).zip(best) {
            tree.parents[row] = parent;
            tree.tokens[row] = id;
            parent = row;
        }
    }

    pub(super) fn remember(
        &mut self,
        tree: &ProposalTree,
        prompt: &[u32],
        generated: &[u32],
        predictions: &[u32],
        selected: &[usize],
        call: usize,
    ) {
        self.previous_call = call;
        self.previous_edges.clear();
        self.previous_edges.extend(
            tree.parents
                .iter()
                .copied()
                .zip(tree.tokens.iter().copied()),
        );
        for (row, &prediction) in predictions.iter().enumerate() {
            if !selected.contains(&row) {
                self.records.push(Discarded {
                    suffix: Suffix::at(tree, row, prompt, generated),
                    prediction,
                    call,
                    row,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_main_ties_and_expands_with_new_predecessor() {
        let tree = ProposalTree::build(1, 4, 7, |level, pred| {
            if level == 0 {
                vec![(10, 0.0), (20, 0.0)]
            } else {
                vec![(pred + 1, 5.0), (pred + 2, 0.0)]
            }
        })
        .unwrap();
        assert_eq!(tree.tokens, [1, 10, 11, 12, 20, 21, 22]);
        assert_eq!(tree.parents, [0, 0, 1, 2, 0, 4, 5]);
        let (path, output) = tree.walk(&[20, 11, 12, 99, 21, 22, 88], 7);
        assert_eq!(path, [0, 4, 5, 6]);
        assert_eq!(output, [20, 21, 22, 88]);
    }

    #[test]
    fn misses_leaves_and_clipped_tails() {
        for depth in 2..=8 {
            let tree = ProposalTree::build(0, depth, depth * 2, |level, _| {
                (0..16)
                    .map(|i| (level as u32 + 1 + 10 * i, -(i as f32)))
                    .collect()
            })
            .unwrap();
            assert_eq!(tree.tokens.len(), 2 * depth);
            for matched in 0..depth {
                let mut predictions = vec![999; tree.tokens.len()];
                predictions[..matched].copy_from_slice(&tree.tokens[1..=matched]);
                let (rows, output) = tree.walk(&predictions, depth);
                assert_eq!(rows, (0..=matched).collect::<Vec<_>>());
                assert_eq!(output[..matched], tree.tokens[1..=matched]);
                assert_eq!(output[matched], 999);
                assert_eq!(output.len(), matched + 1);
            }
        }
        let tree = ProposalTree {
            tokens: vec![0, 1],
            parents: vec![0, 0],
        };
        assert_eq!(tree.walk(&[1, 2], 1), (vec![0], vec![1]));
        assert_eq!(tree.walk(&[4, 2], 1), (vec![0], vec![4]));
    }

    #[test]
    fn learns_only_unselected_paths_with_their_own_ancestry() {
        let tree = ProposalTree {
            tokens: vec![8, 9, 10, 11, 12, 42, 7, 55],
            parents: vec![0, 0, 1, 2, 0, 4, 5, 2],
        };
        let predictions = [9, 10, 13, 14, 15, 16, 17, 18];
        let (rows, _) = tree.walk(&predictions, 4);
        assert_eq!(rows, [0, 1, 2]);
        let mut history = BranchHistory::default();
        history.remember(&tree, &[2, 3], &[4, 8], &predictions, &rows, 1);
        let origins: Vec<_> = history
            .records
            .iter()
            .map(|r| (r.row, r.prediction))
            .collect();
        assert_eq!(origins, [(3, 14), (4, 15), (5, 16), (6, 17), (7, 18)]);
        let fork = &history.records[3].suffix;
        assert_eq!(&fork.ids[..fork.len], &[7, 42, 12, 8, 4, 3, 2]);
        let long = Suffix::at(&tree, 6, &[100, 99, 98, 2, 3], &[4, 8]);
        assert_eq!(long.ids, [7, 42, 12, 8, 4, 3, 2, 98]);
        assert_eq!(long.common(fork), 7);
        assert_eq!(history.best(fork, 0).unwrap().1.prediction, 17);
        let query = Suffix::at(&tree, 6, &[2, 3], &[4, 8]);
        drop(history);
        assert!(BranchHistory::default().best(&query, 0).is_none());
    }

    #[test]
    fn prefers_length_then_recency_then_first_row_and_skips_duplicates() {
        let mut tree = ProposalTree {
            tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            parents: vec![0, 0, 1, 2, 0, 4, 1, 2],
        };
        let mut history = BranchHistory::default();
        let mut add = |path: &[u32], prediction, call, row| {
            history.records.push(Discarded {
                suffix: Suffix::at(&tree, 0, &[], path),
                prediction,
                call,
                row,
            });
        };
        add(&[90, 91, 1], 99, 1, 1);
        add(&[90, 91, 1], 22, 2, 2);
        add(&[90, 91, 1], 23, 2, 3);
        add(&[91, 1], 24, 3, 1);
        add(&[90, 91, 1], 2, 3, 2); // main child
        add(&[1, 2], 25, 3, 3); // must not retry after duplicate
        add(&[91, 1, 2], 7, 3, 4); // original row 6, later displaced
        add(&[2, 3], 33, 3, 5);
        add(&[3], 34, 4, 1);
        assert!(history
            .best(&Suffix::at(&tree, 0, &[77], &[3]), 0)
            .is_none());
        // Keep this original ranking and displacement fixture unfiltered.
        history
            .substitute_if(&mut tree, 4, &[90, 91], &[1], |_, _, _, _, _| true)
            .unwrap();
        assert_eq!(tree.tokens, [1, 2, 3, 4, 5, 6, 22, 33]);
        assert_eq!(tree.parents, [0, 0, 1, 2, 0, 4, 0, 2]);
        // A proposed ID is powerless unless the new target agrees.
        let (rows, out) = tree.walk(&[2, 3, 33, 0, 0, 0, 0, 44], 4);
        assert_eq!(rows, [0, 1, 2, 7]);
        assert_eq!(out, [2, 3, 33, 44]);
    }

    #[test]
    fn clipped_tree_keeps_depth_and_width_and_linear_tail_stays_linear() {
        for depth in 2..=8 {
            let mut tree = ProposalTree::build(1, depth, 2 * depth, |level, _| {
                (0..16)
                    .map(|i| (2 + level as u32 + 10 * i, -(i as f32)))
                    .collect()
            })
            .unwrap();
            let mut history = BranchHistory::default();
            for parent in 0..depth - 1 {
                history.records.push(Discarded {
                    suffix: Suffix::at(&tree, parent, &[0], &[1]),
                    prediction: 500 + parent as u32,
                    call: 1,
                    row: parent + 1,
                });
            }
            history.substitute(&mut tree, depth, &[0], &[1]).unwrap();
            assert_eq!(tree.tokens.len(), 2 * depth);
            assert_eq!(tree.parents.len(), 2 * depth);
            for i in 0..depth {
                assert_eq!(tree.tokens[i], 1 + i as u32);
                assert_eq!(tree.parents[i], i.saturating_sub(1));
            }
            for i in 0..depth - 1 {
                assert_eq!(tree.parents[depth + 1 + i], i);
                assert_eq!(tree.tokens[depth + 1 + i], 500 + i as u32);
            }
            tree.tokens.truncate(depth);
            tree.parents.truncate(depth);
            history.substitute(&mut tree, depth, &[0], &[1]).unwrap();
            assert_eq!(tree.tokens, (1..=depth as u32).collect::<Vec<_>>());
            assert_eq!(tree.walk(&tree.tokens, 1), (vec![0], vec![1]));
        }
    }

    // A five-row spine with an alternative child of row 2 in the last slot.
    fn supported_tree(records: &[(&[u32], u32, usize)]) -> ProposalTree {
        let mut tree = ProposalTree {
            tokens: (1..=10).collect(),
            parents: vec![0, 0, 1, 2, 3, 0, 5, 6, 1, 2],
        };
        let mut history = BranchHistory::default();
        for (row, &(path, prediction, call)) in records.iter().enumerate() {
            history.records.push(Discarded {
                suffix: Suffix::at(&tree, 0, &[], path),
                prediction,
                call,
                row: row + 1,
            });
        }
        history.substitute(&mut tree, 5, &[90], &[1]).unwrap();
        tree
    }

    #[test]
    fn root_must_be_in_the_match() {
        let original = supported_tree(&[]);
        assert_eq!(supported_tree(&[(&[1], 40, 1)]).tokens, original.tokens);
        assert_eq!(supported_tree(&[(&[2, 3], 40, 1)]).tokens, original.tokens);
        let anchored = supported_tree(&[(&[1, 2, 3], 40, 1)]);
        assert_eq!((anchored.parents[9], anchored.tokens[9]), (2, 40));
        assert_eq!(supported_tree(&[(&[1, 2], 41, 1)]).tokens[9], 41);
    }

    #[test]
    fn corroboration_counts_distinct_calls_and_resets_between_requests() {
        let same = supported_tree(&[(&[2, 3], 40, 1), (&[2, 3], 40, 1)]);
        assert_eq!(same.tokens[9], 10);
        let confirmed = supported_tree(&[(&[2, 3], 40, 1), (&[2, 3], 40, 9)]);
        assert_eq!((confirmed.parents[9], confirmed.tokens[9]), (2, 40));
        let fresh = supported_tree(&[(&[2, 3], 40, 10)]);
        assert_eq!(fresh.tokens, same.tokens);
        assert_eq!(fresh.parents, same.parents);
    }

    #[test]
    fn require_same_length_and_id_without_retrying_a_runner_up() {
        let shorter = supported_tree(&[(&[3, 4], 40, 1), (&[2, 3, 4], 40, 2)]);
        assert_eq!(shorter.tokens[9], 10);
        let split = supported_tree(&[(&[2, 3], 40, 1), (&[2, 3], 40, 2), (&[2, 3], 41, 3)]);
        assert_eq!(split.tokens, supported_tree(&[]).tokens);
    }

    #[test]
    fn duplicate_veto_precedes_displacement_even_with_root_support() {
        let tree = supported_tree(&[(&[1, 2, 3], 41, 1), (&[1, 2, 3], 10, 2), (&[90, 1], 40, 2)]);
        assert_eq!(tree.tokens, [1, 2, 3, 4, 5, 6, 7, 8, 9, 40]);
        assert_eq!(tree.parents[9], 0);
    }

    #[test]
    fn supported_leaf_still_needs_a_fresh_prediction_and_room_for_credit() {
        let tree = supported_tree(&[(&[2, 3], 40, 1), (&[2, 3], 40, 2)]);
        let mut predictions = [2, 3, 40, 0, 0, 0, 0, 0, 0, 42];
        assert_eq!(tree.walk(&predictions, 3), (vec![0, 1, 2], vec![2, 3, 40]));
        assert_eq!(
            tree.walk(&predictions, 4),
            (vec![0, 1, 2, 9], vec![2, 3, 40, 42])
        );
        predictions[2] = 41;
        assert_eq!(tree.walk(&predictions, 4), (vec![0, 1, 2], vec![2, 3, 41]));
    }

    // Rows 2, 7 and 10 end in [2, 3]. Their predecessors are the root,
    // another branch's last input before the suffix, and 7 respectively.
    fn witness_history(predecessor: u32, child: u32, third_vote: u32) -> BranchHistory {
        let tree = ProposalTree {
            tokens: vec![9, 2, 3, child, 8, predecessor, 2, 3, 7, 2, 3],
            parents: vec![0, 0, 1, 2, 0, 4, 5, 6, 0, 8, 9],
        };
        let predictions = [1, 3, 40, 50, 4, 2, 3, 40, 2, 3, third_vote];
        let mut h = BranchHistory::default();
        h.remember(&tree, &[], &[9], &predictions, &[0], 1);
        h
    }

    fn witness_offer(h: &mut BranchHistory) -> ProposalTree {
        let mut tree = supported_tree(&[]);
        h.substitute(&mut tree, 5, &[], &[9, 1]).unwrap();
        tree
    }

    #[test]
    fn previous_branches_include_root_and_ignore_main_vote() {
        let tree = witness_offer(&mut witness_history(6, 40, 4));
        assert_eq!((tree.parents[9], tree.tokens[9]), (2, 40));
        let mut pred = [2, 3, 41, 0, 0, 0, 0, 0, 0, 42];
        assert_eq!(tree.walk(&pred, 5).1, [2, 3, 41]);
        pred[2] = 40;
        assert_eq!(tree.walk(&pred, 3).0, [0, 1, 2]);
        assert_eq!(tree.walk(&pred, 5).0, [0, 1, 2, 9]);
    }

    #[test]
    fn predicted_id_must_be_a_child_of_a_tied_row() {
        // 40 exists elsewhere in the tree but is not a child of either voter.
        assert_eq!(witness_offer(&mut witness_history(40, 41, 4)).tokens[9], 10);
    }

    #[test]
    fn repeated_predecessor_and_outside_prefix_do_not_count() {
        assert_eq!(witness_offer(&mut witness_history(9, 40, 4)).tokens[9], 10);
        let tree = ProposalTree {
            tokens: vec![2, 3, 40, 8, 2, 3],
            parents: vec![0, 0, 1, 0, 3, 4],
        };
        let mut h = BranchHistory::default();
        // The first suffix begins at the root. The preceding 7 is outside.
        h.remember(&tree, &[], &[7, 2], &[1, 40, 50, 2, 3, 40], &[0], 1);
        assert_eq!(witness_offer(&mut h).tokens[9], 10);
    }

    #[test]
    fn conflicting_tied_prediction_vetoes_branch_witness() {
        assert_eq!(witness_offer(&mut witness_history(6, 40, 41)).tokens[9], 10);
    }

    #[test]
    fn witness_expires_even_after_a_call_without_discards_and_on_reset() {
        let mut h = witness_history(6, 40, 4);
        assert_eq!(witness_offer(&mut h).tokens[9], 40);
        let next = ProposalTree {
            tokens: vec![1, 8],
            parents: vec![0, 0],
        };
        h.remember(&next, &[], &[9, 1], &[8, 1], &[0, 1], 2);
        assert_eq!(witness_offer(&mut h).tokens[9], 10);
        assert_eq!(witness_offer(&mut BranchHistory::default()).tokens[9], 10);
    }

    fn chain_tree() -> ProposalTree {
        ProposalTree {
            tokens: (1..=16).collect(),
            parents: vec![0, 0, 1, 2, 3, 4, 5, 6, 6, 6, 0, 0, 0, 0, 0, 0],
        }
    }

    fn chain_history(records: &[(&[u32], u32)]) -> BranchHistory {
        let tree = chain_tree();
        let mut history = BranchHistory::default();
        for (i, &(path, prediction)) in records.iter().enumerate() {
            history.records.push(Discarded {
                suffix: Suffix::at(&tree, 0, &[], path),
                prediction,
                call: i + 1,
                row: 1,
            });
        }
        history
    }

    #[test]
    fn seed_requires_unanimity_at_the_longest_discarded_suffix() {
        let query = Suffix::at(&chain_tree(), 7, &[], &[1]);
        assert_eq!(chain_history(&[(&[8], 20)]).terminal_seed(&query), None);
        let mut h = chain_history(&[(&[7, 8], 20), (&[7, 8], 21)]);
        assert_eq!(h.terminal_seed(&query), None);
        h.records
            .extend(chain_history(&[(&[6, 7, 8], 22), (&[6, 7, 8], 22)]).records);
        assert_eq!(h.terminal_seed(&query), Some(22));
        assert_eq!(BranchHistory::default().terminal_seed(&query), None);
    }

    #[test]
    fn repeat_requires_two_known_successors_and_stops_on_conflict() {
        let mut query = Suffix::at(&chain_tree(), 0, &[], &[9, 2]);
        // The trailing 2 has no successor. A query extension is not evidence.
        assert_eq!(query.repeated_successor(&[9, 2, 3, 2]), None);
        assert_eq!(query.repeated_successor(&[9, 2, 3, 8, 2, 3, 2]), Some(3));
        assert_eq!(query.repeated_successor(&[9, 2, 3, 9, 2, 3, 2, 4]), Some(3));
        assert_eq!(query.repeated_successor(&[9, 2, 3, 9, 2, 3, 9, 2, 4]), None);
        for id in 1..=9 {
            query.push(id);
        }
        assert_eq!(query.ids, [9, 8, 7, 6, 5, 4, 3, 2]);
        assert_eq!(query.len, SUFFIX_LIMIT);
    }

    #[test]
    fn chain_preserves_supported_leaf_and_walks_only_fresh_predictions() {
        let mut tree = chain_tree();
        let mut h = chain_history(&[(&[23, 1], 50), (&[7, 8], 20), (&[7, 9], 20)]);
        let prompt = [20, 21, 22, 23, 20, 21];
        let generated = [22, 23, 1];
        let keep = h.substitute(&mut tree, 8, &prompt, &generated).unwrap();
        assert_eq!(keep, 15);
        h.extend_terminal(&mut tree, keep, 8, 20, &prompt, &generated);
        assert_eq!(&tree.tokens[11..], &[20, 21, 22, 23, 50]);
        // Equal lengths favor the first terminal. The rooted leaf stays put.
        assert_eq!(&tree.parents[11..], &[7, 11, 12, 13, 0]);
        let mut pred = [2, 3, 4, 5, 6, 7, 8, 20, 0, 0, 0, 21, 22, 23, 24, 51];
        let (rows, out) = tree.walk(&pred, 20);
        assert_eq!(rows, [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14]);
        assert_eq!(out, [2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23, 24]);
        pred[12] = 99;
        assert_eq!(tree.walk(&pred, 20).1, [2, 3, 4, 5, 6, 7, 8, 20, 21, 99]);
        pred[0] = 50;
        assert_eq!(tree.walk(&pred, 20), (vec![0, 15], vec![50, 51]));
    }

    #[test]
    fn longer_alternate_wins_with_output_and_parent_clipping() {
        let h = chain_history(&[(&[7, 8], 30), (&[7, 9], 20)]);
        let prompt = [30, 31, 30, 31, 20, 21, 22, 23, 20, 21, 22, 23];
        for remaining in 8..=13 {
            let mut tree = chain_tree();
            h.extend_terminal(&mut tree, 16, 8, remaining, &prompt, &[1]);
            let n = (remaining - 8).min(4);
            match n {
                0 | 1 => assert_eq!(tree.tokens, chain_tree().tokens),
                2 => assert_eq!(&tree.tokens[14..], &[30, 31]),
                _ => {
                    assert_eq!(&tree.tokens[16 - n..], &[20, 21, 22, 23][..n]);
                    assert_eq!(tree.parents[16 - n], 8);
                }
            }
        }
        let mut tree = chain_tree();
        tree.parents[13] = 6;
        let late = chain_history(&[(&[7, 14], 20)]);
        late.extend_terminal(&mut tree, 16, 8, 20, &prompt, &[1]);
        assert_eq!(&tree.tokens[13..], &[14, 20, 21]);
        assert_eq!(&tree.parents[13..], &[6, 13, 14]);
    }
}
