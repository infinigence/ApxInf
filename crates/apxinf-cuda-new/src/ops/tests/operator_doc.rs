//! Keeps the model-facing CUDA operator catalog complete.
//!
//! The test intentionally checks presence rather than prose correctness. A
//! reviewer remains responsible for verifying contracts, limitations, and
//! status whenever an operator changes.

use std::collections::BTreeSet;

use crate::ops::conv1d::contracts as conv1d_contracts;
use crate::ops::relative_attention::contracts as relative_attention_contracts;
use crate::ops::{attention_contracts, contracts as gemm_contracts};

#[cfg(feature = "ultrafast")]
use crate::ops::ultrafast::contracts as ultrafast_contracts;
// Only read the Rust contract list on a default build. No AOT or device needed.
#[cfg(not(feature = "ultrafast"))]
#[path = "../ultrafast/contracts.rs"]
mod ultrafast_contracts;

const CATALOG: &str = include_str!("../../../cuda-operator.md");
const MARKER_PREFIX: &str = "<!-- l3-operator:";
const MARKER_SUFFIX: &str = " -->";

fn documented_operator_ids() -> Vec<&'static str> {
    CATALOG
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix(MARKER_PREFIX)
                .and_then(|value| value.strip_suffix(MARKER_SUFFIX))
        })
        .collect()
}

#[test]
fn every_l3_operator_appears_once_in_cuda_operator_doc() {
    let documented = documented_operator_ids();
    let documented_set: BTreeSet<_> = documented.iter().copied().collect();
    // This is the catalog of operator families, not a closed GEMM/Attention
    // assumption. A new family must expose semantic doc IDs and join this
    // iterator so its public L3 surface is covered by the same check.
    let expected_ids: Vec<_> = gemm_contracts::Semantic::ALL
        .iter()
        .copied()
        .map(gemm_contracts::Semantic::doc_id)
        .chain(
            attention_contracts::Semantic::ALL
                .iter()
                .copied()
                .map(attention_contracts::Semantic::doc_id),
        )
        .chain(ultrafast_contracts::DOC_IDS.iter().copied())
        .chain(crate::ops::volume::DOC_IDS.iter().copied())
        .chain(crate::ops::moe::DOC_IDS.iter().copied())
        .chain(crate::ops::rope::DOC_IDS.iter().copied())
        .chain(crate::ops::conv1d::DOC_IDS.iter().copied())
        .chain([
            "ChannelL2Norm",
            "ChannelL2NormSilu",
            "FusedAddChannelL2NormSilu",
        ])
        .chain([
            "Multiply",
            "RgbToPatchesStaged",
            "RgbToPatchesReciprocal",
            "F64Recurrence",
            "IndexedColumnMean",
        ])
        .chain(
            conv1d_contracts::Conv1dSemantic::ALL
                .iter()
                .copied()
                .map(conv1d_contracts::Conv1dSemantic::doc_id),
        )
        .chain(
            relative_attention_contracts::Semantic::ALL
                .iter()
                .copied()
                .map(relative_attention_contracts::Semantic::doc_id),
        )
        .collect();
    let expected: BTreeSet<_> = expected_ids.iter().copied().collect();

    assert_eq!(
        documented.len(),
        documented_set.len(),
        "cuda-operator.md contains duplicate L3 operator markers"
    );
    assert_eq!(
        expected_ids.len(),
        expected.len(),
        "public L3 semantics contain duplicate documentation identifiers"
    );
    assert_eq!(
        documented_set, expected,
        "cuda-operator.md and the public L3 semantic list differ"
    );
}

#[cfg(feature = "ultrafast")]
#[test]
fn ultrafast_bindings_resolve_to_catalog_entries() {
    let used: BTreeSet<_> = crate::ops::ultrafast::SPECS
        .iter()
        .map(|s| s.op.doc_id())
        .collect();
    let catalog: BTreeSet<_> = documented_operator_ids().into_iter().collect();
    assert!(used.is_subset(&catalog));
    for id in ultrafast_contracts::DOC_IDS {
        assert!(used.contains(id), "no binding implements {id}");
    }
}
