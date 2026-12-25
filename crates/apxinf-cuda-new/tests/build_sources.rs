#[path = "../build_support/sources.rs"]
mod sources;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn native_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("native")
}

fn rel_posix(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn discovers_expected_generic_sources_deterministically() {
    let native = native_root();
    let first = sources::discover_generic_sources(&native);
    let second = sources::discover_generic_sources(&native);
    assert_eq!(first, second, "source discovery must be deterministic");

    assert!(
        !first.is_empty(),
        "discovered generic sources must be non-empty"
    );

    let rels: Vec<String> = first.iter().map(|p| rel_posix(&native, p)).collect();
    let mut sorted = rels.clone();
    sorted.sort();
    assert_eq!(rels, sorted, "discovered sources must be sorted");

    let unique: BTreeSet<&str> = rels.iter().map(String::as_str).collect();
    assert_eq!(
        unique.len(),
        rels.len(),
        "discovered sources must contain no duplicates"
    );

    for path in &first {
        assert!(path.is_file(), "missing discovered source: {}", path.display());
    }

    for excluded in sources::EXCLUDED_GENERIC_SOURCES {
        assert!(
            !unique.contains(excluded),
            "arch-gated source leaked into generic_sources: {excluded}"
        );
    }

    assert!(
        !unique.contains("adapters/nvtx.c"),
        "adapters/nvtx.c is built separately via cc::Build when NVTX is enabled"
    );

    assert_eq!(
        rels.iter()
            .filter(|r| r.as_str() == "adapters/attention/providers/fa2.cpp")
            .count(),
        1,
        "fa2.cpp must be included exactly once"
    );

    for extra in sources::EXTRA_GENERIC_SOURCES {
        assert!(
            unique.contains(extra),
            "expected extra generic source missing: {extra}"
        );
    }

    for anchor in ["adapters/runtime.cpp", "kernels/custom/gemv.cu"] {
        assert!(
            unique.contains(anchor),
            "expected anchor generic source missing: {anchor}"
        );
    }

    sources::verify_no_overlap(&[("generic", &first)]);
}

#[test]
fn auto_discovers_new_adapter_source_without_editing_build_rs() {
    let root = std::env::temp_dir().join(format!(
        "apxinf-build-sources-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let new_op = root.join("adapters/new_op/kernel.cu");
    std::fs::create_dir_all(new_op.parent().unwrap()).unwrap();
    std::fs::write(&new_op, "").unwrap();
    std::fs::write(root.join("adapters/new_op/header.cuh"), "").unwrap();
    std::fs::write(root.join("adapters/nvtx.c"), "").unwrap();
    std::fs::write(root.join("adapters/README.md"), "").unwrap();

    let custom_op = root.join("kernels/custom/foo.cpp");
    std::fs::create_dir_all(custom_op.parent().unwrap()).unwrap();
    std::fs::write(&custom_op, "").unwrap();

    let excluded = root.join("adapters/attention/providers/cutlass.cu");
    std::fs::create_dir_all(excluded.parent().unwrap()).unwrap();
    std::fs::write(&excluded, "").unwrap();

    let discovered = sources::discover_generic_sources(&root);
    let rels: BTreeSet<String> = discovered.iter().map(|p| rel_posix(&root, p)).collect();
    assert!(rels.contains("adapters/new_op/kernel.cu"));
    assert!(rels.contains("kernels/custom/foo.cpp"));
    assert!(!rels.contains("adapters/new_op/header.cuh"));
    assert!(!rels.contains("adapters/nvtx.c"));
    assert!(!rels.contains("adapters/README.md"));
    assert!(!rels.contains("adapters/attention/providers/cutlass.cu"));

    let baseline_count = discovered.len();
    let extra_cu = root.join("adapters/new_op/second_kernel.cu");
    std::fs::write(&extra_cu, "").unwrap();
    let after_add = sources::discover_generic_sources(&root);
    assert_eq!(
        after_add.len(),
        baseline_count + 1,
        "adding a new .cu file must increase discovered count by 1 without editing build.rs or tests"
    );
    let after_rels: BTreeSet<String> = after_add.iter().map(|p| rel_posix(&root, p)).collect();
    assert!(after_rels.contains("adapters/new_op/second_kernel.cu"));

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[should_panic(expected = "duplicate native source")]
fn verify_no_overlap_rejects_duplicate_across_groups() {
    let dup = PathBuf::from("crates/apxinf-cuda-new/native/adapters/runtime.cpp");
    sources::verify_no_overlap(&[("generic", &[dup.clone()]), ("cutlass", &[dup])]);
}
