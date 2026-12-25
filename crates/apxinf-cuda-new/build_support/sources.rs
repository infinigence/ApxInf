use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Arch-gated files living under `native/adapters/` or `native/kernels/custom/`
/// that must NOT be compiled into `generic_sources`.
pub const EXCLUDED_GENERIC_SOURCES: &[&str] = &[
    "adapters/attention/providers/cutlass.cu",
    "adapters/attention/providers/cutlass_persistent.cu",
    "adapters/attention/providers/segmented_sm110.cu",
    "adapters/gdn/providers/bf16_prefill_sm110.cu",
    "kernels/custom/gdn_bf16_prefill_prologue.cu",
];

/// Generic (non-arch-gated) translation units located outside
/// `native/adapters/` and `native/kernels/custom/`.
pub const EXTRA_GENERIC_SOURCES: &[&str] = &[
    "framework/tuning_db.cpp",
    "kernels/rope/multimodal.cu",
    "kernels/flashinfer_gdn/flashinfer_gdn_tma.cpp",
    "kernels/moe/routed.cu",
    "tests/framework_backend.cu",
];

const AUTO_SCAN_DIRS: &[&str] = &["adapters", "kernels/custom"];

fn normalized_relative(native_root: &Path, path: &Path) -> String {
    path.strip_prefix(native_root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn collect_cu_cpp(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut children = Vec::new();
    for entry in entries {
        let entry = entry.unwrap_or_else(|err| panic!("read {}: {err}", root.display()));
        children.push(entry.path());
    }
    children.sort();
    for path in children {
        if path.is_dir() {
            collect_cu_cpp(&path, out);
        } else if path.is_file() {
            let is_source = matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("cu" | "cpp")
            );
            if is_source {
                out.push(path);
            }
        }
    }
}

/// Automatically discover generic `.cu`/`.cpp` sources under `native/adapters/`
/// and `native/kernels/custom/`, excluding arch-gated files and adding the
/// explicit generic sources outside those two trees.
pub fn discover_generic_sources(native_root: &Path) -> Vec<PathBuf> {
    let mut discovered = Vec::new();
    for subdir in AUTO_SCAN_DIRS {
        collect_cu_cpp(&native_root.join(subdir), &mut discovered);
    }

    let mut entries: Vec<(String, PathBuf)> = discovered
        .into_iter()
        .map(|path| (normalized_relative(native_root, &path), path))
        .filter(|(rel, _)| !EXCLUDED_GENERIC_SOURCES.contains(&rel.as_str()))
        .collect();

    for extra in EXTRA_GENERIC_SOURCES {
        let path = native_root.join(extra);
        entries.push(((*extra).to_string(), path));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut seen = BTreeMap::new();
    for (rel, path) in &entries {
        if let Some(prev) = seen.insert(rel.clone(), path.clone()) {
            panic!(
                "duplicate generic source discovered: `{rel}` ({} and {})",
                prev.display(),
                path.display()
            );
        }
    }

    entries.into_iter().map(|(_, path)| path).collect()
}

/// Emit `cargo:rerun-if-changed` for the auto-scanned source directories and
/// their subdirectories so adding a new `.cu`/`.cpp` file without editing
/// `build.rs` reliably re-triggers discovery.
pub fn emit_rerun_dirs(native_root: &Path) {
    fn visit(dir: &Path) {
        if !dir.is_dir() {
            return;
        }
        println!("cargo:rerun-if-changed={}", dir.display());
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                subdirs.push(path);
            }
        }
        subdirs.sort();
        for sub in subdirs {
            visit(&sub);
        }
    }

    for subdir in AUTO_SCAN_DIRS {
        visit(&native_root.join(subdir));
    }
}

/// Panic if any source file appears more than once within or across build groups.
pub fn verify_no_overlap(groups: &[(&str, &[PathBuf])]) {
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for (group_name, paths) in groups {
        for path in *paths {
            let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
            let key = canonical.to_string_lossy().replace('\\', "/");
            if let Some(prev_group) = seen.insert(key.clone(), (*group_name).to_string()) {
                panic!(
                    "duplicate native source `{}` appears in both `{prev_group}` and `{group_name}`",
                    path.display()
                );
            }
        }
    }
}
