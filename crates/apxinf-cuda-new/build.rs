#[path = "build_support/conv3d_fingerprint.rs"]
mod conv3d_fingerprint;
use std::env;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "build_support/attention_fingerprint.rs"]
mod attention_fingerprint;
#[path = "build_support/cuda_arch.rs"]
mod cuda_arch;
#[path = "build_support/gemm_fingerprint.rs"]
mod gemm_fingerprint;
#[path = "build_support/nvcc_build.rs"]
mod nvcc_build;

use cuda_arch::{
    gencode_args, is_cutlass_sm100_family, select_cuda_arch, target_features, ArchSelection,
    ArchSource,
};

fn stable_source_key(source: &Path, native: &Path) -> u64 {
    // FNV-1a is deterministic across Rust releases and hosts. Source paths are
    // relative to the crate's native tree, so Cargo OUT_DIR changes do not
    // alter the key.
    let path = source.strip_prefix(native).unwrap_or(source);
    path.to_string_lossy()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

fn migrate_sibling_object_cache(
    out: &Path,
    object: &Path,
    deps: &Path,
    stamp: &Path,
    cmdline: &str,
) -> bool {
    let Some(build_root) = out.parent().and_then(Path::parent) else {
        return false;
    };
    // Native commands are identical across Cargo profiles (-O3 is explicit).
    // Reuse only through the same full argv and dependency validation below.
    let target_root = build_root
        .parent()
        .and_then(Path::parent)
        .unwrap_or(build_root);
    let roots = [
        build_root.to_path_buf(),
        target_root.join("debug/build"),
        target_root.join("release/build"),
    ];
    let entries = roots
        .into_iter()
        .filter_map(|root| std::fs::read_dir(root).ok())
        .flatten();
    let Some(object_name) = object.file_name() else {
        return false;
    };
    let Some(deps_name) = deps.file_name() else {
        return false;
    };
    let Some(stamp_name) = stamp.file_name() else {
        return false;
    };
    let current_out = out.to_string_lossy();
    for entry in entries.flatten() {
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with("apxinf-cuda-new-")
        {
            continue;
        }
        let candidate_out = entry.path().join("out");
        if candidate_out == out {
            continue;
        }
        let candidate_object = candidate_out.join(object_name);
        let candidate_deps = candidate_out.join(deps_name);
        let candidate_stamp = candidate_out.join(stamp_name);
        let candidate_out_text = candidate_out.to_string_lossy();
        let candidate_cmdline = cmdline.replace(current_out.as_ref(), candidate_out_text.as_ref());
        if !nvcc_build::object_is_current(
            &candidate_object,
            &candidate_deps,
            &candidate_stamp,
            &candidate_cmdline,
        ) {
            continue;
        }
        std::fs::copy(&candidate_object, object).unwrap_or_else(|error| {
            panic!(
                "migrate {} to {}: {error}",
                candidate_object.display(),
                object.display()
            )
        });
        let dependency_rule = std::fs::read_to_string(&candidate_deps)
            .unwrap_or_else(|error| panic!("read {}: {error}", candidate_deps.display()))
            .replace(candidate_out_text.as_ref(), current_out.as_ref());
        std::fs::write(deps, dependency_rule)
            .unwrap_or_else(|error| panic!("write {}: {error}", deps.display()));
        std::fs::write(stamp, cmdline)
            .unwrap_or_else(|error| panic!("write {}: {error}", stamp.display()));
        return true;
    }
    false
}

fn write_arch_header(out: &Path, selection: &ArchSelection) -> PathBuf {
    let path = out.join("apxinf_cuda_arches.h");
    let mut header = String::from(
        "#pragma once\n#include <cstddef>\n#include <cstdint>\nnamespace apxinf::gemm {\n\
         constexpr uint64_t kDeviceFeatureNativeFp8 = UINT64_C(1) << 0;\n\
         constexpr uint64_t kDeviceFeatureCutlassSm100 = UINT64_C(1) << 1;\n\
         constexpr uint64_t kDeviceFeatureFa2 = UINT64_C(1) << 2;\n\
         constexpr uint64_t kDeviceFeatureCutlassSm89Bf16Geglu = UINT64_C(1) << 3;\n\
         constexpr uint64_t kDeviceFeatureCutlassSm87W8A8 = UINT64_C(1) << 4;\n\
         constexpr uint64_t kDeviceFeatureFixedSm110 = UINT64_C(1) << 5;\n\
         struct CompiledTarget { int sm; uint64_t features; };\n\
         constexpr CompiledTarget kCompiledTargets[] = {\n",
    );
    for target in &selection.targets {
        let features = target_features(target);
        writeln!(header, "  {{{}, UINT64_C({features})}},", target.sm()).unwrap();
    }
    header.push_str(
        "};\n\
         inline const CompiledTarget* compiled_target(int sm) {\n\
           for (const auto& target : kCompiledTargets) {\n\
             if (target.sm == sm) return &target;\n\
           }\n\
           return nullptr;\n\
         }\n\
         }  // namespace apxinf::gemm\n",
    );
    // Rewrite only when the content actually changed: every adapter that
    // includes this header is a dependency in its `.d` file, so bumping the
    // mtime on an unchanged header would force the object cache to rebuild all
    // of them on every run.
    if std::fs::read_to_string(&path).ok().as_deref() != Some(header.as_str()) {
        std::fs::write(&path, header)
            .unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
    }
    path
}

fn rerun_tree(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rerun_tree(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn rerun_paths(root: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rerun_paths(&path, files);
        } else {
            files.push(path);
        }
    }
}

fn copy_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination)
        .unwrap_or_else(|error| panic!("create {}: {error}", destination.display()));
    for entry in std::fs::read_dir(source)
        .unwrap_or_else(|error| panic!("read {}: {error}", source.display()))
    {
        let entry = entry.unwrap_or_else(|error| panic!("read directory entry: {error}"));
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        if source_path.is_dir() {
            copy_tree(&source_path, &destination_path);
        } else {
            std::fs::copy(&source_path, &destination_path).unwrap_or_else(|error| {
                panic!(
                    "copy {} to {}: {error}",
                    source_path.display(),
                    destination_path.display()
                )
            });
        }
    }
}

fn stage_patched_fa2(native: &Path, fa2_root: &Path, out: &Path) -> PathBuf {
    let staged = out.join("fa2-direct-e4m3-patched");
    let patch = native.join("patches").join("fa2-direct-e4m3-output.patch");
    // Re-staging rewrites every file in the tree, which bumps the mtime of the
    // patched sources the E4M3 translation units depend on. Skip it when the
    // exact source tree and patch that produced the current staging are
    // unchanged, so the object cache survives a rebuild that only touched Rust.
    let stamp = out.join("fa2-direct-e4m3-patched.stamp");
    let mut fingerprint = 0x6c62272e07bb014262b821756295c58du128;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            fingerprint ^= u128::from(*byte);
            fingerprint = fingerprint.wrapping_mul(0x0000000001000000000000000000013b);
        }
    };
    let mut files = Vec::new();
    rerun_paths(&fa2_root.join("flash_attn"), &mut files);
    files.sort_unstable();
    for file in &files {
        feed(file.to_string_lossy().as_bytes());
        feed(
            &std::fs::read(file).unwrap_or_else(|error| {
                panic!("read FA2 staging input {}: {error}", file.display())
            }),
        );
    }
    feed(
        &std::fs::read(&patch)
            .unwrap_or_else(|error| panic!("read FA2 patch {}: {error}", patch.display())),
    );
    let key = format!("{fingerprint:032x}");
    if staged.is_dir() && std::fs::read_to_string(&stamp).ok().as_deref() == Some(key.as_str()) {
        return staged;
    }
    if staged.exists() {
        std::fs::remove_dir_all(&staged)
            .unwrap_or_else(|error| panic!("remove {}: {error}", staged.display()));
    }
    copy_tree(&fa2_root.join("flash_attn"), &staged.join("flash_attn"));
    let mut command = Command::new(if cfg!(windows) { "git" } else { "patch" });
    command.current_dir(&staged);
    if cfg!(windows) {
        command.args(["apply", "--unsafe-paths", "-p0"]).arg(&patch);
    } else {
        command
            .args(["--batch", "--forward", "-p0", "-i"])
            .arg(&patch);
    }
    run(&mut command, "apply FA2 direct-E4M3 patch");
    std::fs::write(&stamp, &key)
        .unwrap_or_else(|error| panic!("write {}: {error}", stamp.display()));
    staged
}

fn cuda_library_directories(cuda: &str, cpu_arch: &str) -> Vec<PathBuf> {
    [
        format!("{cuda}/lib/x64"),
        format!("{cuda}/lib64"),
        format!("{cuda}/lib"),
        format!("{cuda}/targets/{cpu_arch}/lib"),
        format!("{cuda}/targets/aarch64-linux/lib"),
        format!("{cuda}/targets/x86_64-linux/lib"),
        format!("{cuda}/thor/targets/aarch64-linux/lib"),
    ]
    .into_iter()
    .map(PathBuf::from)
    .filter(|path| path.is_dir())
    .collect()
}

fn run(command: &mut Command, action: &str) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("{action}: {error}"));
    assert!(status.success(), "{action} failed with {status}");
}

/// Locate a cuDNN installation for the optional conv1d provider.
///
/// For the ordinary conv1d path the provider is an optimization, not a
/// requirement: without cuDNN the adapter still runs its own kernels, so a
/// missing installation degrades performance instead of failing the build.
/// The direct channel-last path (used by the GPT-SoVITS vocoder) is the
/// exception: it is only implemented by the provider, so without cuDNN a
/// channel-last launch returns UNSUPPORTED at prepare time rather than
/// falling back. `APXINF_CUDNN_ROOT` pins a specific installation; otherwise
/// the CUDA toolkit include directory and the distribution multiarch include
/// directories are searched.
fn cudnn_include_directory(cuda: &str, cpu_arch: &str) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=APXINF_CUDNN_ROOT");
    let mut candidates = Vec::new();
    if let Some(root) = env::var_os("APXINF_CUDNN_ROOT") {
        let root = PathBuf::from(root);
        for library in ["lib64", "lib"] {
            let directory = root.join(library);
            if directory.is_dir() {
                println!("cargo:rustc-link-search=native={}", directory.display());
            }
        }
        candidates.push(root.join("include"));
        candidates.push(root);
    }
    candidates.push(PathBuf::from(cuda).join("include"));
    candidates.push(PathBuf::from("/usr/include"));
    if !cpu_arch.is_empty() {
        candidates.push(PathBuf::from(format!("/usr/include/{cpu_arch}-linux-gnu")));
    }
    candidates
        .into_iter()
        .find(|directory| directory.join("cudnn.h").is_file())
}

fn configure_nvtx(cuda: &str, library_directories: &[PathBuf]) {
    if env::var_os("CARGO_FEATURE_NVTX").is_none() {
        return;
    }
    let header = PathBuf::from(cuda).join("include/nvtx3/nvToolsExt.h");
    if header.is_file() {
        let adapter =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("native/adapters/nvtx.c");
        println!("cargo:rerun-if-changed={}", adapter.display());
        println!("cargo:rerun-if-changed={}", header.display());
        cc::Build::new()
            .file(adapter)
            .include(PathBuf::from(cuda).join("include"))
            .compile("apxinf_nvtx");
        if !cfg!(windows) {
            println!("cargo:rustc-link-lib=dl");
        }
        println!("cargo:rustc-cfg=nvtx_header");
        return;
    }
    let has_v3 = library_directories.iter().any(|directory| {
        directory.join("libnvtx3interop.so").is_file()
            || directory.join("libnvtx3interop.so.1").is_file()
    });
    let has_v2 = library_directories.iter().any(|directory| {
        directory.join("libnvToolsExt.so").is_file()
            || directory.join("libnvToolsExt.so.1").is_file()
    });
    if has_v3 {
        println!("cargo:rustc-cfg=nvtx_v3");
    } else if has_v2 {
        println!("cargo:rustc-cfg=nvtx_v2");
    } else {
        println!(
            "cargo:warning=NVTX unavailable: no NVTX3 header or legacy library; markers disabled"
        );
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(apxinf_nvfp4_gemm_swiglu)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_segmented_attention_sm110)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_edge_nvfp4_moe)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_edge_bf16_moe)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_fa2_decode)");
    println!("cargo:rustc-check-cfg=cfg(nvtx_header)");
    println!("cargo:rustc-check-cfg=cfg(nvtx_v2)");
    println!("cargo:rustc-check-cfg=cfg(nvtx_v3)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_qwen35_suffix_fmha)");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=APXINF_CUDNN_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=APXINF_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=APXINF_CUDA_ARCH_CUTLASS");
    println!("cargo:rerun-if-env-changed=APXINF_KERNEL_BUILD_ID");
    println!("cargo:rerun-if-env-changed=CUDA_VISIBLE_DEVICES");
    println!("cargo:rerun-if-changed=build_support/cuda_arch.rs");
    println!("cargo:rerun-if-changed=build_support/attention_fingerprint.rs");
    println!("cargo:rerun-if-changed=build_support/conv3d_fingerprint.rs");
    println!("cargo:rerun-if-changed=build_support/gemm_fingerprint.rs");

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let native = manifest.join("native");
    let cudnn_include = env::var_os("APXINF_CUDNN_INCLUDE_DIR").map(PathBuf::from);
    if let Some(directory) = &cudnn_include {
        assert!(
            directory.join("cudnn.h").is_file(),
            "APXINF_CUDNN_INCLUDE_DIR must contain cudnn.h"
        );
        rerun_tree(directory);
    }
    rerun_tree(&native);

    let cuda = env::var("CUDA_PATH")
        .or_else(|_| env::var("CUDA_HOME"))
        .unwrap_or_else(|_| "/usr/local/cuda".into());
    let cpu_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let library_directories = cuda_library_directories(&cuda, &cpu_arch);
    let bundled_nvcc = PathBuf::from(&cuda).join(if cfg!(windows) {
        "bin/nvcc.exe"
    } else {
        "bin/nvcc"
    });
    if library_directories.is_empty() || !bundled_nvcc.is_file() {
        let id = env::var("APXINF_KERNEL_BUILD_ID")
            .unwrap_or_else(|_| format!("gemm-no-cuda-{}", env!("CARGO_PKG_VERSION")));
        println!("cargo:rustc-env=APXINF_KERNEL_BUILD_ID={id}");
        println!("cargo:warning=CUDA toolkit not found; native GEMM library was not built");
        return;
    }

    for directory in &library_directories {
        println!("cargo:rustc-link-search=native={}", directory.display());
    }
    configure_nvtx(&cuda, &library_directories);
    let cudnn_include = cudnn_include_directory(&cuda, &cpu_arch);
    println!(
        "cargo:warning=conv1d cuDNN provider: {}",
        match &cudnn_include {
            Some(directory) => format!("enabled ({})", directory.display()),
            None => "disabled (cudnn.h not found); conv1d runs its own kernels, \
                     but the direct channel-last path (GPT-SoVITS vocoder) requires \
                     the provider and will return UNSUPPORTED"
                .to_string(),
        }
    );

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let host = env::var("HOST").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    let selection = select_cuda_arch(
        env::var("APXINF_CUDA_ARCH").ok(),
        env::var("APXINF_CUDA_ARCH_CUTLASS").ok(),
        &host,
        &target,
        &bundled_nvcc,
        &out,
    )
    .unwrap_or_else(|error| {
        panic!(
            "CUDA architecture selection failed: {error}\nSet APXINF_CUDA_ARCH explicitly when cross-compiling"
        )
    });
    match &selection.source {
        ArchSource::Explicit => println!("cargo:warning=GEMM targets selected explicitly"),
        ArchSource::Detected { device } => {
            println!("cargo:warning=GEMM target detected from current CUDA device {device}")
        }
    }
    let target_summary = selection
        .targets
        .iter()
        .map(|target| format!("{} (CUTLASS {})", target.nvcc_arch, target.cutlass_arch))
        .collect::<Vec<_>>()
        .join(", ");
    println!("cargo:warning=GEMM targets: {target_summary}");

    let native_sm110 = selection.targets.iter().any(|target| target.sm() == 110)
        && selection
            .targets
            .iter()
            .any(|target| is_cutlass_sm100_family(&target.cutlass_arch));
    let nvfp4_gemm_swiglu = native_sm110;
    if nvfp4_gemm_swiglu {
        println!("cargo:rustc-cfg=apxinf_nvfp4_gemm_swiglu");
    }
    if native_sm110 {
        println!("cargo:rustc-cfg=apxinf_segmented_attention_sm110");
    }
    // CUDA 13 renamed Thor SM101 to SM110. The checked-in compatibility
    // archive is validated on both runtime spellings; keep the target exact
    // so unrelated Blackwell devices do not select these Thor-only kernels.
    let edge_nvfp4_moe = cpu_arch == "aarch64"
        && selection.targets.len() == 1
        && matches!(selection.targets[0].sm(), 101 | 110);
    if edge_nvfp4_moe {
        println!("cargo:rustc-cfg=apxinf_edge_nvfp4_moe");
        println!("cargo:rustc-cfg=apxinf_qwen35_suffix_fmha");
    }
    let edge_bf16_root = native.join("kernels/edge_bf16_moe");
    let edge_bf16_header = edge_bf16_root
        .join("generated")
        .join("edge_bf16_moe_sm110_grouped.h");
    let edge_bf16_archive = edge_bf16_root
        .join("aot/aarch64-sm110-cuda12")
        .join("libapxinf_edge_bf16_moe_sm110_cuda12.a");
    // The BF16 CuTeDSL archive is emitted for CUDA 12's SM101a spelling, but
    // CUDA 13 identifies the same Thor GPU as SM110 and loads that archive.
    // Its small CUDA runner is compiled for the toolchain's native spelling.
    let edge_bf16_target = cpu_arch == "aarch64"
        && selection.targets.len() == 1
        && matches!(selection.targets[0].sm(), 101 | 110);
    let edge_bf16_moe =
        edge_bf16_target && edge_bf16_header.is_file() && edge_bf16_archive.is_file();
    if edge_bf16_moe {
        println!("cargo:rustc-cfg=apxinf_edge_bf16_moe");
    }

    let build_id_overridden = env::var_os("APXINF_KERNEL_BUILD_ID").is_some();
    let id = env::var("APXINF_KERNEL_BUILD_ID").unwrap_or_else(|_| {
        gemm_fingerprint::build_id(
            &native,
            &target,
            selection
                .targets
                .iter()
                .map(|arch| (arch.nvcc_arch.as_str(), arch.cutlass_arch.as_str())),
        )
    });
    let conv3d_id = conv3d_fingerprint::build_id(
        &native,
        &target,
        selection
            .targets
            .iter()
            .map(|arch| (arch.nvcc_arch.as_str(), arch.cutlass_arch.as_str())),
    );
    // This exact Final port changes provider allocation/ownership and recipe
    // alias lookup, not computation, candidate IDs/configurations, Spec fields
    // or resource limits. Keep the real new build ID, and accept the reviewed
    // parent's exact recipes (plus its existing alias). Any subsequent native
    // edit changes this fingerprint and disables these compatibility entries.
    let scratch_gemm_compat = (!build_id_overridden && target == "aarch64-unknown-linux-gnu")
        .then(|| match id.as_str() {
            "gemm-kb1-cc31b9241c0598330dcf1f542de84f21" => Some((
                "gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3",
                Some("gemm-kb1-bb23d65e2247664ba58ac5c3284fd7bb"),
            )),
            "gemm-kb1-2938d1beac226a3854a69ce82017c98a" => Some((
                "gemm-kb1-15df54cd86ce6dc7fef36a6e56ed7db6",
                Some("gemm-kb1-0df81e227cb4a241a00bc6edae6f1f8e"),
            )),
            "gemm-kb1-df2bdb8f808cedffbae6911d2257ba26" => Some((
                "gemm-kb1-8b146483d1517a74f6694da94bc5f3da",
                Some("gemm-kb1-a19af47548e6ff4b8f2117ac12252682"),
            )),
            "gemm-kb1-44484d2f6865d11ee61123806551b633" => {
                Some(("gemm-kb1-812bc8459711cf7b9e99084cabe3f289", None))
            }
            "gemm-kb1-0c11eeca491b2ece4b9e6e315b4345bf" => {
                Some(("gemm-kb1-643b514ae9b630d87e14928c12e128cd", None))
            }
            _ => None,
        })
        .flatten();
    let parent_gemm_id = scratch_gemm_compat.map(|(parent, _)| parent);
    if let Some(parent_id) = parent_gemm_id {
        println!("cargo:rustc-env=APXINF_GEMM_PARENT_RECIPE_ID={parent_id}");
    }
    // The 68b12f23 Thor-U package was built with this GEMM key. Changing only
    // recipe selection changes the whole-tree build ID, even though the tuned
    // providers and kernels are identical. Expose the old key only while the
    // provider/kernel/ABI source fingerprint still matches that package.
    // Range lookup changes selection code but not the Final providers. Accept
    // Final's previous v11 recipes only for these exact reviewed native trees;
    // any later native edit changes the fingerprint and disables the alias.
    let final_gemm_legacy_id = (!build_id_overridden && target == "aarch64-unknown-linux-gnu")
        .then(|| match id.as_str() {
            // M-only BF16/NVFP4 range selection leaves the reviewed parent's
            // providers, kernels, configuration IDs and ABI unchanged. These
            // exact build IDs keep its measured recipes usable; another native
            // edit invalidates this alias in the usual way.
            "gemm-kb1-e6cb7011a92e22f8de45cfabcc3883e3" => {
                Some("gemm-kb1-bb23d65e2247664ba58ac5c3284fd7bb")
            } // SM110a
            "gemm-kb1-15df54cd86ce6dc7fef36a6e56ed7db6" => {
                Some("gemm-kb1-0df81e227cb4a241a00bc6edae6f1f8e")
            } // SM110 / CUTLASS SM110a
            "gemm-kb1-8b146483d1517a74f6694da94bc5f3da" => {
                Some("gemm-kb1-a19af47548e6ff4b8f2117ac12252682")
            } // SM101 / CUTLASS SM101a
            "gemm-kb1-f51573015db23175e0203f8d2c760a8a" => {
                Some("gemm-kb1-2e8db09abe093fa5281a6de21dc887c4")
            } // SM101
            "gemm-kb1-3ec7033ec00ca910f439d895a641f55e" => {
                Some("gemm-kb1-1964cfa192b3b0571161d31159656308")
            } // SM110
            _ => None,
        })
        .flatten();
    let legacy_gemm_id = scratch_gemm_compat
        .and_then(|(_, legacy)| legacy)
        .or(final_gemm_legacy_id)
        .or_else(|| {
            (!build_id_overridden
                && target == "aarch64-unknown-linux-gnu"
                && gemm_fingerprint::recipe_compat_source_id(&native)
                    == "1a22226531e8e96121e95345ab5304a9")
                .then_some("gemm-kb1-cd9800c2b6bc6d05b55c19c4ea36d605")
        });
    if let Some(legacy_id) = legacy_gemm_id {
        println!("cargo:rustc-env=APXINF_GEMM_LEGACY_RECIPE_ID={legacy_id}");
    }
    let attention_id = attention_fingerprint::build_id(
        &native,
        &target,
        selection
            .targets
            .iter()
            .map(|arch| (arch.nvcc_arch.as_str(), arch.cutlass_arch.as_str())),
    );
    let parent_attention_id = (!build_id_overridden && target == "aarch64-unknown-linux-gnu")
        .then(|| match attention_id.as_str() {
            // Scalar-row child adds a disjoint v9 policy; all existing modes
            // retain identical kernels, candidates, resources and key suffixes.
            "attention-kb1-0ea4b932c5e97a938e7bba7f2cae3269" => {
                Some("attention-kb1-70a31fb1b2940a492cc82c31d0abcdd7")
            }
            "attention-kb1-a301c3816f5503c0e397622f19b8f496" => {
                Some("attention-kb1-4387c29678b8269d2ef3969cf615c001")
            }
            "attention-kb1-70a31fb1b2940a492cc82c31d0abcdd7" => {
                Some("attention-kb1-99d246fa110b8c6cb4d01026d8e87c04")
            }
            "attention-kb1-122a55bc896b825d3c22bbf7b16f8a6b" => {
                Some("attention-kb1-7ca9dc7fcf3e6aa6581e1b935dcf8328")
            }
            "attention-kb1-743e213a6a886941cd8981933e21830c" => {
                Some("attention-kb1-4c680b21569d1211c0db6faeb2dcf177")
            }
            "attention-kb1-9ef5d08015ca73ae7ea8b6b2cdb53a30" => {
                Some("attention-kb1-fca53f8d92228d7a633df772e0dd181b")
            }
            _ => None,
        })
        .flatten();
    if let Some(parent_id) = parent_attention_id {
        println!("cargo:rustc-env=APXINF_ATTENTION_PARENT_RECIPE_ID={parent_id}");
    }
    // Shared runtime bookkeeping also changes Attention's whole-tree ID.
    // Keep the frozen binary's exact recipes usable only while all provider,
    // kernel and ABI sources still match the reviewed compatibility set.
    let final_attention_legacy_id = (target == "aarch64-unknown-linux-gnu")
        .then(|| match attention_id.as_str() {
            "attention-kb1-0ea4b932c5e97a938e7bba7f2cae3269" => {
                Some("attention-kb1-99d246fa110b8c6cb4d01026d8e87c04")
            }
            "attention-kb1-903fed08507ff8f69806467232cc8870" => {
                Some("attention-kb1-add4d4e6cc5d7a3ad958a70ba5557c12")
            } // SM101
            "attention-kb1-278218e6abe897d91d706c1fa37b18dc" => {
                Some("attention-kb1-e471128a0b8a14f0abc3abb7bd1b399e")
            } // SM110
            _ => None,
        })
        .flatten();
    let legacy_attention_id = final_attention_legacy_id.or_else(|| {
        (target == "aarch64-unknown-linux-gnu"
            && attention_fingerprint::recipe_compat_source_id(&native)
                == "7df0ba17376aca6a0a2c38e5512f92c8")
            .then_some("attention-kb1-1be98f5387acae8edc0852a681e9a973")
    });
    if let Some(legacy_id) = legacy_attention_id {
        println!("cargo:rustc-env=APXINF_ATTENTION_LEGACY_RECIPE_ID={legacy_id}");
    }
    assert!(
        !id.chars()
            .any(|character| matches!(character, '\n' | '\r' | '"')),
        "invalid kernel build ID"
    );
    println!("cargo:rustc-env=APXINF_KERNEL_BUILD_ID={id}");
    write_arch_header(&out, &selection);

    let adapters = native.join("adapters");
    let mut generic_sources = [
        "runtime.cpp",
        "graph/frontier.cpp",
        "gemm/candidates.cpp",
        "gemm/tuning_key.cpp",
        "../framework/tuning_db.cpp",
        "gemm/autotune.cpp",
        "gemm/reference.cpp",
        "gemm/execution.cpp",
        "gemm/providers/cublas.cu",
        "gemm/providers/cublaslt.cu",
        "gemm/providers/cutlass.cu",
        "gemm/providers/custom.cu",
        "gemm/providers/pairwise_bf16.cu",
        "gemm/providers/weight_only.cpp",
        "gemm/providers/pairwise_bf16.cu",
        "attention/candidates.cpp",
        "attention/tuning_key.cpp",
        "attention/autotune.cpp",
        "attention/execution.cpp",
        "attention/gates.cpp",
        "attention/providers/custom.cu",
        "attention/staged_bf16.cu",
        "attention/staged_tiled_bf16.cu",
        "attention/materialized_bf16.cu",
        "attention/providers/wide_bf16.cu",
        "elementwise/ops.cpp",
        "cache/ops.cpp",
        "code2wav/ops.cpp",
        "pointwise/fixed_bf16.cu",
        "pointwise/prefill_f16.cpp",
        "activation/fixed_bf16.cu",
        "activation/fixed_decode.cu",
        "activation/fixed_f16.cu",
        "activation/fixed_swiglu_bf16.cu",
        "attention/fixed_bf16.cu",
        "attention/fixed_decode.cu",
        "attention/fixed_f16.cu",
        "cache/fixed_decode.cu",
        "cache/write_token.cu",
        "elementwise/fixed_bf16.cu",
        "elementwise/fixed_decode.cu",
        "elementwise/fixed_f16.cu",
        "elementwise/fixed_rows.cu",
        "attention/gates_rounded_bf16.cu",
        "embedding/fixed_bf16.cu",
        "embedding/fixed_decode.cu",
        "embedding/sinusoidal_table.cu",
        "gemm/gemv.cpp",
        "gdn/fixed.cu",
        "norm/fixed_bf16.cu",
        "norm/warp_welford.cu",
        "norm/fixed_decode.cu",
        "norm/fixed_f16.cu",
        "norm/fixed_gated_bf16.cu",
        "norm/fused_bf16.cu",
        "preprocess/fixed_bf16.cu",
        "preprocess/fixed_f16.cu",
        "preprocess/planning_bf16.cu",
        "quantization/fixed_bf16.cu",
        "quantization/per_tensor.cpp",
        "rope/fixed_bf16.cu",
        "rope/fixed_decode.cu",
        "rope/fixed_f16.cu",
        "rope/interleaved.cu",
        "rope/qkv_bf16.cu",
        "rope/partial.cpp",
        "rope/partial_f16.cpp",
        "../kernels/custom/rope_partial_f16.cu",
        "../kernels/custom/attention_gates_f16.cu",
        "preprocess/ops.cpp",
        "gemm/quantize_f16.cpp",
        "gdn/execution.cpp",
        "gdn/verify.cpp",
        "sampling/argmax.cpp",
        "conv/ops.cpp",
        "sampling/suppress_bf16.cu",
        "sampling/launch.cu",
        "conv1d/fixed_f32.cu",
        "sampling/exponential_race.cu",
        "norm/launch.cu",
        "norm/welford4.cu",
        "pointwise/launch.cu",
        "pointwise/gelu_tanh_exp2.cu",
        "rope/launch.cu",
        "rope/staged_fp32.cu",
        "gather/launch.cu",
        "quantization/launch.cu",
        "cache/l2_warm.cu",
        "volume.cu",
        "conv3d.cu",
        "conv2d.cu",
        "whisper_frontend.cu",
        "qk_norm_rope.cu",
        "recurrence.cu",
        "reduction.cu",
        "tensor_metadata.cu",
        "prefetch/l2_prefetch.cu",
        "attn_helpers/execution.cpp",
        "../kernels/custom/attn_ops.cu",
        "../kernels/custom/mlp_ops.cu",
        "../kernels/custom/model_ops.cu",
        "elementwise/execution.cpp",
        "elementwise/fp16.cpp",
        "gdn/fp16.cpp",
        "../kernels/custom/mlp_ops_f16.cu",
        "../kernels/custom/gdn_ops_f16.cu",
        "moe.cu",
        "../kernels/qwen35/moe.cu",
        "qwen35_attention.cu",
        "../kernels/qwen35/qwen35_attention.cu",
        "graph_switch.cu",
    ]
    .map(|source| adapters.join(source))
    .to_vec();
    generic_sources.push(native.join("kernels/custom/norm_weight_offset.cu"));
    generic_sources.push(native.join("kernels/custom/pointwise_ops.cu"));
    generic_sources.push(native.join("kernels/custom/quantization_ops.cu"));
    generic_sources.push(native.join("kernels/custom/gemv.cu"));
    generic_sources.push(native.join("kernels/custom/nvfp4_weight_gemv.cu"));
    generic_sources.push(native.join("kernels/custom/nvfp4_weight_gemv_f16.cu"));
    generic_sources.push(native.join("kernels/custom/elementwise_ops.cu"));
    generic_sources.push(native.join("kernels/custom/cache_ops.cu"));
    generic_sources.push(native.join("kernels/custom/quant_ops.cu"));
    generic_sources.push(native.join("kernels/rope/multimodal.cu"));
    generic_sources.push(native.join("kernels/custom/preprocess_ops.cu"));
    generic_sources.push(native.join("kernels/custom/gdn_ops.cu"));
    generic_sources.push(native.join("kernels/flashinfer_gdn/flashinfer_gdn_tma.cpp"));
    generic_sources.push(native.join("kernels/custom/rope_partial.cu"));
    generic_sources.push(native.join("kernels/custom/norm_head.cu"));
    generic_sources.push(native.join("kernels/custom/attention_gates.cu"));
    generic_sources.push(native.join("kernels/custom/gather_embedding.cu"));
    generic_sources.push(native.join("kernels/custom/sampling_argmax.cu"));
    generic_sources.push(native.join("kernels/custom/code2wav_ops.cu"));
    generic_sources.push(native.join("adapters/conv1d/launch.cu"));

    generic_sources.push(native.join("kernels/moe/routed.cu"));
    generic_sources.push(native.join("adapters/relative_attention/launch.cu"));
    generic_sources.push(native.join("kernels/custom/conv_ops.cu"));
    generic_sources.push(native.join("tests/framework_backend.cu"));
    if edge_nvfp4_moe {
        generic_sources.push(native.join("kernels/edge_nvfp4_moe/runner.cu"));
        generic_sources.push(native.join("kernels/edge_nvfp4_moe/runner_f16.cu"));
    } else {
        generic_sources.push(native.join("kernels/edge_nvfp4_moe/stub.cpp"));
    }
    if edge_bf16_moe {
        generic_sources.push(native.join("kernels/edge_bf16_moe/runner.cu"));
        generic_sources.push(native.join("kernels/edge_bf16_moe/runner_f16.cu"));
    } else {
        generic_sources.push(native.join("kernels/edge_bf16_moe/stub.cpp"));
    }
    let cutlass_root = native.join("kernels/cutlass");
    let fa2_root = native.join("kernels/fa2");
    let fa2_compat_root = native.join("kernels/fa2_compat");
    let attention_kernel_root = native.join("kernels/attention");
    let mut cutlass_sources = Vec::new();
    let mut sm110_sources = Vec::new();
    if edge_nvfp4_moe && native_sm110 {
        sm110_sources.push(native.join("kernels/edge_nvfp4_moe/quantize_f16_sm110a.cu"));
    }
    let mut cutlass_sm87_sources = Vec::new();
    let mut cutlass_sm89_sources = Vec::new();
    if selection
        .targets
        .iter()
        .any(|target| matches!(target.cutlass_arch.as_str(), "sm_87" | "sm_89"))
    {
        cutlass_sm87_sources.push(cutlass_root.join("ops/gemm").join("gemm_i8_bf16_sm80.cu"));
    }
    if selection
        .targets
        .iter()
        .any(|target| target.cutlass_arch == "sm_89")
    {
        cutlass_sm89_sources.push(
            cutlass_root
                .join("ops/gemm")
                .join("gemm_bf16_geglu_sm89.cu"),
        );
    }
    if selection
        .targets
        .iter()
        .any(|target| is_cutlass_sm100_family(&target.cutlass_arch))
    {
        // The NVFP4-A16 GEMV does not use CUTLASS, but its FP4 conversion
        // instructions require the architecture-specific Blackwell feature
        // target (sm_101a on CUDA 12 Thor, sm_110a on CUDA 13).  Compiling it
        // with generic sm_101 is valid but silently lowers the conversions to
        // a roughly 4x slower sequence.
        cutlass_sources.push(native.join("kernels/custom/nvfp4_a16_blackwell_gemv.cu"));
        cutlass_sources.push(native.join("kernels/custom/nvfp4_a16_blackwell_gemv_f16.cu"));
        let operators = cutlass_root.join("ops/gemm");
        cutlass_sources.extend(
            [
                "gemm_nvfp4_f16_sm100.cu",
                "gemm_e4m3_f16_sm100.cu",
                "gemm_e4m3_geglu_interleaved_sm100.cu",
                "gemm_bf16_geglu_sm100.cu",
                "gemm_bf16_geglu_interleaved_sm100.cu",
                "gemm_nvfp4_sm100.cu",
                "gemm_bf16_gelu_exact_sm100.cu",
                "gemm_bf16_relu2_sm100.cu",
            ]
            .map(|source| operators.join(source)),
        );
        // K-major UP candidate (B in N-major layout); see kernels/upkmajor.
        cutlass_sources.push(native.join("kernels/upkmajor/task-k.cu"));
        if native_sm110 {
            sm110_sources.push(operators.join("gemm_nvfp4_swiglu_sm100.cu"));
            let attention = cutlass_root.join("ops/attention");
            sm110_sources.extend(
                [
                    "fmha_d256_causal_sm110.cu",
                    "fmha_d256_split_batch_sm110.cu",
                    "fmha_strided_groups_sm110.cu",
                    "fmha_d128_causal_sm110.cu",
                ]
                .map(|source| attention.join(source)),
            );
            sm110_sources.extend([
                native.join("adapters/attention/providers/segmented_sm110.cu"),
                native.join("kernels/custom/gdn_bf16_prefill_prologue.cu"),
                native.join("adapters/gdn/providers/bf16_prefill_sm110.cu"),
                native.join("kernels/flashinfer_gdn/gdn_bf16_prefill_sm110_launch.cu"),
            ]);
        }
        cutlass_sources.push(adapters.join("attention/providers/cutlass.cu"));
        cutlass_sources.push(adapters.join("attention/providers/cutlass_persistent.cu"));
        if edge_nvfp4_moe {
            cutlass_sources.push(adapters.join("qwen35_suffix_fmha.cu"));
        }
        // Vendored FlashInfer Cake GDN prefill: plain CUDA C++, but it needs
        // the same compute_110a codegen as the CUTLASS group because it emits
        // tcgen05 and TMA. See native/kernels/flashinfer_gdn/README.md.
        // sm_120/sm_120a (consumer Blackwell) have no tcgen05, so keep the
        // unsupported-status stub there (the Cake prefill emits tcgen05).
        let has_tcgen05 = selection.targets.iter().any(|target| {
            matches!(
                target.cutlass_arch.as_str(),
                "sm_100" | "sm_100a" | "sm_101" | "sm_101a" | "sm_110" | "sm_110a"
            )
        });
        if has_tcgen05 {
            cutlass_sources.push(native.join("kernels/flashinfer_gdn/flashinfer_gdn_launch.cu"));
        } else {
            generic_sources.push(native.join("kernels/flashinfer_gdn/flashinfer_gdn_stub.cpp"));
        }
    } else {
        generic_sources.push(native.join("kernels/custom/nvfp4_a16_blackwell_gemv_stub.cpp"));
        // No sm100 target: the kernel translation unit is absent, so link the
        // unsupported-status stub in its place (a weak symbol is not enough —
        // once the archive resolves the weak definition it never pulls the
        // strong member, which turned the real kernel into the stub on Thor).
        generic_sources.push(native.join("kernels/flashinfer_gdn/flashinfer_gdn_stub.cpp"));
    }
    let has_fa2 = selection.targets.iter().any(|target| target.sm() >= 80);
    // The allocation-free FA2 decode ABI is a stub that returns
    // APXINF_STATUS_UNSUPPORTED unless FA2 was compiled in; surface that so a
    // dependent crate can select the fallback without a runtime failure path.
    if has_fa2 {
        println!("cargo:rustc-cfg=apxinf_fa2_decode");
    }
    // Always compiled: without APXINF_ATTENTION_FA2 the translation unit is
    // only the extern "C" direct-dispatch stubs (strong symbols in the same
    // TU — a weak stub beside a strong member does not link correctly out of
    // a static archive).
    generic_sources.push(adapters.join("attention/providers/fa2.cpp"));
    let mut fa2_sources = Vec::new();
    if has_fa2 {
        fa2_sources.extend(
            [
                "fa2.cu",
                "fa2_decode_splitkv.cu",
                "fa2_packed_gqa.cu",
                "fa2_decode_splitkv_hdim128.cu",
                "flash_attn/flash_fwd_hdim128_bf16_sm80.cu",
                "flash_attn/flash_fwd_hdim256_bf16_sm80.cu",
                "flash_attn/flash_fwd_split_hdim256_bf16_sm80.cu",
            ]
            .map(|source| fa2_root.join(source)),
        );
        fa2_sources.extend(
            [
                "fa2_fwd_hdim96_f16.cu",
                "fa2_fwd_hdim64_bf16.cu",
                "fa2_fwd_hdim96_bf16.cu",
                "fa2_fwd_hdim128_extra.cu",
                "fa2_fwd_hdim256_extra.cu",
                "fa2_fwd_split_hdim256_f16.cu",
            ]
            .map(|source| attention_kernel_root.join(source)),
        );
    }
    let mut fa2_e4m3_sources = Vec::new();
    if selection
        .targets
        .iter()
        .any(|target| is_cutlass_sm100_family(&target.cutlass_arch))
    {
        fa2_e4m3_sources.extend(
            ["fa2_f16_e4m3_522.cu", "fa2_fwd_hdim256_e4m3.cu"]
                .map(|source| attention_kernel_root.join(source)),
        );
    }
    let patched_fa2_root =
        (!fa2_e4m3_sources.is_empty()).then(|| stage_patched_fa2(&native, &fa2_root, &out));
    let missing_sources = generic_sources
        .iter()
        .chain(&cutlass_sources)
        .chain(&sm110_sources)
        .chain(&cutlass_sm87_sources)
        .chain(&cutlass_sm89_sources)
        .chain(&fa2_sources)
        .chain(&fa2_e4m3_sources)
        .filter(|path| !path.is_file())
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>();
    assert!(
        missing_sources.is_empty(),
        "native build sources are missing:\n{}",
        missing_sources.join("\n")
    );

    let cuda_includes = [
        PathBuf::from(format!("{cuda}/include")),
        PathBuf::from(format!("{cuda}/targets/{cpu_arch}/include")),
        PathBuf::from(format!("{cuda}/targets/aarch64-linux/include")),
        PathBuf::from(format!("{cuda}/thor/targets/aarch64-linux/include")),
    ];
    let cutlass_includes = [
        cutlass_root.clone(),
        cutlass_root.join("fmha"),
        cutlass_root.join("include"),
        cutlass_root.join("tools/util/include"),
    ];
    let has_cutlass = !cutlass_sources.is_empty();
    let has_cutlass_sm87 = !cutlass_sm87_sources.is_empty();
    let has_cutlass_sm89 = !cutlass_sm89_sources.is_empty();
    let generic_codegen = gencode_args(
        selection
            .targets
            .iter()
            .map(|target| target.nvcc_arch.clone()),
    );
    let cutlass_codegen = gencode_args(
        selection
            .targets
            .iter()
            .filter(|target| is_cutlass_sm100_family(&target.cutlass_arch))
            .map(|target| target.cutlass_arch.clone()),
    );
    let sm110_codegen = gencode_args(
        selection
            .targets
            .iter()
            .filter(|target| target.sm() == 110)
            .map(|target| target.cutlass_arch.clone()),
    );
    let cutlass_sm89_codegen = gencode_args(
        selection
            .targets
            .iter()
            .filter(|target| target.cutlass_arch == "sm_89")
            .map(|target| target.cutlass_arch.clone()),
    );
    let cutlass_sm87_codegen = gencode_args(
        selection
            .targets
            .iter()
            .filter(|target| matches!(target.cutlass_arch.as_str(), "sm_87" | "sm_89"))
            .map(|target| target.cutlass_arch.clone()),
    );
    let fa2_codegen = gencode_args(
        selection
            .targets
            .iter()
            .filter(|target| target.sm() >= 80)
            .map(|target| target.nvcc_arch.clone()),
    );
    let mut objects = Vec::new();
    let workers = nvcc_build::parallelism();
    let mut jobs: Vec<nvcc_build::CompileJob> = Vec::new();
    for (index, source) in generic_sources
        .drain(..)
        .map(|source| (source, false, false, false, false, false, false))
        .chain(
            cutlass_sources
                .into_iter()
                .map(|source| (source, true, false, false, false, false, false)),
        )
        .chain(
            sm110_sources
                .into_iter()
                .map(|source| (source, false, true, false, false, false, false)),
        )
        .chain(
            cutlass_sm87_sources
                .into_iter()
                .map(|source| (source, false, false, true, false, false, false)),
        )
        .chain(
            cutlass_sm89_sources
                .into_iter()
                .map(|source| (source, false, false, false, true, false, false)),
        )
        .chain(
            fa2_sources
                .into_iter()
                .map(|source| (source, false, false, false, false, true, false)),
        )
        .chain(
            fa2_e4m3_sources
                .into_iter()
                .map(|source| (source, false, false, false, false, false, true)),
        )
        .enumerate()
    {
        let (source, is_cutlass, is_sm110, is_cutlass_sm87, is_cutlass_sm89, is_fa2, is_fa2_e4m3) =
            source;
        let stem = source.file_stem().unwrap().to_string_lossy().to_string();
        let source_key = stable_source_key(&source, &native);
        let object = out.join(format!("gemm-{source_key:016x}-{stem}.o"));
        let mut command = Command::new(&bundled_nvcc);
        command
            .arg("-c")
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .args(if cfg!(windows) {
                &["-O3", "-std=c++17"][..]
            } else {
                &["--compiler-options", "-fPIC", "-O3", "-std=c++17"][..]
            })
            .arg(format!("-I{}", native.join("include").display()))
            .arg(format!("-I{}", out.display()));
        // The conv1d adapter carries an optional cuDNN provider.
        if source.components().any(|part| part.as_os_str() == "conv1d") {
            if let Some(directory) = &cudnn_include {
                command.arg("-DAPXINF_CONV1D_CUDNN=1");
                command.arg(format!("-I{}", directory.display()));
            }
        }
        if matches!(
            source.file_name().and_then(|s| s.to_str()),
            Some(
                "welford4.cu"
                    | "staged_bf16.cu"
                    | "staged_tiled_bf16.cu"
                    | "staged_fp32.cu"
                    | "gelu_tanh_exp2.cu"
            )
        ) {
            command.arg("--fmad=false");
        }
        // The build IDs fold a whole-tree fingerprint, so they change on any
        // kernel edit. Only the two tuning-key translation units read them;
        // putting them on every command line would invalidate the whole object
        // cache whenever one source file moves.
        if source
            .file_name()
            .is_some_and(|name| name == "tuning_key.cpp")
        {
            if source
                .to_string_lossy()
                .replace('\\', "/")
                .contains("/gemm/")
            {
                command.arg(format!("-DAPXINF_GEMM_BUILD_ID=\"{id}\""));
                if let Some(parent_id) = parent_gemm_id {
                    command.arg(format!("-DAPXINF_GEMM_PARENT_BUILD_ID=\"{parent_id}\""));
                }
                if let Some(legacy_id) = legacy_gemm_id {
                    command.arg(format!("-DAPXINF_GEMM_LEGACY_BUILD_ID=\"{legacy_id}\""));
                }
            } else {
                command.arg(format!("-DAPXINF_ATTENTION_BUILD_ID=\"{attention_id}\""));
                if let Some(parent_id) = parent_attention_id {
                    command.arg(format!(
                        "-DAPXINF_ATTENTION_PARENT_BUILD_ID=\"{parent_id}\""
                    ));
                }
                if let Some(legacy_id) = legacy_attention_id {
                    command.arg(format!(
                        "-DAPXINF_ATTENTION_LEGACY_BUILD_ID=\"{legacy_id}\""
                    ));
                }
            }
        }
        if source.file_name().is_some_and(|name| name == "conv3d.cu") {
            if let Some(directory) = &cudnn_include {
                command.arg(format!("-I{}", directory.display()));
            }
            command.arg(format!("-DAPXINF_CONV3D_BUILD_ID=\"{conv3d_id}-{id}\""));
        }
        command.args(if is_sm110 {
            &sm110_codegen
        } else if is_cutlass || is_fa2_e4m3 {
            &cutlass_codegen
        } else if is_cutlass_sm87 {
            &cutlass_sm87_codegen
        } else if is_cutlass_sm89 {
            &cutlass_sm89_codegen
        } else if is_fa2 {
            &fa2_codegen
        } else {
            &generic_codegen
        });
        for include in cuda_includes.iter().filter(|path| path.is_dir()) {
            command.arg(format!("-I{}", include.display()));
        }
        if has_cutlass {
            command.arg("-DAPXINF_GEMM_CUTLASS=1");
            command.arg("-DAPXINF_ATTENTION_CUTLASS=1");
        }
        if nvfp4_gemm_swiglu {
            command.arg("-DAPXINF_NVFP4_GEMM_SWIGLU=1");
        }
        if native_sm110 {
            command.arg("-DAPXINF_SEGMENTED_ATTENTION_SM110=1");
        }
        if edge_nvfp4_moe && native_sm110 {
            command.arg("-DAPXINF_NATIVE_FP4_PACKING=1");
        }
        if edge_nvfp4_moe
            && matches!(
                stem.as_str(),
                "nvfp4_a16_blackwell_gemv" | "nvfp4_a16_blackwell_gemv_f16"
            )
        {
            command.arg("-DAPXINF_THOR_NVFP4_LM_HEAD=1");
        }
        if has_cutlass_sm89 {
            command.arg("-DAPXINF_GEMM_CUTLASS_SM89=1");
        }
        if has_cutlass_sm87 {
            command.arg("-DAPXINF_GEMM_CUTLASS_SM87_W8A8=1");
        }
        if has_fa2 {
            command.arg("-DAPXINF_ATTENTION_FA2=1");
        }
        if !cutlass_codegen.is_empty() {
            command.arg("-DAPXINF_ATTENTION_FA2_E4M3=1");
        }
        if is_cutlass || is_sm110 || is_cutlass_sm87 || is_cutlass_sm89 {
            command.args(["--expt-relaxed-constexpr", "--expt-extended-lambda"]);
            // `nvcc -O3` does not imply `-DNDEBUG`, so every `CUTLASS_ASSERT`
            // survives into device code (97 `BPT.TRAP` instructions in the
            // FMHA family before this). Scoped to the CUTLASS translation
            // units so the other adapters keep their asserts.
            command.arg("-DNDEBUG");
            for include in &cutlass_includes {
                command.arg(format!("-I{}", include.display()));
            }
            if source
                .file_name()
                .is_some_and(|name| name == "gemm_e4m3_geglu_interleaved_sm100.cu")
            {
                command.arg("-DAPXINF_FP8_DUAL_GEGLU_PRODUCTION=1");
            }
            if source
                .file_name()
                .is_some_and(|name| name == "gemm_bf16_geglu_interleaved_sm100.cu")
            {
                command.arg("-DAPXINF_BF16_DUAL_GEGLU_PRODUCTION=1");
            }
            let file_name = source.file_name().and_then(|name| name.to_str());
            const D256_APPROX_EXP: &[&str] = &["-DAPXINF_EX2_APPROX=1", "-DAPXINF_EX2_FTZ=1"];
            const D256_COMMON: &[&str] = &[
                "-DAPXINF_DEBUG_SHOW_SO=0",
                "-DAPXINF_FUSE_ROWSUM=1",
                "-DAPXINF_P_FLUSH_HALF=1",
                "-DAPXINF_CORR_RING2=1",
                "-DAPXINF_LOAD_SHAPE_PER_MODE=1",
            ];
            if file_name == Some("fmha_d128_causal_sm110.cu") {
                // MiniCPM5 head-major prefill FMHA: asm `ex2.approx.ftz`
                // instead of the guarded `exp2f`; equal in the normal range.
                command.args(["-DAPXINF_EX2_APPROX=1", "-DAPXINF_EX2_FTZ=1"]);
            }
            if file_name == Some("fmha_d256_causal_sm110.cu") {
                command.args(D256_APPROX_EXP).args(D256_COMMON).args([
                    "-DAPXINF_EX2_EMU_FREQ=14",
                    "-DAPXINF_EX2_EMU_RES=6",
                    "-DAPXINF_EX2_EMU_START_FRG=0",
                    "-DAPXINF_RESCALE_THRESHOLD=0.0f",
                    "-DAPXINF_KV_DESCENDING=0",
                    "-DAPXINF_ROWSUM_QUARTERS=1",
                    "-DAPXINF_ACC_SCALE_HALF=1",
                    "-DAPXINF_ROWSUM_RESCALE_RN=1",
                    "-DAPXINF_FINAL_NORM=3",
                    "-DAPXINF_S_PIPE_STAGES=2",
                ]);
            }
            if file_name == Some("qwen35_suffix_fmha.cu") {
                command.args(D256_COMMON).args([
                    "-DAPXINF_EX2_APPROX=0",
                    "-DAPXINF_EX2_EMU_RES=0",
                    "-DAPXINF_RESCALE_THRESHOLD=0.0f",
                    "-DAPXINF_KV_DESCENDING=1",
                    "-DAPXINF_ROWSUM_QUARTERS=1",
                    "-DAPXINF_ACC_SCALE_HALF=1",
                    "-DAPXINF_ROWSUM_RESCALE_RN=1",
                    "-DAPXINF_FINAL_NORM=3",
                    "-DAPXINF_S_PIPE_STAGES=2",
                ]);
            }
            if file_name == Some("fmha_d256_split_batch_sm110.cu") {
                command.args(D256_APPROX_EXP).args(D256_COMMON).args([
                    "-DAPXINF_EX2_EMU_RES=0",
                    "-DAPXINF_RESCALE_THRESHOLD=8.0f",
                    "-DAPXINF_KV_DESCENDING=1",
                    "-DAPXINF_ROWSUM_QUARTERS=0",
                    "-DAPXINF_ACC_SCALE_HALF=0",
                    "-DAPXINF_ROWSUM_RESCALE_RN=0",
                    "-DAPXINF_FINAL_NORM=2",
                    "-DAPXINF_LSE_FA4=1",
                ]);
            }
            if file_name == Some("fmha_strided_groups_sm110.cu") {
                command.args([
                    "-DAPXINF_MASK_R2P=1",
                    "-DAPXINF_KV_DESCENDING=1",
                    "-DAPXINF_RESCALE_THRESHOLD=8.0f",
                    "-DAPXINF_EX2_APPROX=1",
                    "-DAPXINF_EX2_FTZ=1",
                    "-DAPXINF_DEBUG_SHOW_SO=0",
                    "-DAPXINF_FUSE_ROWSUM=1",
                    "-DAPXINF_EX2_EMU_FREQ=16",
                    "-DAPXINF_EX2_EMU_RES=4",
                    "-DAPXINF_EX2_EMU_START_FRG=1",
                    "-DAPXINF_ACC_SCALE_HALF=0",
                    "-DAPXINF_FINAL_NORM=1",
                    "-DAPXINF_NO_LSE=1",
                    "-DAPXINF_PERSISTENT=1",
                    "-DAPXINF_NUM_REGS_SOFTMAX=200",
                    "-DAPXINF_NUM_REGS_CORRECTION=64",
                    "-DAPXINF_NUM_REGS_OTHER=48",
                    "-DAPXINF_FMHA_KV_STAGES=4",
                    "-DAPXINF_SKIP_PAD_QSTAGE=1",
                    "-DAPXINF_P_CHUNKS16=1",
                    // The captured WallOSS/Qwen vision gates pin the separate
                    // RN rescale to preserve the translated row-sum arithmetic.
                    "-DAPXINF_ROWSUM_RESCALE_RN=1",
                ]);
            }
            if file_name == Some("gdn_bf16_prefill_sm110_launch.cu") {
                command.args(["-DHEAD_GROUP_LOG2=1", "-DNUM_O_HEADS_LOG2=5", "-DIS_GQA=0"]);
            }
        }
        if is_fa2 || is_fa2_e4m3 {
            command.args([
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            ]);
            // The runtime never enables these FA2 feature axes. Keep the
            // legacy compile-time pruning so every compiled specialization
            // matches the contract and split-KV does not instantiate an
            // unused combinatorial kernel set. The shared constant makes the
            // exact compile policy part of the Attention build fingerprint.
            command.args(attention_fingerprint::FA2_FIXED_FEATURE_DEFINES);
            command.arg(if is_fa2_e4m3 {
                "-DFLASH_NAMESPACE=apxinf_cuda_new_fa2_direct_e4m3"
            } else {
                "-DFLASH_NAMESPACE=apxinf_cuda_new_fa2"
            });
            if is_fa2_e4m3 {
                command.arg("-DAPXINF_FA2_DIRECT_E4M3=1");
            }
            command.arg(format!("-I{}", fa2_compat_root.display()));
            if is_fa2_e4m3 {
                command.arg(format!(
                    "-I{}",
                    patched_fa2_root
                        .as_ref()
                        .expect("E4M3 FA2 staging must exist")
                        .display()
                ));
            }
            command.arg(format!("-I{}", fa2_root.display()));
            command.arg(format!("-I{}", cutlass_root.join("include").display()));
        }
        // Skip the compile when a previous run produced a current object: the
        // recorded command line is identical and every dependency is older.
        // The misses join the worker pool after the loop.
        let deps = out.join(format!("gemm-{source_key:016x}-{stem}.d"));
        let stamp = out.join(format!("gemm-{source_key:016x}-{stem}.cmdline"));
        let cmdline = nvcc_build::describe_command(&command);
        if !cfg!(windows) && nvcc_build::object_is_current(&object, &deps, &stamp, &cmdline) {
            objects.push(object);
            continue;
        }
        if !cfg!(windows) && migrate_sibling_object_cache(&out, &object, &deps, &stamp, &cmdline) {
            objects.push(object);
            continue;
        }
        if !cfg!(windows) { command.arg("-MD").arg("-MF").arg(&deps); }
        jobs.push(nvcc_build::CompileJob {
            command,
            action: format!("compile {}", source.display()),
            stamp,
            cmdline,
        });
        objects.push(object);
    }
    nvcc_build::run_parallel(jobs, workers);

    let archive = out.join(if cfg!(windows) {
        "apxinf_gemm_native.lib"
    } else {
        "libapxinf_gemm_native.a"
    });
    let _ = std::fs::remove_file(&archive);
    let mut ar = Command::new(if cfg!(windows) { "lib.exe" } else { "ar" });
    if cfg!(windows) {
        ar.arg("/NOLOGO")
            .arg(format!("/OUT:{}", archive.display()))
            .args(&objects);
    } else {
        ar.arg("rcs").arg(&archive).args(&objects);
    }
    run(&mut ar, "archive GEMM native objects");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=apxinf_gemm_native");
    if cudnn_include.is_some() {
        println!("cargo:rustc-link-lib=cudnn");
    }
    if edge_nvfp4_moe {
        let edge_aot = native.join("kernels/edge_nvfp4_moe/aot/aarch64-sm110-cuda12");
        println!("cargo:rustc-link-search=native={}", edge_aot.display());
        println!("cargo:rustc-link-lib=static=apxinf_edge_nvfp4_moe_sm110_cuda12");
    }
    if edge_nvfp4_moe {
        println!(
            "cargo:rustc-link-search=native={}",
            native
                .join("kernels/edge_nvfp4_moe/aot/aarch64-sm101-cuda12")
                .display()
        );
        println!("cargo:rustc-link-lib=static=apxinf_edge_fp16_sm101_cuda12");
    }
    if edge_bf16_moe {
        let edge_aot = native.join("kernels/edge_bf16_moe/aot/aarch64-sm110-cuda12");
        println!("cargo:rustc-link-search=native={}", edge_aot.display());
        println!("cargo:rustc-link-lib=static=apxinf_edge_bf16_moe_sm110_cuda12");
    }
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cudart");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=dl");
    }
    // The vendored FlashInfer GDN prefill builds its TMA descriptors with
    // cuTensorMapEncodeTiled, which lives in the driver library rather than
    // the runtime.
    println!("cargo:rustc-link-lib=cuda");
    if !cfg!(windows) {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
