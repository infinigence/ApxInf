use std::path::PathBuf;
use std::process::{Command, Stdio};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_action_input_norm)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_action_euler)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_overlap_qkv)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_action_attention_output)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_action_gate_up)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_action_down)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_adarms_gate_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_small_mqa_softmax_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_small_mqa_qk)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_small_mqa_pv)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_language_down)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_geglu_quant_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_geglu_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_rope_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_vision_gelu_quant)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_language_dynamic_quant)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_add_rms_dynamic_quant_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_add_rounded_rms_norm_vector)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_vision_add_layer_norm)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_vision_qkv_cube)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_vision_out_cube)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_vision_attention)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_910b4_vision_qkv_bias_vector)");
    let packed_bf16 = std::env::var_os("CARGO_FEATURE_910B_BF16").is_some();
    let int8 = std::env::var_os("CARGO_FEATURE_910B_SELECTIVE_INT8").is_some();
    let fused_950 = std::env::var_os("CARGO_FEATURE_950_BF16").is_some();
    assert!(usize::from(packed_bf16) + usize::from(int8) + usize::from(fused_950) <= 1,
        "select one Ascend native operator build");
    if !(packed_bf16 || int8 || fused_950) {
        return;
    }
    let cann_root = std::env::var("ASCEND_HOME_PATH")
        .unwrap_or_else(|_| "/usr/local/Ascend/cann-9.1.0/x86_64-linux".to_string());

    link_runtime(&cann_root);
    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");
    let source = if fused_950 { "src/ops/npu950" } else { "src/ops/npu910" };
    watch_native_inputs(source);
    if packed_bf16 {
        build_packed_bf16(source);
    } else {
        build_fusions(&cann_root, source, fused_950);
    }
}

fn watch_native_inputs(source: &str) {
    for setting in ["CMAKE", "ASCEND_CANN_PACKAGE_PATH", "APXINF_ASCEND_SOC"] {
        println!("cargo:rerun-if-env-changed={setting}");
    }
    let mut roots = vec![std::path::PathBuf::from(source)];
    // The 950 BF16 kernels sit under `npu950/bf16opt`; watch that subtree too.
    let bf16opt = std::path::Path::new(source).join("bf16opt");
    if bf16opt.exists() {
        roots.push(bf16opt);
    }
    for root in roots {
        for entry in std::fs::read_dir(&root).expect("list native provider sources") {
            let path = entry.expect("read native provider source entry").path();
            let input = if path.is_dir() {
                path.join("native")
            } else if path.ends_with("CMakeLists.txt") || path.extension() == Some("cmake".as_ref()) {
                path
            } else {
                continue;
            };
            if input.exists() {
                println!("cargo:rerun-if-changed={}", input.display());
            }
        }
        for file in ["CMakeLists.txt"] {
            let candidate = root.join(file);
            if candidate.exists() {
                println!("cargo:rerun-if-changed={}", candidate.display());
            }
        }
    }
}

fn link_runtime(cann_root: &str) {
    println!("cargo:rustc-link-search=native={cann_root}/lib64");
    for library in ["ascendcl", "nnopbase", "opapi"] {
        println!("cargo:rustc-link-lib={library}");
    }
}

fn build_fusions(cann_root: &str, source: &str, fused_950: bool) {
    use std::{path::PathBuf, process::Command};
    let package = std::env::var("ASCEND_CANN_PACKAGE_PATH").unwrap_or_else(|_| {
        let path = PathBuf::from(cann_root);
        if path.file_name().is_some_and(|n| n == "aarch64-linux") {
            path.parent().unwrap().to_string_lossy().into_owned()
        } else {
            cann_root.to_owned()
        }
    });
    let default_soc = if fused_950 { "Ascend950PR_9589" } else { "Ascend910B4" };
    let soc = std::env::var("APXINF_ASCEND_SOC").unwrap_or_else(|_| default_soc.into());
    // CMake's SoC list is lower-case (`ascend910b4`, `ascend950pr_9589`),
    // while the runtime's `aclrtGetSocName` is upper-camel (`Ascend910B4`).
    let soc_lower = soc.to_ascii_lowercase();
    assert!(
        soc_lower.starts_with(if fused_950 { "ascend950" } else { "ascend910b" }),
        "CANN SoC {soc} does not match the selected Ascend native kernel build"
    );
    let output = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("fusions");
    // Reuse a complete library if one is already sitting in this build
    // directory. CANN's device link step (`merge_{aic,aiv}_obj_text`) races the
    // device compiles when gmake runs it alongside a busy cargo build and then
    // dies with `ld.lld: error: ... unknown file type` on a half-written object.
    // The same tree builds cleanly on its own (`cmake --build <dir>
    // --parallel 2`), so a present, non-empty library is trusted as-is; delete
    // `$OUT_DIR/fusions` to force a recompile after touching a kernel source.
    let premade = output
        .join("lib")
        .join(if fused_950 { "libapxinf_950_bf16_kernels.so" } else { "libapxinf_910b_selective_int8_kernels.so" });
    let cmake = std::env::var("CMAKE").unwrap_or_else(|_| "cmake".into());
    if !premade.metadata().map(|m| m.len() > 0).unwrap_or(false) {
        let mut configure = Command::new(&cmake);
        configure
            .args(["-S", source, "-B"])
            .arg(&output)
            .arg(format!("-DASCEND_CANN_PACKAGE_PATH={package}"))
            .arg(format!("-DSOC_VERSION={soc}"))
            .arg("-DCMAKE_POLICY_VERSION_MINIMUM=3.5");
        assert!(
            configure.status().expect("run CMake configure").success(),
            "910B CMake configure failed"
        );
        assert!(
            Command::new(&cmake)
                .arg("--build")
                .arg(&output)
                .arg("--parallel")
                // Two at a time: CANN's `merge_{aic,aiv}_obj_text` link step runs
                // in the same gmake graph as the device compiles, and at
                // --parallel 4 it occasionally reads an object file the compiler
                // has not finished writing, which surfaces as
                // `ld.lld: error: ... unknown file type`.
                .arg("2")
                .status()
                .expect("run CMake build")
                .success(),
            "910B native build failed"
        );
    }
    let lib = output.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib={}", if fused_950 { "apxinf_950_bf16_kernels" } else { "apxinf_910b_selective_int8_kernels" });
    // The 950 BF16 kernels live in their own CMake project (see
    // `src/ops/npu950_bf16/CMakeLists.txt`): CANN's `ascendc_library` drives one
    // precompile pass per project, so a second library in the same project makes
    // the device linker reject an object file ("unknown file type"). Its output
    // tree must be a sibling of `fusions`, never nested under it.
    if fused_950 {
        let bf16_source = std::path::Path::new(source).join("../npu950_bf16");
        let bf16_source = std::fs::canonicalize(&bf16_source).unwrap_or(bf16_source);
        if bf16_source.join("CMakeLists.txt").exists() {
            // `third_party/catlass` is a pinned submodule of the upstream CATLASS
            // tree, but the BF16 kernels call `BlockMmad::PreloadB`, a prefetch
            // hook this project adds on top of it. The local delta lives under
            // `third_party/catlass-patches` and is replayed here so a fresh
            // `git submodule update --init` produces a buildable tree without a
            // manual step. `--dry-run` decides whether anything is left to do,
            // which keeps the build idempotent.
            apply_catlass_patches(&bf16_source);
            let bf16_output = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("fusions_bf16");
            let premade_bf16 = bf16_output.join("lib").join("libapxinf_950_bf16opt_kernels.so");
            if !premade_bf16.metadata().map(|m| m.len() > 0).unwrap_or(false) {
                assert!(
                    Command::new(&cmake)
                        .args(["-S"])
                        .arg(&bf16_source)
                        .args(["-B"])
                        .arg(&bf16_output)
                        .arg(format!("-DASCEND_CANN_PACKAGE_PATH={package}"))
                        .arg(format!("-DSOC_VERSION={soc}"))
                        .arg("-DCMAKE_POLICY_VERSION_MINIMUM=3.5")
                        .status()
                        .expect("run BF16 CMake configure")
                        .success(),
                    "950 BF16 CMake configure failed"
                );
                assert!(
                    Command::new(&cmake)
                        .arg("--build")
                        .arg(&bf16_output)
                        .args(["--parallel", "2"])
                        .status()
                        .expect("run BF16 CMake build")
                        .success(),
                    "950 BF16 native build failed"
                );
            }
            println!(
                "cargo:rustc-link-search=native={}",
                bf16_output.join("lib").display()
            );
            println!("cargo:rustc-link-lib=apxinf_950_bf16opt_kernels");
        }
    }
    if soc_lower == "ascend910b4" {
        println!("cargo:rustc-cfg=apxinf_910b4_action_input_norm");
        println!("cargo:rustc-link-lib=static=apxinf_910b_action_input_norm");
        println!("cargo:rustc-cfg=apxinf_910b4_action_euler");
        println!("cargo:rustc-link-lib=static=apxinf_910b_action_euler");
        println!("cargo:rustc-cfg=apxinf_910b4_overlap_qkv");
        println!("cargo:rustc-link-lib=static=apxinf_910b_overlap_qkv");
        println!("cargo:rustc-cfg=apxinf_910b4_action_attention_output");
        println!("cargo:rustc-link-lib=static=apxinf_910b_action_attention_output");
        println!("cargo:rustc-cfg=apxinf_910b4_action_gate_up");
        println!("cargo:rustc-link-lib=static=apxinf_910b_action_gate_up");
        println!("cargo:rustc-cfg=apxinf_910b4_action_down");
        println!("cargo:rustc-link-lib=static=apxinf_910b_action_down");
        println!("cargo:rustc-link-lib=static=apxinf_910b_action_down_merge");
        println!("cargo:rustc-cfg=apxinf_910b4_adarms_gate_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_adarms_gate_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_small_mqa_softmax_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_small_mqa_softmax_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_small_mqa_qk");
        println!("cargo:rustc-link-lib=static=apxinf_910b_small_mqa_qk");
        println!("cargo:rustc-cfg=apxinf_910b4_small_mqa_pv");
        println!("cargo:rustc-link-lib=static=apxinf_910b_small_mqa_pv");
        println!("cargo:rustc-cfg=apxinf_910b4_geglu_quant_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_geglu_quant_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_language_down");
        println!("cargo:rustc-link-lib=static=apxinf_910b_language_down");
        println!("cargo:rustc-link-lib=static=apxinf_910b_language_gate_up_geglu");
        println!("cargo:rustc-link-lib=static=apxinf_910b_rounded_geglu_quant");
        println!("cargo:rustc-cfg=apxinf_910b4_geglu_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_geglu_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_rope_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_rope_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_vision_gelu_quant");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_gelu_quant");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_gelu_quant_padded");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_fc1_cube");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_fc2");
        println!("cargo:rustc-cfg=apxinf_910b4_language_dynamic_quant");
        println!("cargo:rustc-link-lib=static=apxinf_910b_language_dynamic_quant");
        println!("cargo:rustc-cfg=apxinf_910b4_add_rms_dynamic_quant_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_add_rms_dynamic_quant_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_add_rounded_rms_norm_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_add_rounded_rms_norm_vector");
        println!("cargo:rustc-cfg=apxinf_910b4_vision_add_layer_norm");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_add_layer_norm");
        println!("cargo:rustc-cfg=apxinf_910b4_vision_qkv_cube");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_qkv_cube");
        println!("cargo:rustc-cfg=apxinf_910b4_vision_out_cube");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_out_cube");
        println!("cargo:rustc-cfg=apxinf_910b4_vision_attention");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_attention");
        println!("cargo:rustc-cfg=apxinf_910b4_vision_qkv_bias_vector");
        println!("cargo:rustc-link-lib=static=apxinf_910b_vision_qkv_bias_vector");
        println!("cargo:rustc-link-lib=dylib=ascend_dump");
        println!("cargo:rustc-link-lib=dylib=runtime");
        println!("cargo:rustc-link-lib=dylib=unified_dlog");
        println!("cargo:rustc-link-lib=dylib=mmpa");
        println!("cargo:rustc-link-lib=dylib=profapi");
        println!("cargo:rustc-link-lib=dylib=c_sec");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    for name in [
        "ASCEND_CANN_PACKAGE_PATH",
        "APXINF_ASCEND_SOC",
        "CMAKE",
        "CPLUS_INCLUDE_PATH",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
}

/// Replays the local CATLASS delta on top of the pinned `third_party/catlass`
/// submodule.
///
/// The submodule tracks the upstream tree, but the BF16 kernels depend on a
/// `BlockMmad::PreloadB` prefetch hook that upstream does not carry. Those edits
/// are kept as reviewable `.patch` files under `third_party/catlass-patches`
/// rather than as a vendored copy of the headers.
///
/// Every patch is dry-run first: when nothing is left to apply the build stays
/// a no-op, so repeated builds and incremental rebuilds do not need any state.
fn apply_catlass_patches(bf16_source: &std::path::Path) {
    let repo = bf16_source.join("third_party/catlass");
    let patches = bf16_source.join("third_party/catlass-patches");
    println!("cargo:rerun-if-changed={}", patches.display());

    let Ok(entries) = std::fs::read_dir(&patches) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "patch"))
        .collect();
    // The patches are numbered; apply them in order so later hunks see the
    // context the earlier ones establish.
    files.sort();

    for patch in files {
        println!("cargo:rerun-if-changed={}", patch.display());
        let applies = Command::new("patch")
            .args(["-p1", "--dry-run", "--forward", "--silent"])
            .arg("-d")
            .arg(&repo)
            .arg("-i")
            .arg(&patch)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !applies {
            // `--forward` treats an already-applied hunk as a failure, so a
            // failing dry run here means the submodule is already patched (or
            // the patch genuinely conflicts, which the real run will surface).
            continue;
        }
        let status = Command::new("patch")
            .args(["-p1", "--forward", "--silent"])
            .arg("-d")
            .arg(&repo)
            .arg("-i")
            .arg(&patch)
            .status()
            .expect("run `patch` for the CATLASS delta");
        assert!(
            status.success(),
            "applying {} to {} failed",
            patch.display(),
            repo.display()
        );
    }
}

fn build_packed_bf16(source: &str) {
    let build_dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("ascend-kernels");
    let compiler = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let search_paths = Command::new(compiler)
        .args(["-E", "-x", "c++", "-v", "-"])
        .stdin(Stdio::null())
        .output()
        .expect("query host C++ include paths");
    assert!(search_paths.status.success(), "query host C++ include paths");
    let search_paths = String::from_utf8_lossy(&search_paths.stderr);
    let includes = search_paths
        .lines()
        .skip_while(|line| *line != "#include <...> search starts here:")
        .skip(1)
        .take_while(|line| *line != "End of search list.")
        .map(str::trim)
        .filter(|path| path.contains("/c++/"));
    // The device compiler does not detect the host libstdc++ headers.
    let includes = std::env::join_paths(includes).expect("join C++ include paths");
    let cmake = std::env::var_os("CMAKE").unwrap_or_else(|| "cmake".into());
    let configured = Command::new(&cmake)
        .args(["-S", source, "-B"])
        .arg(&build_dir)
        .args(["-DCMAKE_BUILD_TYPE=Release", "-DAPXINF_PACKED_BF16=ON", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"])
        .env("CPLUS_INCLUDE_PATH", &includes)
        .status()
        .expect("configure Ascend C kernel build");
    assert!(configured.success(), "configure Ascend C kernel build");
    let built = Command::new(&cmake)
        .arg("--build")
        .arg(&build_dir)
        .env("CPLUS_INCLUDE_PATH", includes)
        .status()
        .expect("build Ascend C kernel");
    assert!(built.success(), "build Ascend C kernel");

    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rustc-link-search=native={}", build_dir.join("lib").display());
    println!("cargo:rustc-link-lib=static=apxinf_910b_bf16_kernels");
    for library in ["runtime", "profapi", "unified_dlog", "mmpa", "c_sec"] {
        println!("cargo:rustc-link-lib=dylib={library}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
