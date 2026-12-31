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
    let native_bf16 = std::env::var_os("CARGO_FEATURE_910B_BF16_NATIVE").is_some();
    let cann_bf16 = std::env::var_os("CARGO_FEATURE_910B_BF16_CANN").is_some();
    let bf16_int8 = std::env::var_os("CARGO_FEATURE_910B_BF16_INT8").is_some();
    let int8 = std::env::var_os("CARGO_FEATURE_910B_SELECTIVE_INT8").is_some();
    let fused_950 = std::env::var_os("CARGO_FEATURE_950_BF16").is_some();
    assert!(usize::from(cann_bf16) + usize::from(packed_bf16) + usize::from(int8) + usize::from(fused_950) <= 1,
        "select one Ascend native operator build");
    if !(cann_bf16 || packed_bf16 || int8 || fused_950) {
        return;
    }
    let cann_root = std::env::var("ASCEND_HOME_PATH")
        .unwrap_or_else(|_| "/usr/local/Ascend/cann-9.1.0/x86_64-linux".to_string());

    link_runtime(&cann_root);
    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");
    if cann_bf16 {
        if native_bf16 {
            let source = "src/ops/npu910";
            watch_native_inputs(source);
            build_bf16_kernels(
                source,
                "APXINF_NATIVE_BF16",
                "apxinf_910b_native_bf16_kernels",
                bf16_int8,
            );
        }
        return;
    }
    let source = if fused_950 { "src/ops/npu950" } else { "src/ops/npu910" };
    watch_native_inputs(source);
    if packed_bf16 {
        build_bf16_kernels(source, "APXINF_PACKED_BF16", "apxinf_910b_bf16_kernels", false);
    } else {
        build_fusions(&cann_root, source, fused_950);
    }
}

fn watch_native_inputs(source: &str) {
    for setting in ["CMAKE", "ASCEND_CANN_PACKAGE_PATH", "APXINF_ASCEND_SOC", "APXINF_CATLASS_INCLUDE"] {
        println!("cargo:rerun-if-env-changed={setting}");
    }
    for entry in std::fs::read_dir(source).expect("list native provider sources") {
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
    let cmake = std::env::var("CMAKE").unwrap_or_else(|_| "cmake".into());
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
            .arg("4")
            .status()
            .expect("run CMake build")
            .success(),
        "910B native build failed"
    );
    let lib = output.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib={}", if fused_950 { "apxinf_950_bf16_kernels" } else { "apxinf_910b_selective_int8_kernels" });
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

fn build_bf16_kernels(source: &str, option: &str, library: &str, bf16_int8: bool) {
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
        .args(["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"])
        .arg(format!("-D{option}=ON"))
        .arg(format!(
            "-DAPXINF_BF16_INT8={}",
            if bf16_int8 { "ON" } else { "OFF" }
        ))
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
    println!("cargo:rustc-link-lib=static={library}");
    for library in ["runtime", "profapi", "unified_dlog", "mmpa", "c_sec"] {
        println!("cargo:rustc-link-lib=dylib={library}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
