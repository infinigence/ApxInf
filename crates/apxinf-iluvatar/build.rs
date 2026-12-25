use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(apxinf_iluvatar_runtime)");
    println!("cargo:rerun-if-env-changed=COREX_PATH");
    println!("cargo:rerun-if-env-changed=APXINF_ILUVATAR_ARCH");
    println!("cargo:rerun-if-changed=kernels");
    let root =
        PathBuf::from(env::var_os("COREX_PATH").unwrap_or_else(|| "/usr/local/corex".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let clangxx = root.join("bin/clang++");
    if !clangxx.is_file() {
        let watch = root
            .ancestors()
            .find(|p| p.parent().is_some() && p.is_dir())
            .map_or_else(|| out.join("missing-sdk"), PathBuf::from);
        println!("cargo:rerun-if-changed={}", watch.display());
        println!(
            "cargo:warning=Iluvatar CoreX SDK not found at {}. Building without device support.",
            root.display()
        );
        return;
    }
    println!("cargo:rerun-if-changed={}", clangxx.display());
    let sdk = |name: &str| {
        let path = root.join(name);
        let watch = path
            .ancestors()
            .take_while(|p| *p != root)
            .find(|p| p.exists())
            .unwrap_or(&path);
        println!("cargo:rerun-if-changed={}", watch.display());
        path
    };
    let arch = env::var("APXINF_ILUVATAR_ARCH").unwrap_or_else(|_| "ivcore11".into());
    for name in [
        "include/cuda_runtime.h",
        "include/cublas_v2.h",
        "include/cuda_bf16.h",
        "lib64/libcublas.so",
        "lib64/libcudart.so",
    ] {
        sdk(name);
    }
    let has_cuinfer_header = sdk("include/ixinfer.h").is_file();
    let has_cuinfer_lib = sdk("lib64/libcuinfer.so").is_file();
    let cuinfer = has_cuinfer_header && has_cuinfer_lib;
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(out.join("libapxinf_iluvatar_native.a"));
    for name in ["runtime", "pi05"] {
        let object = out.join(format!("{name}.o"));
        let mut compiler = Command::new(&clangxx);
        if cuinfer {
            compiler.arg("-DAPXINF_ILUVATAR_CUINFER");
        }
        let status = compiler
            .args([
                "-x",
                "ivcore",
                "-std=c++17",
                "-fPIC",
                "-O3",
            ])
            .arg(format!("--cuda-path={}", root.display()))
            .arg(format!("--offload-arch={arch}"))
            .arg("-I")
            .arg(root.join("include"))
            .arg("-c")
            .arg(format!("kernels/{name}.cu"))
            .arg("-o")
            .arg(&object)
            .status()
            .expect("run CoreX clang++");
        assert!(status.success(), "CoreX clang++ failed compiling {name}");
        ar.arg(object);
    }
    assert!(ar.status().expect("run ar").success(), "ar failed");
    println!("cargo:rustc-cfg=apxinf_iluvatar_runtime");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=apxinf_iluvatar_native");
    println!("cargo:rustc-link-lib=cublas");
    if cuinfer {
        println!("cargo:rustc-link-lib=cuinfer");
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
