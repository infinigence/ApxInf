use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(apxinf_maca_runtime)");
    println!("cargo:rerun-if-env-changed=MACA_PATH");
    println!("cargo:rerun-if-env-changed=APXINF_MACA_ARCH");
    println!("cargo:rerun-if-changed=kernels");
    let root = PathBuf::from(env::var_os("MACA_PATH").unwrap_or_else(|| "/opt/maca".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mxcc = root.join("mxgpu_llvm/bin/mxcc");
    if !mxcc.is_file() {
        // Moving a pre-extracted SDK changes the existing parent's mtime,
        // but the SDK and mxcc can both be older than the stub.
        // A missing marker requests a retry if watching the parent would
        // make Cargo scan the entire filesystem.
        let watch = root
            .ancestors()
            .find(|p| p.parent().is_some() && p.is_dir())
            .map_or_else(|| out.join("missing-sdk"), PathBuf::from);
        println!("cargo:rerun-if-changed={}", watch.display());
        println!(
            "cargo:warning=MXMACA SDK not found at {}. Building without device support.",
            root.display()
        );
        return;
    }
    println!("cargo:rerun-if-changed={}", mxcc.display());
    // Track the containing directory while an optional SDK file is absent.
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
    let arch = env::var("APXINF_MACA_ARCH").unwrap_or_else(|_| "native".into());
    for name in [
        "include/mcr",
        "include/mcblas",
        "include/common",
        "lib/libmcblas.so",
        "lib/libmccompiler.so",
        "lib/libmcruntime.so",
    ] {
        sdk(name);
    }
    let flash =
        sdk("include/flash_attn/flash_attn.h").is_file() && sdk("lib/libmcFlashAttn.so").is_file();
    let infer = sdk("include/mcflashinfer/activation.cuh").is_file()
        && sdk("tools/cu-bridge/include/cuda_bf16.h").is_file()
        && sdk("tools/cu-bridge/include/cuda_runtime.h").is_file()
        && sdk("lib/libruntime_cu.so").is_file();
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(out.join("libapxinf_maca_native.a"));
    for name in ["runtime", "pi05"] {
        let object = out.join(format!("{name}.o"));
        let mut compiler = Command::new(&mxcc);
        if flash {
            compiler.arg("-DAPXINF_MC_FLASH_ATTN");
        }
        if infer && name == "pi05" {
            compiler
                .arg("-DAPXINF_MC_FLASH_INFER")
                .arg("-I")
                .arg(root.join("include/mcr"))
                .arg("-I")
                .arg(root.join("tools/cu-bridge/include"));
        }
        let status = compiler
            .args([
                "-x",
                "maca",
                "-offload-arch",
                &arch,
                "-std=c++17",
                "-fPIC",
                "-O3",
            ])
            .arg(format!("--maca-path={}", root.display()))
            .arg("-I")
            .arg(root.join("include"))
            .arg("-c")
            .arg(format!("kernels/{name}.maca"))
            .arg("-o")
            .arg(&object)
            .status()
            .expect("run mxcc");
        assert!(status.success(), "mxcc failed compiling {name}");
        ar.arg(object);
    }
    assert!(ar.status().expect("run ar").success(), "ar failed");
    println!("cargo:rustc-cfg=apxinf_maca_runtime");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=apxinf_maca_native");
    println!("cargo:rustc-link-lib=mcblas");
    if flash {
        println!("cargo:rustc-link-lib=mcFlashAttn");
    }
    if infer {
        // MXMACA's cu-bridge launch ABI is used by the mcFlashInfer headers.
        println!("cargo:rustc-link-lib=runtime_cu");
    }
    // mxcc's device module registration and launch stubs live in libmccompiler.
    println!("cargo:rustc-link-lib=mccompiler");
    println!("cargo:rustc-link-lib=mcruntime");
    println!("cargo:rustc-link-lib=stdc++");
}
