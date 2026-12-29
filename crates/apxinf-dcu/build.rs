//! Build for Hygon BW with DTK. No device query is needed at build time.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(apxinf_dcu_runtime)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_dcu_das)");
    println!("cargo:rerun-if-env-changed=DTK_PATH");
    println!("cargo:rerun-if-env-changed=APXINF_DCU_DAS_ROOT");
    println!("cargo:rerun-if-changed=kernels");
    let root = PathBuf::from(env::var_os("DTK_PATH").unwrap_or_else(|| "/opt/dtk".into()));
    let sdk = |relative: &str| {
        let path = root.join(relative);
        // An SDK installed in place can have older timestamps than the stub.
        let watch = path
            .ancestors()
            .take_while(|p| *p != root)
            .find(|p| p.exists())
            .unwrap_or(&root);
        println!("cargo:rerun-if-changed={}", watch.display());
        path
    };
    let compiler = sdk("bin/hipcc");
    if !compiler.is_file() || !sdk("lib/libgalaxyhip.so").is_file() {
        println!("cargo:rustc-env=APXINF_DCU_ARCH=none");
        println!(
            "cargo:warning=apxinf-dcu: Hygon DTK not found at {}, building a stub",
            root.display()
        );
        return;
    }
    let arch = "gfx936";
    assert!(
        sdk("include/du_mma.h").is_file(),
        "apxinf-dcu requires DTK with du_mma.h"
    );
    for path in ["include/hip", "include/hipblas", "lib/libhipblas.so"] {
        sdk(path);
    }
    let lt = sdk("include/hipblaslt/hipblaslt.h").is_file() && sdk("lib/libhipblaslt.so").is_file();
    let mut sources = vec![
        "apxinf_dcu",
        "norm",
        "elementwise",
        "native_attention",
        "rope",
        "dtk_attention",
    ];
    let das = env::var_os("APXINF_DCU_DAS_ROOT").map(|dir| {
        let dir = PathBuf::from(dir);
        let generated = dir.join("build-mha-hip/generated/flash_attn_cutlass");
        let cutlass = dir.join("csrc/cutlass/include");
        assert!(
            generated.join("src/flash_fwd_launch_template.h").is_file()
                && generated.join("src/flash_mha_runtime.h").is_file()
                && cutlass.join("cutlass/bfloat16.h").is_file(),
            "APXINF_DCU_DAS_ROOT needs generated OpenDAS headers and CUTLASS (see doc/dcu-pi05.md)"
        );
        println!("cargo:rerun-if-changed={}", generated.display());
        println!("cargo:rerun-if-changed={}", cutlass.display());
        println!("cargo:rustc-cfg=apxinf_dcu_das");
        sources.push("das_attention");
        [generated.clone(), generated.join("src"), cutlass]
    });

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compile = |name: &str| {
        let mut cmd = Command::new(&compiler);
        cmd.args([
            "-c",
            "-O3",
            "-fPIC",
            "-std=c++17",
            "-DHIPBLAS_V2",
            "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
        ])
        // DTK hipcc otherwise follows the ROCM_PATH of an AMD installation.
        .arg(format!("--rocm-path={}", root.display()))
        .arg(format!("--offload-arch={arch}"))
        .arg(format!("-DAPXINF_DCU_HAS_BLASLT={}", i32::from(lt)));
        if name == "das_attention" {
            // Keep the uneven-K checks for 72-wide heads and truncate BF16 in OpenDAS.
            cmd.args([
                "-DNDEBUG",
                "-DUSE_ROCM",
                "-ffast-math",
                "-mno-fma",
                "-DDCU_ASM",
                "-DFLASH_ATTENTION_BF16_TYPE=1",
                "-DFLASHATTENTION_DISABLE_BACKWARD",
                "-DFLASHATTENTION_DISABLE_DROPOUT",
                "-DFLASHATTENTION_DISABLE_ALIBI",
                "-DFLASHATTENTION_DISABLE_SOFTCAP",
                "-DFLASHATTENTION_DISABLE_LOCAL",
                "-DBWDSEPARATE",
                "-DBF162FLOAT_USE_ASM",
                "-mllvm",
                "-enable-num-vgprs-512=true",
            ]);
            for path in das.as_ref().unwrap() {
                cmd.arg("-I").arg(path);
            }
        }
        let status = cmd
            .arg(format!("kernels/{name}.hip"))
            .arg("-o")
            .arg(out.join(format!("{name}.o")))
            .status()
            .expect("failed to run DTK hipcc");
        assert!(status.success(), "hipcc failed compiling {name}.hip");
    };
    // Bound concurrent hipcc memory use, including the OpenDAS templates.
    let jobs = env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1usize)
        .clamp(1, 4);
    for group in sources.chunks(jobs) {
        std::thread::scope(|scope| {
            for name in group {
                let compile = &compile;
                scope.spawn(move || compile(name));
            }
        });
    }

    // A rebuild with OpenDAS disabled must not keep the old archive member.
    let archive = out.join("libapxinf_dcu_kernels.a");
    if archive.exists() {
        std::fs::remove_file(&archive).expect("remove previous DCU kernel archive");
    }
    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .args(sources.iter().map(|name| out.join(format!("{name}.o"))))
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "failed to archive DCU kernels");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=apxinf_dcu_kernels");
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=galaxyhip");
    println!("cargo:rustc-link-lib=dylib=hipblas");
    if lt {
        println!("cargo:rustc-link-lib=dylib=hipblaslt");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=apxinf_dcu_runtime");
    println!("cargo:rustc-env=APXINF_DCU_ARCH={arch}");
}
