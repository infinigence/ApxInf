//! Compile the HIP device code when a ROCm or Hygon DTK toolchain is present.
//!
//! With HIP: every translation unit in [`SOURCES`], plus the target's attention
//! kernels (vendored CK on gfx11, DTK MMA on gfx936 when available),
//! is compiled by `hipcc` for one GPU architecture,
//! the objects are archived, the archive is linked with `amdhip64` and
//! `hipblas`, and the `apxinf_hip_runtime` cfg is set. Units compile in
//! parallel through a bounded pool, and a unit whose object is newer than
//! everything it depends on is not recompiled: the CK units are slow and
//! their inputs rarely change.
//!
//! hipBLASLt is optional. When its header is present the second GEMM provider
//! is compiled in and `hipblaslt` is linked; otherwise the provider's entry
//! points become stubs and `native::gemm` keeps using hipBLAS. That keeps the
//! crate buildable on ROCm installs that predate hipBLASLt.
//!
//! Without ROCm the crate still builds — macOS and CUDA-only hosts compile the
//! workspace with `--features hip` — but the runtime cfg is absent, the C ABI is
//! replaced by stubs, and `HipBackend::new` reports that the backend was built
//! without ROCm. That fails at the point someone asks for a HIP device, not at
//! link time on a machine that never meant to run HIP.
//!
//! Environment:
//! - `ROCM_PATH` — HIP root, default `/opt/rocm`, then `/opt/dtk`.
//! - `APXINF_HIP_ARCH` — target, e.g. `gfx1151` or `gfx936`. Defaults to the
//!   first visible GPU. Required when building on a host whose
//!   GPU differs from the deployment target, or that has no GPU.
//! - `APXINF_HIP_DAS_ROOT` — optional OpenDAS flash-attention tree after
//!   pure HIP code generation. Only used on DTK gfx936.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

/// Device translation units under `kernels/`. All of them include `common.h`.
const SOURCES: &[&str] = &[
    "apxinf_hip.hip",
    "norm.hip",
    "elementwise.hip",
    "native_attention.hip",
    "rope.hip",
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(apxinf_hip_runtime)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_hip_dtk_mma)");
    println!("cargo:rustc-check-cfg=cfg(apxinf_hip_das)");
    println!("cargo:rerun-if-env-changed=APXINF_HIP_DAS_ROOT");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=APXINF_HIP_ARCH");
    println!("cargo:rerun-if-changed=kernels/common.h");
    println!("cargo:rerun-if-changed=kernels/dtk_attention.hip");
    println!("cargo:rerun-if-changed=kernels/das_attention.hip");
    for source in SOURCES {
        println!("cargo:rerun-if-changed=kernels/{source}");
    }
    println!("cargo:rerun-if-changed=kernels/ck_attention.hip");
    println!("cargo:rerun-if-changed=kernels/ck");

    let rocm = env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if !Path::new("/opt/rocm/bin/hipcc").is_file()
                && Path::new("/opt/dtk/bin/hipcc").is_file()
            {
                "/opt/dtk".into()
            } else {
                "/opt/rocm".into()
            }
        });
    let hipcc = rocm.join("bin/hipcc");
    if !hipcc.is_file() {
        println!(
            "cargo:warning=apxinf-hip: no hipcc at {}; building without the HIP runtime",
            hipcc.display()
        );
        println!("cargo:rustc-env=APXINF_HIP_ARCH=none");
        return;
    }

    // DTK ships the HIP runtime as libgalaxyhip, with an amdhip64 symlink.
    let dtk = rocm.join("lib/libgalaxyhip.so").is_file();
    let arch = target_arch(&rocm, dtk);
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("kernels");
    // Freshness alone would reuse objects across a toolchain change: an
    // in-place ROCm upgrade touches no file in this repository. Fold the
    // compiler's identity into the object names, like the arch below.
    let toolchain = hipcc_version(&hipcc);

    // Probed by header, not by ROCm version: a version table would go stale,
    // and a missing header is exactly what breaks the compile.
    let blaslt = rocm.join("include/hipblaslt/hipblaslt.h").is_file();
    if !blaslt {
        println!(
            "cargo:warning=apxinf-hip: no hipblaslt.h under {}; \
             building with hipBLAS as the only GEMM provider",
            rocm.display()
        );
    }

    let ck = kernels.join("ck");
    let ck_include = ck.join("include");
    let ck_fmha = ck.join("example/ck_tile/01_fmha");
    let ck_generated = ck.join("generated");
    // Probed before anything is spawned: the always-compiled units need to
    // know whether `ck_attention.hip` will define the CK entry points or they
    // must carry stubs.
    // Only gfx11 has matching instances in our generated CK dispatchers.
    let has_ck = arch.starts_with("gfx11") && ck_generated.join("fmha_fwd_api.cpp").is_file();

    let mut sources = SOURCES.to_vec();
    let mut das = None;
    if dtk && arch == "gfx936" && rocm.join("include/du_mma.h").is_file() {
        sources.push("dtk_attention.hip");
        println!("cargo:rustc-cfg=apxinf_hip_dtk_mma");
        if let Some(root) = env::var_os("APXINF_HIP_DAS_ROOT").map(PathBuf::from) {
            let generated = root.join("build-mha-hip/generated/flash_attn_cutlass");
            let cutlass = root.join("csrc/cutlass/include");
            assert!(
                generated.join("src/flash_fwd_launch_template.h").is_file()
                    && generated.join("src/flash_mha_runtime.h").is_file()
                    && cutlass.join("cutlass/bfloat16.h").is_file(),
                "APXINF_HIP_DAS_ROOT requires OpenDAS pure HIP sources and CUTLASS headers; see doc/hip-pi05.md"
            );
            println!("cargo:rerun-if-changed={}", generated.display());
            println!("cargo:rerun-if-changed={}", cutlass.display());
            das = Some((generated, cutlass));
            sources.push("das_attention.hip");
            println!("cargo:rustc-cfg=apxinf_hip_das");
        }
    }

    let common = newest(&[kernels.join("common.h")]);
    let mut units: Vec<Unit> = sources
        .iter()
        .map(|source| Unit {
            source: kernels.join(source),
            // The arch is part of the name: an object compiled for another
            // `APXINF_HIP_ARCH` must not be mistaken for a fresh one, or it
            // defeats the arch check in `HipContext::new`.
            object: out_dir.join(format!(
                "{arch}_{toolchain}_{}.o",
                Path::new(source).file_stem().unwrap().to_string_lossy()
            )),
            ck: false,
            inputs_changed: common,
        })
        .collect();
    if has_ck {
        // CK units depend on the whole vendored tree, which only changes on a
        // CK bump.
        let ck_inputs = newest_in(&ck).max(common);
        let mut generated: Vec<PathBuf> = std::fs::read_dir(&ck_generated)
            .unwrap_or_else(|e| panic!("apxinf-hip: read {}: {e}", ck_generated.display()))
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "cpp"))
            .collect();
        generated.sort();
        for source in std::iter::once(kernels.join("ck_attention.hip")).chain(generated) {
            let name = source.file_stem().unwrap().to_string_lossy().into_owned();
            units.push(Unit {
                object: out_dir.join(format!("{arch}_{toolchain}_ck_{name}.o")),
                source,
                ck: true,
                inputs_changed: ck_inputs,
            });
        }
    } else if arch.starts_with("gfx11") {
        println!(
            "cargo:warning=apxinf-hip: no vendored CK at {}; using native attention",
            ck.display()
        );
    }

    let compile = |unit: &Unit| {
        // Cargo tracks both external trees. Rebuild this one unit even when
        // switching to a checkout whose files have older timestamps.
        let is_das = unit.source.ends_with("das_attention.hip");
        if !is_das
            && is_fresh(
                &unit.object,
                std::slice::from_ref(&unit.source),
                unit.inputs_changed,
            )
        {
            return;
        }
        let mut command = Command::new(&hipcc);
        if dtk {
            // DTK 26.04 requires opt-in for hipDataType GEMMs and sync shuffles.
            command.args(["-DHIPBLAS_V2", "-DHIP_ENABLE_WARP_SYNC_BUILTINS"]);
        }
        command
            .args(["-c", "-O3", "-fPIC"])
            .arg(format!("--offload-arch={arch}"))
            .arg(format!("-DAPXINF_HIP_HAS_BLASLT={}", blaslt as i32))
            .arg(format!("-DAPXINF_HIP_HAS_CK={}", has_ck as i32));
        if is_das {
            let (generated, cutlass) = das.as_ref().unwrap();
            // Use the OpenDAS BF16 round-toward-zero conversion (type 1)
            // and retain uneven-K checks for PI0.5's 72-column vision heads.
            command.args([
                "-std=c++17",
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
            for path in [generated, &generated.join("src"), cutlass] {
                command.arg("-I").arg(path);
            }
        } else if unit.ck {
            // CK's own CMake flags for its FMHA forward kernels (ROCm >= 6.2);
            // recorded in kernels/ck/VENDOR.md.
            command
                .args(["-std=c++20", "-DCK_TILE_FMHA_FWD_FAST_EXP2=1"])
                .args([
                    "-fgpu-flush-denormals-to-zero",
                    "-fno-offload-uniform-block",
                ])
                .args([
                    "-mllvm",
                    "--lsr-drop-solution=1",
                    "-mllvm",
                    "-enable-post-misched=0",
                ])
                .arg("-fbracket-depth=1024")
                .args([
                    "-DCK_TILE_FMHA_FWD_SPLITKV_API=1",
                    "-DCK_TILE_FMHA_FWD_APPENDKV_API=0",
                ])
                .arg("-DCK_TILE_FMHA_FWD_PAGEDKV_API=0")
                .args(["-Wno-undefined-func-template", "-Wno-float-equal"])
                .arg("-I")
                .arg(&ck_include)
                .arg("-I")
                .arg(&ck_fmha)
                .arg("-I")
                .arg(&kernels);
        } else {
            command.arg("-std=c++17");
        }
        let output = command
            .arg(&unit.source)
            .arg("-o")
            .arg(&unit.object)
            .output()
            .unwrap_or_else(|e| panic!("apxinf-hip: failed to run {}: {e}", hipcc.display()));
        if !output.status.success() {
            // ROCm's device linker needs libxml2.so.2; distributions that ship
            // a newer libxml2 report it here. LD_LIBRARY_PATH must reach a
            // compatible copy before the build starts.
            panic!(
                "apxinf-hip: hipcc failed on {} for {arch}\n{}{}",
                unit.source.display(),
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };
    // Each hipcc takes about 1.5 GB and the host may be unified-memory: the
    // pool is bounded, never one process per unit. `APXINF_HIP_BUILD_JOBS`
    // overrides Cargo's `NUM_JOBS`; 16 is the ceiling either way so a large
    // host cannot be scaled into an OOM.
    let jobs = job_limit();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(units.len()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                match units.get(index) {
                    Some(unit) => compile(unit),
                    None => break,
                }
            });
        }
    });
    let objects: Vec<&PathBuf> = units.iter().map(|unit| &unit.object).collect();

    let archive = out_dir.join("libapxinf_hip_kernels.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("apxinf-hip: failed to run ar");
    assert!(status.success(), "apxinf-hip: ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=apxinf_hip_kernels");
    println!(
        "cargo:rustc-link-search=native={}",
        rocm.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=hipblas");
    if blaslt {
        println!("cargo:rustc-link-lib=dylib=hipblaslt");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-check-cfg=cfg(apxinf_hip_ck)");
    if has_ck {
        println!("cargo:rustc-cfg=apxinf_hip_ck");
    }
    println!("cargo:rustc-cfg=apxinf_hip_runtime");
    // The runtime refuses a device whose architecture differs from this one:
    // a mismatched code object only fails later, as "invalid device function".
    println!("cargo:rustc-env=APXINF_HIP_ARCH={arch}");
    println!("cargo:warning=apxinf-hip: HIP kernels built for {arch}");
}

fn target_arch(rocm: &Path, dtk: bool) -> String {
    if let Ok(arch) = env::var("APXINF_HIP_ARCH") {
        let arch = arch.trim().to_string();
        assert!(
            arch.starts_with("gfx"),
            "apxinf-hip: APXINF_HIP_ARCH must name a gfx target such as gfx1151, got `{arch}`"
        );
        return arch;
    }
    // DTK's rocm_agent_enumerator lists all SDK targets, even on a single BW.
    let probe = if dtk {
        "llvm/bin/amdgpu-arch"
    } else {
        "bin/rocm_agent_enumerator"
    };
    Command::new(rocm.join(probe))
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(str::trim)
                .map(|line| line.split(':').next().unwrap_or_default())
                .find(|line| line.starts_with("gfx") && *line != "gfx000")
                .map(str::to_string)
        })
        .unwrap_or_else(|| {
            panic!(
                "apxinf-hip: found hipcc but no GPU to target; set APXINF_HIP_ARCH (e.g. gfx1151)"
            )
        })
}

/// One `hipcc` translation unit, its output object, and whether it builds
/// with Composable Kernel's include paths and flags.
struct Unit {
    source: PathBuf,
    object: PathBuf,
    /// Compiled with Composable Kernel's include paths and flags.
    ck: bool,
    /// Newest modification time among the unit's headers.
    inputs_changed: SystemTime,
}

/// How many `hipcc` processes run at once: `APXINF_HIP_BUILD_JOBS`, then
/// Cargo's `NUM_JOBS`, then the machine's parallelism, capped at 16 so the
/// pool cannot scale a large host into an OOM.
fn job_limit() -> usize {
    env::var("APXINF_HIP_BUILD_JOBS")
        .ok()
        .and_then(|value| value.parse().ok())
        .or_else(|| env::var("NUM_JOBS").ok().and_then(|value| value.parse().ok()))
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .clamp(1, 16)
}

/// A short token identifying the hipcc that will compile the objects.
fn hipcc_version(hipcc: &Path) -> String {
    let output = Command::new(hipcc).arg("--version").output();
    let text = output
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    // "HIP version: 7.2.53211-..." -> "7.2.53211"; hash the line as a fallback.
    let version = text
        .lines()
        .find_map(|line| line.strip_prefix("HIP version: "))
        .map(|v| {
            v.split(|c: char| !(c.is_ascii_digit() || c == '.'))
                .next()
                .unwrap_or("")
                .to_string()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            format!(
                "h{:08x}",
                text.bytes()
                    .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32))
            )
        });
    version.replace('.', "_")
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn newest(paths: &[PathBuf]) -> SystemTime {
    paths
        .iter()
        .filter_map(|p| modified(p))
        .max()
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Newest modification time of any file under `dir`.
fn newest_in(dir: &Path) -> SystemTime {
    let mut newest = SystemTime::UNIX_EPOCH;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Some(time) = modified(&path) {
                newest = newest.max(time);
            }
        }
    }
    newest
}

/// An object is fresh when it is newer than its sources, its headers and this
/// build script (whose flags it was compiled with).
fn is_fresh(object: &Path, sources: &[PathBuf], inputs: SystemTime) -> bool {
    let Some(built) = modified(object) else {
        return false;
    };
    let script = modified(&Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("build.rs"));
    built > newest(sources) && built > inputs && script.is_none_or(|time| built > time)
}
