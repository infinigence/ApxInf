// SPDX-License-Identifier: Apache-2.0
//! Path-independent build identity for the SM89 registry, image and host ABI.

use std::fs;
use std::path::Path;
use std::process::Command;

pub const FLAGS: &[&str] = &[
    "-c",
    "-O3",
    "-std=c++17",
    "-arch=sm_89",
    "-Xcompiler",
    "-fPIC",
];

pub fn generate(root: &Path, out: &Path, nvcc: &Path, target: &str) {
    // Match the FNV-1a/128 build stamps used by the GEMM and Attention adapters.
    let mut hash = 0x6c62272e07bb014262b821756295c58du128;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes.len().to_le_bytes().iter().chain(bytes) {
            hash ^= u128::from(*byte);
            hash = hash.wrapping_mul(0x0000000001000000000000000000013b);
        }
    };
    let version = Command::new(nvcc)
        .arg("--version")
        .output()
        .expect("run nvcc");
    assert!(version.status.success(), "could not identify nvcc");
    feed(b"ultrafast-sm89-v1");
    feed(target.as_bytes());
    feed(&version.stdout);
    for flag in FLAGS {
        feed(flag.as_bytes());
    }
    let mut files = Vec::new();
    for dir in [
        "native/adapters/ultrafast",
        "native/kernels/ultrafast",
        "native/framework",
    ] {
        super::rerun_paths(&root.join(dir), &mut files);
    }
    files.retain(|file| {
        matches!(
            file.extension().and_then(|s| s.to_str()),
            Some("cpp" | "cu" | "cuh" | "h" | "hpp" | "py")
        )
    });
    for header in ["ultrafast.h", "ultrafast_types.h", "types.h", "status.h"] {
        files.push(root.join("native/include/apxinf_cuda").join(header));
    }
    files.push(root.join("src/ffi/abi/ultrafast.rs"));
    files.sort_unstable();
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        feed(
            path.strip_prefix(root)
                .unwrap()
                .to_str()
                .unwrap()
                .as_bytes(),
        );
        feed(&fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())));
    }
    for name in [
        "ultrafast.rs",
        "ultrafast.inc",
        "ultrafast_ops.h",
        "ultrafast.bin",
    ] {
        feed(name.as_bytes());
        feed(&fs::read(out.join(name)).expect("read UltraFast AOT output"));
    }
    let hi = hash >> 64;
    let lo = hash as u64;
    let size = fs::metadata(out.join("ultrafast.bin")).unwrap().len();
    fs::write(
        out.join("ultrafast_build.rs"),
        format!("pub(crate) const BUILD_ID: [u64; 2] = [0x{hi:016x}, 0x{lo:016x}];\n"),
    )
    .unwrap();
    fs::write(
        out.join("ultrafast_build.h"),
        format!(
            "#pragma once\n#include <stdint.h>\n\
            constexpr uint64_t kBuildId[2] = {{0x{hi:016x}ULL, 0x{lo:016x}ULL}};\n\
            constexpr uint64_t kImageBytes = {size}ULL;\n"
        ),
    )
    .unwrap();
}
