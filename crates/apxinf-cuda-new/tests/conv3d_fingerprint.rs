#[path = "../build_support/conv3d_fingerprint.rs"]
mod conv3d_fingerprint;

#[test]
fn explicit_cudnn_headers_bind_contents_without_installation_path() {
    let root = std::env::temp_dir().join(format!("apxinf-conv3d-headers-{}", std::process::id()));
    let native = root.join("native");
    let first = root.join("first");
    let second = root.join("second");
    for directory in [&native, &first, &second] {
        std::fs::create_dir_all(directory).unwrap();
    }
    std::fs::write(first.join("cudnn.h"), "header-v1").unwrap();
    std::fs::write(second.join("cudnn.h"), "header-v1").unwrap();
    let previous = std::env::var_os("APXINF_CUDNN_INCLUDE_DIR");
    let fingerprint = |directory: &std::path::Path| {
        std::env::set_var("APXINF_CUDNN_INCLUDE_DIR", directory);
        conv3d_fingerprint::build_id(
            &native,
            "aarch64-unknown-linux-gnu",
            [("sm_110", "sm_110a")],
        )
    };
    let original = fingerprint(&first);
    assert_eq!(
        original,
        fingerprint(&second),
        "installation paths do not change semantics"
    );
    std::fs::write(second.join("cudnn.h"), "header-v2").unwrap();
    assert_ne!(
        original,
        fingerprint(&second),
        "changed headers invalidate recipes"
    );
    if let Some(value) = previous {
        std::env::set_var("APXINF_CUDNN_INCLUDE_DIR", value);
    } else {
        std::env::remove_var("APXINF_CUDNN_INCLUDE_DIR");
    }
    std::fs::remove_dir_all(root).unwrap();
}
