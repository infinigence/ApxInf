use apxinf_core::Error;
use apxinf_model::{AutoModel, VideoRequest};

#[test]
fn frame_conditioning_checks_sizes_before_loading_weights() {
    let request = VideoRequest {
        prompt: "A paper boat on a pond",
        width: 32,
        height: 64,
        frames: 22,
        steps: 20,
        seed: 42,
    };
    let frame = vec![128; request.width * request.height * 3];
    assert!(matches!(
        request.with_first_frame(&frame[1..]),
        Err(Error::Contract(_))
    ));
    let conditioned = request.with_first_frame(&frame).unwrap();
    assert_eq!(conditioned.request(), &request);
    assert_eq!(conditioned.last_rgb(), None);
    assert!(matches!(
        conditioned.with_last_frame(&[]),
        Err(Error::Contract(_))
    ));
    let last = vec![255; frame.len()];
    let pair = conditioned.with_last_frame(&last).unwrap();
    assert_eq!(pair.first_rgb(), frame.as_slice());
    assert_eq!(pair.last_rgb(), Some(last.as_slice()));
}

#[test]
fn cuda_package_keeps_its_registry_name() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("apxinf_h3.json"), "{}").unwrap();
    assert_eq!(
        AutoModel::detect_model_name(root.path()).unwrap(),
        "minimax-h3"
    );
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn fl2va_detection_requires_both_class_and_partition() {
    let root = tempfile::tempdir().unwrap();
    let partition = root.path().join("FL2VA");
    std::fs::create_dir(&partition).unwrap();
    let index = partition.join("model_index.json");
    for (class, variant) in [("Other", "fl2va"), ("MiniMaxH3Pipeline", "ref2va")] {
        let manifest = serde_json::json!({"_class_name":class,"_minimax_h3":{"partition":variant}});
        std::fs::write(&index, manifest.to_string()).unwrap();
        assert_ne!(
            AutoModel::detect_model_name(root.path()).ok().as_deref(),
            Some("metal_minimax_h3")
        );
    }
    std::fs::write(
        &index,
        r#"{"_class_name":"MiniMaxH3Pipeline","_minimax_h3":{"partition":"fl2va"}}"#,
    )
    .unwrap();
    for path in [root.path(), partition.as_path()] {
        assert_eq!(
            AutoModel::detect_model_name(path).unwrap(),
            "metal_minimax_h3"
        );
    }
}
