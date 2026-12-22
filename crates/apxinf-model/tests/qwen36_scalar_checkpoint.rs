//! Run with QWEN36_CHECKPOINT pointing to the mixed-precision 35B package.
use apxinf_model::cuda_qwen36_scalar::{config::Qwen35MoeConfig, loader::load_qwen35_runtime_weights};
use std::path::PathBuf;

#[test]
#[ignore = "requires the full Qwen3.6-35B-A3B-NVFP4 checkpoint"]
fn load_native_mixed_precision_checkpoint() {
    let root = PathBuf::from(std::env::var_os("QWEN36_CHECKPOINT").expect("set QWEN36_CHECKPOINT"));
    let config = Qwen35MoeConfig::from_json_file(&root.join("config.json")).unwrap();
    let (tensors, _) = apxinf_loader::safetensors::load_native_path(&root).unwrap();
    let weights = load_qwen35_runtime_weights(&config, tensors).unwrap();
    assert_eq!(weights.layers.len(), 40);
    assert_eq!(weights.embedding.shape().dims(), &[248_320, 2048]);
}
