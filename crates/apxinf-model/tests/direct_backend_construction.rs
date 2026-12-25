//! Fresh-process direct construction tests for `GeneralLlama` and `GeneralQwen3VL`.
//!
//! This binary intentionally never calls `register_builtin_models()` or
//! `AutoModel::load_model`, proving direct constructors do not depend on prior
//! registry initialization.

use std::collections::HashMap;
use std::process::Command;

use apxinf_core::{Device, Tensor};
use apxinf_loader::ModelConfig;
use apxinf_model::qwen3vl::config::{Qwen3VLTextConfig, Qwen3VLVisionConfig};
use apxinf_model::registry::DeviceKind;
use apxinf_model::{registry, GeneralLlama, GeneralQwen3VL, LlmTrait, Qwen3VLConfig};

fn run_in_fresh_process(test_name: &str, body: impl FnOnce()) {
    if std::env::var_os("APXINF_DIRECT_CONSTRUCT_CHILD").is_none() {
        let exe = std::env::current_exe().expect("locate test binary");
        let output = Command::new(exe)
            .args(["--exact", test_name, "--nocapture"])
            .env("APXINF_DIRECT_CONSTRUCT_CHILD", "1")
            .output()
            .expect("spawn fresh process for direct constructor test");
        assert!(
            output.status.success(),
            "fresh-process probe `{test_name}` failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    assert!(
        registry::get_backend(DeviceKind::Cpu).is_none(),
        "child process must start with an empty backend registry"
    );
    body();
}

fn tiny_llama_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 16,
        hidden_size: 8,
        intermediate_size: 12,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        max_seq_len: 16,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
    }
}

fn tiny_llama_weights(config: &ModelConfig) -> HashMap<String, Tensor> {
    let make = |shape: Vec<usize>| {
        let len: usize = shape.iter().product();
        Tensor::from_f32(shape, &vec![0.01f32; len]).unwrap()
    };
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".into(),
        make(vec![config.vocab_size, config.hidden_size]),
    );
    let p = "model.layers.0";
    tensors.insert(format!("{p}.input_layernorm.weight"), make(vec![config.hidden_size]));
    tensors.insert(
        format!("{p}.self_attn.q_proj.weight"),
        make(vec![config.n_heads * config.head_dim(), config.hidden_size]),
    );
    tensors.insert(
        format!("{p}.self_attn.k_proj.weight"),
        make(vec![config.n_kv_heads * config.head_dim(), config.hidden_size]),
    );
    tensors.insert(
        format!("{p}.self_attn.v_proj.weight"),
        make(vec![config.n_kv_heads * config.head_dim(), config.hidden_size]),
    );
    tensors.insert(
        format!("{p}.self_attn.o_proj.weight"),
        make(vec![config.hidden_size, config.n_heads * config.head_dim()]),
    );
    tensors.insert(
        format!("{p}.post_attention_layernorm.weight"),
        make(vec![config.hidden_size]),
    );
    tensors.insert(
        format!("{p}.mlp.gate_proj.weight"),
        make(vec![config.intermediate_size, config.hidden_size]),
    );
    tensors.insert(
        format!("{p}.mlp.up_proj.weight"),
        make(vec![config.intermediate_size, config.hidden_size]),
    );
    tensors.insert(
        format!("{p}.mlp.down_proj.weight"),
        make(vec![config.hidden_size, config.intermediate_size]),
    );
    tensors.insert("model.norm.weight".into(), make(vec![config.hidden_size]));
    tensors.insert(
        "lm_head.weight".into(),
        make(vec![config.vocab_size, config.hidden_size]),
    );
    tensors
}

fn tiny_qwen3vl_config() -> Qwen3VLConfig {
    Qwen3VLConfig {
        text: Qwen3VLTextConfig {
            hidden_size: 8,
            intermediate_size: 12,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            vocab_size: 16,
            max_position_embeddings: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            mrope_section: [1, 1, 0],
            mrope_interleaved: true,
            tie_word_embeddings: true,
        },
        vision: Qwen3VLVisionConfig {
            depth: 0,
            hidden_size: 8,
            intermediate_size: 12,
            num_heads: 2,
            head_dim: 4,
            patch_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            spatial_merge_size: 2,
            num_position_embeddings: 4,
            out_hidden_size: 8,
            deepstack_visual_indexes: vec![],
        },
        image_token_id: 1,
        video_token_id: 2,
        vision_start_token_id: 3,
        vision_end_token_id: 4,
    }
}

#[test]
fn direct_cpu_llama_load_works_without_registry_init() {
    run_in_fresh_process("direct_cpu_llama_load_works_without_registry_init", || {
        let config = tiny_llama_config();
        let weights = tiny_llama_weights(&config);
        let mut model =
            GeneralLlama::load(config.clone(), weights, Device::Cpu).expect("CPU direct load");
        let logits = model.forward(&[1], 0).expect("CPU forward");
        assert_eq!(logits.shape().dims(), &[1, config.vocab_size]);
    });
}

#[test]
fn direct_cuda_llama_load_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_cuda_llama_load_does_not_depend_on_registry_init",
        || {
            let config = tiny_llama_config();
            let weights = tiny_llama_weights(&config);
            let result = GeneralLlama::load(config, weights, Device::Cuda(0));
            #[cfg(not(feature = "cuda"))]
            {
                let err = result.err().expect("CUDA disabled build must fail");
                assert!(
                    err.to_string().contains("CUDA support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(feature = "cuda")]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("CUDA support not compiled in"),
                    "CUDA-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_cuda_qwen3vl_from_weights_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_cuda_qwen3vl_from_weights_does_not_depend_on_registry_init",
        || {
            let config = tiny_qwen3vl_config();
            let result = GeneralQwen3VL::from_weights(config, HashMap::new(), Device::Cuda(0));
            #[cfg(not(feature = "cuda"))]
            {
                let err = result.err().expect("CUDA disabled build must fail");
                assert!(
                    err.to_string().contains("CUDA support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(feature = "cuda")]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("CUDA support not compiled in"),
                    "CUDA-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_hip_llama_load_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_hip_llama_load_does_not_depend_on_registry_init",
        || {
            let config = tiny_llama_config();
            let weights = tiny_llama_weights(&config);
            let result = GeneralLlama::load(config, weights, Device::Hip(0));
            #[cfg(not(feature = "hip"))]
            {
                let err = result.err().expect("HIP disabled build must fail");
                assert!(
                    err.to_string().contains("HIP support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(feature = "hip")]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("HIP support not compiled in"),
                    "HIP-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_hip_qwen3vl_from_weights_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_hip_qwen3vl_from_weights_does_not_depend_on_registry_init",
        || {
            let config = tiny_qwen3vl_config();
            let result = GeneralQwen3VL::from_weights(config, HashMap::new(), Device::Hip(0));
            #[cfg(not(feature = "hip"))]
            {
                let err = result.err().expect("HIP disabled build must fail");
                assert!(
                    err.to_string().contains("HIP support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(feature = "hip")]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("HIP support not compiled in"),
                    "HIP-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_dcu_llama_load_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_dcu_llama_load_does_not_depend_on_registry_init",
        || {
            let config = tiny_llama_config();
            let weights = tiny_llama_weights(&config);
            let result = GeneralLlama::load(config, weights, Device::Dcu(0));
            #[cfg(not(feature = "dcu"))]
            {
                let err = result.err().expect("DCU disabled build must fail");
                assert!(
                    err.to_string().contains("DCU support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(feature = "dcu")]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("DCU support not compiled in"),
                    "DCU-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_dcu_qwen3vl_from_weights_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_dcu_qwen3vl_from_weights_does_not_depend_on_registry_init",
        || {
            let config = tiny_qwen3vl_config();
            let result = GeneralQwen3VL::from_weights(config, HashMap::new(), Device::Dcu(0));
            #[cfg(not(feature = "dcu"))]
            {
                let err = result.err().expect("DCU disabled build must fail");
                assert!(
                    err.to_string().contains("DCU support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(feature = "dcu")]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("DCU support not compiled in"),
                    "DCU-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_metal_llama_load_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_metal_llama_load_does_not_depend_on_registry_init",
        || {
            let config = tiny_llama_config();
            let weights = tiny_llama_weights(&config);
            let result = GeneralLlama::load(config, weights, Device::Metal(0));
            #[cfg(not(all(feature = "mlx", target_os = "macos", target_arch = "aarch64")))]
            {
                let err = result.err().expect("MLX disabled build must fail");
                assert!(
                    err.to_string().contains("MLX support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("MLX support not compiled in"),
                    "MLX-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}

#[test]
fn direct_metal_qwen3vl_from_weights_does_not_depend_on_registry_init() {
    run_in_fresh_process(
        "direct_metal_qwen3vl_from_weights_does_not_depend_on_registry_init",
        || {
            let config = tiny_qwen3vl_config();
            let result = GeneralQwen3VL::from_weights(config, HashMap::new(), Device::Metal(0));
            #[cfg(not(all(feature = "mlx", target_os = "macos", target_arch = "aarch64")))]
            {
                let err = result.err().expect("MLX disabled build must fail");
                assert!(
                    err.to_string().contains("MLX support not compiled in"),
                    "unexpected error: {err}"
                );
            }
            #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
            if let Err(err) = result {
                assert!(
                    !err.to_string().contains("MLX support not compiled in"),
                    "MLX-enabled fresh process hit empty registry: {err}"
                );
            }
        },
    );
}
