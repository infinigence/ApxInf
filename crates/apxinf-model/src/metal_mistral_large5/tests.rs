//! Synthetic unit and parity tests for native Metal Mistral Large 5.

use super::config::{Config, Variant};
use super::model::MistralLarge5Model;
use super::weights::Weights;
use crate::{GenerationCancellation, GenerationOptions, GenerationRequest, LlmInput, LlmTrait};
use apxinf_core::Tensor;
use apxinf_mlx::{Array, MlxBackend, MlxDType, Stream};
use std::collections::HashMap;

fn det_bf16(stream: &Stream, shape: &[usize], seed: usize, scale: f32) -> Array {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| {
            let v = ((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17))) % 199) as f32 - 99.0;
            v * scale
        })
        .collect();
    Array::from_f32(stream, shape, &data)
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap()
}

fn det_f32(stream: &Stream, shape: &[usize], seed: usize, scale: f32) -> Array {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| {
            let v = ((i.wrapping_mul(29).wrapping_add(seed.wrapping_mul(13))) % 97) as f32 - 48.0;
            v * scale
        })
        .collect();
    Array::from_f32(stream, shape, &data).unwrap()
}

fn insert_affine8(
    map: &mut HashMap<String, Array>,
    stream: &Stream,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    seed: usize,
) {
    let dense = det_bf16(stream, &[out_dim, in_dim], seed, 0.004);
    let [w, s, b] = dense.quantize(64, 8).unwrap();
    map.insert(format!("{prefix}.weight"), w);
    map.insert(format!("{prefix}.scales"), s);
    map.insert(format!("{prefix}.biases"), b);
}

fn insert_mxfp4_switch(
    map: &mut HashMap<String, Array>,
    stream: &Stream,
    prefix: &str,
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    seed: usize,
) {
    let dense = det_bf16(stream, &[experts, out_dim, in_dim], seed, 0.004);
    let [w, s] = dense.quantize_mxfp4().unwrap();
    map.insert(format!("{prefix}.weight"), w);
    map.insert(format!("{prefix}.scales"), s);
}

fn build_tiny_hybrid_model(variant: Variant, index_topk: usize) -> MistralLarge5Model {
    let backend = MlxBackend::new(0).unwrap();
    let stream = backend.stream();
    let raw = format!(
        r#"{{
            "model_type": "mistral_large5",
            "text_config": {{
                "model_type": "mistral_large5",
                "vocab_size": 32,
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "max_position_embeddings": 1024,
                "tie_word_embeddings": false,
                "layer_types": ["linear_attention", "full_attention"],
                "ffn_layer_types": ["moe", "dense"],
                "activation_tanh_clamp_scale": 16.0,
                "num_residual_streams": 3,
                "wide_residual_max_forget": 0.1,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "linear_num_householder": 3,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "moe_latent_size": 64,
                "n_shared_experts": 1,
                "routed_scaling_factor": 3.16,
                "use_load_balancing_bias": true,
                "router_bias_space": "score",
                "scoring_func": "sigmoid",
                "norm_topk_prob": true,
                "index_topk": {index_topk},
                "index_n_heads": 4,
                "index_head_dim": 16,
                "indexer_norm_eps": 1e-6,
                "unemb_logits_in_fp32": true
            }},
            "quantization": {{
                "group_size": 64,
                "bits": 8,
                "mode": "affine",
                "language_model.model.layers.0.mlp.switch_mlp.w1": {{
                    "group_size": 32,
                    "bits": 4,
                    "mode": "mxfp4"
                }},
                "language_model.model.layers.0.mlp.switch_mlp.w2": {{
                    "group_size": 32,
                    "bits": 4,
                    "mode": "mxfp4"
                }}
            }}
        }}"#
    );
    let config = Config::from_json(&raw).unwrap();
    let t = &config.text;
    let mut map = HashMap::new();

    insert_affine8(&mut map, stream, "language_model.model.embed_tokens", t.vocab_size, t.hidden_size, 1);
    insert_affine8(&mut map, stream, "language_model.lm_head", t.vocab_size, t.hidden_size, 2);
    map.insert(
        "language_model.model.norm.weight".into(),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    map.insert(
        "language_model.model.wide_residual_readout.read_logit".into(),
        det_f32(stream, &[3], 3, 0.02),
    );

    // Layer 0: GDP + MoE
    let l0 = "language_model.model.layers.0";
    map.insert(
        format!("{l0}.input_layernorm.weight"),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    for sub in ["read_logit", "write_logit", "retention_logit"] {
        map.insert(
            format!("{l0}.attention_wide_residual.{sub}"),
            det_f32(stream, &[3], 10, 0.01),
        );
        map.insert(
            format!("{l0}.ffn_wide_residual.{sub}"),
            det_f32(stream, &[3], 11, 0.01),
        );
    }
    let conv_dim = t.gdp_conv_dim();
    let out_dim = t.gdp_output_dim();
    insert_affine8(
        &mut map,
        stream,
        &format!("{l0}.self_attn.wqkv_gate"),
        conv_dim + out_dim,
        t.hidden_size,
        12,
    );
    map.insert(
        format!("{l0}.self_attn.w_decay_beta.weight"),
        det_bf16(
            stream,
            &[t.linear_num_value_heads * (1 + t.linear_num_householder), t.hidden_size],
            13,
            0.005,
        ),
    );
    map.insert(
        format!("{l0}.self_attn.conv1d.weight"),
        det_bf16(stream, &[conv_dim, t.linear_conv_kernel_dim, 1], 14, 0.01),
    );
    map.insert(
        format!("{l0}.self_attn.A_log"),
        det_f32(stream, &[t.linear_num_value_heads], 15, 0.01),
    );
    map.insert(
        format!("{l0}.self_attn.dt_bias"),
        det_f32(stream, &[t.linear_num_value_heads], 16, 0.01),
    );
    map.insert(
        format!("{l0}.self_attn.o_norm.weight"),
        Array::from_f32(stream, &[out_dim], &vec![1.0; out_dim])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l0}.self_attn.o_proj"),
        t.hidden_size,
        out_dim,
        17,
    );
    map.insert(
        format!("{l0}.post_attention_layernorm.weight"),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    map.insert(
        format!("{l0}.mlp.shortcut_wide_residual.read_logit"),
        det_f32(stream, &[3], 18, 0.01),
    );
    map.insert(
        format!("{l0}.mlp.shortcut_norm.weight"),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    map.insert(
        format!("{l0}.mlp.gate.weight"),
        det_bf16(stream, &[t.n_routed_experts, t.hidden_size], 19, 0.01),
    );
    map.insert(
        format!("{l0}.mlp.router_biases"),
        det_f32(stream, &[t.n_routed_experts], 20, 0.01),
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l0}.mlp.routed_expert_down_proj"),
        t.moe_latent_size,
        t.hidden_size,
        21,
    );
    map.insert(
        format!("{l0}.mlp.routed_expert_norm.weight"),
        Array::from_f32(stream, &[t.moe_latent_size], &vec![1.0; t.moe_latent_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l0}.mlp.routed_expert_up_proj"),
        t.hidden_size,
        t.moe_latent_size,
        22,
    );
    insert_mxfp4_switch(
        &mut map,
        stream,
        &format!("{l0}.mlp.switch_mlp.w1"),
        t.n_routed_experts,
        t.moe_intermediate_size,
        t.moe_latent_size,
        23,
    );
    insert_mxfp4_switch(
        &mut map,
        stream,
        &format!("{l0}.mlp.switch_mlp.w2"),
        t.n_routed_experts,
        t.moe_latent_size,
        t.moe_intermediate_size,
        24,
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l0}.mlp.shared_experts.w1"),
        t.moe_intermediate_size,
        t.hidden_size,
        25,
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l0}.mlp.shared_experts.w2"),
        t.hidden_size,
        t.moe_intermediate_size,
        26,
    );

    // Layer 1: Sparse MQA + Dense FFN
    let l1 = "language_model.model.layers.1";
    map.insert(
        format!("{l1}.input_layernorm.weight"),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    for sub in ["read_logit", "write_logit", "retention_logit"] {
        map.insert(
            format!("{l1}.attention_wide_residual.{sub}"),
            det_f32(stream, &[3], 30, 0.01),
        );
        map.insert(
            format!("{l1}.ffn_wide_residual.{sub}"),
            det_f32(stream, &[3], 31, 0.01),
        );
    }
    let qkv_out = t.num_attention_heads * t.head_dim + 2 * t.num_key_value_heads * t.head_dim;
    insert_affine8(
        &mut map,
        stream,
        &format!("{l1}.self_attn.qkv_proj"),
        qkv_out,
        t.hidden_size,
        32,
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l1}.self_attn.o_proj"),
        t.hidden_size,
        t.num_attention_heads * t.head_dim,
        33,
    );
    map.insert(
        format!("{l1}.self_attn.indexer.q_input_norm.weight"),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    map.insert(
        format!("{l1}.self_attn.indexer.q_input_norm.bias"),
        Array::zeros(stream, &[t.hidden_size], MlxDType::BF16).unwrap(),
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l1}.self_attn.indexer.wq_b"),
        t.index_n_heads * t.index_head_dim,
        t.hidden_size,
        34,
    );
    map.insert(
        format!("{l1}.self_attn.indexer.wk.weight"),
        det_bf16(stream, &[t.index_head_dim, t.hidden_size], 35, 0.01),
    );
    map.insert(
        format!("{l1}.self_attn.indexer.k_norm.weight"),
        Array::from_f32(stream, &[t.index_head_dim], &vec![1.0; t.index_head_dim])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    map.insert(
        format!("{l1}.self_attn.indexer.k_norm.bias"),
        Array::zeros(stream, &[t.index_head_dim], MlxDType::BF16).unwrap(),
    );
    map.insert(
        format!("{l1}.self_attn.indexer.weights_proj.weight"),
        det_bf16(stream, &[t.index_n_heads, t.hidden_size], 36, 0.01),
    );
    map.insert(
        format!("{l1}.post_attention_layernorm.weight"),
        Array::from_f32(stream, &[t.hidden_size], &vec![1.0; t.hidden_size])
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap(),
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l1}.mlp.w1"),
        t.intermediate_size,
        t.hidden_size,
        37,
    );
    insert_affine8(
        &mut map,
        stream,
        &format!("{l1}.mlp.w2"),
        t.hidden_size,
        t.intermediate_size,
        38,
    );

    let weights = Weights::from_map(&config, map).unwrap();
    MistralLarge5Model::new(config, weights, backend, variant).unwrap()
}

fn to_f32(model: &MistralLarge5Model, tensor: &Tensor) -> Vec<f32> {
    model
        .backend()
        .to_cpu(tensor)
        .unwrap()
        .to_f32_vec()
        .unwrap()
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn tiny_hybrid_prefill_decode_reset_and_variant_parity() {
    let mut reference = build_tiny_hybrid_model(Variant::Reference, 4);
    let mut optimized = build_tiny_hybrid_model(Variant::Optimized, 4);

    let prompt = [1u32, 5, 11, 17, 23, 2];
    let t_ref = reference.prefill(LlmInput::text(&prompt)).unwrap();
    let p_ref = to_f32(&reference, &t_ref);
    let t_opt = optimized.prefill(LlmInput::text(&prompt)).unwrap();
    let p_opt = to_f32(&optimized, &t_opt);
    assert_eq!(p_ref.len(), 32);
    for (a, b) in p_ref.iter().zip(p_opt.iter()) {
        assert!((a - b).abs() <= 1e-4, "prefill diff: ref={a} opt={b}");
    }

    // Multi-step decode crosses the sparse indexer threshold (index_topk=4 < kv_len=6..9).
    for (step, &tok) in [3u32, 9, 14].iter().enumerate() {
        let pos = (prompt.len() + step) as u32;
        let td_ref = reference.forward(&[tok], pos).unwrap();
        let d_ref = to_f32(&reference, &td_ref);
        let td_opt = optimized.forward(&[tok], pos).unwrap();
        let d_opt = to_f32(&optimized, &td_opt);
        for (a, b) in d_ref.iter().zip(d_opt.iter()) {
            assert!(
                (a - b).abs() <= 1e-3,
                "decode step {step} diff: ref={a} opt={b}"
            );
        }
    }

    // Reset must reproduce exact prefill and decode outputs.
    optimized.reset();
    let t_again = optimized.prefill(LlmInput::text(&prompt)).unwrap();
    let p_again = to_f32(&optimized, &t_again);
    assert_eq!(p_again, p_opt);
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn greedy_sequence_lookahead_and_rollback_preserve_recurrent_state() {
    let mut model = build_tiny_hybrid_model(Variant::Optimized, 8);
    let prompt = [2u32, 4, 6];

    // Generate 4 tokens via GreedySequence, stopping early via cancellation after 2.
    let cancel = GenerationCancellation::default();
    let mut streamed = Vec::new();
    let mut opts = GenerationOptions::default();
    opts.max_new_tokens = Some(4);
    let mut on_token = |tok: crate::GeneratedToken| {
        streamed.push(tok.token_id);
        if streamed.len() == 2 {
            cancel.cancel();
        }
    };
    let out = model
        .generate_streaming_cancellable_dyn(
            GenerationRequest {
                input: LlmInput::text(&prompt),
                options: &opts,
            },
            &cancel,
            &mut on_token,
        )
        .unwrap();
    assert_eq!(out.token_ids(), streamed);
    assert_eq!(streamed.len(), 2);
    // Position must have rolled back to prompt.len() + published - 1 == 4
    // (the second published token has not been fed yet).
    assert_eq!(model.position(), prompt.len() + 1);

    // Continuing with the second published token must match a fresh non-cancelled run.
    let t_cont = model.forward(&[streamed[1]], 4).unwrap();
    let cont_logits = to_f32(&model, &t_cont);

    model.reset();
    let _ = model.prefill(LlmInput::text(&prompt)).unwrap();
    let _ = model.forward(&[streamed[0]], 3).unwrap();
    let t_fresh = model.forward(&[streamed[1]], 4).unwrap();
    let fresh_logits = to_f32(&model, &t_fresh);
    assert_eq!(cont_logits, fresh_logits);
}
