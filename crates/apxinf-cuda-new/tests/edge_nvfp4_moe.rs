//! SM110 TensorRT-Edge-LLM NVFP4 MoE synthetic parity and timing.

use std::time::Instant;

use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::ops::moe::{
    fused_routed_moe_expanded, fused_routed_moe_expanded_workspace_size,
};
use apxinf_cuda_new::{
    encode_cache_element, fused_routed_moe, fused_routed_moe_available,
    fused_routed_moe_workspace_size, prepare_expert_scales, transfers, CudaBuffer, CudaContext,
    EdgeNvfp4MoeArgs, EdgeNvfp4MoeWeights, RoutedMoeConfig,
};
use half::bf16;

const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 512;
const BLOCK: usize = 16;

fn upload(ctx: &CudaContext, tensor: &Tensor) -> Tensor {
    transfers::to_cuda(tensor, ctx.device_id()).unwrap()
}

fn repeated_expert_tensor(
    ctx: &CudaContext,
    one_expert: &[u8],
    shape: Vec<usize>,
    dtype: DType,
) -> Tensor {
    let buffer = CudaBuffer::alloc(EXPERTS * one_expert.len(), ctx.device_id()).unwrap();
    for expert in 0..EXPERTS {
        buffer
            .view(expert * one_expert.len(), one_expert.len())
            .unwrap()
            .copy_from_host_on(one_expert, ctx.stream())
            .unwrap();
    }
    buffer.as_tensor(Shape::new(shape), dtype).unwrap()
}

fn decode_cache_element(code: u8) -> f32 {
    let code = code & 0x7f;
    let exponent = (code >> 3) & 0x0f;
    let fraction = (code & 7) as f32;
    if exponent == 0 {
        fraction * 0.001953125
    } else {
        (1.0 + fraction * 0.125) * 2.0f32.powi(exponent as i32 - 7)
    }
}

fn nearest_e2m1(value: f32) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = value.signum();
    let magnitude = value.abs();
    sign * VALUES
        .into_iter()
        .min_by(|left, right| {
            (magnitude - left)
                .abs()
                .total_cmp(&(magnitude - right).abs())
        })
        .unwrap()
}

fn quant_dequant_block(value: f32, global_scale: f32) -> f32 {
    let sf = decode_cache_element(encode_cache_element(value.abs() / (6.0 * global_scale)));
    if sf == 0.0 {
        0.0
    } else {
        nearest_e2m1(value / (sf * global_scale)) * sf * global_scale
    }
}

#[test]
fn expanded_workspace_replaces_route_output_with_padded_gather_map() {
    let config = RoutedMoeConfig::new(EXPERTS, TOP_K);
    let expanded =
        |tokens| fused_routed_moe_expanded_workspace_size(config, tokens, HIDDEN, INTERMEDIATE);
    if !fused_routed_moe_available() {
        assert!(expanded(64).is_err());
        return;
    }
    for tokens in [1, 4, 5, 63, 64, 65, 24 * 1024, 36 * 1024] {
        let shared = fused_routed_moe_workspace_size(config, tokens, HIDDEN, INTERMEDIATE).unwrap();
        let routes = tokens * TOP_K;
        let gather = if tokens >= 64 {
            (routes + 127 * EXPERTS).div_ceil(128) * 128 * std::mem::size_of::<i32>()
        } else {
            0
        };
        assert_eq!(
            shared - expanded(tokens).unwrap(),
            routes * HIDDEN * DType::F16.size_in_bytes() - gather,
            "tokens={tokens}"
        );
    }
    assert!(fused_routed_moe_expanded_workspace_size(config, 64, 1024, INTERMEDIATE).is_err());
}

#[test]
fn qwen35_edge_nvfp4_synthetic_matches_quantized_constant_reference() {
    run_synthetic(DType::BF16, None, false);
}

#[test]
#[ignore = "exclusive SM101 FP16 MoE AOT precision and Graph checks"]
fn fp16_edge_nvfp4_matches_quantized_fp32_reference_and_graphs() {
    for tokens in [1, 4, 64] {
        run_synthetic(DType::F16, Some(tokens), false);
    }
}

#[test]
#[ignore = "exclusive Thor compact FP16 MoE workspace, parity and Graph checks"]
fn expanded_fp16_edge_nvfp4_uses_exact_workspace_and_preserves_guard() {
    for tokens in [5, 64, 1024] {
        run_synthetic(DType::F16, Some(tokens), true);
    }
}

fn run_synthetic(dtype: DType, tokens_override: Option<usize>, expanded: bool) {
    let ctx = CudaContext::new(0).unwrap();
    if matches!(ctx.caps().sm, 101 | 110) {
        assert!(
            fused_routed_moe_available(),
            "Thor must expose the validated fused NVFP4 provider"
        );
    } else if !fused_routed_moe_available() {
        eprintln!("skipping Thor-only Edge NVFP4 MoE test");
        return;
    }
    let tokens = tokens_override.unwrap_or_else(|| {
        std::env::var("APXINF_EDGE_MOE_TOKENS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(1)
    });
    let config = RoutedMoeConfig::new(EXPERTS, TOP_K);

    let input_values = vec![bf16::from_f32(1.0); tokens * HIDDEN];
    let input = upload(
        &ctx,
        &if dtype == DType::F16 {
            Tensor::from_f16(vec![tokens, HIDDEN], &vec![half::f16::ONE; tokens * HIDDEN]).unwrap()
        } else {
            Tensor::from_bf16(vec![tokens, HIDDEN], &input_values).unwrap()
        },
    );
    let expert_ids = (0..tokens)
        .flat_map(|_| 0..TOP_K as i32)
        .collect::<Vec<_>>();
    let expert_ids = upload(
        &ctx,
        &Tensor::from_i32(vec![tokens, TOP_K], &expert_ids).unwrap(),
    );
    let expert_weights = upload(
        &ctx,
        &Tensor::from_f32(
            vec![tokens, TOP_K],
            &vec![1.0 / TOP_K as f32; tokens * TOP_K],
        )
        .unwrap(),
    );

    // Both E2M1 nibbles are 0.5. The small E4M3 block scale keeps the
    // constant-reference accumulation away from saturation.
    let weight_scale = 1.0 / 256.0;
    let scale_code = encode_cache_element(weight_scale);
    let fc1_weight = repeated_expert_tensor(
        &ctx,
        &vec![0x11; 2 * INTERMEDIATE * HIDDEN / 2],
        vec![EXPERTS, 2 * INTERMEDIATE, HIDDEN / 2],
        DType::E2M1Pair,
    );
    let (fc1_scale_one, _) = prepare_expert_scales(
        &vec![scale_code; 2 * INTERMEDIATE * HIDDEN / BLOCK],
        2 * INTERMEDIATE,
        HIDDEN / BLOCK,
    )
    .unwrap();
    let fc1_scales = repeated_expert_tensor(
        &ctx,
        &fc1_scale_one,
        vec![
            EXPERTS,
            (2 * INTERMEDIATE).div_ceil(128),
            (HIDDEN / BLOCK).div_ceil(4),
            32,
            4,
            4,
        ],
        DType::F8E4M3,
    );
    let fc2_weight = repeated_expert_tensor(
        &ctx,
        &vec![0x11; HIDDEN * INTERMEDIATE / 2],
        vec![EXPERTS, HIDDEN, INTERMEDIATE / 2],
        DType::E2M1Pair,
    );
    let (fc2_scale_one, _) = prepare_expert_scales(
        &vec![scale_code; HIDDEN * INTERMEDIATE / BLOCK],
        HIDDEN,
        INTERMEDIATE / BLOCK,
    )
    .unwrap();
    let fc2_scales = repeated_expert_tensor(
        &ctx,
        &fc2_scale_one,
        vec![
            EXPERTS,
            HIDDEN.div_ceil(128),
            (INTERMEDIATE / BLOCK).div_ceil(4),
            32,
            4,
            4,
        ],
        DType::F8E4M3,
    );
    let unit = upload(
        &ctx,
        &Tensor::from_f32(vec![EXPERTS], &vec![1.0; EXPERTS]).unwrap(),
    );
    let size = if expanded {
        fused_routed_moe_expanded_workspace_size
    } else {
        fused_routed_moe_workspace_size
    };
    let bytes = size(config, tokens, HIDDEN, INTERMEDIATE).unwrap();
    let allocation = CudaBuffer::alloc(bytes + 256, ctx.device_id()).unwrap();
    let workspace = allocation.view(0, bytes).unwrap();
    let guard = allocation.view(bytes, 256).unwrap();
    guard.fill_async(0xa5, ctx.stream()).unwrap();
    let shape = if expanded {
        vec![tokens, TOP_K, HIDDEN]
    } else {
        vec![tokens, HIDDEN]
    };
    let output_bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    let mut output = CudaBuffer::alloc_zeros(output_bytes, ctx.device_id())
        .unwrap()
        .as_tensor(Shape::new(shape), dtype)
        .unwrap();

    let launch = if expanded {
        fused_routed_moe_expanded
    } else {
        fused_routed_moe
    };
    let mut run = || {
        launch(
            &ctx,
            EdgeNvfp4MoeArgs {
                config,
                intermediate: INTERMEDIATE,
                input: &input,
                expert_ids: &expert_ids,
                expert_weights: &expert_weights,
                weights: EdgeNvfp4MoeWeights {
                    fc1_weight: &fc1_weight,
                    fc1_scales: &fc1_scales,
                    fc1_alpha: &unit,
                    input_global_scale: &unit,
                    fc2_weight: &fc2_weight,
                    fc2_scales: &fc2_scales,
                    fc2_alpha: &unit,
                    down_input_scale: &unit,
                },
                workspace: &workspace,
                output: &mut output,
            },
        )
        .unwrap();
    };
    run();
    ctx.synchronize().unwrap();
    let iterations = std::env::var("APXINF_EDGE_MOE_BENCH_ITERS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1);
    let started = Instant::now();
    for _ in 0..iterations {
        run();
    }
    ctx.synchronize().unwrap();
    if dtype == DType::F16 {
        let graph = apxinf_cuda_new::capture(&ctx, || {
            run();
            Ok(())
        })
        .unwrap();
        for _ in 0..3 {
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
        }
        assert!(transfers::to_cpu(&input)
            .unwrap()
            .as_f16()
            .unwrap()
            .iter()
            .all(|v| *v == half::f16::ONE));
    }
    drop(run);
    println!(
        "Edge SM110 NVFP4 MoE tokens={tokens}: {:?}/iteration",
        started.elapsed() / iterations
    );

    let mut tail = [0u8; 256];
    guard.copy_to_host(&mut tail).unwrap();
    assert_eq!(tail, [0xa5; 256]);

    let effective_input = quant_dequant_block(1.0, 1.0);
    let projection_weight = 0.5 * decode_cache_element(scale_code);
    let round = |v: f32| {
        if dtype == DType::F16 {
            half::f16::from_f32(v).to_f32()
        } else {
            bf16::from_f32(v).to_f32()
        }
    };
    let gate = round(HIDDEN as f32 * effective_input * projection_weight);
    let activated = (gate / (1.0 + (-gate).exp())) * gate;
    let effective_intermediate = quant_dequant_block(activated, 1.0);
    let expected = round(INTERMEDIATE as f32 * effective_intermediate * projection_weight);
    // Every route has the same weights and contributes exactly 1/top_k.
    let expected = if expanded {
        expected / TOP_K as f32
    } else {
        expected
    };
    let host = transfers::to_cpu(&output).unwrap();
    let actual: Vec<f32> = if dtype == DType::F16 {
        host.as_f16().unwrap().iter().map(|v| v.to_f32()).collect()
    } else {
        host.as_bf16().unwrap().iter().map(|v| v.to_f32()).collect()
    };
    let tolerance = expected.abs().max(1.0) * 0.08;
    for (index, value) in actual.into_iter().enumerate() {
        assert!(value.is_finite(), "output[{index}] is not finite");
        assert!(
            (value - expected).abs() <= tolerance,
            "output[{index}]={value}, expected {expected} within {tolerance}"
        );
    }
}
