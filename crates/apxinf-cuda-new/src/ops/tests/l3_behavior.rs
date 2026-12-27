//! Per-operator L3 semantic and conditional Graph behavior tests.
//!
//! Every new L3 operator must add a public semantic-contract test here. Add a
//! Graph replay test only when the operator has an independent execution path,
//! resource lifetime, binding rule, or capture behavior not already covered by
//! the shared framework tests.

use super::framework::{bytes_tensor, f16_tensor, f32_tensor, tensor, values, zeros_tensor};
use super::*;
use crate::CudaContext;
use apxinf_core::{DType, Shape};
use half::{bf16, f16};

fn f16_values(tensor: &apxinf_core::Tensor) -> Vec<f32> {
    let buffer = crate::CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|value| f16::from_bits(u16::from_ne_bytes([value[0], value[1]])).to_f32())
        .collect()
}

fn f32_values(tensor: &apxinf_core::Tensor) -> Vec<f32> {
    let buffer = crate::CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_ne_bytes(value.try_into().unwrap()))
        .collect()
}

fn i32_values(tensor: &apxinf_core::Tensor) -> Vec<i32> {
    let buffer = crate::CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0u8; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn raw_bytes(tensor: &apxinf_core::Tensor) -> Vec<u8> {
    let buffer = crate::CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0u8; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
}

fn rgb_buffer(device: usize, bytes: &[u8]) -> crate::CudaBuffer {
    let buffer = crate::CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, bytes, buffer.ptr() as usize).unwrap();
    buffer
}

#[test]
fn argmax_uses_one_semantic_with_an_optional_remap_binding() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let logits = tensor(0, vec![1, 4], &[1.0, 4.0, 3.0, 2.0]);
    let index = zeros_tensor(0, vec![1], DType::I32);
    argmax(&ctx, ArgmaxArgs::new(&logits, &index)).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(i32_values(&index), [1]);

    let remap_values = [10_i32, 20, 30, 40];
    let remap_bytes = remap_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let remap = bytes_tensor(0, vec![4], DType::I32, &remap_bytes);
    let remapped_index = zeros_tensor(0, vec![1], DType::I32);
    let graph = crate::capture(&ctx, || {
        argmax(
            &ctx,
            ArgmaxArgs::new(&logits, &remapped_index).with_remap(&remap),
        )
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(i32_values(&remapped_index), [20]);
}

#[test]
fn preprocess_infers_output_dtype_and_preserves_layout_and_graph_semantics() {
    use apxinf_core::DType;
    use preprocess::{
        ImageLayout, PatchGeometry, PatchNormalization, PreprocessArgs, PreprocessSpec,
    };

    let ctx = CudaContext::new(0).unwrap();
    let logical = [0_u8, 64, 255, 32, 96, 224, 16, 128, 240, 48, 160, 208];
    let expected = logical
        .iter()
        .map(|value| f32::from(*value) * (2.0 / 255.0) - 1.0)
        .collect::<Vec<_>>();
    let geometry = PatchGeometry::Uniform {
        views: 1,
        image_height: 2,
        image_width: 2,
        patch_size: 1,
        temporal_patch_size: 1,
        merge_size: 1,
    };

    let nhwc = rgb_buffer(0, &logical);
    let f32_output = zeros_tensor(0, vec![4, 3], DType::F32);
    preprocess::preprocess(
        &ctx,
        PreprocessArgs {
            images: &nhwc,
            patches: &f32_output,
            lookup_table: None,
            spec: PreprocessSpec {
                layout: ImageLayout::Nhwc,
                geometry,
                normalization: PatchNormalization::UnitRange,
            },
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    for (actual, expected) in f32_values(&f32_output).iter().zip(&expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    let nchw_bytes = [0_u8, 32, 16, 48, 64, 96, 128, 160, 255, 224, 240, 208];
    let nchw = rgb_buffer(0, &nchw_bytes);
    let f16_output = zeros_tensor(0, vec![4, 3], DType::F16);
    preprocess::preprocess(
        &ctx,
        PreprocessArgs {
            images: &nchw,
            patches: &f16_output,
            lookup_table: None,
            spec: PreprocessSpec {
                layout: ImageLayout::Nchw,
                geometry,
                normalization: PatchNormalization::UnitRange,
            },
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let expected_f16 = expected
        .iter()
        .map(|value| f16::from_f32(*value).to_f32())
        .collect::<Vec<_>>();
    assert_eq!(f16_values(&f16_output), expected_f16);

    let bf16_output = zeros_tensor(0, vec![4, 3], DType::BF16);
    let graph = crate::capture(&ctx, || {
        preprocess::preprocess(
            &ctx,
            PreprocessArgs {
                images: &nhwc,
                patches: &bf16_output,
                lookup_table: None,
                spec: PreprocessSpec {
                    layout: ImageLayout::Nhwc,
                    geometry,
                    normalization: PatchNormalization::UnitRange,
                },
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let expected_bf16 = expected
        .iter()
        .map(|value| bf16::from_f32(*value).to_f32())
        .collect::<Vec<_>>();
    assert_eq!(values(&bf16_output), expected_bf16);
}

#[test]
fn add_mul_and_scale_use_caller_owned_outputs_and_infer_dtype() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let left = tensor(0, vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let right = tensor(0, vec![2, 2], &[0.5, 1.0, 1.5, 2.0]);
    let sum = zeros_tensor(0, vec![2, 2], DType::BF16);
    let scaled = zeros_tensor(0, vec![2, 2], DType::BF16);
    let graph = crate::capture(&ctx, || {
        elementwise::add(&ctx, &left, &right, &sum)?;
        elementwise::scale(&ctx, &sum, &scaled, 2.0)
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&sum), [1.5, 3.0, 4.5, 6.0]);
    assert_eq!(values(&scaled), [3.0, 6.0, 9.0, 12.0]);

    let left = f16_tensor(0, vec![4], &[1.0, 2.0, 3.0, 4.0]);
    let right = f16_tensor(0, vec![4], &[0.5, 1.0, 1.5, 2.0]);
    let sum = zeros_tensor(0, vec![4], DType::F16);
    let scaled = zeros_tensor(0, vec![4], DType::F16);
    elementwise::add(&ctx, &left, &right, &sum).unwrap();
    elementwise::scale(&ctx, &sum, &scaled, 0.5).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(f16_values(&sum), [1.5, 3.0, 4.5, 6.0]);
    assert_eq!(f16_values(&scaled), [0.75, 1.5, 2.25, 3.0]);

    let left = f32_tensor(0, vec![4], &[1.0, 2.0, 3.0, 4.0]);
    let right = f32_tensor(0, vec![4], &[0.5, 1.0, 1.5, 2.0]);
    let sum = zeros_tensor(0, vec![4], DType::F32);
    let product = zeros_tensor(0, vec![4], DType::F32);
    let graph = crate::capture(&ctx, || {
        elementwise::add(&ctx, &left, &right, &sum)?;
        elementwise::mul(&ctx, &sum, &right, &product)
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(f32_values(&sum), [1.5, 3.0, 4.5, 6.0]);
    assert_eq!(f32_values(&product), [0.75, 3.0, 6.75, 12.0]);
}

#[test]
fn norm_family_uses_three_formal_entries_and_replays_as_one_graph() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(0, vec![2, 4], &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -3.0]);
    let residual = tensor(0, vec![2, 4], &[0.5, -0.5, 1.0, -1.0, 2.0, 1.5, -0.5, 0.25]);
    let weight = tensor(0, vec![4], &[1.0, 1.0, 1.0, 1.0]);
    let normalized = zeros_tensor(0, vec![2, 4], DType::BF16);
    let hidden = zeros_tensor(0, vec![2, 4], DType::BF16);
    let fused_hidden = zeros_tensor(0, vec![2, 4], DType::BF16);
    let fused_normalized = zeros_tensor(0, vec![2, 4], DType::BF16);

    let graph = crate::capture(&ctx, || {
        norm::norm(&ctx, NormArgs::rms(&input, &weight, &normalized, 1e-6))?;
        residual_add(
            &ctx,
            ResidualAddArgs {
                input: &input,
                bias: None,
                residual: &residual,
                gate: None,
                hidden: &hidden,
                bias_order: BiasOrder::SingleRound,
            },
        )?;
        fused_add_norm(
            &ctx,
            FusedAddNormArgs {
                input: &input,
                bias: None,
                residual: &residual,
                gate: None,
                hidden: &fused_hidden,
                normalized: Some(&fused_normalized),
                kind: NormKind::Rms,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: false,
                },
                quantized: None,
                numerics: NormNumerics::Flexible,
                bias_order: BiasOrder::SingleRound,
                eps: 1e-6,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    let input_values = values(&input);
    let residual_values = values(&residual);
    let expected_hidden = input_values
        .iter()
        .zip(&residual_values)
        .map(|(input, residual)| bf16::from_f32(input + residual).to_f32())
        .collect::<Vec<_>>();
    assert_eq!(values(&hidden), expected_hidden);
    assert_eq!(values(&fused_hidden), expected_hidden);

    for (source, actual) in [
        (input_values.as_slice(), values(&normalized)),
        (expected_hidden.as_slice(), values(&fused_normalized)),
    ] {
        for (row, actual_row) in source.chunks_exact(4).zip(actual.chunks_exact(4)) {
            let inverse_rms = (row.iter().map(|value| value * value).sum::<f32>() / 4.0 + 1e-6)
                .sqrt()
                .recip();
            for (value, actual) in row.iter().zip(actual_row) {
                let expected = bf16::from_f32(value * inverse_rms).to_f32();
                assert!((actual - expected).abs() <= 0.016, "{actual} != {expected}");
            }
        }
    }
}

#[test]
fn stable_decode_norm_is_a_formal_graph_safe_candidate() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let f32_input = f32_tensor(0, vec![1, 2], &[3.0, 4.0]);
    let f32_weight = f32_tensor(0, vec![2], &[1.0, 1.0]);
    let f32_output = zeros_tensor(0, vec![1, 2], DType::F32);

    let residual = tensor(0, vec![1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let delta = tensor(0, vec![1, 4], &[1.0, 1.0, 1.0, 1.0]);
    let weight = tensor(0, vec![4], &[1.0, 1.0, 1.0, 1.0]);
    let normalized = zeros_tensor(0, vec![1, 4], DType::BF16);

    let graph = crate::capture(&ctx, || {
        let mut plain = NormArgs::rms(&f32_input, &f32_weight, &f32_output, 1e-6);
        plain.numerics = NormNumerics::StableDecode;
        norm::norm(&ctx, plain)?;
        fused_add_norm(
            &ctx,
            FusedAddNormArgs {
                input: &delta,
                bias: None,
                residual: &residual,
                gate: None,
                hidden: &residual,
                normalized: Some(&normalized),
                kind: NormKind::Rms,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: false,
                },
                quantized: None,
                numerics: NormNumerics::StableDecode,
                bias_order: BiasOrder::SingleRound,
                eps: 1e-6,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    let inverse_rms = (12.5_f32 + 1e-6).sqrt().recip();
    for (actual, expected) in f32_values(&f32_output)
        .iter()
        .zip([3.0 * inverse_rms, 4.0 * inverse_rms])
    {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    let expected_hidden = [3.0_f32, 4.0, 5.0, 6.0];
    assert_eq!(values(&residual), expected_hidden);
    let inverse_rms = (expected_hidden
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        / 4.0
        + 1e-6)
        .sqrt()
        .recip();
    for (actual, value) in values(&normalized).iter().zip(expected_hidden) {
        let expected = bf16::from_f32(value * inverse_rms).to_f32();
        assert!((actual - expected).abs() <= 0.016, "{actual} != {expected}");
    }
}

#[test]
fn planning_norm_contracts_use_formal_entries_and_replay_in_graph() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(
        0,
        vec![2, 8],
        &[
            1.0, -2.0, 3.0, -4.0, 0.5, -0.75, 1.25, -1.5, -1.0, 2.5, -3.5, 4.5, -0.25, 0.625,
            -1.125, 1.75,
        ],
    );
    let residual = tensor(
        0,
        vec![2, 8],
        &[
            0.5, 1.0, -0.5, 0.25, -1.0, 2.0, -2.5, 3.0, 1.5, -0.25, 0.75, -1.25, 2.25, -3.0, 0.5,
            1.0,
        ],
    );
    let weight = tensor(
        0,
        vec![8],
        &[0.0, 0.125, -0.25, 0.5, -0.5, 0.25, -0.125, 0.375],
    );
    let separate_hidden = zeros_tensor(0, vec![2, 8], DType::BF16);
    let separate_normalized = zeros_tensor(0, vec![2, 8], DType::BF16);
    let fused_hidden = zeros_tensor(0, vec![2, 8], DType::BF16);
    let fused_normalized = zeros_tensor(0, vec![2, 8], DType::BF16);

    let projection = tensor(
        0,
        vec![2, 8],
        &[
            0.25, -0.5, 0.75, -1.0, 1.25, -1.5, 1.75, -2.0, 2.0, -1.75, 1.5, -1.25, 1.0, -0.75,
            0.5, -0.25,
        ],
    );
    let gate = tensor(0, vec![8], &[-0.5, -0.25, 0.0, 0.125, 0.25, 0.5, 0.75, 1.0]);
    let scale = tensor(
        0,
        vec![8],
        &[0.0, 0.25, -0.25, 0.5, -0.5, 0.125, -0.125, 0.75],
    );
    let shift = tensor(
        0,
        vec![8],
        &[0.5, -0.5, 0.25, -0.25, 0.125, -0.125, 0.75, -0.75],
    );
    let adaptive_hidden = zeros_tensor(0, vec![2, 8], DType::BF16);
    let adaptive_normalized = zeros_tensor(0, vec![2, 8], DType::BF16);
    let adaptive_fused_hidden = zeros_tensor(0, vec![2, 8], DType::BF16);
    let adaptive_fused_normalized = zeros_tensor(0, vec![2, 8], DType::BF16);

    let graph = crate::capture(&ctx, || {
        residual_add(
            &ctx,
            ResidualAddArgs {
                input: &input,
                bias: None,
                residual: &residual,
                gate: None,
                hidden: &separate_hidden,
                bias_order: BiasOrder::SingleRound,
            },
        )?;
        let mut plain = NormArgs::rms(&separate_hidden, &weight, &separate_normalized, 1e-6)
            .with_weight_offset();
        plain.numerics = NormNumerics::StablePlanning;
        norm::norm(&ctx, plain)?;
        fused_add_norm(
            &ctx,
            FusedAddNormArgs {
                input: &input,
                bias: None,
                residual: &residual,
                gate: None,
                hidden: &fused_hidden,
                normalized: Some(&fused_normalized),
                kind: NormKind::Rms,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: true,
                },
                quantized: None,
                numerics: NormNumerics::StablePlanning,
                bias_order: BiasOrder::SingleRound,
                eps: 1e-6,
            },
        )?;

        residual_add(
            &ctx,
            ResidualAddArgs {
                input: &projection,
                bias: None,
                residual: &residual,
                gate: Some(ResidualGate::UnitOffset(&gate)),
                hidden: &adaptive_hidden,
                bias_order: BiasOrder::SingleRound,
            },
        )?;
        norm::norm(
            &ctx,
            NormArgs {
                input: &adaptive_hidden,
                output: Some(&adaptive_normalized),
                kind: NormKind::Rms,
                affine: Affine::WeightedAdaptive {
                    weight: &weight,
                    scale: &scale,
                    shift: &shift,
                },
                quantized: None,
                numerics: NormNumerics::Flexible,
                eps: 1e-6,
            },
        )?;
        fused_add_norm(
            &ctx,
            FusedAddNormArgs {
                input: &projection,
                bias: None,
                residual: &residual,
                gate: Some(ResidualGate::UnitOffset(&gate)),
                hidden: &adaptive_fused_hidden,
                normalized: Some(&adaptive_fused_normalized),
                kind: NormKind::Rms,
                affine: Affine::WeightedAdaptive {
                    weight: &weight,
                    scale: &scale,
                    shift: &shift,
                },
                quantized: None,
                numerics: NormNumerics::Flexible,
                bias_order: BiasOrder::SingleRound,
                eps: 1e-6,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    assert_eq!(raw_bytes(&separate_hidden), raw_bytes(&fused_hidden));
    assert_eq!(
        raw_bytes(&separate_normalized),
        raw_bytes(&fused_normalized)
    );
    assert_eq!(
        raw_bytes(&adaptive_hidden),
        raw_bytes(&adaptive_fused_hidden)
    );
    assert_eq!(
        raw_bytes(&adaptive_normalized),
        raw_bytes(&adaptive_fused_normalized)
    );
}

#[test]
fn bf16_static_e4m3_norm_preserves_legacy_bits_and_replays_as_one_graph() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(
        0,
        vec![2, 8],
        &[
            1.0, -2.0, 3.0, -4.0, 0.5, -0.75, 1.25, -1.5, -1.0, 2.5, -3.5, 4.5, -0.25, 0.625,
            -1.125, 1.75,
        ],
    );
    let residual = tensor(
        0,
        vec![2, 8],
        &[
            0.5, 0.25, -0.5, 1.0, -1.5, 2.0, 0.75, -0.25, 1.25, -0.5, 0.875, -1.0, 0.375, -0.75,
            1.5, -2.0,
        ],
    );
    let projection_bias = tensor(
        0,
        vec![8],
        &[0.25, -0.5, 0.75, -1.0, 0.125, -0.25, 0.5, -0.75],
    );
    let weight = tensor(
        0,
        vec![8],
        &[1.0, 0.75, 1.25, 0.5, 1.5, 0.875, 1.125, 0.625],
    );
    let bias = tensor(
        0,
        vec![8],
        &[0.0, 0.25, -0.25, 0.5, -0.5, 0.125, -0.125, 0.375],
    );
    let eps = 1e-5;
    let scale = 0.125;

    let rms = zeros_tensor(0, vec![2, 8], DType::F8E4M3);
    let layer = zeros_tensor(0, vec![2, 8], DType::F8E4M3);
    let fused_hidden = zeros_tensor(0, vec![2, 8], DType::BF16);
    let fused_normalized = zeros_tensor(0, vec![2, 8], DType::F8E4M3);
    let graph = crate::capture(&ctx, || {
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: None,
                kind: NormKind::Rms,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: false,
                },
                quantized: Some(QuantOut::StaticE4m3 {
                    output: &rms,
                    scale,
                }),
                numerics: NormNumerics::Flexible,
                eps,
            },
        )?;
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: None,
                kind: NormKind::Layer,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: Some(&bias),
                    offset: false,
                },
                quantized: Some(QuantOut::StaticE4m3 {
                    output: &layer,
                    scale,
                }),
                numerics: NormNumerics::Flexible,
                eps,
            },
        )?;
        fused_add_norm(
            &ctx,
            FusedAddNormArgs {
                input: &input,
                bias: Some(&projection_bias),
                residual: &residual,
                gate: None,
                hidden: &fused_hidden,
                normalized: None,
                kind: NormKind::Layer,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: Some(&bias),
                    offset: false,
                },
                quantized: Some(QuantOut::StaticE4m3 {
                    output: &fused_normalized,
                    scale,
                }),
                numerics: NormNumerics::Flexible,
                bias_order: BiasOrder::SingleRound,
                eps,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    assert_eq!(
        raw_bytes(&rms),
        [71, 204, 86, 207, 68, 194, 75, 198, 198, 77, 215, 79, 186, 63, 201, 71]
    );
    assert_eq!(
        raw_bytes(&layer),
        [74, 196, 86, 197, 52, 176, 76, 30, 202, 79, 218, 83, 207, 60, 206, 76]
    );
    assert_eq!(
        raw_bytes(&fused_hidden),
        [
            224, 63, 16, 192, 80, 64, 128, 192, 96, 191, 128, 63, 32, 64, 32, 192, 0, 63, 192, 63,
            240, 191, 32, 64, 128, 62, 192, 190, 96, 63, 128, 191,
        ]
    );
    assert_eq!(
        raw_bytes(&fused_normalized),
        [76, 196, 84, 193, 207, 72, 81, 190, 58, 79, 217, 83, 201, 194, 68, 192]
    );
}

#[test]
fn adaptive_layer_norm_dual_output_preserves_legacy_bits_and_graph_replay() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(
        0,
        vec![2, 8],
        &[
            1.0, -2.0, 3.0, -4.0, 0.5, -0.75, 1.25, -1.5, -1.0, 2.5, -3.5, 4.5, -0.25, 0.625,
            -1.125, 1.75,
        ],
    );
    let modulation = tensor(
        0,
        vec![16],
        &[
            0.0, 0.125, -0.25, 0.5, -0.375, 0.25, 0.75, -0.5, 0.25, -0.5, 0.75, -1.0, 0.125, -0.25,
            0.5, -0.75,
        ],
    );
    let eps = 1e-5;
    let scale = 0.125;

    let plain = zeros_tensor(0, vec![2, 8], DType::BF16);
    let native = zeros_tensor(0, vec![2, 8], DType::BF16);
    let quantized = zeros_tensor(0, vec![2, 8], DType::F8E4M3);
    let graph = crate::capture(&ctx, || {
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: Some(&plain),
                kind: NormKind::Layer,
                affine: Affine::Adaptive { style: &modulation },
                quantized: None,
                numerics: NormNumerics::Flexible,
                eps,
            },
        )?;
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: Some(&native),
                kind: NormKind::Layer,
                affine: Affine::Adaptive { style: &modulation },
                quantized: Some(QuantOut::StaticE4m3 {
                    output: &quantized,
                    scale,
                }),
                numerics: NormNumerics::Flexible,
                eps,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    let legacy_native_oracle = [
        99, 63, 182, 191, 251, 63, 108, 192, 190, 62, 4, 191, 234, 63, 133, 191, 189, 190, 0, 63,
        6, 191, 208, 63, 119, 189, 24, 190, 46, 191, 239, 190,
    ];
    assert_eq!(raw_bytes(&plain), legacy_native_oracle);
    assert_eq!(raw_bytes(&native), legacy_native_oracle);
    assert_eq!(
        raw_bytes(&quantized),
        [78, 211, 88, 223, 68, 200, 87, 208, 196, 72, 200, 85, 175, 186, 203, 199]
    );
}

#[test]
fn rowwise_quantized_norm_matches_legacy_entries_and_replays_as_one_graph() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(
        0,
        vec![2, 8],
        &[
            1.0, -2.0, 3.0, -4.0, 0.5, -0.75, 1.25, -1.5, -1.0, 2.5, -3.5, 4.5, -0.25, 0.625,
            -1.125, 1.75,
        ],
    );
    let residual = tensor(
        0,
        vec![2, 8],
        &[
            0.5, 0.25, -0.5, 1.0, -1.5, 2.0, 0.75, -0.25, 1.25, -0.5, 0.875, -1.0, 0.375, -0.75,
            1.5, -2.0,
        ],
    );
    let projection_bias = tensor(
        0,
        vec![8],
        &[0.25, -0.5, 0.75, -1.0, 0.125, -0.25, 0.5, -0.75],
    );
    let weight = tensor(
        0,
        vec![8],
        &[1.0, 0.75, 1.25, 0.5, 1.5, 0.875, 1.125, 0.625],
    );
    let bias = tensor(
        0,
        vec![8],
        &[0.0, 0.25, -0.25, 0.5, -0.5, 0.125, -0.125, 0.375],
    );
    let modulation = tensor(
        0,
        vec![16],
        &[
            0.0, 0.125, -0.25, 0.5, -0.375, 0.25, 0.75, -0.5, 0.25, -0.5, 0.75, -1.0, 0.125, -0.25,
            0.5, -0.75,
        ],
    );
    let eps = 1e-5;

    let rms_values = zeros_tensor(0, vec![2, 12], DType::F8E4M3);
    let rms_scales = zeros_tensor(0, vec![2], DType::F32);
    let fused_hidden = zeros_tensor(0, vec![2, 8], DType::BF16);
    let fused_values = zeros_tensor(0, vec![2, 12], DType::F8E4M3);
    let fused_scales = zeros_tensor(0, vec![2], DType::F32);
    let adaptive_native = zeros_tensor(0, vec![2, 8], DType::BF16);
    let adaptive_values = zeros_tensor(0, vec![2, 8], DType::I8);
    let adaptive_scales = zeros_tensor(0, vec![2], DType::F32);
    let layer_native = zeros_tensor(0, vec![2, 8], DType::BF16);
    let layer_values = zeros_tensor(0, vec![2, 8], DType::I8);
    let layer_scales = zeros_tensor(0, vec![2], DType::F32);

    let graph = crate::capture(&ctx, || {
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: None,
                kind: NormKind::Rms,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: false,
                },
                quantized: Some(QuantOut::RowwiseE4m3 {
                    values: &rms_values,
                    scales: &rms_scales,
                }),
                numerics: NormNumerics::Flexible,
                eps,
            },
        )?;
        fused_add_norm(
            &ctx,
            FusedAddNormArgs {
                input: &input,
                bias: Some(&projection_bias),
                residual: &residual,
                gate: None,
                hidden: &fused_hidden,
                normalized: None,
                kind: NormKind::Rms,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: false,
                },
                quantized: Some(QuantOut::RowwiseE4m3 {
                    values: &fused_values,
                    scales: &fused_scales,
                }),
                numerics: NormNumerics::Flexible,
                bias_order: BiasOrder::SingleRound,
                eps,
            },
        )?;
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: Some(&adaptive_native),
                kind: NormKind::Layer,
                affine: Affine::Adaptive { style: &modulation },
                quantized: Some(QuantOut::RowwiseI8 {
                    values: &adaptive_values,
                    scales: &adaptive_scales,
                }),
                numerics: NormNumerics::Flexible,
                eps,
            },
        )?;
        norm::norm(
            &ctx,
            NormArgs {
                input: &input,
                output: Some(&layer_native),
                kind: NormKind::Layer,
                affine: Affine::Weight {
                    weight: &weight,
                    bias: Some(&bias),
                    offset: false,
                },
                quantized: Some(QuantOut::RowwiseI8 {
                    values: &layer_values,
                    scales: &layer_scales,
                }),
                numerics: NormNumerics::Flexible,
                eps,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    assert_eq!(
        raw_bytes(&rms_values),
        [
            111, 243, 126, 247, 107, 234, 114, 238, 0, 0, 0, 0, 237, 116, 254, 118, 226, 102, 240,
            110, 0, 0, 0, 0,
        ]
    );
    assert_eq!(
        raw_bytes(&rms_scales),
        [122, 215, 131, 59, 202, 161, 135, 59]
    );
    assert_eq!(
        raw_bytes(&fused_hidden),
        [
            224, 63, 16, 192, 80, 64, 128, 192, 96, 191, 128, 63, 32, 64, 32, 192, 0, 63, 192, 63,
            240, 191, 32, 64, 128, 62, 192, 190, 96, 63, 128, 191,
        ]
    );
    assert_eq!(
        raw_bytes(&fused_values),
        [
            116, 244, 126, 246, 241, 108, 122, 243, 0, 0, 0, 0, 108, 117, 254, 119, 105, 232, 116,
            239, 0, 0, 0, 0,
        ]
    );
    assert_eq!(
        raw_bytes(&fused_scales),
        [15, 62, 112, 59, 35, 132, 128, 59]
    );
    assert_eq!(
        raw_bytes(&adaptive_native),
        [
            99, 63, 182, 191, 251, 63, 108, 192, 190, 62, 4, 191, 234, 63, 133, 191, 189, 190, 0,
            63, 6, 191, 208, 63, 119, 189, 24, 190, 46, 191, 239, 190,
        ]
    );
    assert_eq!(
        raw_bytes(&adaptive_values),
        [31, 207, 68, 129, 13, 238, 63, 220, 227, 39, 215, 127, 251, 244, 203, 220]
    );
    assert_eq!(
        raw_bytes(&adaptive_scales),
        [183, 219, 237, 60, 71, 163, 81, 60]
    );
    assert_eq!(
        raw_bytes(&layer_native),
        [
            35, 63, 187, 190, 226, 63, 203, 190, 190, 61, 122, 189, 59, 63, 104, 60, 31, 191, 107,
            63, 24, 192, 176, 63, 114, 191, 72, 62, 98, 191, 59, 63,
        ]
    );
    assert_eq!(
        raw_bytes(&layer_values),
        [46, 230, 127, 227, 7, 252, 53, 1, 223, 49, 129, 74, 205, 10, 209, 39]
    );
    assert_eq!(
        raw_bytes(&layer_scales),
        [143, 199, 99, 60, 101, 50, 153, 60]
    );
}

#[test]
fn decode_rope_uses_tensor_bindings_and_head_major_multihead_cache() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let position_bytes = 1_u32.to_ne_bytes();
    let position_tensor = bytes_tensor(0, vec![1], DType::I32, &position_bytes);
    let position = crate::CudaBuffer::from_tensor(&position_tensor)
        .unwrap()
        .address();

    let input = f32_tensor(0, vec![1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let mut output = zeros_tensor(0, vec![1, 4], DType::F32);
    let graph = crate::capture(&ctx, || {
        decode_rotation(
            &ctx,
            DecodeRotationArgs {
                input: &input,
                output: &mut output,
                heads: 1,
                head_dim: 4,
                theta: 10_000.0,
                position: DecodeRotationPosition::OneDimensional(position),
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let rotated = f32_values(&output);
    let expected = [
        1.0 * 1.0_f32.cos() - 3.0 * 1.0_f32.sin(),
        2.0 * 0.01_f32.cos() - 4.0 * 0.01_f32.sin(),
        1.0 * 1.0_f32.sin() + 3.0 * 1.0_f32.cos(),
        2.0 * 0.01_f32.sin() + 4.0 * 0.01_f32.cos(),
    ];
    for (actual, expected) in rotated.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    let query = tensor(
        0,
        vec![1, 1, 2, 4],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    );
    let key = tensor(
        0,
        vec![1, 1, 2, 4],
        &[9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
    );
    let value = tensor(
        0,
        vec![1, 1, 2, 4],
        &[17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0],
    );
    let mut query_out = zeros_tensor(0, vec![1, 1, 2, 4], DType::BF16);
    let mut key_cache = zeros_tensor(0, vec![1, 2, 3, 4], DType::BF16);
    let mut value_cache = zeros_tensor(0, vec![1, 2, 3, 4], DType::BF16);
    let graph = crate::capture(&ctx, || {
        decode_rope(
            &ctx,
            DecodeRopeArgs::new(
                &query,
                &key,
                &value,
                &mut query_out,
                &mut key_cache,
                &mut value_cache,
                position,
                10_000.0,
            ),
        )
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        values(&value_cache),
        [
            0.0, 0.0, 0.0, 0.0, 17.0, 18.0, 19.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            21.0, 22.0, 23.0, 24.0, 0.0, 0.0, 0.0, 0.0,
        ]
    );
}

#[test]
fn decode_rope_skips_cache_write_past_capacity() {
    let ctx = CudaContext::new(0).unwrap();
    let position_bytes = 3_u32.to_ne_bytes();
    let position_tensor = bytes_tensor(0, vec![1], DType::I32, &position_bytes);
    let position = crate::CudaBuffer::from_tensor(&position_tensor)
        .unwrap()
        .address();
    let query = tensor(0, vec![1, 1, 2, 4], &[1.0; 8]);
    let key = tensor(0, vec![1, 1, 2, 4], &[2.0; 8]);
    let value = tensor(0, vec![1, 1, 2, 4], &[3.0; 8]);
    let mut query_out = zeros_tensor(0, vec![1, 1, 2, 4], DType::BF16);
    let mut key_cache = zeros_tensor(0, vec![1, 2, 3, 4], DType::BF16);
    let mut value_cache = zeros_tensor(0, vec![1, 2, 3, 4], DType::BF16);
    decode_rope(
        &ctx,
        DecodeRopeArgs::new(
            &query,
            &key,
            &value,
            &mut query_out,
            &mut key_cache,
            &mut value_cache,
            position,
            10_000.0,
        ),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert!(
        values(&key_cache).iter().all(|&value| value == 0.0),
        "K cache must stay empty when pos >= capacity"
    );
    assert!(
        values(&value_cache).iter().all(|&value| value == 0.0),
        "V cache must stay empty when pos >= capacity"
    );
}

#[test]
fn vision_position_fuses_interpolation_merge_order_ids_and_graph_replay() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    // A 2x2 learned table whose interpolation onto 4x4 is exactly
    // [2 * row + column, 16 + 2 * row + column].
    let table = tensor(0, vec![4, 2], &[0.0, 16.0, 3.0, 19.0, 6.0, 22.0, 9.0, 25.0]);
    let mut embeddings = zeros_tensor(0, vec![16, 2], DType::BF16);
    let mut position_ids = zeros_tensor(0, vec![16, 2], DType::I32);
    let enqueue = |embeddings: &mut apxinf_core::Tensor, position_ids: &mut apxinf_core::Tensor| {
        vision_position(
            &ctx,
            VisionPositionArgs {
                table: &table,
                embeddings,
                position_ids,
                height: 4,
                width: 4,
                merge_size: 2,
            },
        )
    };
    enqueue(&mut embeddings, &mut position_ids).unwrap();
    ctx.synchronize().unwrap();

    let expected_ids = vec![
        0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 0, 2, 1, 3, 0, 3, 1, 2, 2, 2, 3, 3, 2,
        3, 3,
    ];
    let expected_embeddings = expected_ids
        .chunks_exact(2)
        .flat_map(|position| {
            let value = (2 * position[0] + position[1]) as f32;
            [value, 16.0 + value]
        })
        .collect::<Vec<_>>();
    assert_eq!(i32_values(&position_ids), expected_ids);
    assert_eq!(values(&embeddings), expected_embeddings);

    let graph = crate::capture(&ctx, || enqueue(&mut embeddings, &mut position_ids)).unwrap();
    let embedding_buffer = crate::CudaBuffer::from_tensor(&embeddings).unwrap();
    let id_buffer = crate::CudaBuffer::from_tensor(&position_ids).unwrap();
    embedding_buffer
        .copy_from_host_on(&vec![0xff; embedding_buffer.len()], ctx.stream())
        .unwrap();
    id_buffer
        .copy_from_host_on(&vec![0xff; id_buffer.len()], ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(i32_values(&position_ids), expected_ids);
    assert_eq!(values(&embeddings), expected_embeddings);
}

#[test]
fn vision_position_rejects_non_square_tables() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let table = tensor(0, vec![3, 2], &[0.0; 6]);
    let mut embeddings = zeros_tensor(0, vec![4, 2], DType::BF16);
    let mut position_ids = zeros_tensor(0, vec![4, 2], DType::I32);
    let error = vision_position(
        &ctx,
        VisionPositionArgs {
            table: &table,
            embeddings: &mut embeddings,
            position_ids: &mut position_ids,
            height: 2,
            width: 2,
            merge_size: 2,
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("square table"), "{error}");
}

#[test]
fn pointwise_exact_gelu_runs_on_all_bf16_vector_paths() {
    let ctx = CudaContext::new(0).unwrap();
    for cols in [3, 2, 4] {
        let input = tensor(0, vec![1, cols], &vec![1.0; cols]);
        let bias = tensor(0, vec![cols], &vec![0.0; cols]);
        let mut output = tensor(0, vec![1, cols], &vec![0.0; cols]);
        let mut args = PointwiseArgs::new(PointwiseSemantic::BiasActivation, &input, &mut output);
        args.bias = Some(&bias);
        args.activation = PointwiseActivation::GeluExact;
        pointwise(&ctx, args).unwrap();
        ctx.synchronize().unwrap();
        for actual in values(&output) {
            assert!((actual - 0.83984375).abs() < 1e-6, "cols={cols}: {actual}");
        }
    }
}

#[test]
fn rowwise_swiglu_accepts_logical_bias_with_padded_projection() {
    let ctx = CudaContext::new(0).unwrap();
    let gate_up = tensor(0, vec![1, 12], &[1.0; 12]);
    // The GEMM projection is physically padded to 12 columns, but the
    // checkpoint bias describes only the logical gate/up pair (2 * 5).
    let bias = tensor(0, vec![10], &[0.0; 10]);
    let quantized =
        crate::ops::pointwise::swiglu_quantize_rows(&ctx, &gate_up, Some(&bias), 5, 8).unwrap();
    ctx.synchronize().unwrap();

    assert_eq!(quantized.values.shape().dims(), [1, 8]);
    assert!(f32_values(&quantized.scales)[0].is_finite());
    let output = raw_bytes(&quantized.values);
    assert!(output[..5].iter().any(|value| *value != 0));
    assert_eq!(&output[5..], &[0, 0, 0]);
}

#[test]
fn quantization_rotate_rowwise_i8_matches_exact_host_reference() {
    use apxinf_core::DType;

    // Independent of the kernel's radix-4 butterfly: build the 256x256 matrix by
    // repeated Kronecker products and multiply directly. Inputs are small
    // integers, so every product and partial sum is exact in FP32 and the
    // rotated values are exact multiples of 1/16 in either evaluation order.
    fn hadamard_unscaled() -> Vec<f32> {
        let h4: [[f32; 4]; 4] = [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ];
        let mut h = vec![vec![1.0f32]];
        for _ in 0..4 {
            let n = h.len();
            let mut next = vec![vec![0.0f32; n * 4]; n * 4];
            for (i, row) in h.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    for a in 0..4 {
                        for b in 0..4 {
                            next[i * 4 + a][j * 4 + b] = value * h4[a][b];
                        }
                    }
                }
            }
            h = next;
        }
        h.into_iter().flatten().collect()
    }

    let ctx = CudaContext::new(0).unwrap();
    let h = hadamard_unscaled();
    for (rows, cols) in [(1usize, 256usize), (5, 768), (7, 5376), (3, 14336)] {
        let source: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + i / cols * 11) % 31) as f32) - 15.0)
            .collect();
        let input = tensor(0, vec![rows, cols], &source);
        let mut values_out = zeros_tensor(0, vec![rows, cols], DType::I8);
        let mut scales_out = zeros_tensor(0, vec![rows], DType::F32);
        let mut args = QuantizationArgs::new(
            QuantizationSemantic::RotateRowwiseI8,
            &input,
            &mut values_out,
        );
        args.scales = Some(&mut scales_out);
        quantization(&ctx, args).unwrap();
        ctx.synchronize().unwrap();

        let mut q = vec![0u8; rows * cols];
        crate::CudaBuffer::from_tensor(&values_out)
            .unwrap()
            .copy_to_host(&mut q)
            .unwrap();
        let mut s = vec![0u8; rows * 4];
        crate::CudaBuffer::from_tensor(&scales_out)
            .unwrap()
            .copy_to_host(&mut s)
            .unwrap();
        for row in 0..rows {
            let mut rotated = vec![0.0f32; cols];
            for group in 0..cols / 256 {
                for j in 0..256 {
                    let mut acc = 0.0f32;
                    for i in 0..256 {
                        acc += source[row * cols + group * 256 + i] * h[i * 256 + j];
                    }
                    rotated[group * 256 + j] = acc / 16.0;
                }
            }
            let amax = rotated.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = (amax / 127.0).max(1.0e-12);
            let got = f32::from_ne_bytes(s[row * 4..row * 4 + 4].try_into().unwrap());
            assert_eq!(got, scale, "rows={rows} cols={cols} row={row} scale");
            for (col, value) in rotated.iter().enumerate() {
                let expected = (value / scale).round().clamp(-128.0, 127.0) as i8;
                assert_eq!(
                    q[row * cols + col] as i8,
                    expected,
                    "rows={rows} cols={cols} row={row} col={col}"
                );
            }
        }
    }
}

#[test]
fn quantization_rotate_rowwise_i8_rejects_unaligned_width() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = zeros_tensor(0, vec![2, 255], DType::BF16);
    let mut values_out = zeros_tensor(0, vec![2, 255], DType::I8);
    let mut scales_out = zeros_tensor(0, vec![2], DType::F32);
    let mut args = QuantizationArgs::new(
        QuantizationSemantic::RotateRowwiseI8,
        &input,
        &mut values_out,
    );
    args.scales = Some(&mut scales_out);
    let error = quantization(&ctx, args).unwrap_err();
    assert!(error.to_string().contains("multiple of 256"), "{error}");
}

#[test]
fn quantization_rejects_packed_fp4_input() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = zeros_tensor(0, vec![1, 16], DType::E2M1Pair);
    for (semantic, dtype) in [
        (QuantizationSemantic::FixedScaleE4m3, DType::F8E4M3),
        (QuantizationSemantic::RowwiseE4m3, DType::F8E4M3),
        (QuantizationSemantic::CastF16ToBf16, DType::BF16),
        (QuantizationSemantic::CastBf16ToF32, DType::F32),
        (QuantizationSemantic::CastF32ToBf16, DType::BF16),
        (QuantizationSemantic::SliceColumnsBf16, DType::BF16),
        (QuantizationSemantic::RowwiseI8, DType::I8),
        (QuantizationSemantic::RotateRowwiseI8, DType::I8),
    ] {
        let mut output = zeros_tensor(0, vec![1, 16], dtype);
        let error =
            quantization(&ctx, QuantizationArgs::new(semantic, &input, &mut output)).unwrap_err();
        assert!(
            error.to_string().contains("requires F16 or BF16")
                || error.to_string().contains("dtype disagrees"),
            "{semantic:?}: {error}"
        );
    }
}

#[test]
fn quantization_casts_bf16_to_f32_exactly() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let source = [1.0, -2.5, 0.125, 65_536.0];
    let input = tensor(0, vec![1, source.len()], &source);
    let mut output = zeros_tensor(0, vec![1, source.len()], DType::F32);
    quantization(
        &ctx,
        QuantizationArgs::new(QuantizationSemantic::CastBf16ToF32, &input, &mut output),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let buffer = crate::CudaBuffer::from_tensor(&output).unwrap();
    let mut bytes = vec![0u8; source.len() * 4];
    buffer.copy_to_host(&mut bytes).unwrap();
    let actual = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(actual, source);
}

#[test]
fn quantization_casts_f32_to_bf16_with_rounding() {
    use apxinf_core::{DType, Shape};

    let ctx = CudaContext::new(0).unwrap();
    let source = [1.0f32, -2.5, 0.1, 65_536.0];
    let bytes = unsafe {
        std::slice::from_raw_parts(source.as_ptr().cast::<u8>(), std::mem::size_of_val(&source))
    };
    let buffer = crate::CudaBuffer::alloc(bytes.len(), 0).unwrap();
    buffer.copy_from_host_on(bytes, ctx.stream()).unwrap();
    let input = buffer
        .as_tensor(Shape::new(vec![1, source.len()]), DType::F32)
        .unwrap();
    let mut output = zeros_tensor(0, vec![1, source.len()], DType::BF16);
    quantization(
        &ctx,
        QuantizationArgs::new(QuantizationSemantic::CastF32ToBf16, &input, &mut output),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let expected = source
        .iter()
        .map(|value| bf16::from_f32(*value).to_f32())
        .collect::<Vec<_>>();
    assert_eq!(values(&output), expected);
}

#[test]
fn silu_mul_rowwise_i8_dispatch_matches_legacy_and_replays_in_graph() {
    use crate::ffi::abi::quantization as abi;
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (rows, cols) = if ctx.caps().sm == 87 {
        (156, 6144)
    } else {
        (5, 64)
    };
    let count = rows * cols;
    let gate_values = (0..count)
        .map(|index| ((index as f32) * 0.0031).sin() * 2.0)
        .collect::<Vec<_>>();
    let up_values = (0..count)
        .map(|index| ((index as f32) * 0.0023).cos() * 1.5)
        .collect::<Vec<_>>();
    let gate = tensor(0, vec![rows, cols], &gate_values);
    let up = tensor(0, vec![rows, cols], &up_values);
    let legacy_values = zeros_tensor(0, vec![rows, cols], DType::I8);
    let legacy_scales = zeros_tensor(0, vec![rows], DType::F32);
    let gate_buffer = crate::CudaBuffer::from_tensor(&gate).unwrap();
    let up_buffer = crate::CudaBuffer::from_tensor(&up).unwrap();
    let legacy_values_buffer = crate::CudaBuffer::from_tensor(&legacy_values).unwrap();
    let legacy_scales_buffer = crate::CudaBuffer::from_tensor(&legacy_scales).unwrap();
    unsafe {
        let status = if ctx.caps().sm == 87 {
            abi::apxinf_quantization_silu_mul_quantize_rows_bf16_int8_packed4(
                gate_buffer.ptr(),
                up_buffer.ptr(),
                legacy_values_buffer.ptr(),
                legacy_scales_buffer.ptr(),
                rows as i32,
                cols as i32,
                ctx.stream().handle(),
            )
        } else {
            abi::apxinf_quantization_silu_mul_quantize_rows_bf16_int8(
                gate_buffer.ptr(),
                up_buffer.ptr(),
                legacy_values_buffer.ptr(),
                legacy_scales_buffer.ptr(),
                rows as i32,
                cols as i32,
                ctx.stream().handle(),
            )
        };
        crate::ffi::raw::cuda_runtime::check_cuda(status).unwrap();
    }

    let mut output = zeros_tensor(0, vec![rows, cols], DType::I8);
    let mut scales = zeros_tensor(0, vec![rows], DType::F32);
    let graph = crate::capture(&ctx, || {
        let mut args =
            QuantizationArgs::new(QuantizationSemantic::SiluMulRowwiseI8, &gate, &mut output);
        args.secondary = Some(&up);
        args.scales = Some(&mut scales);
        quantization(&ctx, args)
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    assert_eq!(raw_bytes(&output), raw_bytes(&legacy_values));
    assert_eq!(raw_bytes(&scales), raw_bytes(&legacy_scales));
}

#[test]
fn gdn_gated_norm_infers_sequence_dtype_and_optionally_quantizes_in_graph() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (tokens, heads, head_dim) = (2, 2, 128);
    let dims = vec![tokens, heads, head_dim];
    let elements = tokens * heads * head_dim;
    let input_values = (0..elements)
        .map(|index| ((index as f32) * 0.017).sin())
        .collect::<Vec<_>>();
    let gate_values = (0..elements)
        .map(|index| ((index as f32) * 0.013).cos())
        .collect::<Vec<_>>();
    let weight_values = (0..head_dim)
        .map(|index| 0.75 + index as f32 / head_dim as f32)
        .collect::<Vec<_>>();
    let input = f16_tensor(0, dims.clone(), &input_values);
    let gate = tensor(0, dims.clone(), &gate_values);
    let weight = tensor(0, vec![head_dim], &weight_values);
    let reference = zeros_tensor(0, dims.clone(), DType::BF16);
    gdn_gated_norm(
        &ctx,
        GdnGatedNormArgs {
            input: &input,
            gate: GdnGate::Dense(&gate),
            weight: &weight,
            output: &reference,
            quantized: None,
            epsilon: 1e-6,
        },
    )
    .unwrap();

    let output = zeros_tensor(0, dims.clone(), DType::BF16);
    let quantized = zeros_tensor(0, dims, DType::F8E4M3);
    let graph = crate::capture(&ctx, || {
        gdn_gated_norm(
            &ctx,
            GdnGatedNormArgs {
                input: &input,
                gate: GdnGate::Dense(&gate),
                weight: &weight,
                output: &output,
                quantized: Some(GdnQuantizedOutput {
                    tensor: &quantized,
                    input_scale: 0.125,
                }),
                epsilon: 1e-6,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    assert_eq!(values(&output), values(&reference));
    let quantized_buffer = crate::CudaBuffer::from_tensor(&quantized).unwrap();
    let mut bytes = vec![0_u8; quantized_buffer.len()];
    quantized_buffer.copy_to_host(&mut bytes).unwrap();
    assert!(bytes.iter().any(|byte| *byte != 0));
}

#[test]
fn gdn_gated_norm_expresses_strided_gate_layout_in_one_entry() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (tokens, heads, head_dim) = (2, 2, 8);
    let rows = tokens * heads;
    let input_values = (0..rows * head_dim)
        .map(|index| ((index as f32) * 0.17).sin())
        .collect::<Vec<_>>();
    let dense_gate_values = (0..rows * head_dim)
        .map(|index| ((index as f32) * 0.11).cos())
        .collect::<Vec<_>>();
    let weight_values = (0..head_dim)
        .map(|index| 0.75 + index as f32 / head_dim as f32)
        .collect::<Vec<_>>();
    let mut strided_gate_values = vec![0.0; tokens * heads * head_dim * 2];
    for token in 0..tokens {
        let source = token * heads * head_dim;
        let destination = token * heads * head_dim * 2 + heads * head_dim;
        strided_gate_values[destination..destination + heads * head_dim]
            .copy_from_slice(&dense_gate_values[source..source + heads * head_dim]);
    }

    let input = tensor(0, vec![rows, head_dim], &input_values);
    let dense_gate = tensor(0, vec![rows, head_dim], &dense_gate_values);
    let strided_gate = tensor(0, vec![tokens, heads * head_dim * 2], &strided_gate_values);
    let weight = tensor(0, vec![head_dim], &weight_values);
    let dense = zeros_tensor(0, vec![rows, head_dim], DType::BF16);
    let strided = zeros_tensor(0, vec![rows, head_dim], DType::BF16);

    gdn_gated_norm(
        &ctx,
        GdnGatedNormArgs {
            input: &input,
            gate: GdnGate::Dense(&dense_gate),
            weight: &weight,
            output: &dense,
            quantized: None,
            epsilon: 1e-6,
        },
    )
    .unwrap();
    let graph = crate::capture(&ctx, || {
        gdn_gated_norm(
            &ctx,
            GdnGatedNormArgs {
                input: &input,
                gate: GdnGate::Strided {
                    tensor: &strided_gate,
                    column_offset: heads * head_dim,
                    heads,
                },
                weight: &weight,
                output: &strided,
                quantized: None,
                epsilon: 1e-6,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    for (dense, strided) in values(&dense).iter().zip(values(&strided)) {
        assert!((dense - strided).abs() <= 0.016, "{dense} != {strided}");
    }
}

fn u32_buffer(device: usize, values: &[u32]) -> crate::CudaBuffer {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let buffer = crate::CudaBuffer::alloc(bytes.len(), device).unwrap();
    crate::transfers::copy_host_to_device(device, &bytes, buffer.ptr() as usize).unwrap();
    buffer
}

#[test]
fn standalone_rope_semantics_share_the_family_dispatch_and_replay() {
    let ctx = CudaContext::new(0).unwrap();
    let input_values = [0.25, -0.5, 0.75, -1.0, 0.125, 0.375, -0.625, 0.875];
    let input = tensor(0, vec![2, 1, 4], &input_values);

    let eager = rope_apply_batched(&ctx, &input, 1, 4, 10_000.0, 0).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(&raw_bytes(&eager)[..8], &raw_bytes(&input)[..8]);

    let mrope =
        rope_apply_mrope(&ctx, &input, 1, 4, 10_000.0, [0, 1, 1], &[0, 0, 0, 0, 0, 0]).unwrap();
    let vision = rope_apply_vision_2d(&ctx, &input, 1, 4, 10_000.0, &[0, 0, 0, 0]).unwrap();
    let f16_input = f16_tensor(0, vec![1, 1, 4], &[0.25, -0.5, 0.75, -1.0]);
    let f16_output = rope::apply_half_split(&ctx, &f16_input, 1, 4, 10_000.0, 0).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw_bytes(&mrope), raw_bytes(&input));
    assert_eq!(raw_bytes(&vision), raw_bytes(&input));
    assert_eq!(raw_bytes(&f16_output), raw_bytes(&f16_input));

    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    prepare_with_session(&session, || {
        rope_apply_batched(&ctx, &input, 1, 4, 10_000.0, 0).map(|_| ())
    })
    .unwrap();
    let mut captured = None;
    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            captured = Some(rope_apply_batched(&ctx, &input, 1, 4, 10_000.0, 0)?);
            Ok(())
        })
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw_bytes(captured.as_ref().unwrap()), raw_bytes(&eager));
}

#[test]
fn fractional_mrope_rejects_conflicts_and_allows_safe_views() {
    let ctx = CudaContext::new(0).unwrap();
    let shape = Shape::new(vec![2, 1, 4]);
    let output_bytes = 16;
    let position_bytes = 24;
    let shared = crate::CudaBuffer::alloc_zeros_async(
        position_bytes + output_bytes,
        ctx.device_id(),
        ctx.stream(),
    )
    .unwrap();
    let view = |offset| {
        shared
            .view(offset, output_bytes)
            .unwrap()
            .as_tensor(shape.clone(), DType::BF16)
            .unwrap()
    };
    let input_values = [0.25, -0.5, 0.75, -1.0, 0.125, 0.375, -0.625, 0.875];
    let input = tensor(0, vec![2, 1, 4], &input_values);
    let separate_positions =
        crate::CudaBuffer::alloc_zeros_async(position_bytes, ctx.device_id(), ctx.stream())
            .unwrap();
    let run = |input: &_, output: &_, positions: &_| {
        rope_apply_fractional_mrope_into(&ctx, input, output, 1, 4, 10_000.0, [0, 1, 1], positions)
    };
    let graph = crate::capture(&ctx, || {
        let rejected = [
            run(&view(0), &view(2), &separate_positions),
            run(&input, &view(position_bytes - 4), &shared),
        ]
        .map(|result| {
            result.is_err_and(|err| {
                err.to_string()
                    .contains("partial input/output or positions/output overlap")
            })
        });
        assert_eq!(rejected, [true, true]);
        // Only the first 24 bytes of `shared` are read as positions.
        run(&input, &view(position_bytes), &shared)
    })
    .unwrap();
    graph.replay().unwrap();
    let in_place = tensor(0, vec![2, 1, 4], &input_values);
    run(&in_place, &in_place, &separate_positions).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw_bytes(&view(position_bytes)), raw_bytes(&input));
    assert_eq!(raw_bytes(&in_place), raw_bytes(&input));
}

#[test]
fn fractional_mrope_graph_retains_all_bindings_after_caller_drops_them() {
    use crate::CudaBuffer;
    use std::sync::Arc;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(
        0,
        vec![2, 1, 4],
        &[0.25, -0.5, 0.75, -1.0, 0.125, 0.375, -0.625, 0.875],
    );
    let output = zeros_tensor(0, vec![2, 1, 4], DType::BF16);
    let position_values = [0.5_f32, 1.25, -0.75, 1.5, -0.25, 0.75];
    let positions = CudaBuffer::from_tensor(&f32_tensor(0, vec![2, 3], &position_values)).unwrap();
    let expected =
        rope_apply_fractional_mrope(&ctx, &input, 1, 4, 10_000.0, [0, 1, 1], &position_values)
            .unwrap();
    ctx.synchronize().unwrap();
    let input_storage = CudaBuffer::from_tensor(&input).unwrap();
    let output_storage = CudaBuffer::from_tensor(&output).unwrap();
    let owners = [&input_storage, &output_storage, &positions]
        .map(|buffer| Arc::downgrade(buffer.allocation_owner()));
    let readback = CudaBuffer::alloc(output_storage.len(), 0).unwrap();
    let graph = crate::capture(&ctx, || {
        rope_apply_fractional_mrope_into(
            &ctx,
            &input,
            &output,
            1,
            4,
            10_000.0,
            [0, 1, 1],
            &positions,
        )?;
        readback
            .copy_from_device_async(&output_storage, output_storage.len(), ctx.stream())
            .map_err(apxinf_core::Error::Cuda)
    })
    .unwrap();
    drop((input, output, positions, input_storage, output_storage));
    assert!(owners.iter().all(|owner| owner.upgrade().is_some()));
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let mut actual = vec![0; readback.len()];
    readback.copy_to_host(&mut actual).unwrap();
    assert_eq!(actual, raw_bytes(&expected));
    drop(graph);
    assert!(owners.iter().all(|owner| owner.upgrade().is_none()));
}

#[test]
fn fractional_mrope_graph_preserves_session_arena_reuse() {
    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(
        0,
        vec![2, 1, 4],
        &[0.25, -0.5, 0.75, -1.0, 0.125, 0.375, -0.625, 0.875],
    );
    let positions =
        crate::CudaBuffer::alloc_zeros_async(24, ctx.device_id(), ctx.stream()).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    let phase = crate::PreparedPhase::prepare_and_capture(&ctx, session, || {
        let shape = input.shape().clone();
        let scratch = ctx.allocate_output(shape.clone(), DType::BF16)?;
        let address = crate::CudaBuffer::from_tensor(&scratch).unwrap().ptr();
        rope_apply_fractional_mrope_into(
            &ctx,
            &input,
            &scratch,
            1,
            4,
            10_000.0,
            [0, 1, 1],
            &positions,
        )?;
        drop(scratch);
        let next = ctx.allocate_output(shape, DType::BF16)?;
        assert_eq!(
            crate::CudaBuffer::from_tensor(&next).unwrap().ptr(),
            address
        );
        Ok(())
    })
    .unwrap();
    phase.replay().unwrap();
    ctx.synchronize().unwrap();
}

#[test]
fn rope_half_split_f16_matches_fp32_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let input_values = [0.25, -0.5, 0.75, -1.0, 0.125, 0.375, -0.625, 0.875];
    let input = f16_tensor(0, vec![2, 1, 4], &input_values);
    let output = rope::apply_half_split(&ctx, &input, 1, 4, 10_000.0, 3).unwrap();
    ctx.synchronize().unwrap();

    let mut expected = Vec::with_capacity(input_values.len());
    for (token, values) in input_values.chunks_exact(4).enumerate() {
        let position = (token + 3) as f32;
        let mut rotated = [0.0; 4];
        for index in 0..2 {
            let angle = position / 10_000.0_f32.powf((2 * index) as f32 / 4.0);
            let (sin, cos) = angle.sin_cos();
            rotated[index] = values[index] * cos - values[index + 2] * sin;
            rotated[index + 2] = values[index] * sin + values[index + 2] * cos;
        }
        expected.extend(rotated);
    }

    for (actual, expected) in f16_values(&output).iter().zip(expected) {
        assert!((actual - expected).abs() <= 2e-3, "{actual} != {expected}");
    }
}

#[test]
fn gather_replace_rows_preserves_unmapped_rows() {
    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(0, vec![3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let replacement = tensor(0, vec![1, 2], &[7.0, 8.0]);
    let row_map = u32_buffer(0, &[u32::MAX, 0, u32::MAX]);
    let mut output = zeros_tensor(0, vec![3, 2], apxinf_core::DType::BF16);
    let mut args = GatherArgs::new(GatherSemantic::ReplaceRows, &input, &mut output);
    args.replacement = Some(&replacement);
    args.row_map = Some(&row_map);
    gather(&ctx, args).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&output), vec![1.0, 2.0, 7.0, 8.0, 5.0, 6.0]);
}

#[test]
fn multimodal_rope_rejects_unimplemented_section_layouts() {
    let ctx = CudaContext::new(0).unwrap();
    let mut data = zeros_tensor(0, vec![1, 1, 256], apxinf_core::DType::BF16);
    let positions = zeros_tensor(0, vec![1, 3], apxinf_core::DType::I32);
    let error = multimodal_rope(
        &ctx,
        MultimodalRopeArgs {
            data: &mut data,
            positions: &positions,
            rotary_dim: 64,
            sections: [10, 11, 11],
            theta: 1_000_000.0,
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("validated d3-mini"), "{error}");
}

#[test]
fn vision_rope_position_and_table_bindings_share_one_graph_safe_family_entry() {
    let ctx = CudaContext::new(0).unwrap();
    let (tokens, heads, head_dim) = (2, 2, 4);
    let width = 3 * heads * head_dim;
    let qkv_values = (0..tokens * width)
        .map(|index| ((index % 17) as f32 - 8.0) / 8.0)
        .collect::<Vec<_>>();
    let bias_values = (0..width)
        .map(|index| ((index % 7) as f32 - 3.0) / 32.0)
        .collect::<Vec<_>>();
    let qkv = tensor(0, vec![tokens, width], &qkv_values);
    let bias = tensor(0, vec![width], &bias_values);
    let positions = u32_buffer(0, &[1, 3, 2, 4]);
    let theta = 10_000.0;
    let table =
        rope::prepare_vision_2d_rotation_table(&ctx, tokens, head_dim, theta, &positions).unwrap();

    let output_shape = Shape::new(vec![tokens, heads, head_dim]);
    let mut direct_q = ctx
        .allocate_output(output_shape.clone(), DType::BF16)
        .unwrap();
    let mut direct_k = ctx
        .allocate_output(output_shape.clone(), DType::BF16)
        .unwrap();
    let mut direct_v = ctx
        .allocate_output(output_shape.clone(), DType::BF16)
        .unwrap();
    rope::split_qkv_vision(
        &ctx,
        rope::VisionQkvRopeArgs {
            qkv: &qkv,
            bias: &bias,
            q: &mut direct_q,
            k: &mut direct_k,
            v: &mut direct_v,
            heads,
            head_dim,
            rotation: rope::VisionRotation::Positions {
                ids: &positions,
                theta,
            },
        },
    )
    .unwrap();
    let mut table_q = ctx
        .allocate_output(output_shape.clone(), DType::BF16)
        .unwrap();
    let mut table_k = ctx
        .allocate_output(output_shape.clone(), DType::BF16)
        .unwrap();
    let mut table_v = ctx
        .allocate_output(output_shape.clone(), DType::BF16)
        .unwrap();
    rope::split_qkv_vision(
        &ctx,
        rope::VisionQkvRopeArgs {
            qkv: &qkv,
            bias: &bias,
            q: &mut table_q,
            k: &mut table_k,
            v: &mut table_v,
            heads,
            head_dim,
            rotation: rope::VisionRotation::Table(&table),
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw_bytes(&direct_q), raw_bytes(&table_q));
    assert_eq!(raw_bytes(&direct_k), raw_bytes(&table_k));
    assert_eq!(raw_bytes(&direct_v), raw_bytes(&table_v));

    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    prepare_with_session(&session, || {
        let mut query = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
        let mut key = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
        let mut value = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
        rope::split_qkv_vision(
            &ctx,
            rope::VisionQkvRopeArgs {
                qkv: &qkv,
                bias: &bias,
                q: &mut query,
                k: &mut key,
                v: &mut value,
                heads,
                head_dim,
                rotation: rope::VisionRotation::Table(&table),
            },
        )
    })
    .unwrap();
    let mut captured_output = None;
    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut query = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
            let mut key = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
            let mut value = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
            rope::split_qkv_vision(
                &ctx,
                rope::VisionQkvRopeArgs {
                    qkv: &qkv,
                    bias: &bias,
                    q: &mut query,
                    k: &mut key,
                    v: &mut value,
                    heads,
                    head_dim,
                    rotation: rope::VisionRotation::Table(&table),
                },
            )?;
            captured_output = Some((query, key, value));
            Ok(())
        })
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let (captured_q, captured_k, captured_v) = captured_output.unwrap();
    assert_eq!(raw_bytes(&direct_q), raw_bytes(&captured_q));
    assert_eq!(raw_bytes(&direct_k), raw_bytes(&captured_k));
    assert_eq!(raw_bytes(&direct_v), raw_bytes(&captured_v));
}

#[test]
fn rounded_axial_rope_preserves_legacy_rounding_and_graph_replay() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (tokens, heads, head_dim) = (2, 1, 4);
    let width = 3 * heads * head_dim;
    let qkv_values = (0..tokens * width)
        .map(|index| ((index % 13) as f32 - 6.0) / 7.0)
        .collect::<Vec<_>>();
    let bias_values = (0..width)
        .map(|index| ((index % 5) as f32 - 2.0) / 31.0)
        .collect::<Vec<_>>();
    let qkv = tensor(0, vec![tokens, width], &qkv_values);
    let bias = tensor(0, vec![width], &bias_values);
    let position_values = [1_i32, 3, 2, 4];
    let position_bytes = position_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let positions = bytes_tensor(0, vec![tokens, 2], DType::I32, &position_bytes);

    let mut eager_q = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    let mut eager_k = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    let mut eager_v = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    split_qkv_axial_rope(
        &ctx,
        AxialRopeArgs {
            qkv: &qkv,
            bias: Some(&bias),
            positions: &positions,
            query: &mut eager_q,
            key: &mut eager_k,
            value: &mut eager_v,
            theta: 10_000.0,
            numerics: AxialRopeNumerics::RoundedInput,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();

    // V is not rotated. This checks the legacy BF16 add-and-round point
    // independently from graph determinism below.
    let projection = heads * head_dim;
    let expected_v = (0..tokens)
        .flat_map(|token| {
            let qkv_values = &qkv_values;
            let bias_values = &bias_values;
            (0..projection).map(move |col| {
                let input =
                    bf16::from_f32(qkv_values[token * width + 2 * projection + col]).to_f32();
                let bias = bf16::from_f32(bias_values[2 * projection + col]).to_f32();
                bf16::from_f32(input + bias).to_f32()
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(values(&eager_v), expected_v);

    let mut captured_q = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    let mut captured_k = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    let mut captured_v = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    let graph = crate::capture(&ctx, || {
        split_qkv_axial_rope(
            &ctx,
            AxialRopeArgs {
                qkv: &qkv,
                bias: Some(&bias),
                positions: &positions,
                query: &mut captured_q,
                key: &mut captured_k,
                value: &mut captured_v,
                theta: 10_000.0,
                numerics: AxialRopeNumerics::RoundedInput,
            },
        )
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw_bytes(&eager_q), raw_bytes(&captured_q));
    assert_eq!(raw_bytes(&eager_k), raw_bytes(&captured_k));
    assert_eq!(raw_bytes(&eager_v), raw_bytes(&captured_v));
}

#[test]
fn mrope_cache_split_honors_offset_and_replays_bit_identically() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (tokens, q_heads, kv_heads, head_dim, capacity) = (2, 2, 1, 4, 4);
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let width = q_width + 2 * kv_width;
    let qkv_values = (0..tokens * width)
        .map(|index| ((index % 19) as f32 - 9.0) / 9.0)
        .collect::<Vec<_>>();
    let bias_values = (0..width)
        .map(|index| ((index % 7) as f32 - 3.0) / 37.0)
        .collect::<Vec<_>>();
    let qkv = tensor(0, vec![tokens, width], &qkv_values);
    let bias = tensor(0, vec![width], &bias_values);
    let position_values = [1_i32, 3, 5, 2, 4, 6];
    let position_bytes = position_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let positions = bytes_tensor(0, vec![tokens, 3], DType::I32, &position_bytes);
    let cache_values = vec![-7.0; capacity * kv_width];

    let run = |query: &mut apxinf_core::Tensor,
               key_cache: &mut apxinf_core::Tensor,
               value_cache: &mut apxinf_core::Tensor| {
        split_qkv_mrope_cache(
            &ctx,
            MropeCacheArgs {
                qkv: &qkv,
                bias: Some(&bias),
                positions: &positions,
                query,
                key_cache,
                value_cache,
                theta: 10_000.0,
                sections: [1, 1, 0],
                cache_offset: 1,
            },
        )
    };

    let mut eager_q = zeros_tensor(0, vec![tokens, q_heads, head_dim], DType::BF16);
    let mut eager_k = tensor(0, vec![capacity, kv_heads, head_dim], &cache_values);
    let mut eager_v = tensor(0, vec![capacity, kv_heads, head_dim], &cache_values);
    run(&mut eager_q, &mut eager_k, &mut eager_v).unwrap();
    ctx.synchronize().unwrap();

    let key_values = values(&eager_k);
    let value_values = values(&eager_v);
    assert_eq!(&key_values[..kv_width], &cache_values[..kv_width]);
    assert_eq!(&key_values[3 * kv_width..], &cache_values[3 * kv_width..]);
    assert_eq!(&value_values[..kv_width], &cache_values[..kv_width]);
    assert_eq!(&value_values[3 * kv_width..], &cache_values[3 * kv_width..]);
    let expected_v = (0..tokens)
        .flat_map(|token| {
            let qkv_values = &qkv_values;
            let bias_values = &bias_values;
            (0..kv_width).map(move |col| {
                let input =
                    bf16::from_f32(qkv_values[token * width + q_width + kv_width + col]).to_f32();
                let bias = bf16::from_f32(bias_values[q_width + kv_width + col]).to_f32();
                bf16::from_f32(input + bias).to_f32()
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(&value_values[kv_width..3 * kv_width], expected_v);

    let mut captured_q = zeros_tensor(0, vec![tokens, q_heads, head_dim], DType::BF16);
    let mut captured_k = tensor(0, vec![capacity, kv_heads, head_dim], &cache_values);
    let mut captured_v = tensor(0, vec![capacity, kv_heads, head_dim], &cache_values);
    let graph = crate::capture(&ctx, || {
        run(&mut captured_q, &mut captured_k, &mut captured_v)
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw_bytes(&eager_q), raw_bytes(&captured_q));
    assert_eq!(raw_bytes(&eager_k), raw_bytes(&captured_k));
    assert_eq!(raw_bytes(&eager_v), raw_bytes(&captured_v));
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention_reference(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    batch: usize,
    query_tokens: usize,
    key_tokens: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let mut output = vec![0.0; batch * query_tokens * query_heads * head_dim];
    for batch_index in 0..batch {
        for query_token in 0..query_tokens {
            for query_head in 0..query_heads {
                let kv_head = query_head / (query_heads / kv_heads);
                let valid_keys = if causal {
                    (query_token + key_tokens - query_tokens + 1).min(key_tokens)
                } else {
                    key_tokens
                };
                let mut scores = Vec::with_capacity(valid_keys);
                for key_token in 0..valid_keys {
                    let mut score = 0.0;
                    for dimension in 0..head_dim {
                        let q = (((batch_index * query_tokens + query_token) * query_heads
                            + query_head)
                            * head_dim)
                            + dimension;
                        let k = (((batch_index * key_tokens + key_token) * kv_heads + kv_head)
                            * head_dim)
                            + dimension;
                        score += query[q] * key[k];
                    }
                    scores.push(score * scale);
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator: f32 = scores.iter().map(|score| (score - maximum).exp()).sum();
                for dimension in 0..head_dim {
                    let result = scores
                        .iter()
                        .enumerate()
                        .map(|(key_token, score)| {
                            let v = (((batch_index * key_tokens + key_token) * kv_heads + kv_head)
                                * head_dim)
                                + dimension;
                            ((*score - maximum).exp() / denominator) * value[v]
                        })
                        .sum();
                    let output_index = (((batch_index * query_tokens + query_token) * query_heads
                        + query_head)
                        * head_dim)
                        + dimension;
                    output[output_index] = result;
                }
            }
        }
    }
    output
}

#[allow(clippy::too_many_arguments)]
pub(super) fn kv_cache_attention_reference(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    batch: usize,
    query_tokens: usize,
    valid_key_tokens: usize,
    key_capacity: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    query_start: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let mut output = vec![0.0; batch * query_tokens * query_heads * head_dim];
    for batch_index in 0..batch {
        for query_token in 0..query_tokens {
            for query_head in 0..query_heads {
                let kv_head = query_head / (query_heads / kv_heads);
                let keys = if causal {
                    (query_start + query_token + 1).min(valid_key_tokens)
                } else {
                    valid_key_tokens
                };
                let mut scores = Vec::with_capacity(keys);
                for key_token in 0..keys {
                    let mut score = 0.0;
                    for dimension in 0..head_dim {
                        let q = (((batch_index * query_tokens + query_token) * query_heads
                            + query_head)
                            * head_dim)
                            + dimension;
                        let k = (((batch_index * key_capacity + key_token) * kv_heads + kv_head)
                            * head_dim)
                            + dimension;
                        score += query[q] * key[k];
                    }
                    scores.push(score * scale);
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator: f32 = scores.iter().map(|score| (score - maximum).exp()).sum();
                for dimension in 0..head_dim {
                    let result = scores
                        .iter()
                        .enumerate()
                        .map(|(key_token, score)| {
                            let v = (((batch_index * key_capacity + key_token) * kv_heads
                                + kv_head)
                                * head_dim)
                                + dimension;
                            ((*score - maximum).exp() / denominator) * value[v]
                        })
                        .sum();
                    let output_index = (((batch_index * query_tokens + query_token) * query_heads
                        + query_head)
                        * head_dim)
                        + dimension;
                    output[output_index] = result;
                }
            }
        }
    }
    output
}

#[test]
fn gemm_has_its_own_semantic_api() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.online_tune = false;
    gemm(&ctx, args).unwrap();
    assert!(values(&out).iter().all(|&value| value == 3.0));
}

#[test]
fn gemm_geglu_is_a_separate_semantic_domain() {
    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (3, 5, 1024);
    let a_values = vec![0.25; m * k];
    let b_values: Vec<_> = (0..k * n).map(|i| ((i % 11) as f32 - 5.0) / 16.0).collect();
    let a = tensor(0, vec![m, k], &a_values);
    let b = tensor(0, vec![k, n], &b_values);
    let mut out = tensor(0, vec![m, n / 2], &vec![0.0; m * n / 2]);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.online_tune = false;
    gemm_geglu(&ctx, GemmGegluArgs { gemm: args }).unwrap();
    let actual = values(&out);
    assert_eq!(actual.len(), m * n / 2);
    for row in 0..m {
        for column in 0..n / 2 {
            let dot = |target| {
                bf16::from_f32(
                    (0..k)
                        .map(|inner| a_values[row * k + inner] * b_values[inner * n + target])
                        .sum(),
                )
                .to_f32()
            };
            let gate = dot(column);
            let expected = 0.5
                * gate
                * (1.0 + (0.79788456 * (gate + 0.044715 * gate.powi(3))).tanh())
                * dot(column + n / 2);
            assert!((actual[row * n / 2 + column] - expected).abs() < 0.01);
        }
    }
}

#[test]
fn gemm_swiglu_keeps_pair_layout_and_provider_padding_private() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![1, 1], &[1.0]);
    let mut weights = vec![1.0; 512];
    weights[256..].fill(2.0);
    let b = tensor(0, vec![1, 512], &weights);
    let mut out = tensor(0, vec![1, 256], &[0.0; 256]);
    let session = crate::ExecutionSession::with_capacity(4096, 0).unwrap();
    let enqueue = || {
        let mut gemm = GemmArgs::new(&a, &b, &mut out);
        gemm.weight_layout = GemmWeightLayout::GateUpPairs { pair_width: 256 };
        gemm.policy.online_tune = false;
        gemm_swiglu(&ctx, GemmSwiGluArgs::new(gemm))
    };
    prepare_with_session(&session, enqueue).unwrap();
    ctx.synchronize().unwrap();

    let rounded_silu = bf16::from_f32(1.0 / (1.0 + (-1.0f32).exp())).to_f32();
    let expected = bf16::from_f32(rounded_silu * 2.0).to_f32();
    let expected_output = values(&out);
    assert!(expected_output
        .iter()
        .all(|actual| (*actual - expected).abs() < 1e-3));

    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut gemm = GemmArgs::new(&a, &b, &mut out);
            gemm.weight_layout = GemmWeightLayout::GateUpPairs { pair_width: 256 };
            gemm.policy.online_tune = false;
            gemm_swiglu(&ctx, GemmSwiGluArgs::new(gemm))
        })
    })
    .unwrap();
    let sentinel = std::iter::repeat(bf16::from_f32(-123.0).to_bits())
        .take(256)
        .flat_map(u16::to_ne_bytes)
        .collect::<Vec<_>>();
    crate::CudaBuffer::from_tensor(&out)
        .unwrap()
        .copy_from_host_on(&sentinel, ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), expected_output);
}

#[test]
fn gemm_bias_gelu_has_its_own_semantic_api() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let bias = tensor(0, vec![4], &[0.5; 4]);
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.online_tune = false;
    gemm_bias_gelu(
        &ctx,
        GemmBiasGeluArgs {
            gemm: args,
            bias: &bias,
        },
    )
    .unwrap();
    let output = values(&out);
    let x: f32 = 3.5;
    let expected = 0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x.powi(3))).tanh());
    assert!(output.iter().all(|value| (*value - expected).abs() < 0.02));
}

#[test]
fn gemm_bias_has_its_own_semantic_api() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let bias = tensor(0, vec![4], &[0.5, -0.5, 1.0, -1.0]);
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.online_tune = false;
    gemm_bias(
        &ctx,
        GemmBiasArgs {
            gemm: args,
            bias: &bias,
        },
    )
    .unwrap();
    let expected = [3.5, 2.5, 4.0, 2.0, 3.5, 2.5, 4.0, 2.0];
    for (actual, expected) in values(&out).iter().zip(expected) {
        assert!((*actual - expected).abs() < 0.01);
    }
}

#[test]
fn gemm_bias_rounds_once_after_bias_for_bf16_output() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![1, 1], &[1.0078125]);
    let b = tensor(0, vec![1, 1], &[1.0078125]);
    let bias = tensor(0, vec![1], &[0.00390625]);
    let mut out = zeros_tensor(0, vec![1, 1], DType::BF16);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.policy.online_tune = false;
    gemm_bias(
        &ctx,
        GemmBiasArgs {
            gemm: args,
            bias: &bias,
        },
    )
    .unwrap();

    // round_bf16(a*b + bias) is 1.0234375. Rounding a*b to BF16 first
    // lands on a tie after adding bias and incorrectly returns 1.015625.
    assert_eq!(values(&out), [1.0234375]);
}

#[test]
fn gemm_bias_accepts_output_major_checkpoint_weights_and_replays() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(0, vec![2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let weight = tensor(
        0,
        vec![4, 3],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    );
    let bias = tensor(0, vec![4], &[0.5, -0.5, 1.0, -1.0]);
    let mut out = zeros_tensor(0, vec![2, 4], DType::BF16);
    let session = crate::ExecutionSession::with_capacity(4096, 0).unwrap();
    let enqueue = || {
        let mut gemm = GemmArgs::new(&input, &weight, &mut out);
        gemm.weight_layout = GemmWeightLayout::OutputMajor;
        gemm.policy.online_tune = false;
        gemm_bias(&ctx, GemmBiasArgs { gemm, bias: &bias })
    };
    prepare_with_session(&session, enqueue).unwrap();
    ctx.synchronize().unwrap();
    let expected = [1.5, 1.5, 4.0, 5.0, 4.5, 4.5, 7.0, 14.0];
    assert_eq!(values(&out), expected);

    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut gemm = GemmArgs::new(&input, &weight, &mut out);
            gemm.weight_layout = GemmWeightLayout::OutputMajor;
            gemm.policy.online_tune = false;
            gemm_bias(&ctx, GemmBiasArgs { gemm, bias: &bias })
        })
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), expected);
}

#[test]
fn output_major_gemm_bias_matches_the_legacy_cublas_rounding_path() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (7, 64, 48);
    let input_values = (0..m * k)
        .map(|index| ((index * 17 % 41) as f32 - 20.0) / 32.0)
        .collect::<Vec<_>>();
    let weight_values = (0..n * k)
        .map(|index| ((index * 29 % 53) as f32 - 26.0) / 64.0)
        .collect::<Vec<_>>();
    let bias_values = (0..n)
        .map(|index| ((index * 7 % 19) as f32 - 9.0) / 128.0)
        .collect::<Vec<_>>();
    let input = tensor(0, vec![m, k], &input_values);
    let weight = tensor(0, vec![n, k], &weight_values);
    let bias = tensor(0, vec![n], &bias_values);

    let rounded_bias = values(&bias);
    let accumulator_values = (0..m)
        .flat_map(|_| rounded_bias.iter().copied())
        .collect::<Vec<_>>();
    let accumulator = f32_tensor(0, vec![m, n], &accumulator_values);
    let input_buffer = crate::CudaBuffer::from_tensor(&input).unwrap();
    let weight_buffer = crate::CudaBuffer::from_tensor(&weight).unwrap();
    let accumulator_buffer = crate::CudaBuffer::from_tensor(&accumulator).unwrap();
    ctx.cublas()
        .gemm_bf16_f32_ex(
            crate::cublas::CublasTranspose::None,
            crate::cublas::CublasTranspose::Transpose,
            m,
            n,
            k,
            1.0,
            &input_buffer,
            k as i32,
            &weight_buffer,
            k as i32,
            1.0,
            &accumulator_buffer,
            n as i32,
        )
        .unwrap();
    let baseline = zeros_tensor(0, vec![m, n], DType::BF16);
    quantization::cast(&ctx, &accumulator, &baseline).unwrap();

    let mut actual = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut gemm = GemmArgs::new(&input, &weight, &mut actual);
    gemm.weight_layout = GemmWeightLayout::OutputMajor;
    gemm.policy.online_tune = false;
    gemm_bias(&ctx, GemmBiasArgs { gemm, bias: &bias }).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&actual), values(&baseline));
}

#[test]
fn legacy_cublas_numerics_are_selected_through_gemm_policy() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (m, k, n) = (7, 64, 48);
    let input_values = (0..m * k)
        .map(|index| ((index * 17 % 41) as f32 - 20.0) / 32.0)
        .collect::<Vec<_>>();
    let weight_values = (0..k * n)
        .map(|index| ((index * 29 % 53) as f32 - 26.0) / 64.0)
        .collect::<Vec<_>>();
    let input = tensor(0, vec![m, k], &input_values);
    let weight = tensor(0, vec![k, n], &weight_values);
    let baseline = zeros_tensor(0, vec![m, n], DType::BF16);
    let input_buffer = crate::CudaBuffer::from_tensor(&input).unwrap();
    let weight_buffer = crate::CudaBuffer::from_tensor(&weight).unwrap();
    let baseline_buffer = crate::CudaBuffer::from_tensor(&baseline).unwrap();
    ctx.cublas()
        .gemm(
            DType::BF16,
            m,
            n,
            k,
            1.0,
            &input_buffer,
            &weight_buffer,
            0.0,
            &baseline_buffer,
        )
        .unwrap();

    let mut actual = zeros_tensor(0, vec![m, n], DType::BF16);
    let session = crate::ExecutionSession::with_capacity(4096, 0).unwrap();
    let enqueue = || {
        let mut gemm = GemmArgs::new(&input, &weight, &mut actual);
        gemm.policy.numerics = GemmNumerics::LegacyCublas;
        gemm.policy.online_tune = false;
        crate::ops::gemm(&ctx, gemm)
    };
    prepare_with_session(&session, enqueue).unwrap();
    ctx.synchronize().unwrap();
    let expected = values(&baseline);
    assert_eq!(values(&actual), expected);

    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut gemm = GemmArgs::new(&input, &weight, &mut actual);
            gemm.policy.numerics = GemmNumerics::LegacyCublas;
            gemm.policy.online_tune = false;
            crate::ops::gemm(&ctx, gemm)
        })
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&actual), expected);
}

#[test]
fn packed_qkv_attention_uses_static_metadata_and_replays_numeric_output() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm < 100 {
        return;
    }
    let (batch, tokens, heads, head_dim) = (2, 256, 16, 72);
    let elements = batch * tokens * heads * head_dim;
    let mut packed_values = Vec::with_capacity(3 * elements);
    let mut expected = Vec::with_capacity(elements);
    for batch_index in 0..batch {
        for token in 0..tokens {
            for plane in 0..3 {
                for head in 0..heads {
                    for dimension in 0..head_dim {
                        packed_values.push(match plane {
                            0 => 0.25,
                            1 => 0.5,
                            _ => (batch_index * 8 + token % 8 + head + dimension % 4) as f32 / 32.0,
                        });
                    }
                }
            }
            for head in 0..heads {
                for dimension in 0..head_dim {
                    expected.push(((batch_index * 8 + head + dimension % 4) as f32 + 3.5) / 32.0);
                }
            }
        }
    }
    let qkv = f16_tensor(0, vec![batch, tokens, 3, heads, head_dim], &packed_values);
    let mut out = f16_tensor(
        0,
        vec![batch, tokens, heads, head_dim],
        &vec![0.0; elements],
    );
    let normalized =
        super::attention_contracts::normalize(&ctx, AttentionArgs::from_packed_qkv(&qkv, &mut out))
            .unwrap();
    assert_eq!(normalized.spec.semantic, 0);
    assert_eq!(normalized.spec.qkv_layout, 1);
    assert!(normalized.bindings.decode_meta.is_null());
    assert_eq!(normalized.spec.dynamic_decode, 0);
    assert!(normalized.resources.is_empty());
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    prepare_with_session(&session, || {
        let mut args = AttentionArgs::from_packed_qkv(&qkv, &mut out);
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        attention(&ctx, args)
    })
    .unwrap();
    let eager = crate::transfers::to_cpu(&out)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    for (actual, reference) in eager.iter().zip(&expected) {
        assert!(
            (actual - reference).abs() < 0.002,
            "{actual} != {reference}"
        );
    }
    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut args = AttentionArgs::from_packed_qkv(&qkv, &mut out);
            args.policy.online_tune = false;
            args.policy.cache_dir = Some(String::new());
            attention(&ctx, args)
        })
    })
    .unwrap();
    let sentinel: Vec<_> = (0..elements)
        .flat_map(|_| half::f16::from_f32(-123.0).to_bits().to_ne_bytes())
        .collect();
    let output = crate::CudaBuffer::from_tensor(&out).unwrap();
    for _ in 0..2 {
        output.copy_from_host_on(&sentinel, ctx.stream()).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        let replayed = crate::transfers::to_cpu(&out)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(replayed, eager);
    }
}

#[test]
fn attention_supports_mha_gqa_mqa_and_causal_masking() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, query_tokens, key_tokens, query_heads, head_dim) = (1, 2, 3, 4, 2);
    let query_values: Vec<_> = (0..batch * query_tokens * query_heads * head_dim)
        .map(|index| (index as f32 - 7.0) / 8.0)
        .collect();
    let scale = 0.5;

    for (kv_heads, causal) in [(4, false), (2, false), (1, false), (2, true)] {
        let key_values: Vec<_> = (0..batch * key_tokens * kv_heads * head_dim)
            .map(|index| ((index * 3 % 11) as f32 - 5.0) / 8.0)
            .collect();
        let value_values: Vec<_> = (0..batch * key_tokens * kv_heads * head_dim)
            .map(|index| ((index * 5 % 13) as f32 - 6.0) / 8.0)
            .collect();
        let query = tensor(
            0,
            vec![batch, query_tokens, query_heads, head_dim],
            &query_values,
        );
        let key = tensor(0, vec![batch, key_tokens, kv_heads, head_dim], &key_values);
        let value = tensor(
            0,
            vec![batch, key_tokens, kv_heads, head_dim],
            &value_values,
        );
        let mut out = tensor(
            0,
            vec![batch, query_tokens, query_heads, head_dim],
            &vec![0.0; query_values.len()],
        );
        let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
        args.scale = scale;
        args.mask = if causal {
            AttentionMask::Causal
        } else {
            AttentionMask::None
        };
        args.policy.online_tune = false;
        attention(&ctx, args).unwrap();

        let expected = attention_reference(
            &query_values,
            &key_values,
            &value_values,
            batch,
            query_tokens,
            key_tokens,
            query_heads,
            kv_heads,
            head_dim,
            scale,
            causal,
        );
        for (index, (actual, expected)) in values(&out).iter().zip(expected).enumerate() {
            assert!(
                (*actual - expected).abs() < 0.02,
                "attention element {index} for kv_heads={kv_heads}, causal={causal} is {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn stable_f16_gqa_is_a_graph_safe_dense_attention_candidate() {
    use apxinf_core::DType;

    let ctx = CudaContext::new(0).unwrap();
    let (batch, query_tokens, key_tokens, query_heads, kv_heads, head_dim) = (1, 2, 3, 4, 2, 4);
    let query_values = (0..batch * query_tokens * query_heads * head_dim)
        .map(|index| (index as f32 - 8.0) / 16.0)
        .collect::<Vec<_>>();
    let key_values = (0..batch * key_tokens * kv_heads * head_dim)
        .map(|index| (index as f32 - 5.0) / 12.0)
        .collect::<Vec<_>>();
    let value_values = (0..batch * key_tokens * kv_heads * head_dim)
        .map(|index| (index as f32 - 7.0) / 10.0)
        .collect::<Vec<_>>();
    let query = f16_tensor(
        0,
        vec![batch, query_tokens, query_heads, head_dim],
        &query_values,
    );
    let key = f16_tensor(0, vec![batch, key_tokens, kv_heads, head_dim], &key_values);
    let value = f16_tensor(
        0,
        vec![batch, key_tokens, kv_heads, head_dim],
        &value_values,
    );
    let mut output = zeros_tensor(
        0,
        vec![batch, query_tokens, query_heads, head_dim],
        DType::F16,
    );

    let normalized = {
        let mut args = AttentionArgs::new(&query, &key, &value, &mut output).causal();
        args.numerics = AttentionNumerics::Stable;
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        super::attention_contracts::normalize(&ctx, args).unwrap()
    };
    let execution = super::attention_execution::prepare(&ctx, normalized).unwrap();
    assert!(
        execution.summary().starts_with("cublas-f16-gqa-stable "),
        "unexpected stable F16 provider: {}",
        execution.summary()
    );

    let session = ExecutionSession::with_capacity(4096, 0).unwrap();
    prepare_with_session(&session, || {
        let mut args = AttentionArgs::new(&query, &key, &value, &mut output).causal();
        args.numerics = AttentionNumerics::Stable;
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        attention(&ctx, args)
    })
    .unwrap();
    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut args = AttentionArgs::new(&query, &key, &value, &mut output).causal();
            args.numerics = AttentionNumerics::Stable;
            args.policy.online_tune = false;
            args.policy.cache_dir = Some(String::new());
            attention(&ctx, args)
        })
    })
    .unwrap();
    graph.replay().unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    let scale = 1.0 / (head_dim as f32).sqrt();
    let expected = attention_reference(
        &query_values,
        &key_values,
        &value_values,
        batch,
        query_tokens,
        key_tokens,
        query_heads,
        kv_heads,
        head_dim,
        scale,
        true,
    );
    for (actual, expected) in f16_values(&output).iter().zip(expected) {
        assert!((actual - expected).abs() < 0.01, "{actual} != {expected}");
    }
}

#[test]
fn attention_prepares_before_capture_and_replays_from_cache() {
    let ctx = CudaContext::new(0).unwrap();
    let query = tensor(0, vec![1, 2, 2, 2], &[0.25; 8]);
    let key = tensor(0, vec![1, 3, 1, 2], &[0.5; 6]);
    let value = tensor(0, vec![1, 3, 1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut out = tensor(0, vec![1, 2, 2, 2], &[0.0; 8]);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || {
        let mut prepare = AttentionArgs::new(&query, &key, &value, &mut out);
        prepare.policy.online_tune = false;
        attention(&ctx, prepare)
    })
    .unwrap();
    let expected = values(&out);

    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut captured = AttentionArgs::new(&query, &key, &value, &mut out);
            captured.policy.online_tune = false;
            attention(&ctx, captured)
        })
    })
    .unwrap();
    let output = crate::CudaBuffer::from_tensor(&out).unwrap();
    let sentinel: Vec<_> = (0..8)
        .flat_map(|_| bf16::from_f32(-123.0).to_bits().to_ne_bytes())
        .collect();
    output.copy_from_host_on(&sentinel, ctx.stream()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), expected);
}

#[test]
fn kv_cache_attention_uses_trailing_causal_positions() {
    let ctx = CudaContext::new(0).unwrap();
    let query_values = vec![0.5, -0.25, 0.25, 0.75];
    let key_values = vec![0.25, 0.5, -0.5, 0.25, 0.75, -0.25];
    let value_values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let query = tensor(0, vec![1, 2, 1, 2], &query_values);
    let key = tensor(0, vec![1, 3, 1, 2], &key_values);
    let value = tensor(0, vec![1, 3, 1, 2], &value_values);
    let mut out = tensor(0, vec![1, 2, 1, 2], &[0.0; 4]);
    let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out);
    args.policy.online_tune = false;
    kv_cache_attention(&ctx, args).unwrap();

    let expected = attention_reference(
        &query_values,
        &key_values,
        &value_values,
        1,
        2,
        3,
        1,
        1,
        2,
        1.0 / 2.0_f32.sqrt(),
        true,
    );
    for (actual, expected) in values(&out).iter().zip(expected) {
        assert!((*actual - expected).abs() < 0.02);
    }
}

#[test]
fn kv_cache_attention_honors_capacity_valid_length_and_query_position() {
    let ctx = CudaContext::new(0).unwrap();
    let query_values = vec![0.5, -0.25, 0.25, 0.75, -0.5, 0.5, 0.75, 0.25];
    let key_values = vec![
        0.25, 0.5, -0.5, 0.25, 0.75, -0.25, 0.5, 0.5, 99.0, 99.0, -0.25, 0.75, 0.5, -0.5, 0.25,
        0.25, -0.75, 0.5, 88.0, 88.0,
    ];
    let value_values = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 999.0, 999.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7,
        1.8, 888.0, 888.0,
    ];
    let query = tensor(0, vec![2, 2, 1, 2], &query_values);
    let key = tensor(0, vec![2, 5, 1, 2], &key_values);
    let value = tensor(0, vec![2, 5, 1, 2], &value_values);
    let mut out = tensor(0, vec![2, 2, 1, 2], &[0.0; 8]);
    let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out);
    args.valid_key_tokens = 4;
    args.query_start = 1;
    args.policy.online_tune = false;
    kv_cache_attention(&ctx, args).unwrap();

    let expected = kv_cache_attention_reference(
        &query_values,
        &key_values,
        &value_values,
        2,
        2,
        4,
        5,
        1,
        1,
        2,
        1,
        1.0 / 2.0_f32.sqrt(),
        true,
    );
    for (index, (actual, expected)) in values(&out).iter().zip(expected).enumerate() {
        assert!(
            (*actual - expected).abs() < 0.02,
            "KV-cache capacity result {index} is {actual}, expected {expected}"
        );
    }
}

#[test]
fn kv_cache_graph_replays_all_positions_with_one_capacity_spec() {
    let ctx = CudaContext::new(0).unwrap();
    let head_dim = 64;
    let key_capacity = 64;
    let query_values: Vec<_> = (0..head_dim)
        .map(|index| ((index * 3 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let key_values: Vec<_> = (0..key_capacity * head_dim)
        .map(|index| ((index * 5 % 19) as f32 - 9.0) / 16.0)
        .collect();
    let value_values: Vec<_> = (0..key_capacity * head_dim)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
        .collect();
    let query = tensor(0, vec![1, 1, 1, head_dim], &query_values);
    let key = tensor(0, vec![1, key_capacity, 1, head_dim], &key_values);
    let value = tensor(0, vec![1, key_capacity, 1, head_dim], &value_values);
    let mut out = tensor(0, vec![1, 1, 1, head_dim], &vec![0.0; head_dim]);
    let decode_meta = KvCacheDecodeMeta::new(0, key_capacity).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || {
        let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out)
            .with_decode_meta(&decode_meta);
        args.valid_key_tokens = 1;
        args.query_start = 0;
        args.policy.online_tune = false;
        kv_cache_attention(&ctx, args)
    })
    .unwrap();

    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out)
                .with_decode_meta(&decode_meta);
            args.valid_key_tokens = 1;
            args.query_start = 0;
            args.policy.online_tune = false;
            kv_cache_attention(&ctx, args)
        })
    })
    .unwrap();

    // This crosses every old power-of-two bucket boundary, including 7/8/9,
    // and reaches valid_len == key_capacity without preparing or capturing
    // another execution.
    for valid_key_tokens in 1..=key_capacity {
        // Updating after synchronization is required because replay is async.
        decode_meta
            .update(valid_key_tokens, valid_key_tokens - 1)
            .unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        let expected = kv_cache_attention_reference(
            &query_values,
            &key_values,
            &value_values,
            1,
            1,
            valid_key_tokens,
            key_capacity,
            1,
            1,
            head_dim,
            valid_key_tokens - 1,
            1.0 / (head_dim as f32).sqrt(),
            true,
        );
        let actual = values(&out);
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (*actual - expected).abs() < 0.03 + 0.02 * expected.abs(),
                "step-{valid_key_tokens} graph output {index} is {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn kv_cache_decode_meta_enforces_capacity() {
    let decode_meta = KvCacheDecodeMeta::new(0, 9).unwrap();
    decode_meta.update(9, 8).unwrap();
    assert!(decode_meta.update(10, 9).is_err());
}

#[test]
fn kv_cache_decode_meta_rejects_non_decode_queries() {
    let ctx = CudaContext::new(0).unwrap();
    let key = tensor(0, vec![1, 4, 1, 2], &[0.25; 8]);
    let value = tensor(0, vec![1, 4, 1, 2], &[0.5; 8]);
    let decode_meta = KvCacheDecodeMeta::new(0, 4).unwrap();

    let query = tensor(0, vec![1, 2, 1, 2], &[0.75; 4]);
    let mut out = tensor(0, vec![1, 2, 1, 2], &[0.0; 4]);
    let args =
        KvCacheAttentionArgs::new(&query, &key, &value, &mut out).with_decode_meta(&decode_meta);
    let error = kv_cache_attention(&ctx, args).unwrap_err();
    assert!(error.to_string().contains("causal single-token"), "{error}");

    let query = tensor(0, vec![1, 1, 1, 2], &[0.75; 2]);
    let mut out = tensor(0, vec![1, 1, 1, 2], &[0.0; 2]);
    let args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out)
        .with_decode_meta(&decode_meta)
        .non_causal();
    let error = kv_cache_attention(&ctx, args).unwrap_err();
    assert!(error.to_string().contains("causal single-token"), "{error}");

    let query = tensor(0, vec![2, 1, 1, 2], &[0.75; 4]);
    let key = tensor(0, vec![2, 4, 1, 2], &[0.25; 16]);
    let value = tensor(0, vec![2, 4, 1, 2], &[0.5; 16]);
    let mut out = tensor(0, vec![2, 1, 1, 2], &[0.0; 4]);
    let args =
        KvCacheAttentionArgs::new(&query, &key, &value, &mut out).with_decode_meta(&decode_meta);
    let error = kv_cache_attention(&ctx, args).unwrap_err();
    assert!(error.to_string().contains("batch-1"), "{error}");
}

#[test]
fn allocation_free_fa2_decode_matches_attention_contract() {
    let ctx = CudaContext::new(0).unwrap();
    let query_values: Vec<_> = (0..24 * 256)
        .map(|index| ((index * 7 % 31) as f32 - 15.0) / 32.0)
        .collect();
    for key_tokens in [128, 2048, 2176] {
        let cache_values = 4 * key_tokens * 256;
        let key_values: Vec<_> = (0..cache_values)
            .map(|index| ((index * 5 % 29) as f32 - 14.0) / 32.0)
            .collect();
        let value_values: Vec<_> = (0..cache_values)
            .map(|index| ((index * 11 % 37) as f32 - 18.0) / 32.0)
            .collect();
        let query = tensor(0, vec![1, 1, 24, 256], &query_values);
        let key = tensor(0, vec![1, key_tokens, 4, 256], &key_values);
        let value = tensor(0, vec![1, key_tokens, 4, 256], &value_values);
        let mut reference = tensor(0, vec![1, 1, 24, 256], &vec![0.0; 24 * 256]);
        let direct = tensor(0, vec![1, 1, 24, 256], &vec![0.0; 24 * 256]);
        let workspace = zeros_tensor(
            0,
            vec![decode_attention_workspace_bytes().div_ceil(4)],
            apxinf_core::DType::F32,
        );

        let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut reference);
        args.valid_key_tokens = key_tokens;
        args.query_start = key_tokens - 1;
        args.policy.online_tune = true;
        args.policy.allow_fallback = false;
        kv_cache_attention(&ctx, args).unwrap();
        decode_attention(
            &ctx,
            &query,
            &key,
            &value,
            &direct,
            &workspace,
            key_tokens,
            1.0 / 256.0f32.sqrt(),
        )
        .unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(
            values(&direct),
            values(&reference),
            "key_tokens={key_tokens}"
        );
    }
}

#[test]
fn kv_cache_attention_non_causal_uses_only_valid_cache_rows() {
    let ctx = CudaContext::new(0).unwrap();
    let query_values = vec![0.5, -0.25];
    let key_values = vec![0.25, 0.5, -0.5, 0.25, 0.75, -0.25, 99.0, 99.0];
    let value_values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 999.0, 999.0];
    let query = tensor(0, vec![1, 1, 1, 2], &query_values);
    let key = tensor(0, vec![1, 4, 1, 2], &key_values);
    let value = tensor(0, vec![1, 4, 1, 2], &value_values);
    let mut out = tensor(0, vec![1, 1, 1, 2], &[0.0; 2]);
    let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out).non_causal();
    args.valid_key_tokens = 3;
    args.policy.online_tune = false;
    kv_cache_attention(&ctx, args).unwrap();

    let expected = kv_cache_attention_reference(
        &query_values,
        &key_values,
        &value_values,
        1,
        1,
        3,
        4,
        1,
        1,
        2,
        0,
        1.0 / 2.0_f32.sqrt(),
        false,
    );
    for (actual, expected) in values(&out).iter().zip(expected) {
        assert!((*actual - expected).abs() < 0.02);
    }
}

#[test]
fn segmented_attention_keeps_packed_segments_isolated() {
    let ctx = CudaContext::new(0).unwrap();
    let query_values = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let key_values = vec![1.0, 0.0, 0.0, 1.0, 1.0, -1.0];
    let value_values = vec![2.0, 4.0, 6.0, 8.0, 100.0, 200.0];
    let query = tensor(0, vec![3, 1, 2], &query_values);
    let key = tensor(0, vec![3, 1, 2], &key_values);
    let value = tensor(0, vec![3, 1, 2], &value_values);
    let mut out = tensor(0, vec![3, 1, 2], &[0.0; 6]);
    let host_offsets = [0, 2, 3];
    let offsets = u32_buffer(0, &host_offsets);
    let mut args =
        SegmentedAttentionArgs::new(&query, &key, &value, &mut out, &offsets, &host_offsets);
    args.policy.online_tune = false;
    segmented_attention(&ctx, args).unwrap();

    let mut expected = attention_reference(
        &query_values[..4],
        &key_values[..4],
        &value_values[..4],
        1,
        2,
        2,
        1,
        1,
        2,
        1.0 / 2.0_f32.sqrt(),
        false,
    );
    expected.extend_from_slice(&value_values[4..]);
    for (actual, expected) in values(&out).iter().zip(expected) {
        assert!((*actual - expected).abs() < 0.02);
    }
}

#[test]
fn segmented_attention_prepares_before_capture_and_replays_from_cache() {
    let ctx = CudaContext::new(0).unwrap();
    let query = tensor(0, vec![3, 1, 2], &[0.25; 6]);
    let key = tensor(0, vec![3, 1, 2], &[0.5; 6]);
    let value = tensor(0, vec![3, 1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut out = tensor(0, vec![3, 1, 2], &[0.0; 6]);
    let host_offsets = [0, 2, 3];
    let offsets = u32_buffer(0, &host_offsets);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || {
        let mut args =
            SegmentedAttentionArgs::new(&query, &key, &value, &mut out, &offsets, &host_offsets);
        args.policy.online_tune = false;
        segmented_attention(&ctx, args)
    })
    .unwrap();
    with_session(&session, || {
        let mut args =
            SegmentedAttentionArgs::new(&query, &key, &value, &mut out, &offsets, &host_offsets);
        args.policy.online_tune = false;
        segmented_attention(&ctx, args)
    })
    .unwrap();
    ctx.synchronize().unwrap();
    let expected = values(&out);

    let graph = crate::capture(&ctx, || {
        with_session(&session, || {
            let mut args = SegmentedAttentionArgs::new(
                &query,
                &key,
                &value,
                &mut out,
                &offsets,
                &host_offsets,
            );
            args.policy.online_tune = false;
            segmented_attention(&ctx, args)
        })
    })
    .unwrap();
    let output = crate::CudaBuffer::from_tensor(&out).unwrap();
    let sentinel: Vec<_> = (0..6)
        .flat_map(|_| bf16::from_f32(-123.0).to_bits().to_ne_bytes())
        .collect();
    output.copy_from_host_on(&sentinel, ctx.stream()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&out), expected);
}

#[test]
fn attention_semantics_use_distinct_native_registries() {
    let ctx = CudaContext::new(0).unwrap();
    let query = tensor(0, vec![1, 1, 1, 2], &[0.5, -0.25]);
    let key = tensor(0, vec![1, 2, 1, 2], &[0.25, 0.5, -0.5, 0.25]);
    let value = tensor(0, vec![1, 2, 1, 2], &[1.0, 2.0, 3.0, 4.0]);

    let mut dense_out = tensor(0, vec![1, 1, 1, 2], &[0.0; 2]);
    let mut dense_args = AttentionArgs::new(&query, &key, &value, &mut dense_out);
    dense_args.policy.online_tune = false;
    let dense = super::attention_execution::prepare(
        &ctx,
        super::attention_contracts::normalize(&ctx, dense_args).unwrap(),
    )
    .unwrap();

    let mut cache_out = tensor(0, vec![1, 1, 1, 2], &[0.0; 2]);
    let mut cache_args = KvCacheAttentionArgs::new(&query, &key, &value, &mut cache_out);
    cache_args.valid_key_tokens = 1;
    cache_args.query_start = 0;
    cache_args.policy.online_tune = false;
    let cache = super::attention_execution::prepare(
        &ctx,
        super::normalize_kv_cache_attention(&ctx, cache_args).unwrap(),
    )
    .unwrap();

    let segmented_query = tensor(0, vec![2, 1, 2], &[0.5, -0.25, 0.25, 0.75]);
    let segmented_key = tensor(0, vec![2, 1, 2], &[0.25, 0.5, -0.5, 0.25]);
    let segmented_value = tensor(0, vec![2, 1, 2], &[1.0, 2.0, 3.0, 4.0]);
    let mut segmented_out = tensor(0, vec![2, 1, 2], &[0.0; 4]);
    let host_offsets = [0, 2];
    let offsets = u32_buffer(0, &host_offsets);
    let mut segmented_args = SegmentedAttentionArgs::new(
        &segmented_query,
        &segmented_key,
        &segmented_value,
        &mut segmented_out,
        &offsets,
        &host_offsets,
    );
    segmented_args.policy.online_tune = false;
    let segmented = super::attention_execution::prepare(
        &ctx,
        super::normalize_segmented_attention(&ctx, segmented_args).unwrap(),
    )
    .unwrap();

    let dense_summary = dense.summary();
    let cache_summary = cache.summary();
    let segmented_summary = segmented.summary();
    assert!(dense_summary.starts_with("custom-attention-fallback "));
    assert!(cache_summary.starts_with("custom-kv-cache-attention "));
    assert!(
        segmented_summary.starts_with("custom-segmented-attention ")
            || segmented_summary.starts_with("flash-attention-2-segmented ")
            || segmented_summary.starts_with("specialized-segmented-vision-sm110 "),
        "unexpected segmented Attention candidate: {segmented_summary}"
    );
    assert_ne!(dense_summary, cache_summary);
    assert_ne!(dense_summary, segmented_summary);
    assert_ne!(cache_summary, segmented_summary);
}

#[test]
fn video_precision_semantics_reject_incompatible_bindings() {
    use crate::{ChannelL2NormArgs,F64RecurrenceState,PreparedIndexedMean,Unfold3dGeometry};
    use crate::ops::volume::{PreparedUnfold3d,Unfold3dArgs};
    let ctx=CudaContext::new(0).unwrap();
    let input=tensor(0,vec![2,3],&[1.;6]);let weight=tensor(0,vec![3],&[1.;3]);
    let mut out=tensor(0,vec![2,3],&[0.;6]);
    assert!(crate::channel_l2_norm(&ctx,ChannelL2NormArgs{input:&input,weight:&weight,out:&mut out,eps:0.}).is_err());
    let secondary=tensor(0,vec![3,2],&[1.;6]);
    let mut multiply=crate::PointwiseArgs::new(crate::PointwiseSemantic::Multiply,&input,&mut out);
    multiply.secondary=Some(&secondary);assert!(crate::pointwise(&ctx,multiply).is_err());
    let state=F64RecurrenceState::new(&ctx,6).unwrap();
    assert!(state.prepare_reset(&ctx,&input,&out).is_err()); // BF16 is not an FP32 boundary.
    assert!(PreparedIndexedMean::new(&ctx,&input,&out,&[0;6]).is_err());
    let volume=input.reshape(vec![1,1,2,3]).unwrap();
    assert!(PreparedUnfold3d::new(&ctx,Unfold3dArgs{input:&volume,history:None,row_start:0,out:&mut out,
        geometry:Unfold3dGeometry{kernel:[1;3],stride:[0,1,1],padding_before:[0;3],padding_after:[0;3]}}).is_err());
    let images=crate::CudaBuffer::alloc(3,0).unwrap();
    let mut args=crate::GatherArgs::rgb_to_patches(&images,&mut out,crate::GatherPatchGeometry{views:1,image_size:1,patch_size:1,nhwc:true});
    args.semantic=crate::GatherSemantic::RgbToPatchesStaged;
    assert!(crate::gather(&ctx,args).is_err());
    // The reciprocal recipe validates the same geometry/shape contract.
    let mut args=crate::GatherArgs::rgb_to_patches(&images,&mut out,crate::GatherPatchGeometry{views:1,image_size:1,patch_size:1,nhwc:true});
    args.semantic=crate::GatherSemantic::RgbToPatchesReciprocal;
    assert!(crate::gather(&ctx,args).is_err());
}

// ---- FP32 one-dimensional convolution family -------------------------------------------------------------------------------------

/// Deterministic pseudo-random values in [-0.5, 0.5).
fn conv1d_values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

/// `F.pad(mode="replicate")` or zero padding, then a valid strided, dilated cross-correlation, in FP64.
#[allow(clippy::too_many_arguments)]
fn conv1d_reference(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    batch: usize,
    cin: usize,
    cout: usize,
    len: usize,
    out_len: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    before: usize,
    replicate: bool,
    depthwise: bool,
) -> Vec<f64> {
    let mut out = vec![0f64; batch * cout * out_len];
    for b in 0..batch {
        for co in 0..cout {
            for t in 0..out_len {
                let mut acc = bias.map_or(0.0, |b| b[co] as f64);
                let channels: Vec<usize> = if depthwise {
                    vec![co]
                } else {
                    (0..cin).collect()
                };
                for ci in channels {
                    for k in 0..kernel {
                        let s = (t * stride + k * dilation) as i64 - before as i64;
                        let s = if s < 0 || s >= len as i64 {
                            if !replicate { continue } else if s < 0 { 0 } else { len as i64 - 1 }
                        } else { s };
                        let weight = if depthwise { w[co * kernel + k] } else { w[(co * cin + ci) * kernel + k] };
                        acc += weight as f64 * x[(b * cin + ci) * len + s as usize] as f64;
                    }
                }
                out[(b * cout + co) * out_len + t] = acc;
            }
        }
    }
    out
}

fn assert_close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-6);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - w).abs())
        .fold(0.0, f64::max);
    assert!(
        worst <= 2e-5 * scale,
        "{what}: worst error {worst:.3e} against scale {scale:.3e}"
    );
}

#[test]
fn conv1d_matches_a_reference_for_dense_dilated_replicate_and_depthwise_shapes() {
    use crate::{vocoder_conv1d, VocoderConv1dArgs, Conv1dPadding};
    let ctx = CudaContext::new(0).unwrap();
    // (batch, cin, cout, len, kernel, stride, dilation, before, out_len, replicate, depthwise): the shapes of a BigVGAN decoder
    // (k 7 pre/post convs, dilated k 3/7/11 residual convs, the depthwise k 12 anti-aliasing filter with stride 2) plus edge cases
    // (a single output column, an output longer than the padded input, tile-size remainders in time and channels).
    for (i, &(batch, cin, cout, len, kernel, stride, dilation, before, out_len, replicate, depthwise)) in [
        (2usize, 32usize, 40usize, 37usize, 7usize, 1usize, 1usize, 3usize, 37usize, false, false),
        (1, 16, 16, 100, 3, 1, 5, 5, 100, false, false),
        (1, 8, 8, 64, 11, 1, 3, 15, 64, false, false),
        (2, 70, 65, 130, 3, 1, 1, 1, 130, false, false),
        (1, 4, 3, 1, 1, 1, 1, 0, 1, false, false),
        (1, 8, 8, 200, 12, 2, 1, 5, 100, true, true),
        (2, 6, 6, 51, 12, 1, 1, 5, 51, true, true),
        (1, 5, 5, 9, 12, 2, 1, 5, 5, true, true),
        (1, 3, 2, 10, 5, 3, 2, 4, 6, true, false),
    ]
    .iter()
    .enumerate()
    {
        let x = conv1d_values(batch * cin * len, 1 + i as u32);
        let weight_len = if depthwise {
            cin * kernel
        } else {
            cout * cin * kernel
        };
        let w = conv1d_values(weight_len, 100 + i as u32);
        let bias = conv1d_values(cout, 200 + i as u32);
        let x_t = f32_tensor(0, vec![batch, cin, len], &x);
        let w_t = f32_tensor(0, if depthwise { vec![cin, 1, kernel] } else { vec![cout, cin, kernel] }, &w);
        let b_t = f32_tensor(0, vec![cout], &bias);
        let out = zeros_tensor(0, vec![batch, cout, out_len], DType::F32);
        let padding = if replicate { Conv1dPadding::Replicate { before } } else { Conv1dPadding::Zeros { before } };
        vocoder_conv1d(&ctx, VocoderConv1dArgs { input: &x_t, weight: &w_t, bias: Some(&b_t), out: &out, stride, dilation, padding, depthwise }).unwrap();
        ctx.synchronize().unwrap();
        let want = conv1d_reference(&x, &w, Some(&bias), batch, cin, cout, len, out_len, kernel, stride, dilation, before, replicate, depthwise);
        assert_close(&f32_values(&out), &want, &format!("case {i}: conv1d {batch}x{cin}->{cout} len {len} k {kernel} s {stride} d {dilation}"));
        // without bias
        let out = zeros_tensor(0, vec![batch, cout, out_len], DType::F32);
        vocoder_conv1d(&ctx, VocoderConv1dArgs { input: &x_t, weight: &w_t, bias: None, out: &out, stride, dilation, padding, depthwise }).unwrap();
        ctx.synchronize().unwrap();
        let want = conv1d_reference(&x, &w, None, batch, cin, cout, len, out_len, kernel, stride, dilation, before, replicate, depthwise);
        assert_close(&f32_values(&out), &want, &format!("case {i}: conv1d without bias"));
    }
}

/// The dense and depthwise kernels derive `t * stride + k * dilation - before` per tap. Each field is admitted up to `i32::MAX`, so
/// that sum leaves i32 well before any shape is rejected: it must be formed in 64-bit or the gather reads the wrong column (or drops
/// the tap) and returns a silently wrong result.
#[test]
fn conv1d_matches_a_reference_where_stride_and_padding_products_exceed_i32() {
    use crate::{vocoder_conv1d, VocoderConv1dArgs, Conv1dPadding};
    let ctx = CudaContext::new(0).unwrap();
    // (batch, cin, cout, len, kernel, stride, dilation, before, out_len, replicate, depthwise), all admitted: before = 2^30 with
    // stride = 2^30 makes `t * stride` reach 3 * 2^30 at t = 3, and dilation = 2^30 makes `k * dilation` reach 2^31 at k = 2.
    for (i, &(batch, cin, cout, len, kernel, stride, dilation, before, out_len, replicate, depthwise)) in [
        (1usize, 1usize, 1usize, 3usize, 1usize, 1usize << 30, 1usize, 1usize << 30, 4usize, true, false),
        (1, 1, 1, 3, 1, 1 << 30, 1, 1 << 30, 4, false, false),
        (1, 2, 2, 3, 1, 1 << 30, 1, 1 << 30, 4, true, true),
        (1, 1, 1, 3, 3, 1, 1 << 30, 0, 3, false, false),
    ]
    .iter()
    .enumerate()
    {
        let x = conv1d_values(batch * cin * len, 11 + i as u32);
        let weight_len = if depthwise { cin * kernel } else { cout * cin * kernel };
        let w = conv1d_values(weight_len, 120 + i as u32);
        let bias = conv1d_values(cout, 220 + i as u32);
        let x_t = f32_tensor(0, vec![batch, cin, len], &x);
        let w_t = f32_tensor(0, if depthwise { vec![cin, 1, kernel] } else { vec![cout, cin, kernel] }, &w);
        let b_t = f32_tensor(0, vec![cout], &bias);
        let out = zeros_tensor(0, vec![batch, cout, out_len], DType::F32);
        let padding = if replicate { Conv1dPadding::Replicate { before } } else { Conv1dPadding::Zeros { before } };
        vocoder_conv1d(&ctx, VocoderConv1dArgs { input: &x_t, weight: &w_t, bias: Some(&b_t), out: &out, stride, dilation, padding, depthwise }).unwrap();
        ctx.synchronize().unwrap();
        let want = conv1d_reference(&x, &w, Some(&bias), batch, cin, cout, len, out_len, kernel, stride, dilation, before, replicate, depthwise);
        assert_close(&f32_values(&out), &want, &format!("case {i}: wide conv1d {batch}x{cin}->{cout} len {len} k {kernel} s {stride} d {dilation} before {before}"));
    }
}

/// `F.pad(replicate)` then `F.conv_transpose1d(stride)`, cropped and scaled, in FP64; weight `[cin, cout / groups, kernel]`.
#[allow(clippy::too_many_arguments)]
fn conv_transpose1d_reference(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    batch: usize,
    cin: usize,
    cout: usize,
    len: usize,
    kernel: usize,
    stride: usize,
    replicate_pad: usize,
    crop_left: usize,
    out_len: usize,
    groups: usize,
    scale: f32,
) -> Vec<f64> {
    let padded_len = len + 2 * replicate_pad;
    let mut out = vec![0f64; batch * cout * out_len];
    let (gin, gout) = (cin / groups, cout / groups);
    for b in 0..batch {
        for co in 0..cout {
            let group = co / gout;
            for j in 0..out_len {
                let tf = (j + crop_left) as i64;
                let mut acc = 0f64;
                // Sweep the taps and invert `p * stride + k = tf` rather than sweeping the padded columns: the same terms, but a
                // column sweep costs `len + 2 * replicate_pad` iterations per output and cannot reach the padding boundary below.
                for k in 0..kernel {
                    let numerator = tf - k as i64;
                    if numerator < 0 || numerator % stride as i64 != 0 {
                        continue;
                    }
                    let p = numerator / stride as i64;
                    if p >= padded_len as i64 {
                        continue;
                    }
                    let s = (p - replicate_pad as i64).clamp(0, len as i64 - 1) as usize;
                    for cg in 0..gin {
                        let ci = group * gin + cg;
                        acc += x[(b * cin + ci) * len + s] as f64
                            * w[(ci * gout + (co - group * gout)) * kernel + k] as f64;
                    }
                }
                out[(b * cout + co) * out_len + j] =
                    acc * scale as f64 + bias.map_or(0.0, |v| v[co] as f64);
            }
        }
    }
    out
}

#[test]
fn conv_transpose1d_matches_a_reference_for_plain_cropped_and_anti_aliased_shapes() {
    use crate::{conv_transpose1d, ConvTranspose1dArgs};
    let ctx = CudaContext::new(0).unwrap();
    // (batch, cin, cout, len, kernel, stride, replicate_pad, crop_left, out_len, groups, scale): the vocoder's upsamplers
    // (k 9 / s 5 with padding (k - s) / 2 cropped on both sides, k 4 / s 2), the anti-aliasing depthwise k 12 / s 2 with its replicate
    // padding, crop and ratio scale, and degenerate ones (stride 1, a single input column, no crop).
    for (i, &(batch, cin, cout, len, kernel, stride, rpad, crop, out_len, groups, scale)) in [
        (1usize, 24usize, 12usize, 37usize, 9usize, 5usize, 0usize, 2usize, 181usize, 1usize, 1.0f32),
        (2, 8, 4, 20, 4, 2, 0, 1, 38, 1, 1.0),
        (1, 6, 6, 50, 12, 2, 5, 15, 100, 6, 2.0),
        (1, 3, 3, 7, 12, 2, 5, 15, 14, 3, 2.0),
        (1, 4, 5, 1, 6, 3, 0, 0, 6, 1, 0.5),
        (1, 4, 4, 13, 3, 1, 0, 1, 13, 1, 1.0),
    ]
    .iter()
    .enumerate()
    {
        let x = conv1d_values(batch * cin * len, 7 + i as u32);
        let w = conv1d_values(cin * (cout / groups) * kernel, 70 + i as u32);
        let bias = conv1d_values(cout, 90 + i as u32);
        let x_t = f32_tensor(0, vec![batch, cin, len], &x);
        let w_t = f32_tensor(0, vec![cin, cout / groups, kernel], &w);
        let b_t = f32_tensor(0, vec![cout], &bias);
        let out = zeros_tensor(0, vec![batch, cout, out_len], DType::F32);
        conv_transpose1d(&ctx, ConvTranspose1dArgs { input: &x_t, weight: &w_t, bias: Some(&b_t), out: &out, stride, replicate_pad: rpad, crop_left: crop, groups, scale }).unwrap();
        ctx.synchronize().unwrap();
        let want = conv_transpose1d_reference(&x, &w, Some(&bias), batch, cin, cout, len, kernel, stride, rpad, crop, out_len, groups, scale);
        assert_close(&f32_values(&out), &want, &format!("case {i}: conv_transpose1d {cin}->{cout} len {len} k {kernel} s {stride}"));
    }
}

/// The gather kernel derives `padded = in_len + 2 * pad_left` and `tf = j + crop_left`. Both leave i32 for shapes the wrapper admits,
/// and a wrapped `padded` turns every tap's `p < padded` test into a skip: the output collapses to `bias` with no input contribution.
#[test]
fn conv_transpose1d_matches_a_reference_where_padding_and_crop_exceed_i32() {
    use crate::{conv_transpose1d, ConvTranspose1dArgs};
    let ctx = CudaContext::new(0).unwrap();
    // (batch, cin, cout, len, kernel, stride, replicate_pad, crop_left, out_len, groups, scale). `replicate_pad = 2^30` is the reported
    // repro: `2 * pad_left` is exactly 2^31, one past i32::MAX, with a one-column input and kernel. The large `crop_left` makes
    // `j + crop_left` exceed i32::MAX as well, and the stride-2 depthwise case combines both with a multi-tap parity filter.
    for (i, &(batch, cin, cout, len, kernel, stride, rpad, crop, out_len, groups, scale)) in [
        (1usize, 1usize, 1usize, 1usize, 1usize, 1usize, 1usize << 30, 0usize, 1usize, 1usize, 1.0f32),
        (1, 2, 2, 1, 3, 2, 1 << 30, 1, 3, 2, 1.0),
        (1, 1, 1, 1, 1, 1, 1 << 30, (1usize << 31) - 1, 2, 1, 1.0),
    ]
    .iter()
    .enumerate()
    {
        let x = conv1d_values(batch * cin * len, 17 + i as u32);
        let w = conv1d_values(cin * (cout / groups) * kernel, 170 + i as u32);
        let bias = conv1d_values(cout, 190 + i as u32);
        let x_t = f32_tensor(0, vec![batch, cin, len], &x);
        let w_t = f32_tensor(0, vec![cin, cout / groups, kernel], &w);
        let b_t = f32_tensor(0, vec![cout], &bias);
        let out = zeros_tensor(0, vec![batch, cout, out_len], DType::F32);
        conv_transpose1d(&ctx, ConvTranspose1dArgs { input: &x_t, weight: &w_t, bias: Some(&b_t), out: &out, stride, replicate_pad: rpad, crop_left: crop, groups, scale }).unwrap();
        ctx.synchronize().unwrap();
        let want = conv_transpose1d_reference(&x, &w, Some(&bias), batch, cin, cout, len, kernel, stride, rpad, crop, out_len, groups, scale);
        assert_close(&f32_values(&out), &want, &format!("case {i}: wide conv_transpose1d {cin}->{cout} len {len} k {kernel} s {stride} pad {rpad} crop {crop}"));
    }
}

#[test]
fn snake_beta_matches_the_formula_and_may_run_in_place() {
    use crate::{snake_beta, SnakeBetaArgs};
    let ctx = CudaContext::new(0).unwrap();
    let (batch, channels, len) = (2usize, 5usize, 41usize);
    let x = conv1d_values(batch * channels * len, 3);
    let alpha: Vec<f32> = conv1d_values(channels, 4)
        .iter()
        .map(|v| (v * 2.0).exp())
        .collect();
    let beta: Vec<f32> = conv1d_values(channels, 5)
        .iter()
        .map(|v| (v * 2.0).exp())
        .collect();
    let want: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let c = (i / len) % channels;
            let s = (alpha[c] as f64 * *v as f64).sin();
            *v as f64 + s * s / (beta[c] as f64 + 1e-9)
        })
        .collect();
    let x_t = f32_tensor(0, vec![batch, channels, len], &x);
    let (alpha_t, beta_t) = (f32_tensor(0, vec![channels], &alpha), f32_tensor(0, vec![channels], &beta));
    let out = zeros_tensor(0, vec![batch, channels, len], DType::F32);
    snake_beta(&ctx, SnakeBetaArgs { input: &x_t, alpha: &alpha_t, beta: &beta_t, out: &out }).unwrap();
    ctx.synchronize().unwrap();
    assert_close(&f32_values(&out), &want, "snake_beta");
    snake_beta(&ctx, SnakeBetaArgs { input: &x_t, alpha: &alpha_t, beta: &beta_t, out: &x_t }).unwrap();
    ctx.synchronize().unwrap();
    assert_close(&f32_values(&x_t), &want, "snake_beta in place");
}

#[test]
fn conv1d_family_rejects_inconsistent_arguments() {
    use crate::{vocoder_conv1d, conv_transpose1d, snake_beta, VocoderConv1dArgs, Conv1dPadding, ConvTranspose1dArgs, SnakeBetaArgs};
    let ctx = CudaContext::new(0).unwrap();
    let x = f32_tensor(0, vec![1, 4, 10], &conv1d_values(40, 1));
    let w = f32_tensor(0, vec![6, 4, 3], &conv1d_values(72, 2));
    let out = zeros_tensor(0, vec![1, 6, 10], DType::F32);
    let ok = |padding| VocoderConv1dArgs { input: &x, weight: &w, bias: None, out: &out, stride: 1, dilation: 1, padding, depthwise: false };
    assert!(vocoder_conv1d(&ctx, ok(Conv1dPadding::Zeros { before: 1 })).is_ok());
    // weight with the wrong input-channel count, wrong bias length, zero stride, a non-FP32 input, depthwise with unequal channels
    let bad_weight = f32_tensor(0, vec![6, 3, 3], &conv1d_values(54, 3));
    assert!(vocoder_conv1d(
        &ctx,
        VocoderConv1dArgs {
            weight: &bad_weight,
            ..ok(Conv1dPadding::Zeros { before: 1 })
        }
    )
    .is_err());
    let bad_bias = f32_tensor(0, vec![5], &[0.0; 5]);
    assert!(vocoder_conv1d(
        &ctx,
        VocoderConv1dArgs {
            bias: Some(&bad_bias),
            ..ok(Conv1dPadding::Zeros { before: 1 })
        }
    )
    .is_err());
    assert!(vocoder_conv1d(
        &ctx,
        VocoderConv1dArgs {
            stride: 0,
            ..ok(Conv1dPadding::Zeros { before: 1 })
        }
    )
    .is_err());
    let bf16_input = zeros_tensor(0, vec![1, 4, 10], DType::BF16);
    assert!(vocoder_conv1d(
        &ctx,
        VocoderConv1dArgs {
            input: &bf16_input,
            ..ok(Conv1dPadding::Zeros { before: 1 })
        }
    )
    .is_err());
    assert!(vocoder_conv1d(
        &ctx,
        VocoderConv1dArgs {
            depthwise: true,
            ..ok(Conv1dPadding::Zeros { before: 1 })
        }
    )
    .is_err());
    // transposed: an output longer than the transposed convolution produces, groups that are neither 1 nor depthwise
    let tw = f32_tensor(0, vec![4, 3, 4], &conv1d_values(48, 4));
    let t_out = zeros_tensor(0, vec![1, 3, 100], DType::F32);
    let t_args = ConvTranspose1dArgs { input: &x, weight: &tw, bias: None, out: &t_out, stride: 2, replicate_pad: 0, crop_left: 0, groups: 1, scale: 1.0 };
    assert!(conv_transpose1d(&ctx, t_args).is_err());
    let t_out = zeros_tensor(0, vec![1, 3, 22], DType::F32);
    let t_args = ConvTranspose1dArgs { input: &x, weight: &tw, bias: None, out: &t_out, stride: 2, replicate_pad: 0, crop_left: 0, groups: 2, scale: 1.0 };
    assert!(conv_transpose1d(&ctx, t_args).is_err());
    // snake: alpha of the wrong length
    let alpha = f32_tensor(0, vec![3], &[1.0; 3]);
    let beta = f32_tensor(0, vec![4], &[1.0; 4]);
    assert!(snake_beta(
        &ctx,
        SnakeBetaArgs {
            input: &x,
            alpha: &alpha,
            beta: &beta,
            out: &x
        }
    )
    .is_err());
}

#[test]
fn conv1d_geometry_and_deferred_bias_follow_the_channel_last_contract() {
    let ctx = CudaContext::new(0).unwrap();
    // One input channel, two output channels, kernel 2 over four positions: each
    // output is a pair-weighted sum of two adjacent inputs. Two output channels
    // keep the geometry servable; the provider has no single-output engine.
    let input = f32_tensor(0, vec![1, 4, 1], &[1.0, 2.0, 3.0, 4.0]);
    let weight = f32_tensor(0, vec![2, 1, 2], &[1.0, 1.0, 1.0, 2.0]);
    let bias = f32_tensor(0, vec![2], &[0.5, 0.25]);
    let mut output = zeros_tensor(0, vec![1, 3, 2], DType::F32);
    conv1d(
        &ctx,
        Conv1dArgs::new(Conv1dSemantic::Conv1d, &input, &weight, &mut output).with_bias(&bias),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(f32_values(&output), [3.5, 5.25, 5.5, 8.25, 7.5, 11.25]);

    // `direct_channel_last` applies no bias; the caller adds it afterwards, so
    // its output is the biased result minus the broadcast bias.
    let mut deferred = zeros_tensor(0, vec![1, 3, 2], DType::F32);
    conv1d(
        &ctx,
        Conv1dArgs::new(Conv1dSemantic::Conv1d, &input, &weight, &mut deferred)
            .with_direct_channel_last(),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(f32_values(&deferred), [3.0, 5.0, 5.0, 8.0, 7.0, 11.0]);
}

#[test]
fn conv_transpose1d_scatters_the_adjoint_over_the_dilated_axis() {
    let ctx = CudaContext::new(0).unwrap();
    let input = f32_tensor(0, vec![1, 3, 1], &[3.0, 5.0, 7.0]);
    let weight = f32_tensor(0, vec![1, 1, 2], &[1.0, 1.0]);
    let bias = f32_tensor(0, vec![1], &[0.0]);
    let mut output = zeros_tensor(0, vec![1, 4, 1], DType::F32);
    conv1d(
        &ctx,
        Conv1dArgs::new(
            Conv1dSemantic::ConvTranspose1d,
            &input,
            &weight,
            &mut output,
        )
        .with_bias(&bias),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(f32_values(&output), [3.0, 8.0, 12.0, 7.0]);
}

#[test]
fn conv1d_rejects_geometry_dtype_and_deferred_bias_violations() {
    let ctx = CudaContext::new(0).unwrap();
    let input = f32_tensor(0, vec![1, 4, 1], &[1.0, 2.0, 3.0, 4.0]);
    let weight = f32_tensor(0, vec![1, 1, 2], &[1.0, 1.0]);
    let bias = f32_tensor(0, vec![1], &[0.5]);

    // The output length is implied by the geometry.
    let mut wrong_length = zeros_tensor(0, vec![1, 2, 1], DType::F32);
    let error = conv1d(
        &ctx,
        Conv1dArgs::new(Conv1dSemantic::Conv1d, &input, &weight, &mut wrong_length),
    )
    .unwrap_err();
    assert!(error.to_string().contains("output length"), "{error}");

    // The deferred-bias path owns no bias.
    let mut deferred = zeros_tensor(0, vec![1, 3, 1], DType::F32);
    let error = conv1d(
        &ctx,
        Conv1dArgs::new(Conv1dSemantic::Conv1d, &input, &weight, &mut deferred)
            .with_direct_channel_last()
            .with_bias(&bias),
    )
    .unwrap_err();
    assert!(error.to_string().contains("defers the bias"), "{error}");

    // Input, weight, bias, and output share one dtype.
    let mut half_output = f16_tensor(0, vec![1, 3, 1], &[0.0; 3]);
    let error = conv1d(
        &ctx,
        Conv1dArgs::new(Conv1dSemantic::Conv1d, &input, &weight, &mut half_output).with_bias(&bias),
    )
    .unwrap_err();
    assert!(error.to_string().contains("dtypes must match"), "{error}");
}

#[test]
fn argmax_rows_picks_the_first_maximal_index_per_row() {
    let ctx = CudaContext::new(0).unwrap();
    let rows = 3;
    let cols = 257;
    let mut logits = vec![0.0f32; rows * cols];
    // Row 0: clear winner. Row 1: tie between columns 4 and 130 — first wins.
    // Row 2: all equal — column 0 wins.
    logits[7] = 2.5;
    logits[4] = 1.0;
    logits[130 + cols] = 1.0;
    logits[cols + 4] = 1.0;
    let input = f16_tensor(0, vec![rows, cols], &logits);
    let index = zeros_tensor(0, vec![rows], DType::I32);
    argmax_rows(&ctx, &input, &index).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(i32_values(&index), [7, 4, 0]);
}

#[test]
fn fill_zero_clears_every_supported_dtype() {
    let ctx = CudaContext::new(0).unwrap();
    for (shape, dtype, bytes_per_element) in [
        (vec![3, 5], DType::F32, 4usize),
        (vec![7], DType::F16, 2),
        (vec![2, 2, 2], DType::BF16, 2),
        (vec![9], DType::I32, 4),
        (vec![11], DType::I8, 1),
    ] {
        let count: usize = shape.iter().product();
        let bytes = vec![0xa5u8; count * bytes_per_element];
        let buffer = bytes_tensor(0, shape, dtype, &bytes);
        fill_zero(&ctx, &buffer).unwrap();
        ctx.synchronize().unwrap();
        assert!(
            raw_bytes(&buffer).iter().all(|&byte| byte == 0),
            "{dtype:?} fill zero left nonzero bytes"
        );
    }
}

#[test]
fn write_kv_cache_token_writes_the_metadata_row_in_place() {
    let ctx = CudaContext::new(0).unwrap();
    let (capacity, heads, head_dim) = (8usize, 2usize, 4usize);
    let row_elements = heads * head_dim;
    let cache_values: Vec<f32> = (0..capacity * row_elements)
        .map(|index| index as f32)
        .collect();
    let cache = f16_tensor(0, vec![1, capacity, heads, head_dim], &cache_values);
    let token_values: Vec<f32> = (0..row_elements).map(|index| 100.0 + index as f32).collect();
    let input = f16_tensor(0, vec![1, 1, heads, head_dim], &token_values);
    let meta = KvCacheDecodeMeta::new(0, capacity).unwrap();
    meta.update(6, 5).unwrap();
    write_kv_cache_token(&ctx, &input, &cache, &meta).unwrap();
    ctx.synchronize().unwrap();

    let after = f16_values(&cache);
    let written: Vec<f32> = after[5 * row_elements..6 * row_elements].to_vec();
    assert_eq!(written, token_values, "meta row 5 must receive the token");
    for row in 0..capacity {
        if row == 5 {
            continue;
        }
        let original: Vec<f32> = cache_values[row * row_elements..(row + 1) * row_elements].to_vec();
        assert_eq!(
            &after[row * row_elements..(row + 1) * row_elements],
            &original[..],
            "row {row} must stay untouched"
        );
    }
}

#[test]
fn interleaved_table_rope_rotates_adjacent_pairs_with_f16_boundaries() {
    // The speech CFM decoder's table convention: tables are [time, head_dim]
    // whose even entry (and its odd duplicate) drives the rotation of the
    // matching element pair. The wrapper must expand one thread per (row,
    // pair) over batch * time rows -- not per element -- so the launch covers
    // exactly the activation.
    let ctx = CudaContext::new(0).unwrap();
    let (batch, time, heads, head_dim) = (2usize, 3usize, 2usize, 4usize);
    let rows = batch * time * heads;
    let input: Vec<f32> = (0..rows * head_dim)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.25)
        .collect();
    let mut cos_table = Vec::with_capacity(time * head_dim);
    let mut sin_table = Vec::with_capacity(time * head_dim);
    for t in 0..time {
        for pair in 0..head_dim / 2 {
            let c = (0.125 * (t as f32 + 1.0) + 0.03125 * pair as f32).cos();
            let s = (0.125 * (t as f32 + 1.0) + 0.03125 * pair as f32).sin();
            cos_table.push(c);
            cos_table.push(c);
            sin_table.push(s);
            sin_table.push(s);
        }
    }
    let input_tensor = f16_tensor(0, vec![batch, time, heads, head_dim], &input);
    let cos_tensor = f16_tensor(0, vec![time, head_dim], &cos_table);
    let sin_tensor = f16_tensor(0, vec![time, head_dim], &sin_table);
    let mut output = zeros_tensor(0, vec![batch, time, heads, head_dim], DType::F16);

    rope::apply_pair_table(&ctx, &input_tensor, &cos_tensor, &sin_tensor, &mut output).unwrap();
    ctx.synchronize().unwrap();

    let round16 = |value: f32| f16::from_f32(value).to_f32();
    let actual = f16_values(&output);
    for b in 0..batch {
        for t in 0..time {
            for h in 0..heads {
                for pair in 0..head_dim / 2 {
                    let first = ((b * time + t) * heads + h) * head_dim + 2 * pair;
                    let c = round16(cos_table[t * head_dim + 2 * pair] as f64 as f32);
                    let s = round16(sin_table[t * head_dim + 2 * pair] as f64 as f32);
                    let x1 = round16(input[first]);
                    let x2 = round16(input[first + 1]);
                    let expected_first = round16(round16(x1 * c) - round16(x2 * s));
                    let expected_second = round16(round16(x2 * c) + round16(x1 * s));
                    assert_eq!(
                        (actual[first], actual[first + 1]),
                        (expected_first, expected_second),
                        "row ({b},{t},{h}) pair {pair}"
                    );
                }
            }
        }
    }
}

#[test]
fn whisper_power_covers_elements_past_the_grid_cap() {
    use whisper_frontend::power;

    let ctx = CudaContext::new(0).unwrap();
    // 4096 blocks x 256 threads is the launch cap; the extra tail elements
    // only run under the kernel's grid-stride loop.
    let count = 4096 * 256 + 3;
    let re: Vec<f32> = (0..count).map(|i| (i % 17) as f32 * 0.5).collect();
    let im: Vec<f32> = (0..count).map(|i| (i % 5) as f32 * 0.25).collect();
    let re_tensor = f32_tensor(0, vec![count], &re);
    let im_tensor = f32_tensor(0, vec![count], &im);
    let mut out = zeros_tensor(0, vec![count], DType::F32);
    power(&ctx, &re_tensor, &im_tensor, &mut out).unwrap();
    ctx.synchronize().unwrap();
    let actual = f32_values(&out);
    for index in [0, 1, count / 2, 4096 * 256 - 1, 4096 * 256, count - 1] {
        assert_eq!(
            actual[index],
            re[index] * re[index] + im[index] * im[index],
            "index {index}"
        );
    }
}

#[test]
fn whisper_frames_matches_host_reflection_and_rejects_overflowing_geometry() {
    use whisper_frontend::frames;

    let ctx = CudaContext::new(0).unwrap();
    let (n_samples, n_fft, hop, pad, rows) = (400usize, 400usize, 160usize, 200usize, 2usize);
    let waveform: Vec<f32> = (0..n_samples).map(|i| (i as f32) * 0.001).collect();
    let hann: Vec<f32> = (0..n_fft).map(|i| 1.0 - (i as f32) * 0.001).collect();
    let waveform_tensor = f32_tensor(0, vec![n_samples], &waveform);
    let hann_tensor = f32_tensor(0, vec![n_fft], &hann);
    let mut out = zeros_tensor(0, vec![rows, n_fft], DType::F32);
    frames(
        &ctx,
        &waveform_tensor,
        &hann_tensor,
        &mut out,
        n_fft,
        hop,
        pad,
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let actual = f32_values(&out);
    let reflect = |index: i64| -> usize {
        let length = n_samples as i64;
        let mut index = if index < 0 { -index } else { index };
        if index >= length {
            index = length - 1 - (index - (length - 1));
        }
        index as usize
    };
    for row in 0..rows {
        for column in 0..n_fft {
            let raw = (row * hop) as i64 - pad as i64 + column as i64;
            let expected = waveform[reflect(raw)] * hann[column];
            assert_eq!(actual[row * n_fft + column], expected, "row {row} col {column}");
        }
    }

    // Same shape but eight rows: the last row's reflection would read past
    // the padded signal, so the launch must reject the geometry.
    let mut too_long = zeros_tensor(0, vec![8, n_fft], DType::F32);
    let error = frames(
        &ctx,
        &waveform_tensor,
        &hann_tensor,
        &mut too_long,
        n_fft,
        hop,
        pad,
    )
    .unwrap_err();
    let message = format!("{error}");
    assert!(message.contains("padded signal"), "{message}");

    let error = frames(
        &ctx,
        &waveform_tensor,
        &hann_tensor,
        &mut out,
        usize::MAX,
        hop,
        pad,
    )
    .unwrap_err();
    assert!(error.to_string().contains("geometry"), "{error}");
}

#[test]
fn whisper_power_rejects_short_backing_storage() {
    use apxinf_core::Tensor;

    let ctx = CudaContext::new(0).unwrap();
    let input = f32_tensor(0, vec![32], &[1.0; 32]);
    let short = zeros_tensor(0, vec![1], DType::F32);
    let mut out = Tensor::from_raw_parts(
        Shape::new(vec![32]),
        DType::F32,
        short.device(),
        short.storage().clone(),
    );
    let error = whisper_frontend::power(&ctx, &input, &input, &mut out).unwrap_err();
    assert!(error.to_string().contains("power storage"), "{error}");
}

#[test]
fn qk_norm_and_cache_append_use_the_context_device() {
    use crate::ffi;

    let ctx = CudaContext::new(0).unwrap();
    let input = tensor(0, vec![1, 4], &[1.0; 4]);
    let weight = tensor(0, vec![4], &[1.0; 4]);
    let mut out = zeros_tensor(0, vec![1, 4], DType::BF16);
    let position = zeros_tensor(0, vec![1], DType::I32);
    let cache = zeros_tensor(0, vec![2, 4], DType::BF16);
    let mut count = 0;
    unsafe { ffi::check_cuda(ffi::cudaGetDeviceCount(&mut count)).unwrap() };
    let caller_device = i32::from(count > 1);
    unsafe { ffi::check_cuda(ffi::cudaSetDevice(caller_device)).unwrap() };

    qk_norm_rope(
        &ctx, &input, &weight, &mut out, &position, 1, 4, 4, 10_000.0, 0.0,
    )
    .unwrap();
    cache_append_row(&ctx, &out, &cache, &position).unwrap();
    let mut current = -1;
    unsafe { ffi::check_cuda(ffi::cudaGetDevice(&mut current)).unwrap() };
    assert_eq!(current, caller_device);
    ctx.synchronize().unwrap();
    unsafe { ffi::check_cuda(ffi::cudaSetDevice(0)).unwrap() };
    assert_eq!(values(&cache), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn conv2d_direct_graphs_keep_their_streams_independent() {
    use crate::ffi::abi::{conv2d as abi, status};
    use conv2d::contracts::normalize;

    let left = CudaContext::new(0).unwrap();
    let right = CudaContext::new(0).unwrap();
    let shape = vec![1, 64, 64, 8];
    let count = shape.iter().product::<usize>();
    let left_input = f32_tensor(0, shape.clone(), &vec![1.0; count]);
    let right_input = f32_tensor(0, shape.clone(), &vec![2.0; count]);
    let weight = f32_tensor(0, vec![8, 8, 1, 1], &[1.0; 64]);
    let mut left_out = zeros_tensor(0, shape.clone(), DType::F32);
    let mut right_out = zeros_tensor(0, shape, DType::F32);
    let left_args = normalize(&left, Conv2dArgs::new(&left_input, &weight, &mut left_out)).unwrap();
    let right_args = normalize(
        &right,
        Conv2dArgs::new(&right_input, &weight, &mut right_out),
    )
    .unwrap();
    let left_launch = || unsafe {
        status::check(abi::apxinf_conv2d_launch(
            left.runtime(),
            &left_args.spec,
            &left_args.bindings,
        ))
    };
    let right_launch = || unsafe {
        status::check(abi::apxinf_conv2d_launch(
            right.runtime(),
            &right_args.spec,
            &right_args.bindings,
        ))
    };
    left_launch().unwrap();
    left.synchronize().unwrap();
    let left_graph = crate::capture(&left, left_launch).unwrap();
    let right_graph = crate::capture(&right, right_launch).unwrap();
    for _ in 0..16 {
        left_graph.replay().unwrap();
        right_graph.replay().unwrap();
        left.synchronize().unwrap();
        right.synchronize().unwrap();
        assert!(f32_values(&left_out).iter().all(|value| *value == 8.0));
        assert!(f32_values(&right_out).iter().all(|value| *value == 16.0));
    }
}

#[test]
fn conv2d_prepared_accepts_naturally_aligned_buffer_views() {
    use std::mem::size_of;

    let ctx = CudaContext::new(0).unwrap();
    let shape = Shape::new(vec![1, 8, 8, 16]);
    let bytes = shape.numel() * size_of::<f32>();
    let input = f32_tensor(0, vec![1, 8, 8, 16], &[1.0; 1024]);
    let weight = crate::CudaBuffer::from_tensor(&f32_tensor(0, vec![257], &[1.0; 257]))
        .unwrap()
        .view(size_of::<f32>(), 256 * size_of::<f32>())
        .unwrap()
        .as_tensor(Shape::new(vec![16, 16, 1, 1]), DType::F32)
        .unwrap();
    let mut out = crate::CudaBuffer::alloc(bytes + size_of::<f32>(), 0)
        .unwrap()
        .view(size_of::<f32>(), bytes)
        .unwrap()
        .as_tensor(shape, DType::F32)
        .unwrap();
    conv2d::conv2d(&ctx, Conv2dArgs::new(&input, &weight, &mut out)).unwrap();
    assert!(f32_values(&out).iter().all(|value| *value == 16.0));
}

#[cfg(feature = "ultrafast")]
#[test]
fn ultrafast_signatures_preserve_layout_and_access_contracts() {
    use crate::ultrafast::{Access, Element, Op};

    let kv = Op::Cross.spec(10).unwrap();
    for input in &kv.args[4..6] {
        assert_eq!(input.element, Element::Bf16);
        assert_eq!(input.shape, [10, 1536]);
        assert_eq!(input.stride, 24576);
        assert_eq!(input.access, Access::Read);
        assert_eq!(input.bytes().unwrap(), 2 * (9 * 24576 + 1536));
    }
    for rows in [9, 33, 127, 129, usize::MAX] {
        assert!(Op::Cross.spec(rows).is_err());
    }
    for rows in 138..=160 {
        let packed = Op::QkNorm.spec(rows).unwrap();
        assert_eq!(packed.args[0].shape, [rows, 4096]);
        assert_eq!(packed.args[0].access, Access::ReadWrite);
        assert!(packed.args[1..]
            .iter()
            .all(|arg| arg.access == Access::Read));
        let parts = Op::TextPieces.spec(rows).unwrap();
        assert_eq!(parts.args[2].shape, [2, rows, 2048]);
        assert_eq!(parts.args[2].element, Element::I32);
    }
    assert_eq!(Op::Partial.doc_id(), Op::FinalPartial.doc_id());
    assert_eq!(Op::VisionWarm.doc_id(), Op::VisionResidual.doc_id());
    assert_eq!(Op::MergeDown.doc_id(), "gemm_bias");
}

#[cfg(feature = "ultrafast")]
#[test]
fn ultrafast_step_affine_rounds_the_fused_result_once() -> apxinf_core::Result<()> {
    use crate::ultrafast::{Library, Op};
    use crate::CudaBuffer;

    let _lock = crate::CUDA_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ctx = CudaContext::new(0).unwrap();
    let library = Library::new(&ctx)?;
    // Alternating +/-117/8192 has zero mean. With epsilon 1e-5 the
    // positive lanes normalize to 0.9765625 after BF16 rounding. A fused
    // scale of -0.375 and shift of 0.125 gives -0.2412109375. Rounding
    // the product first would give -0.2421875 and an E4M3 tie at -0.96875.
    let word = |x| bf16::from_f32(x).to_le_bytes();
    let h = 117.0 / 8192.0;
    let input = [word(h), word(-h)].concat().repeat(41 * 768);
    let affine = [word(-0.375).repeat(1536), word(0.125).repeat(1536)]
        .concat()
        .repeat(4);
    for op in [Op::Ada, Op::Adaptive, Op::MergeSelf, Op::MergeCross] {
        let spec = op.spec(0)?;
        let mut values = Vec::new();
        for arg in spec.args {
            let buf = CudaBuffer::alloc_zeros(arg.bytes()?, 0).unwrap();
            match arg.name {
                "X" | "R" => buf.copy_from_host_on(&input, ctx.stream()).unwrap(),
                "A" => buf.copy_from_host_on(&affine, ctx.stream()).unwrap(),
                _ => {}
            }
            values.push(arg.bind(buf)?);
        }
        library.launch(op, 0, &values.iter().collect::<Vec<_>>())?;
        let out = spec.args.iter().position(|arg| arg.name == "Out").unwrap();
        let mut bits = vec![0; spec.args[out].bytes()?];
        values[out]
            .storage()
            .copy_to_host_on(&mut bits, ctx.stream())
            .unwrap();
        if op == Op::Adaptive {
            assert!(bits
                .chunks_exact(4)
                .all(|pair| pair[..2] == word(-0.24121094)));
        } else {
            // 4 * -0.2412109375 rounds to -0.9375 (0xb7), not -1 (0xb8).
            assert!(bits.iter().step_by(2).all(|&x| x == 0xb7), "{op:?}");
        }
    }
    Ok(())
}
