//! Convolution transforms, unmasked softmax, activation and padded row gather.
//!
//! Every case compares against a host reference computed here, so a kernel change
//! that alters the arithmetic shows up as a numeric diff rather than a shape error.

use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{ops, CudaBuffer, CudaContext};

fn upload(ctx: &CudaContext, bytes: &[u8], dims: Vec<usize>, dtype: DType) -> Tensor {
    let buffer = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    buffer.copy_from_host_on(bytes, ctx.stream()).unwrap();
    buffer.as_tensor(Shape::new(dims), dtype).unwrap()
}

fn upload_bf16(ctx: &CudaContext, values: &[f32], dims: Vec<usize>) -> Tensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| half::bf16::from_f32(*value).to_bits().to_le_bytes())
        .collect();
    upload(ctx, &bytes, dims, DType::BF16)
}

fn upload_u32(ctx: &CudaContext, values: &[u32]) -> CudaBuffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let buffer = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    buffer.copy_from_host_on(&bytes, ctx.stream()).unwrap();
    buffer
}

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    let buffer = CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0u8; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|value| half::bf16::from_bits(u16::from_le_bytes([value[0], value[1]])).to_f32())
        .collect()
}

fn rounded(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half::bf16::from_f32(*value).to_f32())
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}[{index}]: {actual} vs {expected}"
        );
    }
}

/// Deterministic pseudo-random values, so a failing case is reproducible.
fn ramp(count: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let phase = ((index * 37) % 101) as f32 / 101.0;
            (phase - 0.5) * 2.0 * scale + offset
        })
        .collect()
}

fn im2col_reference(
    input: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> (Vec<f32>, [usize; 2]) {
    let out_h = (height + 2 * padding[0] - kernel[0]) / stride[0] + 1;
    let out_w = (width + 2 * padding[1] - kernel[1]) / stride[1] + 1;
    let columns = channels * kernel[0] * kernel[1];
    let mut values = vec![0.0; out_h * out_w * columns];
    for oy in 0..out_h {
        for ox in 0..out_w {
            let row = oy * out_w + ox;
            for c in 0..channels {
                for ky in 0..kernel[0] {
                    for kx in 0..kernel[1] {
                        let iy = (oy * stride[0] + ky) as isize - padding[0] as isize;
                        let ix = (ox * stride[1] + kx) as isize - padding[1] as isize;
                        let value = if iy >= 0
                            && (iy as usize) < height
                            && ix >= 0
                            && (ix as usize) < width
                        {
                            input[(iy as usize * width + ix as usize) * channels + c]
                        } else {
                            0.0
                        };
                        values[row * columns + ((c * kernel[0] + ky) * kernel[1] + kx)] = value;
                    }
                }
            }
        }
    }
    (values, [out_h, out_w])
}

fn run_im2col(
    ctx: &CudaContext,
    height: usize,
    width: usize,
    channels: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) {
    let input_values = ramp(height * width * channels, 1.5, 0.25);
    let input = upload_bf16(ctx, &input_values, vec![height * width, channels]);
    let (expected, [out_h, out_w]) = im2col_reference(
        &rounded(&input_values),
        channels,
        height,
        width,
        kernel,
        stride,
        padding,
    );
    let mut output = upload_bf16(
        ctx,
        &vec![0.0; expected.len()],
        vec![out_h * out_w, channels * kernel[0] * kernel[1]],
    );
    ops::conv::im2col(
        ctx,
        ops::conv::Im2colArgs {
            input: &input,
            out: &mut output,
            height,
            width,
            kernel,
            stride,
            padding,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_close(
        &read_bf16(&output),
        &expected,
        0.0,
        &format!("im2col {height}x{width} k{kernel:?} s{stride:?} p{padding:?}"),
    );
}

#[test]
fn im2col_matches_host_reference_with_asymmetric_kernel_and_stride() {
    let ctx = CudaContext::new(0).unwrap();
    // kh != kw and sh != sw, so a swapped h/w decode cannot pass.
    run_im2col(&ctx, 5, 7, 3, [2, 3], [1, 2], [1, 0]);
    run_im2col(&ctx, 6, 4, 5, [3, 1], [2, 1], [1, 1]);
}

#[test]
fn im2col_matches_the_davit_patch_embedding_shapes() {
    let ctx = CudaContext::new(0).unwrap();
    run_im2col(&ctx, 8, 8, 3, [3, 3], [2, 1], [1, 1]);
    // Multi-block extents: 32 * 32 * 16 columns spans far more than one block.
    run_im2col(&ctx, 32, 32, 16, [3, 3], [2, 2], [1, 1]);
}

#[test]
fn im2col_rejects_an_output_that_disagrees_with_the_geometry() {
    let ctx = CudaContext::new(0).unwrap();
    let input = upload_bf16(&ctx, &vec![1.0; 4 * 4 * 2], vec![4 * 4, 2]);
    let mut output = upload_bf16(&ctx, &vec![0.0; 4 * 4 * 2], vec![4 * 4, 2]);
    let error = ops::conv::im2col(
        &ctx,
        ops::conv::Im2colArgs {
            input: &input,
            out: &mut output,
            height: 4,
            width: 4,
            kernel: [3, 3],
            stride: [1, 1],
            padding: [1, 1],
        },
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("im2col output must be"),
        "unexpected error: {error}"
    );
}

fn depthwise_reference(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    channels: usize,
    height: usize,
    width: usize,
    kernel: [usize; 2],
) -> Vec<f32> {
    let mut values = vec![0.0; input.len()];
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                let mut accumulator = bias.map_or(0.0, |bias| bias[c]);
                for ky in 0..kernel[0] {
                    for kx in 0..kernel[1] {
                        let iy = y as isize + ky as isize - (kernel[0] as isize - 1) / 2;
                        let ix = x as isize + kx as isize - (kernel[1] as isize - 1) / 2;
                        if iy < 0 || iy as usize >= height || ix < 0 || ix as usize >= width {
                            continue;
                        }
                        let value = input[(iy as usize * width + ix as usize) * channels + c];
                        let tap = weight[c * kernel[0] * kernel[1] + ky * kernel[1] + kx];
                        accumulator += value * tap;
                    }
                }
                values[(y * width + x) * channels + c] = accumulator;
            }
        }
    }
    values
}

fn run_depthwise(
    ctx: &CudaContext,
    height: usize,
    width: usize,
    channels: usize,
    kernel: [usize; 2],
    with_bias: bool,
) {
    let input_values = rounded(&ramp(height * width * channels, 1.0, 0.0));
    let weight_values = rounded(&ramp(channels * kernel[0] * kernel[1], 0.5, 0.0));
    let bias_values = rounded(&ramp(channels, 0.25, 0.1));
    let input = upload_bf16(ctx, &input_values, vec![height * width, channels]);
    let weight = upload_bf16(
        ctx,
        &weight_values,
        vec![channels, kernel[0] * kernel[1]],
    );
    let bias = with_bias.then(|| upload_bf16(ctx, &bias_values, vec![channels]));
    let mut output = upload_bf16(ctx, &vec![0.0; input_values.len()], vec![height * width, channels]);
    ops::conv::depthwise_conv2d(
        ctx,
        ops::conv::DepthwiseConv2dArgs {
            input: &input,
            weight: &weight,
            bias: bias.as_ref(),
            out: &mut output,
            height,
            width,
            kernel,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let expected = depthwise_reference(
        &input_values,
        &weight_values,
        with_bias.then_some(bias_values.as_slice()),
        channels,
        height,
        width,
        kernel,
    );
    assert_close(
        &read_bf16(&output),
        &expected,
        2e-2,
        &format!("depthwise {height}x{width} k{kernel:?} bias={with_bias}"),
    );
}

#[test]
fn depthwise_conv2d_matches_host_reference_with_and_without_bias() {
    let ctx = CudaContext::new(0).unwrap();
    run_depthwise(&ctx, 7, 7, 8, [3, 3], true);
    run_depthwise(&ctx, 7, 7, 8, [3, 3], false);
    run_depthwise(&ctx, 5, 6, 4, [1, 3], true);
}

#[test]
fn softmax_normalizes_every_row_of_a_non_square_matrix() {
    let ctx = CudaContext::new(0).unwrap();
    let (rows, cols) = (3, 7);
    let values = rounded(&ramp(rows * cols, 4.0, 0.0));
    let input = upload_bf16(&ctx, &values, vec![rows, cols]);
    let output = ops::attention::softmax(&ctx, &input).unwrap();
    ctx.synchronize().unwrap();
    let probabilities = read_bf16(&output);
    for row in 0..rows {
        let slice = &probabilities[row * cols..(row + 1) * cols];
        let sum: f32 = slice.iter().sum();
        assert!((sum - 1.0).abs() < 2e-3, "row {row} sums to {sum}");
        let expected_max = values[row * cols..(row + 1) * cols]
            .iter()
            .fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        let expected: Vec<f32> = values[row * cols..(row + 1) * cols]
            .iter()
            .map(|value| (value - expected_max).exp())
            .collect();
        let total: f32 = expected.iter().sum();
        for (column, value) in expected.iter().enumerate() {
            let expected = value / total;
            assert!(
                (slice[column] - expected).abs() < 2e-2,
                "row {row} column {column}: {} vs {expected}",
                slice[column]
            );
        }
    }
}

#[test]
fn sigmoid_activation_matches_the_host_formula() {
    let ctx = CudaContext::new(0).unwrap();
    let values = rounded(&ramp(1000, 8.0, 0.0));
    let input = upload_bf16(&ctx, &values, vec![250, 4]);
    let mut output = upload_bf16(&ctx, &vec![0.0; values.len()], vec![250, 4]);
    let mut args = ops::PointwiseArgs::new(
        ops::PointwiseSemantic::BiasActivation,
        &input,
        &mut output,
    );
    args.activation = ops::PointwiseActivation::Sigmoid;
    ops::pointwise(&ctx, args).unwrap();
    ctx.synchronize().unwrap();
    let expected: Vec<f32> = values.iter().map(|value| 1.0 / (1.0 + (-value).exp())).collect();
    assert_close(&read_bf16(&output), &expected, 5e-3, "sigmoid");
}

#[test]
fn gather_rows_reads_more_rows_than_the_input_has() {
    let ctx = CudaContext::new(0).unwrap();
    let input_values = rounded(&ramp(2 * 3, 1.0, 0.0));
    let input = upload_bf16(&ctx, &input_values, vec![2, 3]);
    // Window padding re-reads existing rows and the zero sentinel row.
    let table = [0u32, 1, 1, 0, 1, 0];
    let indices = upload_u32(&ctx, &table);
    let mut expected = Vec::new();
    for row in table {
        expected.extend_from_slice(&input_values[row as usize * 3..(row as usize + 1) * 3]);
    }
    let output = ops::elementwise::gather_rows(&ctx, &input, &indices, table.len()).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(output.shape().dims(), [table.len(), 3]);
    assert_close(&read_bf16(&output), &expected, 0.0, "gather rows");
}
