#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

use apxinf_core::Result;
use apxinf_mlx::fusions::RampBlend;
use apxinf_mlx::{Array, Compiled, MlxDType, Stream};

#[test]
fn volume_producer_consumer_rebinds_without_overwriting_retained_output() -> Result<()> {
    let stream = Stream::metal(0)?;
    let kernel = Array::from_f32(&stream, &[1, 1, 2, 1, 2], &[1., 2., 3., 4.])?;
    let bias = Array::from_f32(&stream, &[1], &[1.])?;
    let shape = [1, 2, 1, 4, 1];
    let initial = Array::from_f32(&stream, &shape, &[0., 1., 2., 3., 4., 5., 6., 7.])?;
    let compiled = Compiled::new(&stream, 1, move |args| {
        let doubled = args[0].add(&args[0])?;
        let convolved = doubled.conv3d_f32(&kernel, &bias, [1, 1, 2])?;
        Ok(vec![convolved.add(&convolved)?])
    })?;
    let original = compiled.prepare(&[initial.clone()])?;
    let zeros = Array::zeros(&stream, &shape, MlxDType::F32)?;
    for index in 0..8 {
        let input = if index % 2 == 0 { &zeros } else { &initial };
        let result = compiled.call(std::slice::from_ref(input))?;
        assert_eq!(result[0].shape(), &[1, 1, 1, 2, 1]);
        let expected = if index % 2 == 0 {
            [2., 2.]
        } else {
            [138., 218.]
        };
        assert_eq!(result[0].to_f32_vec()?, expected);
    }
    assert_eq!(original[0].to_f32_vec()?, [138., 218.]);
    Ok(())
}

#[test]
fn async_graph_download_and_stream_drain_agree() -> Result<()> {
    let stream = Stream::metal(0)?;
    let input = Array::from_f32(&stream, &[2, 2], &[1., 2., 3., 4.])?;
    let weight = Array::from_f32(&stream, &[1, 2], &[2., -1.])?;
    let output = input.mps_linear_f32(&weight, None)?;
    stream.async_eval(std::slice::from_ref(&output))?;
    let expected = [0.0_f32, 2.0].map(f32::to_ne_bytes).concat();
    assert_eq!(output.to_bytes_ready()?, expected);
    stream.synchronize()?;
    assert_eq!(output.to_bytes()?, expected);
    Ok(())
}

#[test]
fn volume_rejects_invalid_shapes_and_dtypes() -> Result<()> {
    let stream = Stream::metal(0)?;
    let matrix = Array::zeros(&stream, &[1, 1, 2, 2, 1], MlxDType::F32)?;
    let kernel = Array::zeros(&stream, &[1, 1, 1, 1, 1], MlxDType::F32)?;
    let bias = Array::zeros(&stream, &[1], MlxDType::F32)?;
    assert!(matrix.conv3d_f32(&kernel, &bias, [0, 1, 1]).is_err());
    assert!(matrix.conv3d_f32(&kernel, &matrix, [1; 3]).is_err());
    assert!(matrix.conv3d_f32(&matrix, &bias, [1; 3]).is_err());
    assert!(matrix
        .conv3d_f32(&kernel, &bias.cast(MlxDType::BF16)?, [1; 3])
        .is_err());
    Ok(())
}

#[test]
fn blend_uses_the_selected_axis_and_rounds_the_second_product_first() -> Result<()> {
    let stream = Stream::metal(0)?;
    let source = [0.11_f32, -1.7, 0.4431, 8.218, 3.37, -2.04];
    let later = [-0.71_f32, 3.29, 0.87, -0.044, 1.23, -0.15];
    let ramp = [0_f32, 1. / 3., 2. / 3.];
    let earlier = Array::from_f32(&stream, &[3, 2], &source)?;
    let current = Array::from_f32(&stream, &[3, 2], &later)?;
    let weights = Array::from_f32(&stream, &[3], &ramp)?;
    let blend = RampBlend::new(&stream)?;
    let result = blend.call(&earlier, &current, &weights, 0)?;
    let expected: Vec<_> = source
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let factor = ramp[index / 2];
            value.mul_add(1. - factor, later[index] * factor)
        })
        .collect();
    assert_eq!(result.to_f32_vec()?, expected);
    assert!(blend.call(&earlier, &current, &weights, 1).is_err());
    Ok(())
}
