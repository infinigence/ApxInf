use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{capture, ops::rope::apply_half_split_table_bf16, CudaBuffer, CudaContext};
use half::bf16;

fn upload(shape: &[usize], values: &[f32], dtype: DType) -> Tensor {
    let bytes: Vec<u8> = if dtype == DType::BF16 {
        values
            .iter()
            .flat_map(|&value| bf16::from_f32(value).to_bits().to_ne_bytes())
            .collect()
    } else {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    };
    let buffer = CudaBuffer::alloc(bytes.len(), 0).unwrap();
    buffer.copy_from_host(&bytes).unwrap();
    buffer.as_tensor(Shape::new(shape.to_vec()), dtype).unwrap()
}

fn read(tensor: &Tensor) -> Vec<u16> {
    let mut bytes = vec![0; tensor.size_in_bytes()];
    CudaBuffer::from_tensor(tensor)
        .unwrap()
        .copy_to_host(&mut bytes)
        .unwrap();
    bytes
        .chunks_exact(2)
        .map(|value| u16::from_ne_bytes(value.try_into().unwrap()))
        .collect()
}

#[test]
fn half_split_table_cpu_and_retained_graph() {
    let context = CudaContext::new(0).unwrap();
    for (batch, time, heads, dim) in [(2, 3, 2, 6), (1, 3072, 16, 72), (1, 863, 32, 128)] {
        for dtype in [DType::F32, DType::BF16] {
            for round_products in [false, true] {
                let shape = [batch, time, heads, dim];
                let values: Vec<f32> = (0..batch * time * heads * dim)
                    .map(|index| {
                        let value = ((index * 31 % 997) as f32 - 498.0) / 137.0;
                        if dtype == DType::BF16 {
                            bf16::from_f32(value).to_f32()
                        } else {
                            value
                        }
                    })
                    .collect();
                let cos: Vec<f32> = (0..time * dim)
                    .map(|index| (index as f32 / 101.0).cos())
                    .collect();
                let sin: Vec<f32> = (0..time * dim)
                    .map(|index| (index as f32 / 101.0).sin())
                    .collect();
                let mut expected = vec![0; values.len()];
                for row in 0..batch * time * heads {
                    for pair in 0..dim / 2 {
                        let first = row * dim + pair;
                        let second = first + dim / 2;
                        let table = (row / heads % time) * dim + 2 * pair;
                        let product = |left: f32, right: f32| {
                            let value = left * right;
                            if round_products {
                                bf16::from_f32(value).to_f32()
                            } else {
                                value
                            }
                        };
                        expected[first] = bf16::from_f32(
                            product(values[first], cos[table])
                                - product(values[second], sin[table]),
                        )
                        .to_bits();
                        expected[second] = bf16::from_f32(
                            product(values[second], cos[table])
                                + product(values[first], sin[table]),
                        )
                        .to_bits();
                    }
                }
                let input = upload(&shape, &values, dtype);
                let cosine = upload(&[time, dim], &cos, DType::F32);
                let sine = upload(&[time, dim], &sin, DType::F32);
                let output = upload(&shape, &vec![0.0; values.len()], DType::BF16);
                apply_half_split_table_bf16(
                    &context,
                    &input,
                    &cosine,
                    &sine,
                    &output,
                    round_products,
                )
                .unwrap();
                context.synchronize().unwrap();
                assert_eq!(read(&output), expected);
                let graph = capture(&context, || {
                    apply_half_split_table_bf16(
                        &context,
                        &input,
                        &cosine,
                        &sine,
                        &output,
                        round_products,
                    )
                })
                .unwrap();
                drop(input);
                drop(cosine);
                drop(sine);
                for _ in 0..2 {
                    graph.replay().unwrap();
                    context.synchronize().unwrap();
                    assert_eq!(read(&output), expected);
                }
            }
        }
    }
}

#[test]
fn half_split_table_rejects_overlap_and_wrong_tables() {
    let context = CudaContext::new(0).unwrap();
    let input = upload(&[1, 2, 1, 8], &[0.5; 16], DType::BF16);
    let table = upload(&[2, 8], &[0.5; 16], DType::F32);
    assert!(apply_half_split_table_bf16(&context, &input, &table, &table, &input, true).is_err());
    let output = upload(&[1, 2, 1, 8], &[0.0; 16], DType::BF16);
    assert!(apply_half_split_table_bf16(
        &context,
        &input,
        &table.reshape(vec![16]).unwrap(),
        &table,
        &output,
        true
    )
    .is_err());
    let buffer = CudaBuffer::alloc(34, 0).unwrap();
    let first = buffer
        .view(0, 32)
        .unwrap()
        .as_tensor(input.shape().clone(), DType::BF16)
        .unwrap();
    let second = buffer
        .view(2, 32)
        .unwrap()
        .as_tensor(input.shape().clone(), DType::BF16)
        .unwrap();
    assert!(apply_half_split_table_bf16(&context, &first, &table, &table, &second, true).is_err());
}
