use apxinf_core::DType;
use apxinf_cuda_new::{
    ops::{
        rope_apply_batched, rope_apply_fractional_mrope, rope_apply_mrope, rope_apply_vision_2d,
    },
    CudaBuffer, CudaContext,
};
use half::{bf16, f16};

const LONG_TOKENS: usize = 65_536; // Exceeds CUDA maxGridSize[2] (65,535).

fn upload(ctx: &CudaContext, bytes: &[u8], dims: Vec<usize>, dtype: DType) -> apxinf_core::Tensor {
    let buffer = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    buffer.copy_from_host(bytes).unwrap();
    buffer.as_tensor(dims.into(), dtype).unwrap()
}

fn download(ctx: &CudaContext, tensor: &apxinf_core::Tensor) -> Vec<u8> {
    ctx.synchronize().unwrap();
    let mut bytes = vec![0u8; tensor.size_in_bytes()];
    CudaBuffer::from_tensor(tensor)
        .unwrap()
        .copy_to_host(&mut bytes)
        .unwrap();
    bytes
}

#[test]
#[ignore = "requires a GPU"]
fn rope_apply_supports_more_than_65535_tokens() {
    let ctx = CudaContext::new(0).unwrap();
    let n_heads = 1usize;
    let head_dim = 4usize;
    let theta = 10_000.0f32;
    let last = LONG_TOKENS - 1;

    // 1. Batched 1D RoPE (F32, BF16, F16)
    let mut f32_in = vec![0.0f32; LONG_TOKENS * n_heads * head_dim];
    f32_in[0] = 1.0;
    f32_in[2] = 0.5;
    f32_in[last * head_dim] = 1.5;
    f32_in[last * head_dim + 2] = -0.75;

    let f32_bytes: Vec<u8> = f32_in.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let t_f32 = upload(&ctx, &f32_bytes, vec![LONG_TOKENS, n_heads, head_dim], DType::F32);
    let out_f32 = rope_apply_batched(&ctx, &t_f32, n_heads, head_dim, theta, 0).unwrap();
    let got_f32_bytes = download(&ctx, &out_f32);
    let got_f32: Vec<f32> = got_f32_bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    let angle = last as f32;
    let want0 = 1.5f32 * angle.cos() - (-0.75f32) * angle.sin();
    let want2 = 1.5f32 * angle.sin() + (-0.75f32) * angle.cos();
    assert!((got_f32[0] - 1.0).abs() < 1e-5);
    assert!((got_f32[2] - 0.5).abs() < 1e-5);
    assert!((got_f32[last * head_dim] - want0).abs() < 1e-4);
    assert!((got_f32[last * head_dim + 2] - want2).abs() < 1e-4);

    let bf16_bytes: Vec<u8> = f32_in
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_ne_bytes())
        .collect();
    let t_bf16 = upload(
        &ctx,
        &bf16_bytes,
        vec![LONG_TOKENS, n_heads, head_dim],
        DType::BF16,
    );
    let out_bf16 = rope_apply_batched(&ctx, &t_bf16, n_heads, head_dim, theta, 0).unwrap();
    let got_bf16_bytes = download(&ctx, &out_bf16);
    let got_bf16_last0 = bf16::from_bits(u16::from_ne_bytes(
        got_bf16_bytes[last * head_dim * 2..last * head_dim * 2 + 2]
            .try_into()
            .unwrap(),
    ))
    .to_f32();
    assert!((got_bf16_last0 - want0).abs() < 0.02);

    let f16_bytes: Vec<u8> = f32_in
        .iter()
        .flat_map(|v| f16::from_f32(*v).to_bits().to_ne_bytes())
        .collect();
    let t_f16 = upload(
        &ctx,
        &f16_bytes,
        vec![LONG_TOKENS, n_heads, head_dim],
        DType::F16,
    );
    let out_f16 = rope_apply_batched(&ctx, &t_f16, n_heads, head_dim, theta, 0).unwrap();
    let got_f16_bytes = download(&ctx, &out_f16);
    let got_f16_last0 = f16::from_bits(u16::from_ne_bytes(
        got_f16_bytes[last * head_dim * 2..last * head_dim * 2 + 2]
            .try_into()
            .unwrap(),
    ))
    .to_f32();
    assert!((got_f16_last0 - want0).abs() < 0.01);

    // 2. Multimodal RoPE (u32 and fractional f32 positions)
    let mut mrope_ids = vec![0u32; LONG_TOKENS * 3];
    mrope_ids[last * 3] = 2;
    let out_mrope =
        rope_apply_mrope(&ctx, &t_bf16, n_heads, head_dim, theta, [0, 1, 1], &mrope_ids).unwrap();
    let got_mrope = download(&ctx, &out_mrope);
    let want_mrope0 = 1.5f32 * 2.0f32.cos() - (-0.75f32) * 2.0f32.sin();
    let got_mrope_last0 = bf16::from_bits(u16::from_ne_bytes(
        got_mrope[last * head_dim * 2..last * head_dim * 2 + 2]
            .try_into()
            .unwrap(),
    ))
    .to_f32();
    assert!((got_mrope_last0 - want_mrope0).abs() < 0.02);

    let mrope_f32_ids: Vec<f32> = mrope_ids.iter().map(|&v| v as f32).collect();
    let out_frac = rope_apply_fractional_mrope(
        &ctx,
        &t_bf16,
        n_heads,
        head_dim,
        theta,
        [0, 1, 1],
        &mrope_f32_ids,
    )
    .unwrap();
    assert_eq!(download(&ctx, &out_frac), got_mrope);

    // 3. Vision 2D RoPE
    let mut vis_ids = vec![0u32; LONG_TOKENS * 2];
    vis_ids[last * 2] = 2;
    let out_vis =
        rope_apply_vision_2d(&ctx, &t_bf16, n_heads, head_dim, theta, &vis_ids).unwrap();
    let got_vis = download(&ctx, &out_vis);
    let got_vis_last0 = bf16::from_bits(u16::from_ne_bytes(
        got_vis[last * head_dim * 2..last * head_dim * 2 + 2]
            .try_into()
            .unwrap(),
    ))
    .to_f32();
    assert!((got_vis_last0 - want_mrope0).abs() < 0.02);
}
