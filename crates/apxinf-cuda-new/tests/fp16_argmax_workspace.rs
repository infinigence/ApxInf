//! Exact FP16 selection semantics and retained caller-owned workspace.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::f16;

fn output(ctx: &CudaContext) -> Result<Tensor> {
    CudaBuffer::alloc(4, ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![1]), DType::I32)
        .map_err(Error::Cuda)
}

fn winner(values: &[f16], remap: bool) -> i32 {
    let mut best = f32::NEG_INFINITY;
    let mut index = usize::MAX;
    for (i, value) in values.iter().enumerate() {
        let value = value.to_f32();
        if value > best || (value == best && i < index) {
            best = value;
            index = i;
        }
    }
    let index = if index == usize::MAX { 0 } else { index };
    if remap {
        (values.len() - 1 - index) as i32
    } else {
        index as i32
    }
}

fn fixture(n: usize, mode: usize) -> Vec<f16> {
    let mut values: Vec<_> = (0..n)
        .map(|i| f16::from_f32(((i * 17 + mode * 23) % 2001) as f32 / 100.0 - 10.0))
        .collect();
    match mode {
        1 => values.fill(f16::NAN),
        2 => values.fill(f16::NEG_INFINITY),
        3 => {
            for (i, v) in values.iter_mut().enumerate() {
                *v = f16::from_bits(if i & 1 == 0 { 0x8000 } else { 0 });
            }
            if n > 1 {
                values[0] = f16::NAN;
            }
        }
        4 => {
            values.fill(f16::NAN);
            values[n / 2] = f16::NEG_INFINITY;
        }
        5 => {
            values[n - 1] = f16::INFINITY;
            values[n / 2] = f16::INFINITY;
            values[n / 4] = f16::INFINITY;
        }
        6 => {
            for (i, v) in values.iter_mut().enumerate() {
                *v = f16::from_bits((i.wrapping_mul(31) + 797) as u16);
            }
        }
        _ => {}
    }
    values
}

#[test]
#[ignore = "exclusive SM101/14SM: exact CPU/base, remap, NaN/inf/ties, changed-input Graph and retained workspace"]
fn fp16_argmax_workspace_exact_semantics_and_graph() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    assert_eq!((ctx.caps().sm, ctx.caps().multiprocessor_count), (101, 14));
    for n in [7, 8, 9, 131711, 131712, 131713, 248319, 248320, 248321] {
        let values = fixture(n, 0);
        let logits = transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![n], &values)?)?;
        let remap_values: Vec<_> = (0..n).map(|i| (n - 1 - i) as i32).collect();
        let remap = transfers::to_cuda_on_stream(&ctx, Tensor::from_i32(vec![n], &remap_values)?)?;
        let result = output(&ctx)?;
        let baseline = output(&ctx)?;
        for mapped in [false, true] {
            let workspace = ops::ArgmaxWorkspace::new(&ctx)?;
            let launch = |workspace: &ops::ArgmaxWorkspace| {
                let mut args = ops::ArgmaxArgs::new(&logits, &result).with_workspace(workspace);
                if mapped {
                    args = args.with_remap(&remap);
                }
                ops::argmax(&ctx, args)
            };
            launch(&workspace)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            let graph = apxinf_cuda_new::capture(&ctx, || launch(&workspace))?;
            // Capture must retain the hidden partial storage after this handle
            // drops; all model inputs remain live and change between replays.
            drop(workspace);
            for mode in 0..7 {
                let values = fixture(n, mode);
                CudaBuffer::from_tensor(&logits)
                    .map_err(Error::Cuda)?
                    .copy_from_host_on(
                        &values
                            .iter()
                            .flat_map(|v| v.to_bits().to_ne_bytes())
                            .collect::<Vec<_>>(),
                        ctx.stream(),
                    )
                    .map_err(Error::Cuda)?;
                let mut args = ops::ArgmaxArgs::new(&logits, &baseline);
                if mapped {
                    args = args.with_remap(&remap);
                }
                ops::argmax(&ctx, args)?;
                graph.replay()?;
                ctx.synchronize().map_err(Error::Cuda)?;
                let expected = winner(&values, mapped);
                assert_eq!(transfers::to_cpu(&result)?.as_i32()?, &[expected]);
                assert_eq!(transfers::to_cpu(&baseline)?.as_i32()?, &[expected]);
                let actual = transfers::to_cpu(&logits)?;
                let actual: Vec<_> = actual.as_f16()?.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    actual,
                    values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(transfers::to_cpu(&remap)?.as_i32()?, remap_values);
            }
        }
    }
    for n in [131712, 248320] {
        let values = fixture(n, 6);
        let mut parent_values = vec![f16::from_bits(0xa5a5); n + 2];
        parent_values[1..n + 1].copy_from_slice(&values);
        let parent =
            transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![n + 2], &parent_values)?)?;
        let logits = CudaBuffer::from_tensor(&parent)
            .map_err(Error::Cuda)?
            .view(2, n * 2)
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![n]), DType::F16)
            .map_err(Error::Cuda)?;
        let result = output(&ctx)?;
        let workspace = ops::ArgmaxWorkspace::new(&ctx)?;
        ops::argmax(
            &ctx,
            ops::ArgmaxArgs::new(&logits, &result).with_workspace(&workspace),
        )?;
        ctx.synchronize().map_err(Error::Cuda)?;
        assert_eq!(
            transfers::to_cpu(&result)?.as_i32()?,
            &[winner(&values, false)]
        );
        let host = transfers::to_cpu(&parent)?;
        assert_eq!(
            host.as_f16()?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            parent_values
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
#[ignore = "exclusive SM101/14SM: captured selection retains input, remap and workspace"]
fn fp16_argmax_graph_retains_bindings_and_workspace() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let result = output(&ctx)?;
    let (graph, expected) = {
        let n = 131712;
        let values = fixture(n, 5);
        let expected = winner(&values, true);
        let logits = transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![n], &values)?)?;
        let remap_values: Vec<_> = (0..n).map(|i| (n - 1 - i) as i32).collect();
        let remap = transfers::to_cuda_on_stream(&ctx, Tensor::from_i32(vec![n], &remap_values)?)?;
        let workspace = ops::ArgmaxWorkspace::new(&ctx)?;
        let launch = || {
            ops::argmax(
                &ctx,
                ops::ArgmaxArgs::new(&logits, &result)
                    .with_remap(&remap)
                    .with_workspace(&workspace),
            )
        };
        launch()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        (apxinf_cuda_new::capture(&ctx, launch)?, expected)
    };
    for _ in 0..3 {
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        assert_eq!(transfers::to_cpu(&result)?.as_i32()?, &[expected]);
    }
    Ok(())
}
