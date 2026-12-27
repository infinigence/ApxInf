// SPDX-License-Identifier: Apache-2.0
//! Every SM89 signature has exactly one implementation. Run it both eagerly
//! and in a graph, with identical typed inputs and independent Torch outputs.
use crate::ops::ultrafast::{Access, Binding, Element, Library, Op};
use crate::{capture, CudaBuffer, CudaContext, CUDA_TEST_LOCK};
use apxinf_core::{Error, Result};
use flate2::read::GzDecoder;
use std::io::Read;

const VECTORS: &[u8] = include_bytes!("ultrafast.torch");

fn record(op: Op, rows: usize, mut bytes: &[u8]) -> Vec<u8> {
    let key = format!("{op:?} {rows}");
    while !bytes.is_empty() {
        let end = bytes.iter().position(|&c| c == b'\n').unwrap();
        let (header, rest) = bytes.split_at(end);
        let (name, size) = std::str::from_utf8(header)
            .unwrap()
            .rsplit_once(' ')
            .unwrap();
        let (gz, next) = rest[1..].split_at(size.parse().unwrap());
        if key == name {
            let mut raw = Vec::new();
            GzDecoder::new(gz).read_to_end(&mut raw).unwrap();
            return raw;
        }
        bytes = next;
    }
    panic!("missing Torch fixture: {key}")
}

fn take<'a>(data: &mut &'a [u8], size: usize) -> &'a [u8] {
    let (value, rest) = data.split_at(size);
    *data = rest;
    value
}

fn size(data: &mut &[u8]) -> usize {
    u32::from_le_bytes(take(data, 4).try_into().unwrap()) as usize
}

fn input(data: &mut &[u8], b: &Binding) -> Vec<u8> {
    if b.access == Access::Write {
        return vec![0xa5; b.bytes().unwrap()];
    }
    let n = size(data);
    let pattern = take(data, n);
    let width = *b.shape.last().unwrap() * b.element.bytes();
    let stride = b.stride * b.element.bytes();
    let total = b.shape.iter().product::<usize>() * b.element.bytes();
    let mut logical = pattern.repeat(total.div_ceil(n));
    logical.truncate(total);
    if width == stride {
        return logical;
    }
    let mut result = vec![0xa5; b.bytes().unwrap()];
    for (dst, src) in result.chunks_mut(stride).zip(logical.chunks_exact(width)) {
        dst[..width].copy_from_slice(src);
    }
    result
}

// Every dictionary entry is 64 exact FP32 values, including the final partial block.
fn expected(data: &mut &[u8], b: &Binding) -> Vec<f32> {
    let blocks = size(data);
    let dictionary = take(data, blocks * 256);
    let count = b.shape.iter().product::<usize>();
    let mut floats = Vec::with_capacity(count);
    for _ in 0..count.div_ceil(64) {
        let start = size(data) * 256;
        floats.extend(
            dictionary[start..start + 256]
                .chunks_exact(4)
                .map(|bits| f32::from_le_bytes(bits.try_into().unwrap())),
        );
    }
    floats.truncate(count);
    floats
}

fn e4m3(bits: u8) -> f32 {
    if bits & 0x7f == 0x7f {
        return f32::NAN;
    }
    let sign = if bits & 128 == 0 { 1. } else { -1. };
    let exponent = (bits >> 3 & 15) as i32;
    let fraction = (bits & 7) as f32 / 8.;
    sign * if exponent == 0 {
        fraction / 64.
    } else {
        (1. + fraction) * 2f32.powi(exponent - 7)
    }
}

fn decode(raw: &[u8], b: &Binding) -> Vec<f32> {
    let n = b.element.bytes();
    let width = *b.shape.last().unwrap() * n;
    raw.chunks(b.stride * n)
        .flat_map(|line| line[..width].chunks_exact(n))
        .map(|x| match b.element {
            Element::Bf16 => half::bf16::from_le_bytes(x.try_into().unwrap()).to_f32(),
            Element::F32 => f32::from_le_bytes(x.try_into().unwrap()),
            Element::F64 => f64::from_le_bytes(x.try_into().unwrap()) as f32,
            Element::E4M3 => e4m3(x[0]),
            Element::I8 => x[0] as i8 as f32,
            Element::I32 => i32::from_le_bytes(x.try_into().unwrap()) as f32,
            other => panic!("unsupported output {other:?}"),
        })
        .collect()
}

fn check(op: Op, lengths: &[usize], vectors: &[u8]) -> Result<()> {
    let _lock = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let lib = Library::new(&ctx)?;
    for &rows in lengths {
        let s = op.spec(rows)?;
        let raw = record(op, rows, vectors);
        let mut data = raw.as_slice();
        let mut buffers = Vec::new();
        for b in s.args {
            let bytes = input(&mut data, b);
            let storage = CudaBuffer::alloc(bytes.len(), 0).map_err(Error::Cuda)?;
            storage
                .copy_from_host_on(&bytes, ctx.stream())
                .map_err(Error::Cuda)?;
            buffers.push(b.bind(storage)?);
        }
        let args: Vec<_> = buffers.iter().collect();
        let run = || lib.launch(op, rows, &args);
        run()?;
        let graph = capture(&ctx, run)?;
        assert!(graph.node_count()? > 0);
        let mut eager = Vec::new();
        for (b, x) in s.args.iter().zip(&buffers) {
            if b.access == Access::Read {
                continue;
            }
            let reference = expected(&mut data, b);
            let mut got = vec![0; b.bytes()?];
            x.storage()
                .copy_to_host_on(&mut got, ctx.stream())
                .map_err(Error::Cuda)?;
            eprintln!("{op:?}({rows}) {} {:?}", b.name, b.element);
            super::assert_torch_accuracy(&decode(&got, b), &reference);
            eager.push(got);
        }
        assert!(data.is_empty());
        // Reinitialize all destinations, including read-modify-write inputs.
        let mut data = raw.as_slice();
        for (b, x) in s.args.iter().zip(&buffers) {
            if b.access != Access::Read {
                x.storage()
                    .copy_from_host_on(&input(&mut data, b), ctx.stream())
                    .map_err(Error::Cuda)?;
            } else {
                let n = size(&mut data);
                take(&mut data, n);
            }
        }
        graph.replay()?;
        let mut eager = eager.into_iter();
        for (b, x) in s.args.iter().zip(&buffers) {
            if b.access == Access::Read {
                continue;
            }
            let mut got = vec![0; b.bytes()?];
            x.storage()
                .copy_to_host_on(&mut got, ctx.stream())
                .map_err(Error::Cuda)?;
            assert!(
                eager.next().is_some_and(|first| first == got),
                "{op:?}({rows}) {} changed on graph replay",
                b.name
            );
            super::assert_torch_accuracy(&decode(&got, b), &expected(&mut data, b));
        }
        assert!(data.is_empty() && eager.next().is_none());
    }
    Ok(())
}

macro_rules! candidates {
    ($($name:ident => $op:ident($($m:literal),+);)*) => {
        $(#[test]
        fn $name() -> Result<()> {
            check(Op::$op, &[$($m),+], VECTORS)
        })*
        #[test]
        fn all_signatures_have_a_reference() {
            let covered=[$(Op::$op),*];
            for s in crate::ops::ultrafast::SPECS {
                assert!(covered.contains(&s.op),"missing {:?}",s.op);
            }
        }
    };
}

candidates! {
    vision_down_all_candidates_match_torch => VisionDown(0);
    merge_up_all_candidates_match_torch => MergeUp(0);
    merge_down_all_candidates_match_torch => MergeDown(0);
    deep_norm_all_candidates_match_torch => DeepNorm(0);
    merge_gelu_all_candidates_match_torch => MergeGelu(0);
    vision_add_all_candidates_match_torch => VisionAdd(0);
    state_bias_relu_all_candidates_match_torch => StateBiasRelu(0);
    state_bias_all_candidates_match_torch => StateBias(0);
    embed_all_candidates_match_torch => Embed(149);
    first_down_all_candidates_match_torch => FirstDown(149);
    text_add_all_candidates_match_torch => TextAdd(149);
    vl_norm_all_candidates_match_torch => VlNorm(149);
    separate_all_candidates_match_torch => Separate(149);
    image_all_candidates_match_torch => Image(0);
    state_all_candidates_match_torch => State(0);
    decode_all_candidates_match_torch => Decode(0);
    pad_all_candidates_match_torch => Pad(0);
    patch_all_candidates_match_torch => Patch(0);
    vision_norm_all_candidates_match_torch => VisionNorm(0);
    vision_residual_all_candidates_match_torch => VisionResidual(0);
    vision_warm_all_candidates_match_torch => VisionWarm(0);
    vision_qkv_all_candidates_match_torch => VisionQkv(0);
    vision_attention_all_candidates_match_torch => VisionAttention(0);
    vision_out_all_candidates_match_torch => VisionOut(0);
    vision_up_all_candidates_match_torch => VisionUp(0);
    encode_all_candidates_match_torch => Encode(0);
    join_all_candidates_match_torch => Join(0);
    ada_all_candidates_match_torch => Ada(0);
    attention_out_all_candidates_match_torch => AttentionOut(0);
    pre_ff_all_candidates_match_torch => PreFf(0);
    ff_up_all_candidates_match_torch => FfUp(0);
    partial_all_candidates_match_torch => Partial(0);
    final_partial_all_candidates_match_torch => FinalPartial(0);
    merge_self_all_candidates_match_torch => MergeSelf(0);
    merge_cross_all_candidates_match_torch => MergeCross(0);
    self_qkv_all_candidates_match_torch => SelfQkv(0);
    self_attention_all_candidates_match_torch => SelfAttention(0);
    sum_all_candidates_match_torch => Sum(0);
    adaptive_all_candidates_match_torch => Adaptive(0);
    decoder_up_all_candidates_match_torch => DecoderUp(0);
    decoder_down_all_candidates_match_torch => DecoderDown(0);
    euler_all_candidates_match_torch => Euler(0);
    rotate_all_candidates_match_torch => Rotate(128, 21, 10);
    image_kv_all_candidates_match_torch => ImageKv(128);
    cross_all_candidates_match_torch => Cross(128, 21, 10);
    text_qkv_all_candidates_match_torch => TextQkv(149);
    text_out_all_candidates_match_torch => TextOut(149);
    text_up_all_candidates_match_torch => TextUp(149);
    condition_qkv_all_candidates_match_torch => ConditionQkv(149);
    condition_out_all_candidates_match_torch => ConditionOut(149);
    condition_up_all_candidates_match_torch => ConditionUp(149);
    quant_qkv_all_candidates_match_torch => QuantQkv(149);
    quant_up_all_candidates_match_torch => QuantUp(149);
    quant_out_all_candidates_match_torch => QuantOut(149);
    quant_gate_all_candidates_match_torch => QuantGate(149);
    quant_layer_norm_all_candidates_match_torch => QuantLayerNorm(149);
    quant_plain_all_candidates_match_torch => QuantPlain(149);
    quant_gelu_all_candidates_match_torch => QuantGelu(149);
    qk_norm_all_candidates_match_torch => QkNorm(149);
    causal_all_candidates_match_torch => Causal(149);
    gate_all_candidates_match_torch => Gate(149);
    inject_all_candidates_match_torch => Inject(149);
    condition_all_candidates_match_torch => Condition(149);
    text_pieces_all_candidates_match_torch => TextPieces(149);
    text_fold_all_candidates_match_torch => TextFold(149);
    condition_pieces_all_candidates_match_torch => ConditionPieces(149);
    condition_fold_all_candidates_match_torch => ConditionFold(149);
    text_kv_all_candidates_match_torch => TextKv(21, 10);
}

#[test]
#[ignore = "set APXINF_ULTRAFAST_ALL_SHAPES to the generated --all-shapes fixture"]
fn all_compiled_shapes_match_torch() -> Result<()> {
    use crate::ops::ultrafast::SPECS;
    let path = std::env::var_os("APXINF_ULTRAFAST_ALL_SHAPES").unwrap();
    let bytes = std::fs::read(path).unwrap();
    let mut seen = std::collections::HashSet::new();
    for s in SPECS {
        if seen.insert(s.op) {
            let rows = SPECS
                .iter()
                .filter(|item| item.op == s.op)
                .map(|item| item.rows)
                .collect::<Vec<_>>();
            check(s.op, &rows, &bytes)?;
        }
    }
    Ok(())
}
