//! Independent literal checks through the FP16 compatibility entry used by
//! qwen35_gdn_prefill. Graph replay must observe changed input and history.
use super::gdn_conv_prepare;
use crate::{capture, transfers, CudaBuffer, CudaContext};
use apxinf_core::{DType, Shape, Tensor};

const CHANNELS: usize = 8192;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 32;
const DIM: usize = 128;
const GUARD: usize = 256;

fn words(values: impl IntoIterator<Item = u16>) -> Vec<u8> {
    values.into_iter().flat_map(u16::to_le_bytes).collect()
}

struct Guarded {
    whole: Tensor,
    view: Tensor,
    initial: Vec<u8>,
}

impl Guarded {
    fn new(ctx: &CudaContext, payload: Vec<u8>, shape: Vec<usize>, dtype: DType) -> Self {
        assert_eq!(
            payload.len(),
            shape.iter().product::<usize>() * dtype.size_in_bytes()
        );
        let mut initial = vec![0xa5; payload.len() + 2 * GUARD];
        initial[GUARD..GUARD + payload.len()].copy_from_slice(&payload);
        let buffer = CudaBuffer::alloc(initial.len(), ctx.device_id()).unwrap();
        ctx.synchronize().unwrap();
        buffer.copy_from_host_on(&initial, ctx.stream()).unwrap();
        let whole = buffer
            .as_tensor(Shape::new(vec![initial.len()]), DType::I8)
            .unwrap();
        let view = buffer
            .view(GUARD, payload.len())
            .unwrap()
            .as_tensor(Shape::new(shape), dtype)
            .unwrap();
        Self {
            whole,
            view,
            initial,
        }
    }

    fn write(&self, ctx: &CudaContext, payload: &[u8]) {
        assert_eq!(payload.len() + 2 * GUARD, self.initial.len());
        ctx.synchronize().unwrap();
        CudaBuffer::from_tensor(&self.view)
            .unwrap()
            .copy_from_host_on(payload, ctx.stream())
            .unwrap();
    }

    fn check(&self, payload: Option<&[u8]>) {
        let actual = transfers::to_cpu(&self.whole).unwrap();
        let actual = actual.storage().as_cpu().unwrap();
        assert_eq!(&actual[..GUARD], &self.initial[..GUARD]);
        assert_eq!(
            &actual[actual.len() - GUARD..],
            &self.initial[self.initial.len() - GUARD..]
        );
        assert_eq!(
            &actual[GUARD..actual.len() - GUARD],
            payload.unwrap_or(&self.initial[GUARD..self.initial.len() - GUARD])
        );
    }
}

#[test]
#[ignore = "exclusive SM101/14SM; FP16 temporal4, causal carry, final window, changed-input Graph and guards"]
fn fp16_conv_prepare_causal_literals_and_graph() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    assert_eq!((ctx.caps().sm, ctx.caps().multiprocessor_count), (101, 14));
    for tokens in [64usize, 4096] {
        let input = Guarded::new(
            &ctx,
            vec![0; tokens * CHANNELS * 2],
            vec![tokens, CHANNELS],
            DType::F16,
        );
        let weight = Guarded::new(
            &ctx,
            words((0..CHANNELS).flat_map(|_| [0x3c00, 0x4000, 0x4400, 0x4800])),
            vec![CHANNELS, 4],
            DType::F16,
        );
        let window = Guarded::new(
            &ctx,
            vec![0; CHANNELS * 4 * 2],
            vec![CHANNELS, 4],
            DType::F16,
        );
        let decay = Guarded::new(
            &ctx,
            vec![0; tokens * VALUE_HEADS * 4],
            vec![tokens, VALUE_HEADS],
            DType::F32,
        );
        let q = Guarded::new(
            &ctx,
            vec![0xcd; tokens * KEY_HEADS * DIM * 2],
            vec![tokens, KEY_HEADS, DIM],
            DType::F16,
        );
        let k = Guarded::new(
            &ctx,
            vec![0xcd; tokens * KEY_HEADS * DIM * 2],
            vec![tokens, KEY_HEADS, DIM],
            DType::F16,
        );
        let v = Guarded::new(
            &ctx,
            vec![0xcd; tokens * VALUE_HEADS * DIM * 2],
            vec![tokens, VALUE_HEADS, DIM],
            DType::F16,
        );
        let alpha = Guarded::new(
            &ctx,
            vec![0xcd; tokens * VALUE_HEADS * 4],
            vec![tokens, VALUE_HEADS],
            DType::F32,
        );
        let run = || {
            gdn_conv_prepare(
                &ctx,
                &input.view,
                &weight.view,
                &window.view,
                &q.view,
                &k.view,
                &v.view,
                &decay.view,
                &alpha.view,
                tokens,
                KEY_HEADS,
                VALUE_HEADS,
                1e-6,
            )
        };
        // Initialize the native device capability cache before capture.
        run().unwrap();
        ctx.synchronize().unwrap();
        let graph = capture(&ctx, run).unwrap();
        for carry in [true, false] {
            for last_input in [false, true] {
                let mut input_bits = vec![0u16; tokens * CHANNELS];
                if last_input {
                    input_bits[(tokens - 1) * CHANNELS..].fill(0x3c00);
                }
                let input_bytes = words(input_bits);
                let history = if carry {
                    [0x4880, 0x3c00, 0x4000, 0x4400]
                } else {
                    [0; 4]
                };
                let history_bytes = words((0..CHANNELS).flat_map(|_| history));
                input.write(&ctx, &input_bytes);
                window.write(&ctx, &history_bytes);
                graph.replay().unwrap();
                ctx.synchronize().unwrap();
                // Independent literals, not output from another CUDA helper:
                // history [9,1,2,4] yields sums21/10/4, then FP16 SiLU
                // 21/10/3.927734375. A final unit input yields SiLU(8).
                let qk = words((0..tokens).flat_map(|row| {
                    std::iter::repeat_n(
                        if (carry && row < 3) || (last_input && row == tokens - 1) {
                            0x2da8
                        } else {
                            0
                        },
                        KEY_HEADS * DIM,
                    )
                }));
                let expected_v = words((0..tokens).flat_map(|row| {
                    std::iter::repeat_n(
                        if carry && row < 3 {
                            [0x4d40, 0x4900, 0x43db][row]
                        } else if last_input && row == tokens - 1 {
                            0x47ff
                        } else {
                            0
                        },
                        VALUE_HEADS * DIM,
                    )
                }));
                let final_window = words(
                    (0..CHANNELS).flat_map(|_| [0, 0, 0, if last_input { 0x3c00 } else { 0 }]),
                );
                let expected_alpha: Vec<u8> = std::iter::repeat_n(1.0f32, tokens * VALUE_HEADS)
                    .flat_map(f32::to_le_bytes)
                    .collect();
                input.check(Some(&input_bytes));
                weight.check(None);
                decay.check(None);
                q.check(Some(&qk));
                k.check(Some(&qk));
                v.check(Some(&expected_v));
                alpha.check(Some(&expected_alpha));
                window.check(Some(&final_window));
            }
        }
        // Validation must reject before enqueue or state writeback.
        assert!(gdn_conv_prepare(
            &ctx,
            &input.view,
            &weight.view,
            &window.view,
            &q.view,
            &k.view,
            &v.view,
            &decay.view,
            &alpha.view,
            tokens,
            KEY_HEADS,
            VALUE_HEADS,
            f32::NAN
        )
        .is_err());
        let final_window = words((0..CHANNELS).flat_map(|_| [0, 0, 0, 0x3c00]));
        window.check(Some(&final_window));
        drop(graph);
    }
}
