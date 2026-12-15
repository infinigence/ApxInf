//! GPU oracle/guard tests for GEMM with BF16 A and block-quantized B.
//! Exercise the unified safe GEMM and prepared execution lifecycle. Model/precision/perf acceptance is
//! separate; this fixture is synthetic, including real vocab geometry only.
use apxinf_core::{DType, Device, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
#[path = "support/nvfp4_a16_independent_reference.rs"]
mod reference;
// A test helper, not a new public operator. Output clones retain the same
// device allocation while matching GEMM's caller-owned mutable output API.
fn project(
    ctx: &CudaContext,
    a: &Tensor,
    w: &Tensor,
    s: &Tensor,
    g: &Tensor,
    out: &Tensor,
) -> apxinf_core::Result<()> {
    let mut output = out.clone();
    let mut args = ops::GemmArgs::weight_only_block_quantized(a, w, s, g, &mut output);
    args.policy.online_tune = false;
    args.policy.cache_dir = Some(String::new());
    ops::gemm(ctx, args)
}
fn prepared_capture(
    ctx: &CudaContext,
    mut operation: impl FnMut() -> apxinf_core::Result<()>,
) -> apxinf_core::Result<apxinf_cuda_new::CapturedGraph> {
    let session = ops::ExecutionSession::with_capacity(256, ctx.device_id())?;
    ops::prepare_with_session(&session, &mut operation)?;
    apxinf_cuda_new::capture(ctx, || ops::with_session(&session, operation))
}
const GUARD: usize = 256;
const MAX_ABS: f64 = 0.01;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((reference::bf16(*x).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}
fn decode(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|x| f32::from_bits(u32::from(u16::from_le_bytes([x[0], x[1]])) << 16))
        .collect()
}
fn fnv(b: &[u8]) -> String {
    format!(
        "{:016x}",
        b.iter()
            .fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(*b))
                .wrapping_mul(0x100000001b3))
    )
}
struct Guarded {
    whole: Tensor,
    view: Tensor,
    initial: Vec<u8>,
}
impl Guarded {
    fn new(ctx: &CudaContext, shape: Vec<usize>, dtype: DType, payload: Vec<u8>) -> Self {
        assert_eq!(
            payload.len(),
            shape.iter().product::<usize>() * dtype.size_in_bytes()
        );
        let mut data = vec![0xa5; payload.len() + 2 * GUARD];
        data[GUARD..GUARD + payload.len()].copy_from_slice(&payload);
        let host = Tensor::from_raw(
            Shape::new(vec![data.len()]),
            DType::I8,
            Device::Cpu,
            data.clone(),
        )
        .unwrap();
        let whole = transfers::to_cuda(&host, ctx.device_id()).unwrap();
        let view = CudaBuffer::from_tensor(&whole)
            .unwrap()
            .view(GUARD, payload.len())
            .unwrap()
            .as_tensor(Shape::new(shape), dtype)
            .unwrap();
        let out = Self {
            whole,
            view,
            initial: data,
        };
        assert_eq!(out.raw(), out.initial);
        out
    }
    fn raw(&self) -> Vec<u8> {
        transfers::to_cpu(&self.whole)
            .unwrap()
            .storage()
            .as_cpu()
            .unwrap()
            .to_vec()
    }
    fn payload(&self) -> Vec<u8> {
        let b = self.raw();
        assert!(b[..GUARD]
            .iter()
            .chain(&b[b.len() - GUARD..])
            .all(|x| *x == 0xa5));
        b[GUARD..b.len() - GUARD].to_vec()
    }
    fn readonly(&self) {
        assert_eq!(self.raw(), self.initial);
    }
    fn poison(&self, ctx: &CudaContext) {
        CudaBuffer::from_tensor(&self.view)
            .unwrap()
            .memset_async(
                0xff,
                self.view.shape().numel() * self.view.dtype().size_in_bytes(),
                ctx.stream(),
            )
            .unwrap();
    }
}
struct Weight {
    n: usize,
    k: usize,
    q: Guarded,
    s: Guarded,
    g: Guarded,
}
impl Weight {
    fn new(ctx: &CudaContext, n: usize, k: usize, q: &[u8], s: &[u8], global: f32) -> Self {
        // The independent oracle uses the old tiled fixture; convert only the
        // fixture bytes to the public checkpoint-order NK representation.
        let mut canonical_q = vec![0; q.len()];
        let mut canonical_s = vec![0; s.len()];
        for row in 0..n {
            for kb in 0..k / 64 {
                let tiled = ((row / 128) * (k / 64) + kb) * 128 + row % 128;
                let canonical = row * (k / 64) + kb;
                canonical_q[canonical * 32..canonical * 32 + 32]
                    .copy_from_slice(&q[tiled * 32..tiled * 32 + 32]);
                canonical_s[canonical * 4..canonical * 4 + 4]
                    .copy_from_slice(&s[tiled * 4..tiled * 4 + 4]);
            }
        }
        Self {
            n,
            k,
            q: Guarded::new(ctx, vec![n, k / 2], DType::E2M1Pair, canonical_q),
            s: Guarded::new(ctx, vec![n, k / 16], DType::F8E4M3, canonical_s),
            g: Guarded::new(ctx, vec![1], DType::F32, global.to_le_bytes().to_vec()),
        }
    }
    fn run(&self, ctx: &CudaContext, a: &Guarded, out: &Guarded) -> apxinf_core::Result<()> {
        project(
            ctx,
            &a.view,
            &self.q.view,
            &self.s.view,
            &self.g.view,
            &out.view,
        )
    }
    fn readonly(&self) {
        self.q.readonly();
        self.s.readonly();
        self.g.readonly();
    }
}
fn check(
    w: &Weight,
    a: &Guarded,
    o: &Guarded,
    expected: &[f32],
    rows: usize,
    label: &str,
    constant: bool,
) -> Vec<u8> {
    w.readonly();
    a.readonly();
    let packed_weight_bytes = w.n * w.k / 2;
    let block_scale_bytes = w.n * w.k / 16;
    let global_scale_bytes = 4;
    let total_weight_bytes = packed_weight_bytes + block_scale_bytes + global_scale_bytes;
    let bf16_weight_bytes = w.n * w.k * 2;
    println!("WEIGHT_STORAGE N={} K={} M={rows} packed={packed_weight_bytes} block_scales={block_scale_bytes} global_scale={global_scale_bytes} total={total_weight_bytes} equivalent_bf16={bf16_weight_bytes} ratio={} scope=operator_weight_storage_only", w.n, w.k, total_weight_bytes as f64 / bf16_weight_bytes as f64);
    let raw = o.payload();
    let got = decode(&raw);
    assert_eq!(got.len(), rows * w.n);
    assert_eq!(got.len(), expected.len());
    let mut worst = 0.0f64;
    let mut row_max = vec![0.0f64; rows];
    let mut argmaxes = Vec::new();
    for row in 0..rows {
        let range = row * w.n..(row + 1) * w.n;
        let gr = &got[range.clone()];
        let er = &expected[range];
        for (&x, &y) in gr.iter().zip(er) {
            assert!(x.is_finite() && y.is_finite());
            let e = (f64::from(x) - f64::from(y)).abs();
            worst = worst.max(e);
            row_max[row] = row_max[row].max(e);
        }
        if !constant {
            assert!(
                gr.iter().any(|x| *x != gr[0]),
                "fixture output unexpectedly constant"
            );
        }
        let g = reference::argmax(gr);
        let e = reference::argmax(er);
        assert_eq!(g, e, "argmax differs in row{row}");
        argmaxes.push(g);
    }
    assert!(
        worst < MAX_ABS,
        "{label} max_abs{worst} must be strictly <{MAX_ABS}"
    );
    println!("A16-GATE label={label} N={} K={} M={rows} max_abs={worst} row_max_abs={row_max:?} argmax={argmaxes:?} output_fnv={} readonly_full=true guards=true BF16_A=true global_scale_after_dot=true performance_eligible=false",w.n,w.k,fnv(&raw));
    raw
}
fn ab_a(ctx: &CudaContext, w: &Weight, rows: usize, a: &[f32], expected: &[f32], label: &str) {
    let input = Guarded::new(ctx, vec![rows, w.k], DType::BF16, bytes(a));
    let neg = a.iter().map(|x| -*x).collect::<Vec<_>>();
    let other = Guarded::new(ctx, vec![rows, w.k], DType::BF16, bytes(&neg));
    let out = Guarded::new(
        ctx,
        vec![rows, w.n],
        DType::BF16,
        vec![0xff; rows * w.n * 2],
    );
    let bout = Guarded::new(
        ctx,
        vec![rows, w.n],
        DType::BF16,
        vec![0xff; rows * w.n * 2],
    );
    assert_ne!(
        input.view.storage().as_gpu().unwrap().ptr(),
        other.view.storage().as_gpu().unwrap().ptr()
    );
    assert_ne!(
        out.view.storage().as_gpu().unwrap().ptr(),
        bout.view.storage().as_gpu().unwrap().ptr()
    );
    w.run(ctx, &input, &out).unwrap();
    ctx.synchronize().unwrap();
    let first = check(
        w,
        &input,
        &out,
        expected,
        rows,
        &format!("{label}-A"),
        false,
    );
    w.run(ctx, &other, &bout).unwrap();
    ctx.synchronize().unwrap();
    let b_expected = expected.iter().map(|x| -*x).collect::<Vec<_>>();
    let b = check(
        w,
        &other,
        &bout,
        &b_expected,
        rows,
        &format!("{label}-B-neg"),
        false,
    );
    assert_eq!(out.payload(), first);
    out.poison(ctx);
    w.run(ctx, &input, &out).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        check(
            w,
            &input,
            &out,
            expected,
            rows,
            &format!("{label}-A-repeat"),
            false
        ),
        first
    );
    assert_eq!(bout.payload(), b);
    other.readonly();
}
#[test]
#[ignore = "GPU exclusive lock; M1..4, N128/256, K64/128/192/1984/2048/2112"]
fn packing_oracle() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let mut cases = 0;
    for n in [128, 256] {
        for k in [64, 128, 192, 1984, 2048, 2112] {
            let (q, s) = reference::packed_fixture(n, k);
            let w = Weight::new(&ctx, n, k, &q, &s, 1.0 / 128.0);
            let dense = reference::activation(4, k);
            let gold = reference::evaluate(n, k, 4, &dense, &q, &s, 1.0 / 128.0).unwrap();
            println!("A16-REF N={n} K={k} max_abs_dot={} max_l1_dot={} weight_q_fnv={} weight_scale_fnv={}",gold.max_abs_dot,gold.max_l1_dot,fnv(&q),fnv(&s));
            let mut basis = vec![0.0; 4 * k];
            for row in 0..4 {
                basis[row * k + [0, 15, 16, k - 1][row]] = 1.0;
            }
            let basis_gold = reference::evaluate(n, k, 4, &basis, &q, &s, 1.0 / 128.0).unwrap();
            for rows in 1..=4 {
                ab_a(
                    &ctx,
                    &w,
                    rows,
                    &dense[..rows * k],
                    &gold.output[..rows * n],
                    "dense",
                );
                ab_a(
                    &ctx,
                    &w,
                    rows,
                    &basis[..rows * k],
                    &basis_gold.output[..rows * n],
                    "basis",
                );
                cases += 2;
            }
        }
    }
    println!("A16-GATE small suite PASS cases={cases} executions={} threshold_strict=0.01 mathematical_reference=independent_f64 performance_eligible=false",cases*3);
}
#[test]
#[ignore = "GPU exclusive lock; actual Qwen vocab248320/K2048 geometry, synthetic immutable weights; expensive CPU F64 reference"]
fn real_vocab() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (248320, 2048);
    let (q, s) = reference::packed_fixture(n, k);
    let a = reference::activation(4, k);
    let gold = reference::evaluate(n, k, 4, &a, &q, &s, 1.0 / 128.0).unwrap();
    println!(
        "A16-REF real-vocab synthetic N={n} K={k} max_abs_dot={} max_l1_dot={} q_fnv={} sf_fnv={}",
        gold.max_abs_dot,
        gold.max_l1_dot,
        fnv(&q),
        fnv(&s)
    );
    let w = Weight::new(&ctx, n, k, &q, &s, 1.0 / 128.0);
    for rows in 1..=4 {
        ab_a(
            &ctx,
            &w,
            rows,
            &a[..rows * k],
            &gold.output[..rows * n],
            "real-vocab",
        );
    }
    println!("A16-GATE real-vocab PASS shapes=4 executions=12 all_output_elements_checked=true argmax_checked=true performance_eligible=false");
}
#[test]
#[ignore = "GPU exclusive lock; exhaustive finite weight product oracle and global F32 stage literal"]
fn finite_codes_and_global_scale() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (4096, 64);
    let mut q = vec![0; n * k / 2];
    let mut s = vec![0x38; n * k / 16];
    let finite = (0u8..=255).filter(|c| c & 0x7f != 0x7f).collect::<Vec<_>>();
    for col in 0..4064 {
        let tile = (col / 128) * 128 + col % 128;
        q[tile * 32] = ((col % 16) as u8) & 15;
        s[tile * 4] = finite[col / 16];
    }
    let mut a = vec![0.; k];
    a[0] = 1.;
    let gold = reference::evaluate(n, k, 1, &a, &q, &s, 1.0).unwrap();
    let w = Weight::new(&ctx, n, k, &q, &s, 1.0);
    let input = Guarded::new(&ctx, vec![1, k], DType::BF16, bytes(&a));
    let out = Guarded::new(&ctx, vec![1, n], DType::BF16, vec![0xff; n * 2]);
    w.run(&ctx, &input, &out).unwrap();
    ctx.synchronize().unwrap();
    let b = check(
        &w,
        &input,
        &out,
        &gold.output,
        1,
        "all4064-finite-products",
        false,
    );
    assert_eq!(b, bytes(&gold.output));
    let (n, k) = (256, 192);
    let mut q = vec![0; n * k / 2];
    let mut sf = vec![0; n * k / 16];
    q[513 * 32] = 0x50;
    sf[513 * 4] = 0x30;
    let mut a = vec![0.; 4 * k];
    for row in 0..4 {
        a[row * k + [0, 63, 64, 65][row]] = 1.;
    }
    let mut expected = vec![0.; 4 * n];
    expected[3 * n + 129] = 1.5;
    let w = Weight::new(&ctx, n, k, &q, &sf, 1.);
    let input = Guarded::new(&ctx, vec![4, k], DType::BF16, bytes(&a));
    let out = Guarded::new(&ctx, vec![4, n], DType::BF16, vec![0xff; 4 * n * 2]);
    w.run(&ctx, &input, &out).unwrap();
    ctx.synchronize().unwrap();
    let got = check(
        &w,
        &input,
        &out,
        &expected,
        4,
        "N129-K65-high-nibble-beacon",
        true,
    );
    assert_eq!(got, bytes(&expected));
    let (n, k) = (128, 64);
    let mut q = vec![0; n * k / 2];
    let s = vec![0x38; n * k / 16];
    for col in 0..n {
        for pair in 0..k / 2 {
            q[col * 32 + pair] = if pair % 2 == 0 { 0xa5 } else { 0xaa };
        }
    }
    let w = Weight::new(&ctx, n, k, &q, &s, 1.1);
    for rows in 1..=4 {
        let a = vec![1.0; rows * k];
        let input = Guarded::new(&ctx, vec![rows, k], DType::BF16, bytes(&a));
        let out = Guarded::new(&ctx, vec![rows, n], DType::BF16, vec![0xff; rows * n * 2]);
        w.run(&ctx, &input, &out).unwrap();
        ctx.synchronize().unwrap();
        let b = check(
            &w,
            &input,
            &out,
            &vec![0.0; rows * n],
            rows,
            "global-after-dot-literal",
            true,
        );
        assert!(b.iter().all(|x| *x == 0));
    }
    println!("A16-GATE finite4064 and F32-global-after-dot PASS original=0 wrongly_folded_BF16=-0.125 performance_eligible=false");
}
#[test]
#[ignore = "GPU exclusive lock; all small rows eager/graph/metadata failure gates"]
fn capture_and_validation() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (256, 2048);
    let (q, s) = reference::packed_fixture(n, k);
    let a = reference::activation(4, k);
    let gold = reference::evaluate(n, k, 4, &a, &q, &s, 1.0 / 128.0).unwrap();
    let w = Weight::new(&ctx, n, k, &q, &s, 1.0 / 128.0);
    for rows in 1..=4 {
        let input = Guarded::new(&ctx, vec![rows, k], DType::BF16, bytes(&a[..rows * k]));
        let out = Guarded::new(&ctx, vec![rows, n], DType::BF16, vec![0xff; rows * n * 2]);
        w.run(&ctx, &input, &out).unwrap();
        ctx.synchronize().unwrap();
        let b = check(
            &w,
            &input,
            &out,
            &gold.output[..rows * n],
            rows,
            "capture-warm",
            false,
        );
        let graph = prepared_capture(&ctx, || w.run(&ctx, &input, &out)).unwrap();
        for i in 0..4 {
            out.poison(&ctx);
            if i % 2 == 0 {
                graph.replay().unwrap();
            } else {
                w.run(&ctx, &input, &out).unwrap();
            }
            ctx.synchronize().unwrap();
            assert_eq!(
                check(
                    &w,
                    &input,
                    &out,
                    &gold.output[..rows * n],
                    rows,
                    if i % 2 == 0 { "graph" } else { "eager" },
                    false
                ),
                b
            );
        }
    }
    let (n, k) = (128, 128);
    let (q, s) = reference::packed_fixture(n, k);
    let w = Weight::new(&ctx, n, k, &q, &s, 1.0);
    let input = Guarded::new(&ctx, vec![1, k], DType::BF16, bytes(&vec![1.; k]));
    let before = input.raw();
    assert!(project(
        &ctx,
        &input.view,
        &w.q.view,
        &w.s.view,
        &w.g.view,
        &input.view
    )
    .is_err());
    ctx.synchronize().unwrap();
    assert_eq!(input.raw(), before);
    w.readonly();
    println!("A16-GATE capture PASS shapes=4 graph_replays=8 eager_replays=8 warmups=4 alias_reject_before_write=true performance_eligible=false");
}

#[test]
#[ignore = "Requires exclusively scheduled SM101/110 GPU; M8/16 and metadata rejection"]
fn extra_rows_and_rejections() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (128, 128);
    let (q, s) = reference::packed_fixture(n, k);
    let w = Weight::new(&ctx, n, k, &q, &s, 1.0 / 128.0);
    for rows in [5, 7, 8, 16, 17, 33] {
        let a = reference::activation(rows, k);
        let gold = reference::evaluate(n, k, rows, &a, &q, &s, 1.0 / 128.0).unwrap();
        let input = Guarded::new(&ctx, vec![rows, k], DType::BF16, bytes(&a));
        let out = Guarded::new(&ctx, vec![rows, n], DType::BF16, vec![0xff; rows * n * 2]);
        w.run(&ctx, &input, &out).unwrap();
        ctx.synchronize().unwrap();
        let eager = check(&w, &input, &out, &gold.output, rows, "extra-rows", false);
        let graph = prepared_capture(&ctx, || w.run(&ctx, &input, &out)).unwrap();
        out.poison(&ctx);
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(
            check(
                &w,
                &input,
                &out,
                &gold.output,
                rows,
                "extra-rows-graph",
                false
            ),
            eager
        );
    }
    let input = Guarded::new(&ctx, vec![1, k], DType::BF16, bytes(&vec![1.; k]));
    let out = Guarded::new(&ctx, vec![1, n], DType::BF16, vec![0x5a; n * 2]);
    let before = out.raw();
    let bad_m = Guarded::new(&ctx, vec![5, k], DType::BF16, bytes(&vec![1.; 5 * k]));
    assert!(w.run(&ctx, &bad_m, &out).is_err());
    let host = Tensor::from_bf16(vec![1, k], &vec![half::bf16::from_f32(1.0); k]).unwrap();
    assert!(project(&ctx, &host, &w.q.view, &w.s.view, &w.g.view, &out.view).is_err());
    let wrong_type = Guarded::new(&ctx, vec![1, k], DType::F32, vec![0; k * 4]);
    assert!(w.run(&ctx, &wrong_type, &out).is_err());
    let wrong_scale = Guarded::new(&ctx, vec![1, k / 64, 128, 4], DType::I8, s.clone());
    assert!(project(
        &ctx,
        &input.view,
        &w.q.view,
        &wrong_scale.view,
        &w.g.view,
        &out.view
    )
    .is_err());
    let malformed_scale = Guarded::new(&ctx, vec![s.len()], DType::F8E4M3, s.clone());
    assert!(project(
        &ctx,
        &input.view,
        &w.q.view,
        &malformed_scale.view,
        &w.g.view,
        &out.view
    )
    .is_err());
    let storage = CudaBuffer::alloc(q.len() + 16, ctx.device_id()).unwrap();
    let misaligned = storage
        .view(1, q.len())
        .unwrap()
        .as_tensor(Shape::new(vec![n, k / 2]), DType::E2M1Pair)
        .unwrap();
    assert!(project(
        &ctx,
        &input.view,
        &misaligned,
        &w.s.view,
        &w.g.view,
        &out.view
    )
    .is_err());
    // Same shape N=K ensures this fails for true overlap, not only metadata.
    assert!(w.run(&ctx, &input, &input).is_err());
    ctx.synchronize().unwrap();
    assert_eq!(out.raw(), before);
    input.readonly();
    w.readonly();
}

#[test]
#[ignore = "Requires exclusively scheduled SM101/110 GPU; captured input ownership"]
fn graph_retains_dropped_input_bindings() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (128, 128);
    let out = Guarded::new(&ctx, vec![1, n], DType::BF16, vec![0xff; n * 2]);
    let (graph, gold) = {
        let (q, s) = reference::packed_fixture(n, k);
        let a = reference::activation(1, k);
        let gold = reference::evaluate(n, k, 1, &a, &q, &s, 1.0 / 128.0).unwrap();
        let w = Weight::new(&ctx, n, k, &q, &s, 1.0 / 128.0);
        let input = Guarded::new(&ctx, vec![1, k], DType::BF16, bytes(&a));
        let graph = prepared_capture(&ctx, || w.run(&ctx, &input, &out)).unwrap();
        (graph, gold.output)
    };
    for _ in 0..3 {
        out.poison(&ctx);
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        let got = decode(&out.payload());
        let max_abs = got
            .iter()
            .zip(&gold)
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
            .fold(0.0f64, f64::max);
        assert!(max_abs < MAX_ABS, "dropped binding replay error {max_abs}");
        assert_eq!(reference::argmax(&got), reference::argmax(&gold));
    }
}

#[test]
#[ignore = "Requires exclusively scheduled SM101/110 GPU; mismatched capture stream"]
fn rejects_foreign_capture_stream() {
    let a = CudaContext::new_with_autotune(0, false).unwrap();
    let b = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (128, 64);
    let (q, s) = reference::packed_fixture(n, k);
    let w = Weight::new(&b, n, k, &q, &s, 1.0);
    let input = Guarded::new(&b, vec![1, k], DType::BF16, bytes(&vec![1.0; k]));
    let out = Guarded::new(&b, vec![1, n], DType::BF16, vec![0x5a; n * 2]);
    w.run(&b, &input, &out).unwrap();
    let before = out.raw();
    assert!(prepared_capture(&a, || w.run(&b, &input, &out)).is_err());
    b.synchronize().unwrap();
    assert_eq!(out.raw(), before);
    w.readonly();
    input.readonly();
    // A failed capture must not poison later eager launches.
    w.run(&b, &input, &out).unwrap();
    b.synchronize().unwrap();
    let gold = reference::evaluate(n, k, 1, &vec![1.0; k], &q, &s, 1.0).unwrap();
    check(
        &w,
        &input,
        &out,
        &gold.output,
        1,
        "post-invalid-capture",
        false,
    );
}

#[test]
#[ignore = "Exclusive GPU; mixed-input GEMM rejection boundaries"]
fn mixed_contract_rejections() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (n, k) = (128, 128);
    let (q, s) = reference::packed_fixture(n, k);
    let w = Weight::new(&ctx, n, k, &q, &s, 1.0);
    let a = Guarded::new(&ctx, vec![1, k], DType::BF16, bytes(&vec![1.; k]));
    let out = Guarded::new(&ctx, vec![1, n], DType::BF16, vec![0x5a; n * 2]);
    let before = out.raw();
    let bad_global = Guarded::new(&ctx, vec![2], DType::F32, vec![0; 8]);
    let flat_scales = Guarded::new(&ctx, vec![s.len()], DType::F8E4M3, s.clone());
    let aliased_global = CudaBuffer::from_tensor(&out.view)
        .unwrap()
        .view(0, 4)
        .unwrap()
        .as_tensor(Shape::new(vec![1]), DType::F32)
        .unwrap();
    for case in 0..8 {
        let mut output = out.view.clone();
        let mut args = ops::GemmArgs::weight_only_block_quantized(
            &a.view,
            &w.q.view,
            &w.s.view,
            &w.g.view,
            &mut output,
        );
        args.policy.online_tune = false;
        args.policy.cache_dir = Some(String::new());
        match case {
            0 => args.weight_layout = ops::GemmWeightLayout::Kn,
            1 => args.policy.accumulation_dtype = DType::BF16,
            2 => args.alpha = f32::NAN,
            3 => args.output_scale = 0.0,
            4 => {
                args.quantization = ops::GemmQuantization::BlockScaledWeight {
                    block_scales: &w.s.view,
                    global_scale: &w.g.view,
                    block_size: 0,
                }
            }
            5 => {
                args.quantization = ops::GemmQuantization::BlockScaledWeight {
                    block_scales: &w.s.view,
                    global_scale: &bad_global.view,
                    block_size: 16,
                }
            }
            6 => {
                args.quantization = ops::GemmQuantization::BlockScaledWeight {
                    block_scales: &flat_scales.view,
                    global_scale: &w.g.view,
                    block_size: 16,
                }
            }
            7 => {
                args.quantization = ops::GemmQuantization::BlockScaledWeight {
                    block_scales: &w.s.view,
                    global_scale: &aliased_global,
                    block_size: 16,
                }
            }
            _ => unreachable!(),
        }
        assert!(ops::gemm(&ctx, args).is_err(), "case {case} must reject");
        assert_eq!(out.raw(), before);
    }
    // Structurally valid mode with no legal native candidate: fail before write.
    for (n, k) in [(64, 128), (128, 96)] {
        let a = Guarded::new(&ctx, vec![1, k], DType::BF16, bytes(&vec![1.; k]));
        let q = Guarded::new(&ctx, vec![n, k / 2], DType::E2M1Pair, vec![0; n * k / 2]);
        let s = Guarded::new(&ctx, vec![n, k / 16], DType::F8E4M3, vec![0x38; n * k / 16]);
        let output = Guarded::new(&ctx, vec![1, n], DType::BF16, vec![0x5a; n * 2]);
        let before = output.raw();
        assert!(project(&ctx, &a.view, &q.view, &s.view, &w.g.view, &output.view).is_err());
        assert_eq!(output.raw(), before);
    }
    assert!(
        apxinf_cuda_new::capture(&ctx, || w.run(&ctx, &a, &out)).is_err(),
        "GEMM capture must not prepare a missing execution"
    );
    assert_eq!(out.raw(), before);
    w.readonly();
    a.readonly();
}

#[test]
#[ignore = "GPU exclusive lock; finite activation overflow regression"]
fn block_scale_precedes_large_activation_product() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let n = 128;
    for k in [64, 128, 1024, 2048] {
        let mut q = vec![0; n * k / 2];
        let s = vec![0x28; n * k / 16]; // E4M3 0.25.
        q[0] = 7; // FP4 +6; scaled weight is exactly 1.5.
        let w = Weight::new(&ctx, n, k, &q, &s, 1.0);
        for rows in [1, 2, 3, 4, 8, 16, 17] {
            let mut a = vec![0.; rows * k];
            let mut expected = vec![0.; rows * n];
            for row in 0..rows {
                a[row * k] = f32::from_bits(0x7e800000); // 2^126.
                expected[row * n] = f32::from_bits(0x7ec00000); // 1.5 * 2^126.
            }
            let input = Guarded::new(&ctx, vec![rows, k], DType::BF16, bytes(&a));
            let output = Guarded::new(&ctx, vec![rows, n], DType::BF16, vec![0xff; rows * n * 2]);
            w.run(&ctx, &input, &output).unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(output.payload(), bytes(&expected), "K={k} M={rows}");
            let graph = prepared_capture(&ctx, || w.run(&ctx, &input, &output)).unwrap();
            output.poison(&ctx);
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(output.payload(), bytes(&expected), "graph K={k} M={rows}");
            input.readonly();
            w.readonly();
        }
    }
}
