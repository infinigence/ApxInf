use std::ffi::CString;

use apxinf_core::{DType, Result};

use super::contracts::{alignment, invalid, Normalized};
use super::{
    execution, kv_cache_attention, AttentionMask, AttentionNumerics, KvCacheAttentionArgs,
};
use crate::ffi::abi::{attention as abi, status};
use crate::CudaContext;

/// Causal BF16 KV attention with the arithmetic of independent single-row calls.
///
/// Q must have batch one and one to four right-aligned query rows. The backend
/// may combine rows only when the actual scalar recipe has a qualified exact
/// reduction profile; otherwise it executes prefix-limited single-row calls.
/// Static lengths and all bindings must be prepared before Graph capture, as
/// for ordinary static KV attention. Inputs remain read-only.
pub fn kv_cache_attention_scalar_order(
    ctx: &CudaContext,
    args: KvCacheAttentionArgs<'_>,
) -> Result<()> {
    if args.decode_meta.is_some()
        || args.mask != AttentionMask::Causal
        || args.numerics != AttentionNumerics::Flexible
        || args.query.dtype() != DType::BF16
    {
        return Err(invalid(
            "scalar-order KV attention requires static causal BF16 flexible inputs",
        ));
    }
    // Validate the complete ranges and all output aliases before any enqueue.
    let normalized = kv_cache_attention::normalize(ctx, args)?;
    let spec = normalized.spec;
    if spec.batch != 1
        || !(1..=4).contains(&spec.query_tokens)
        || spec.query_start + spec.query_tokens != spec.key_tokens
    {
        return Err(invalid(
            "scalar-order KV attention requires batch-1 right-aligned queries with 1..4 rows",
        ));
    }
    let mut row = 0;
    while row < spec.query_tokens {
        // Equal key-tile extent preserves every scalar row's split/reduction
        // schedule. This physical grouping rule is private to the backend.
        let position = spec.query_start + row;
        let group = (spec.query_tokens - row).min(64 - position % 64);
        if group > 1 {
            let mut child = prefix_child(&normalized, row, group);
            child.spec.numerics = abi::NUMERICS_SCALAR_ROWS;
            if compatible(ctx, &child)? {
                execution::execute(ctx, child)?;
                row += group;
                continue;
            }
        }
        execution::execute(ctx, prefix_child(&normalized, row, 1))?;
        row += 1;
    }
    Ok(())
}

fn prefix_child(base: &Normalized, row: i64, rows: i64) -> Normalized {
    let mut spec = base.spec;
    spec.query_tokens = rows;
    spec.query_start += row;
    spec.key_tokens = spec.query_start + rows;
    spec.key_capacity = spec.key_tokens;
    let bytes = row as usize * spec.query_heads as usize * spec.head_dim as usize * 2;
    let mut bindings = base.bindings;
    // The whole logical span was checked by normalize; these non-dereferencing
    // pointer offsets select contiguous query/output rows of retained storage.
    bindings.query = bindings.query.cast::<u8>().wrapping_add(bytes).cast();
    bindings.output = bindings.output.cast::<u8>().wrapping_add(bytes).cast();
    spec.q_alignment = alignment(bindings.query);
    spec.output_alignment = alignment(bindings.output.cast_const());
    Normalized {
        spec,
        policy: base.policy.clone(),
        bindings,
        storage: base.storage.clone(),
        resources: base.resources.clone(),
    }
}

fn compatible(ctx: &CudaContext, child: &Normalized) -> Result<bool> {
    let cache = child
        .policy
        .cache_dir
        .as_ref()
        .map(|path| CString::new(path.as_str()))
        .transpose()
        .map_err(|_| invalid("cache path contains NUL"))?;
    let policy = abi::Policy {
        workspace_limit: child.policy.workspace_limit as u64,
        online_tune: child.policy.online_tune as u32,
        allow_fallback: child.policy.allow_fallback as u32,
        graph_safe: child.policy.graph_safe as u32,
        deterministic: child.policy.deterministic as u32,
        cache_dir: cache
            .as_ref()
            .map_or(std::ptr::null(), |path| path.as_ptr()),
    };
    let mut compatible = 0;
    unsafe {
        status::check(abi::apxinf_attention_scalar_rows_compatible(
            ctx.runtime(),
            &child.spec,
            &policy,
            &child.bindings,
            &mut compatible,
        ))?;
    }
    Ok(compatible != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{capture, ops, transfers, CudaBuffer};
    use apxinf_core::{Shape, Tensor};
    use half::bf16;

    fn zeros(ctx: &CudaContext, shape: Vec<usize>) -> Tensor {
        CudaBuffer::alloc_zeros_async(
            shape.iter().product::<usize>() * 2,
            ctx.device_id(),
            ctx.stream(),
        )
        .unwrap()
        .as_tensor(Shape::new(shape), DType::BF16)
        .unwrap()
    }
    fn view(t: &Tensor, offset: usize, shape: Vec<usize>) -> Tensor {
        CudaBuffer::from_tensor(t)
            .unwrap()
            .view(offset * 2, shape.iter().product::<usize>() * 2)
            .unwrap()
            .as_tensor(Shape::new(shape), DType::BF16)
            .unwrap()
    }
    fn bytes(t: &Tensor) -> Vec<u8> {
        let b = CudaBuffer::from_tensor(t).unwrap();
        let mut v = vec![0; b.len()];
        b.copy_to_host(&mut v).unwrap();
        v
    }
    fn fill(ctx: &CudaContext, t: &Tensor, seed: u32, live: usize) -> Vec<u8> {
        let count = t.shape().dims().iter().product::<usize>();
        let mut s = seed;
        let v: Vec<bf16> = (0..count)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                if i >= live {
                    bf16::from_bits(0x7fc1)
                } else {
                    bf16::from_f32((s as i32 as f32) / 1073741824.0)
                }
            })
            .collect();
        transfers::copy_cpu_to_cuda_on_stream(
            ctx,
            Tensor::from_bf16(t.shape().dims().to_vec(), &v).unwrap(),
            t,
        )
        .unwrap();
        ctx.synchronize().unwrap();
        bytes(t)
    }
    fn policy(
        ctx: &CudaContext,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        valid: usize,
        start: usize,
    ) -> Result<Normalized> {
        let mut a = KvCacheAttentionArgs::new(q, k, v, out);
        a.valid_key_tokens = valid;
        a.query_start = start;
        a.policy.online_tune = std::env::var_os("APXINF_SCALAR_ORDER_PREPARE").is_some();
        a.policy.allow_fallback = false;
        kv_cache_attention::normalize(ctx, a)
    }
    fn run(
        ctx: &CudaContext,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        valid: usize,
        start: usize,
    ) -> Result<()> {
        let mut a = KvCacheAttentionArgs::new(q, k, v, out);
        a.valid_key_tokens = valid;
        a.query_start = start;
        a.policy.online_tune = std::env::var_os("APXINF_SCALAR_ORDER_PREPARE").is_some();
        a.policy.allow_fallback = false;
        kv_cache_attention_scalar_order(ctx, a)
    }

    #[test]
    #[ignore = "exclusive CUDA; separate prepare then strict frozen-recipe process"]
    fn scalar_order_matches_m1_and_changed_graph() {
        let recipes = std::env::var("APXINF_SCALAR_ORDER_RECIPES")
            .expect("explicit private recipe directory");
        let ctx = CudaContext::new_with_recipe_options(
            0,
            std::env::var_os("APXINF_SCALAR_ORDER_PREPARE").is_some(),
            Some(recipes),
        )
        .unwrap();
        let mut fast = 0;
        for rows in [2, 3, 4] {
            for end in [32, 8128, 8132, 8191, 8192, 8193, 8321] {
                let q = zeros(&ctx, vec![1, 4, 16, 256]);
                let k = zeros(&ctx, vec![1, end + 17, 2, 256]);
                let v = zeros(&ctx, vec![1, end + 17, 2, 256]);
                let guarded = zeros(&ctx, vec![rows * 4096 + 64]);
                CudaBuffer::from_tensor(&guarded)
                    .unwrap()
                    .fill_async(0x4a, ctx.stream())
                    .unwrap();
                let mut out = view(&guarded, 32, vec![1, rows, 16, 256]);
                ctx.synchronize().unwrap();
                let before_guard = bytes(&guarded);
                let query = view(&q, 0, vec![1, rows, 16, 256]);
                let mut reference = zeros(&ctx, vec![1, rows, 16, 256]);
                let session = ops::ExecutionSession::with_capacity(1 << 20, 0).unwrap();
                let mut graph = None;
                for seed in [83u32, 7291, 17801] {
                    let qb = fill(&ctx, &q, seed, rows * 4096);
                    let kb = fill(&ctx, &k, seed + 177, end * 512);
                    let vb = fill(&ctx, &v, seed + 838, end * 512);
                    for row in 0..rows {
                        let valid = end - rows + row + 1;
                        let qr = view(&query, row * 4096, vec![1, 1, 16, 256]);
                        let kr = view(&k, 0, vec![1, valid, 2, 256]);
                        let vr = view(&v, 0, vec![1, valid, 2, 256]);
                        let mut r = view(&reference, row * 4096, vec![1, 1, 16, 256]);
                        execution::execute(
                            &ctx,
                            policy(&ctx, &qr, &kr, &vr, &mut r, valid, valid - 1).unwrap(),
                        )
                        .unwrap();
                    }
                    let base = policy(&ctx, &query, &k, &v, &mut out, end, end - rows).unwrap();
                    if end == 8132 {
                        let mut child = prefix_child(&base, 0, rows as i64);
                        child.spec.numerics = abi::NUMERICS_SCALAR_ROWS;
                        assert!(
                            compatible(&ctx, &child).unwrap(),
                            "required actual M1 split5 recipe is missing or domain unqualified"
                        );
                        fast += 1;
                    }
                    run(&ctx, &query, &k, &v, &mut out, end, end - rows).unwrap();
                    ctx.synchronize().unwrap();
                    assert_eq!(
                        bytes(&out),
                        bytes(&reference),
                        "eager rows={rows} K={end} seed={seed}"
                    );
                    if graph.is_none() {
                        session
                            .prepare(|| run(&ctx, &query, &k, &v, &mut out, end, end - rows))
                            .unwrap();
                        graph = Some(
                            capture(&ctx, || {
                                session.run(|| run(&ctx, &query, &k, &v, &mut out, end, end - rows))
                            })
                            .unwrap(),
                        );
                    }
                    graph.as_ref().unwrap().replay().unwrap();
                    ctx.synchronize().unwrap();
                    assert_eq!(
                        bytes(&out),
                        bytes(&reference),
                        "changed Q/K/V Graph rows={rows} K={end}"
                    );
                    assert_eq!(bytes(&q), qb);
                    assert_eq!(bytes(&k), kb);
                    assert_eq!(bytes(&v), vb);
                    let guarded_bytes = bytes(&guarded);
                    assert_eq!(&guarded_bytes[..64], &before_guard[..64]);
                    assert_eq!(
                        &guarded_bytes[guarded_bytes.len() - 64..],
                        &before_guard[before_guard.len() - 64..]
                    );
                }
                // Captured executions own their buffers independently of the
                // preparation session, including the packed provider scratch.
                drop(session);
                graph.as_ref().unwrap().replay().unwrap();
                ctx.synchronize().unwrap();
                assert_eq!(bytes(&out), bytes(&reference));
                let original = bytes(&query);
                let mut alias = query.clone();
                assert!(run(&ctx, &query, &k, &v, &mut alias, end, end - rows).is_err());
                assert_eq!(bytes(&query), original);
                let original = bytes(&out);
                let mut a = KvCacheAttentionArgs::new(&query, &k, &v, &mut out);
                a.valid_key_tokens = end;
                a.query_start = end - rows;
                a.mask = AttentionMask::None;
                assert!(kv_cache_attention_scalar_order(&ctx, a).is_err());
                assert_eq!(bytes(&out), original);
                let mut a = KvCacheAttentionArgs::new(&query, &k, &v, &mut out);
                a.valid_key_tokens = end;
                a.query_start = end - rows;
                a.numerics = AttentionNumerics::Stable;
                assert!(kv_cache_attention_scalar_order(&ctx, a).is_err());
                assert_eq!(bytes(&out), original);
            }
        }
        assert_eq!(fast, 9);
    }
}
