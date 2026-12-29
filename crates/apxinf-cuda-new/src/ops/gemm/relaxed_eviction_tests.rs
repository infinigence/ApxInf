//! Relaxed-session eviction soundness (review §8 R9).
//!
//! `ExecutionKey` is split into [`Shape`] (everything that decides the
//! prepared plan) and [`Pooled`] (arena addresses that do not recur across
//! traversals). Eviction drops a cached entry when `shape` matches and the
//! full key does not. These tests pin that contract: a key may only differ in
//! `Pooled` for eviction to fire, and any `Shape` field must block it.

use super::{ExecutionKey, Pooled, Shape};

fn spec() -> crate::ffi::abi::gemm::Spec {
    // All-`Copy` POD; a zeroed value is a valid `Spec` for key identity only.
    unsafe { std::mem::zeroed() }
}

fn shape() -> Shape {
    Shape {
        spec: spec(),
        device: 0,
        b: 0x1000,
        b_version: 7,
        b_is_immutable: 1,
        bias: 0x2000,
        a_scales: 0,
        b_scales: 0,
        a_block_scales: 0,
        b_block_scales: 0,
        stream: 0x3000,
        alpha: 1.0f32.to_bits(),
        output_scale: 1.0f32.to_bits(),
        workspace_limit: 1 << 26,
        graph_safe: true,
        deterministic: false,
        online_tune: false,
        allow_fallback: true,
        cache_dir: None,
    }
}

fn pooled(a: usize, residual: usize, output: usize) -> Pooled {
    Pooled {
        a,
        residual,
        output,
    }
}

fn key(a: usize, residual: usize, output: usize) -> ExecutionKey {
    ExecutionKey {
        shape: shape(),
        pooled: pooled(a, residual, output),
    }
}

#[test]
fn differing_only_in_pooled_addresses_shares_the_execution_shape() {
    let first = key(0x10_0000, 0, 0x20_0000);
    let second = key(0x30_0000, 0, 0x40_0000);
    assert_ne!(first, second, "pooled addresses must still key the cache");
    assert!(
        first.same_execution_shape(&second),
        "a stale entry bound to different pooled addresses must be evictable"
    );
}

#[test]
fn every_shape_field_blocks_eviction() {
    let base = key(0x10_0000, 0, 0x20_0000);

    let mut mutated: Vec<(&str, ExecutionKey)> = Vec::new();

    let mut k = base.clone();
    k.shape.spec.m = 1;
    mutated.push(("spec", k));

    let mut k = base.clone();
    k.shape.device = 1;
    mutated.push(("device", k));

    let mut k = base.clone();
    k.shape.b = 0x9999;
    mutated.push(("b", k));

    let mut k = base.clone();
    k.shape.b_version = 8;
    mutated.push(("b_version", k));

    let mut k = base.clone();
    k.shape.b_is_immutable = 0;
    mutated.push(("b_is_immutable", k));

    let mut k = base.clone();
    k.shape.bias = 0x9999;
    mutated.push(("bias", k));

    let mut k = base.clone();
    k.shape.a_scales = 0x9999;
    mutated.push(("a_scales", k));

    let mut k = base.clone();
    k.shape.b_scales = 0x9999;
    mutated.push(("b_scales", k));

    let mut k = base.clone();
    k.shape.a_block_scales = 0x9999;
    mutated.push(("a_block_scales", k));

    let mut k = base.clone();
    k.shape.b_block_scales = 0x9999;
    mutated.push(("b_block_scales", k));

    let mut k = base.clone();
    k.shape.stream = 0x9999;
    mutated.push(("stream", k));

    let mut k = base.clone();
    k.shape.alpha = 2.0f32.to_bits();
    mutated.push(("alpha", k));

    let mut k = base.clone();
    k.shape.output_scale = 0.5f32.to_bits();
    mutated.push(("output_scale", k));

    let mut k = base.clone();
    k.shape.workspace_limit = 1;
    mutated.push(("workspace_limit", k));

    let mut k = base.clone();
    k.shape.graph_safe = false;
    mutated.push(("graph_safe", k));

    let mut k = base.clone();
    k.shape.deterministic = true;
    mutated.push(("deterministic", k));

    let mut k = base.clone();
    k.shape.online_tune = true;
    mutated.push(("online_tune", k));

    let mut k = base.clone();
    k.shape.allow_fallback = false;
    mutated.push(("allow_fallback", k));

    let mut k = base.clone();
    k.shape.cache_dir = Some("/tmp/cache".into());
    mutated.push(("cache_dir", k));

    for (field, candidate) in mutated {
        assert!(
            !base.same_execution_shape(&candidate),
            "`{field}` is part of the execution shape; eviction must not ignore it"
        );
    }
}
