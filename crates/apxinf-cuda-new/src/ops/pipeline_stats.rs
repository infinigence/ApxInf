//! Operator-cache diagnostics for relaxed execution sessions.
//!
//! Counts, per operator kind, how many prepares hit the relaxed session
//! cache, how many missed it, and how many stale entries relaxed eviction
//! dropped. Only counters — no behaviour depends on them.

use std::sync::atomic::{AtomicU64, Ordering};

static GEMM_HIT: AtomicU64 = AtomicU64::new(0);
static GEMM_MISS: AtomicU64 = AtomicU64::new(0);
static GEMM_EVICTED: AtomicU64 = AtomicU64::new(0);
static ATTENTION_HIT: AtomicU64 = AtomicU64::new(0);
static ATTENTION_MISS: AtomicU64 = AtomicU64::new(0);
static ATTENTION_EVICTED: AtomicU64 = AtomicU64::new(0);

pub fn record_gemm_hit() {
    GEMM_HIT.fetch_add(1, Ordering::Relaxed);
}

pub fn record_gemm_miss() {
    GEMM_MISS.fetch_add(1, Ordering::Relaxed);
}

pub fn record_gemm_evicted(count: u64) {
    GEMM_EVICTED.fetch_add(count, Ordering::Relaxed);
}

pub fn record_attention_hit() {
    ATTENTION_HIT.fetch_add(1, Ordering::Relaxed);
}

pub fn record_attention_miss() {
    ATTENTION_MISS.fetch_add(1, Ordering::Relaxed);
}

pub fn record_attention_evicted(count: u64) {
    ATTENTION_EVICTED.fetch_add(count, Ordering::Relaxed);
}

/// Returns `(hit, miss, evicted)` since the previous call and resets them.
pub fn take_gemm() -> (u64, u64, u64) {
    (
        GEMM_HIT.swap(0, Ordering::Relaxed),
        GEMM_MISS.swap(0, Ordering::Relaxed),
        GEMM_EVICTED.swap(0, Ordering::Relaxed),
    )
}

/// Returns `(hit, miss, evicted)` since the previous call and resets them.
pub fn take_attention() -> (u64, u64, u64) {
    (
        ATTENTION_HIT.swap(0, Ordering::Relaxed),
        ATTENTION_MISS.swap(0, Ordering::Relaxed),
        ATTENTION_EVICTED.swap(0, Ordering::Relaxed),
    )
}
