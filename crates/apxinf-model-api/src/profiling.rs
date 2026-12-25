//! Inference observability: host-side generation metrics and pluggable trace
//! range hooks.
//!
//! [`GenerationProfile`] measures timing metrics (TTFT/TPOT/TPS/latency) in
//! process and reports numbers itself. [`trace`] provides a zero-GPU hook so
//! backend crates (such as `mlx-signpost`) can receive named span markers from
//! portable model code without introducing cross-backend dependencies.

use std::time::{Duration, Instant};

pub mod trace {
    use std::any::Any;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::RwLock;

    pub type RangeFactory = fn(&str) -> Box<dyn Any>;

    static HAS_TRACE_HOOK: AtomicBool = AtomicBool::new(false);
    static TRACE_FACTORY: RwLock<Option<RangeFactory>> = RwLock::new(None);

    /// RAII span guard returned by [`range`]. Drops the backend marker guard
    /// (when a hook is registered) on scope exit.
    pub struct Range {
        #[allow(dead_code)]
        guard: Option<Box<dyn Any>>,
    }

    /// Install a process-wide trace range factory.
    pub fn register_range_factory(factory: RangeFactory) {
        let mut slot = TRACE_FACTORY.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(factory);
        HAS_TRACE_HOOK.store(true, Ordering::Release);
    }

    /// Open a named trace range. When no backend hook is registered, this is a
    /// single relaxed atomic load with no lock or allocation.
    #[inline]
    pub fn range(name: &str) -> Range {
        if !HAS_TRACE_HOOK.load(Ordering::Acquire) {
            return Range { guard: None };
        }
        let factory = *TRACE_FACTORY.read().unwrap_or_else(|e| e.into_inner());
        Range {
            guard: factory.map(|make| make(name)),
        }
    }
}

/// Timing profile for a single generation run.
///
/// Captures key timing points during text generation and computes
/// standard LLM inference metrics: TTFT, TPOT, TPS, and total latency.
pub struct GenerationProfile {
    start_time: Instant,
    first_token_time: Option<Instant>,
    end_time: Option<Instant>,
    excluded_time: Duration,
    input_tokens: usize,
    output_tokens: usize,
}

impl GenerationProfile {
    /// Create a new profile, recording the start time as now.
    pub fn new() -> Self {
        Self {
            start_time: Instant::now(),
            first_token_time: None,
            end_time: None,
            excluded_time: Duration::ZERO,
            input_tokens: 0,
            output_tokens: 0,
        }
    }

    /// Record the moment the first output token is ready (end of prefill).
    pub fn record_first_token(&mut self) {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
        }
    }

    /// Finalize the profile with token counts and record end time.
    pub fn finalize(&mut self, input_tokens: usize, output_tokens: usize) {
        self.end_time = Some(Instant::now());
        self.input_tokens = input_tokens;
        self.output_tokens = output_tokens;
    }

    /// Run application-side work without charging it to engine latency.
    ///
    /// Streaming callbacks commonly perform detokenization and terminal I/O;
    /// neither is part of model execution and both can otherwise inflate TPOT.
    pub fn run_unprofiled<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let output = f();
        self.excluded_time += start.elapsed();
        output
    }

    fn engine_duration(&self, start: Instant, end: Instant) -> Duration {
        end.duration_since(start).saturating_sub(self.excluded_time)
    }

    /// Time to first token (prefill duration) in milliseconds.
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_time.map(|ft| {
            (ft - self.start_time).as_nanos() as f64 / 1_000_000.0
        })
    }

    /// Time per output token (decode phase only, excluding the first token).
    /// The first token is produced by prefill; only subsequent tokens
    /// require a dedicated forward pass.
    pub fn tpot_ms(&self) -> Option<f64> {
        match (self.first_token_time, self.end_time, self.output_tokens) {
            (Some(ft), Some(et), n) if n > 1 => {
                // Decode tokens = output_tokens - 1 (first token comes "free" from prefill)
                Some(
                    self.engine_duration(ft, et).as_nanos() as f64
                        / 1_000_000.0
                        / (n - 1) as f64,
                )
            }
            _ => None,
        }
    }

    /// Generation tokens per second (decode phase only, excluding the first token).
    pub fn generation_tps(&self) -> Option<f64> {
        match (self.first_token_time, self.end_time, self.output_tokens) {
            (Some(ft), Some(et), n) if n > 1 => {
                // Decode tokens = output_tokens - 1 (first token comes "free" from prefill)
                let secs = self.engine_duration(ft, et).as_nanos() as f64 / 1_000_000_000.0;
                Some((n - 1) as f64 / secs)
            }
            _ => None,
        }
    }

    /// Total generation latency in milliseconds.
    pub fn total_latency_ms(&self) -> Option<f64> {
        self.end_time.map(|et| {
            self.engine_duration(self.start_time, et).as_nanos() as f64 / 1_000_000.0
        })
    }

    /// Number of input (prompt) tokens.
    pub fn input_tokens(&self) -> usize {
        self.input_tokens
    }

    /// Number of output (generated) tokens.
    pub fn output_tokens(&self) -> usize {
        self.output_tokens
    }

    /// Format a human-readable summary of all metrics.
    pub fn summary(&self) -> String {
        let ttft = self.ttft_ms()
            .map(|ms| format!("{ms:.1} ms"))
            .unwrap_or_else(|| "N/A".to_string());

        let tpot = self.tpot_ms()
            .map(|ms| format!("{ms:.1} ms/token"))
            .unwrap_or_else(|| "N/A".to_string());

        let gen_tps = self.generation_tps()
            .map(|tps| format!("{tps:.2} tok/s"))
            .unwrap_or_else(|| "N/A".to_string());

        let total = self.total_latency_ms()
            .map(|ms| {
                if ms >= 1000.0 {
                    format!("{:.2} s", ms / 1000.0)
                } else {
                    format!("{ms:.1} ms")
                }
            })
            .unwrap_or_else(|| "N/A".to_string());

        format!(
            "=== Generation Profile ===\n\
             Input tokens:     {}\n\
             Output tokens:    {}\n\
             TTFT:             {}\n\
             TPOT:             {}\n\
             Generation TPS:   {}\n\
             Total latency:    {}\n\
             ========================="
            ,
            self.input_tokens,
            self.output_tokens,
            ttft,
            tpot,
            gen_tps,
            total,
        )
    }
}

impl Default for GenerationProfile {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_time_is_excluded_from_engine_metrics() {
        let start = Instant::now();
        let profile = GenerationProfile {
            start_time: start,
            first_token_time: Some(start + Duration::from_millis(10)),
            end_time: Some(start + Duration::from_millis(100)),
            excluded_time: Duration::from_millis(20),
            input_tokens: 8,
            output_tokens: 3,
        };

        assert_eq!(profile.ttft_ms(), Some(10.0));
        assert_eq!(profile.tpot_ms(), Some(35.0));
        assert_eq!(profile.total_latency_ms(), Some(80.0));
    }

    #[test]
    fn trace_hook_invokes_registered_factory_and_drops_guard() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static STARTED: AtomicUsize = AtomicUsize::new(0);
        static DROPPED: AtomicUsize = AtomicUsize::new(0);
        static LAST_LEN: AtomicUsize = AtomicUsize::new(0);

        struct TestGuard;
        impl Drop for TestGuard {
            fn drop(&mut self) {
                DROPPED.fetch_add(1, Ordering::SeqCst);
            }
        }

        fn hook(name: &str) -> Box<dyn std::any::Any> {
            STARTED.fetch_add(1, Ordering::SeqCst);
            LAST_LEN.store(name.len(), Ordering::SeqCst);
            Box::new(TestGuard)
        }

        let before_start = STARTED.load(Ordering::SeqCst);
        let before_drop = DROPPED.load(Ordering::SeqCst);
        trace::register_range_factory(hook);
        {
            let _guard = trace::range("vision");
            assert_eq!(STARTED.load(Ordering::SeqCst), before_start + 1);
            assert_eq!(DROPPED.load(Ordering::SeqCst), before_drop);
            assert_eq!(LAST_LEN.load(Ordering::SeqCst), "vision".len());
        }
        assert_eq!(DROPPED.load(Ordering::SeqCst), before_drop + 1);
    }
}
