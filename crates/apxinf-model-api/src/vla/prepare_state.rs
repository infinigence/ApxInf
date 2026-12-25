//! Pure, GPU-free state machine for fixed-shape action-model plan lifecycles.
//!
//! Model runners drive this state machine and execute the returned
//! [`PrepareEffect`] list against their concrete backend. Keeping all cache,
//! eviction, fallback, and invalidation decisions pure makes the entire
//! control plane exhaustively testable on CPU via stateful property testing.

use super::{ExecutionMode, ExecutionPolicy, InferenceSpec, PreparationStatus};

/// Lifecycle state of a single cached/prepared inference plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrepareState {
    Empty,
    Capturing {
        spec: InferenceSpec,
        policy: ExecutionPolicy,
        generation: u64,
    },
    Ready {
        spec: InferenceSpec,
        mode: ExecutionMode,
        generation: u64,
        fallback_reason: Option<String>,
    },
    Invalidated {
        generation: u64,
    },
}

impl PrepareState {
    /// Map the internal lifecycle state to the public [`PreparationStatus`].
    pub fn status(&self) -> PreparationStatus {
        match self {
            Self::Ready {
                mode,
                fallback_reason,
                ..
            } => PreparationStatus::Ready {
                mode: *mode,
                fallback_reason: fallback_reason.clone(),
            },
            Self::Invalidated { .. } => PreparationStatus::Invalidated,
            Self::Empty | Self::Capturing { .. } => PreparationStatus::Invalidated,
        }
    }

    /// Stable diagnostic string matching [`super::ActionRuntime::execution_mode`].
    pub fn execution_mode(&self) -> &'static str {
        match self {
            Self::Empty | Self::Capturing { .. } => "unprepared",
            Self::Ready {
                mode: ExecutionMode::Graph,
                ..
            } => "graph",
            Self::Ready {
                mode: ExecutionMode::Eager,
                ..
            } => "eager",
            Self::Invalidated { .. } => "invalidated",
        }
    }

    /// Whether a GPU/device plan resource is currently live and must be dropped
    /// before allocating a replacement.
    pub fn has_live_plan(&self) -> bool {
        matches!(self, Self::Ready { .. } | Self::Capturing { .. })
    }
}

/// Control-plane inputs driving [`PrepareStateMachine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrepareEvent {
    Prepare {
        spec: InferenceSpec,
        policy: ExecutionPolicy,
    },
    Run {
        spec: InferenceSpec,
    },
    CaptureSucceeded,
    CaptureFailed {
        reason: String,
    },
    Invalidate,
    Clear,
}

/// Side effects requested by [`PrepareStateMachine::step`], in execution order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrepareEffect {
    DropPreviousPlan,
    AllocateBuffers(InferenceSpec),
    CaptureGraph(InferenceSpec),
    FallbackEager {
        spec: InferenceSpec,
        reason: String,
    },
    ExecutePlan(u64),
    Reject(String),
}

fn validate_spec(spec: InferenceSpec, max_token_len: Option<usize>) -> Result<(), String> {
    if spec.token_count == 0 {
        return Err("inference spec requires at least one token".into());
    }
    if let Some(limit) = max_token_len {
        if spec.token_count > limit {
            return Err(format!(
                "token count {} exceeds maximum {limit}",
                spec.token_count
            ));
        }
    }
    Ok(())
}

/// Pure transition function for plan lifecycle management.
///
/// Core invariants enforced on every transition:
/// 1. `ExecutionPolicy::RequireGraph` never silently degrades to eager on capture failure.
/// 2. Replacing any live plan emits `DropPreviousPlan` strictly before `AllocateBuffers`.
/// 3. Rejecting an invalid spec preserves any previously cached `Ready` plan untouched.
pub fn step(
    state: PrepareState,
    next_generation: u64,
    max_token_len: Option<usize>,
    event: PrepareEvent,
) -> (PrepareState, u64, Vec<PrepareEffect>) {
    match event {
        PrepareEvent::Prepare { spec, policy } => {
            if let Err(err) = validate_spec(spec, max_token_len) {
                return (state, next_generation, vec![PrepareEffect::Reject(err)]);
            }
            // Reject overlapping prepare while a capture is still in flight without
            // silently discarding the in-flight state.
            if matches!(state, PrepareState::Capturing { .. }) {
                return (
                    state,
                    next_generation,
                    vec![PrepareEffect::Reject(
                        "cannot prepare while graph capture is already in progress".into(),
                    )],
                );
            }

            let mut effects = Vec::new();
            if state.has_live_plan() {
                effects.push(PrepareEffect::DropPreviousPlan);
            }
            let generation = next_generation;
            let next_gen = next_generation.saturating_add(1);
            effects.push(PrepareEffect::AllocateBuffers(spec));
            match policy {
                ExecutionPolicy::Eager => (
                    PrepareState::Ready {
                        spec,
                        mode: ExecutionMode::Eager,
                        generation,
                        fallback_reason: None,
                    },
                    next_gen,
                    effects,
                ),
                ExecutionPolicy::PreferGraph | ExecutionPolicy::RequireGraph => {
                    effects.push(PrepareEffect::CaptureGraph(spec));
                    (
                        PrepareState::Capturing {
                            spec,
                            policy,
                            generation,
                        },
                        next_gen,
                        effects,
                    )
                }
            }
        }

        PrepareEvent::Run { spec } => {
            if let Err(err) = validate_spec(spec, max_token_len) {
                return (state, next_generation, vec![PrepareEffect::Reject(err)]);
            }
            match state {
                PrepareState::Ready {
                    spec: cached_spec,
                    generation,
                    ..
                } if cached_spec == spec => {
                    (state, next_generation, vec![PrepareEffect::ExecutePlan(generation)])
                }
                PrepareState::Capturing { .. } => (
                    state,
                    next_generation,
                    vec![PrepareEffect::Reject(
                        "cannot run while graph capture is in progress".into(),
                    )],
                ),
                other => {
                    let mut effects = Vec::new();
                    if other.has_live_plan() {
                        effects.push(PrepareEffect::DropPreviousPlan);
                    }
                    let generation = next_generation;
                    let next_gen = next_generation.saturating_add(1);
                    effects.push(PrepareEffect::AllocateBuffers(spec));
                    effects.push(PrepareEffect::CaptureGraph(spec));
                    (
                        PrepareState::Capturing {
                            spec,
                            policy: ExecutionPolicy::PreferGraph,
                            generation,
                        },
                        next_gen,
                        effects,
                    )
                }
            }
        }

        PrepareEvent::CaptureSucceeded => match state {
            PrepareState::Capturing {
                spec, generation, ..
            } => (
                PrepareState::Ready {
                    spec,
                    mode: ExecutionMode::Graph,
                    generation,
                    fallback_reason: None,
                },
                next_generation,
                Vec::new(),
            ),
            other => (
                other,
                next_generation,
                vec![PrepareEffect::Reject(
                    "CaptureSucceeded received when no capture was in progress".into(),
                )],
            ),
        },

        PrepareEvent::CaptureFailed { reason } => match state {
            PrepareState::Capturing {
                spec,
                policy: ExecutionPolicy::PreferGraph,
                generation,
            } => (
                PrepareState::Ready {
                    spec,
                    mode: ExecutionMode::Eager,
                    generation,
                    fallback_reason: Some(reason.clone()),
                },
                next_generation,
                vec![PrepareEffect::FallbackEager { spec, reason }],
            ),
            PrepareState::Capturing {
                policy: ExecutionPolicy::RequireGraph,
                ..
            } => (
                PrepareState::Empty,
                next_generation,
                vec![
                    PrepareEffect::DropPreviousPlan,
                    PrepareEffect::Reject(reason),
                ],
            ),
            PrepareState::Capturing {
                policy: ExecutionPolicy::Eager,
                ..
            } => (
                PrepareState::Empty,
                next_generation,
                vec![
                    PrepareEffect::DropPreviousPlan,
                    PrepareEffect::Reject(reason),
                ],
            ),
            other => (
                other,
                next_generation,
                vec![PrepareEffect::Reject(
                    "CaptureFailed received when no capture was in progress".into(),
                )],
            ),
        },

        PrepareEvent::Invalidate => match state {
            PrepareState::Ready { generation, .. } | PrepareState::Capturing { generation, .. } => (
                PrepareState::Invalidated { generation },
                next_generation,
                vec![PrepareEffect::DropPreviousPlan],
            ),
            other => (other, next_generation, Vec::new()),
        },

        PrepareEvent::Clear => {
            let effects = if state.has_live_plan() {
                vec![PrepareEffect::DropPreviousPlan]
            } else {
                Vec::new()
            };
            (PrepareState::Empty, next_generation, effects)
        }
    }
}

/// Stateful wrapper around [`step`] for convenient runner embedding.
#[derive(Clone, Debug)]
pub struct PrepareStateMachine {
    state: PrepareState,
    next_generation: u64,
    max_token_len: Option<usize>,
}

impl PrepareStateMachine {
    pub fn new(max_token_len: Option<usize>) -> Self {
        Self {
            state: PrepareState::Empty,
            next_generation: 1,
            max_token_len,
        }
    }

    pub fn state(&self) -> &PrepareState {
        &self.state
    }

    pub fn execution_mode(&self) -> &'static str {
        self.state.execution_mode()
    }

    pub fn apply(&mut self, event: PrepareEvent) -> Vec<PrepareEffect> {
        let current = std::mem::replace(&mut self.state, PrepareState::Empty);
        let (new_state, next_gen, effects) =
            step(current, self.next_generation, self.max_token_len, event);
        self.state = new_state;
        self.next_generation = next_gen;
        effects
    }

    /// Execute a `Run` event against runner-supplied side effects.
    ///
    /// If `drop_previous` fails (for example, stream synchronization fails),
    /// the state machine rolls back to its pre-event snapshot so a subsequent
    /// retry is not stuck in `Capturing`.
    ///
    /// If `build_plan` fails after the previous plan has already been dropped,
    /// the state machine transitions to `Empty` so a retry can rebuild cleanly.
    pub fn drive_run<E>(
        &mut self,
        spec: InferenceSpec,
        mut drop_previous: impl FnMut() -> Result<(), E>,
        mut build_plan: impl FnMut(InferenceSpec) -> Result<PreparationStatus, E>,
        map_reject: impl FnOnce(String) -> E,
    ) -> Result<(), E> {
        let snapshot = self.clone();
        let effects = self.apply(PrepareEvent::Run { spec });
        for effect in effects {
            match effect {
                PrepareEffect::Reject(reason) => return Err(map_reject(reason)),
                PrepareEffect::DropPreviousPlan => {
                    if let Err(err) = drop_previous() {
                        *self = snapshot;
                        return Err(err);
                    }
                }
                PrepareEffect::AllocateBuffers(_) => {}
                PrepareEffect::CaptureGraph(target_spec) => {
                    let status = match build_plan(target_spec) {
                        Ok(status) => status,
                        Err(err) => {
                            self.apply(PrepareEvent::Clear);
                            return Err(err);
                        }
                    };
                    let event = match status {
                        PreparationStatus::Ready {
                            mode: ExecutionMode::Graph,
                            ..
                        } => PrepareEvent::CaptureSucceeded,
                        PreparationStatus::Ready {
                            mode: ExecutionMode::Eager,
                            fallback_reason,
                        } => PrepareEvent::CaptureFailed {
                            reason: fallback_reason.unwrap_or_else(|| "eager fallback".into()),
                        },
                        _ => PrepareEvent::Clear,
                    };
                    self.apply(event);
                }
                PrepareEffect::FallbackEager { .. } | PrepareEffect::ExecutePlan(_) => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vla::ImageLayout;

    fn spec(tokens: usize) -> InferenceSpec {
        InferenceSpec {
            token_count: tokens,
            image_layout: Some(ImageLayout::Nhwc),
        }
    }

    #[test]
    fn require_graph_capture_failure_rejects_and_never_falls_back_to_eager() {
        let mut sm = PrepareStateMachine::new(Some(200));
        let effects = sm.apply(PrepareEvent::Prepare {
            spec: spec(16),
            policy: ExecutionPolicy::RequireGraph,
        });
        assert_eq!(
            effects,
            vec![
                PrepareEffect::AllocateBuffers(spec(16)),
                PrepareEffect::CaptureGraph(spec(16)),
            ]
        );
        let fail_effects = sm.apply(PrepareEvent::CaptureFailed {
            reason: "cudaStreamEndCapture failed".into(),
        });
        assert_eq!(
            fail_effects,
            vec![
                PrepareEffect::DropPreviousPlan,
                PrepareEffect::Reject("cudaStreamEndCapture failed".into()),
            ]
        );
        assert_eq!(*sm.state(), PrepareState::Empty);
        assert_eq!(sm.execution_mode(), "unprepared");
    }

    #[test]
    fn invalid_input_rejection_preserves_cached_ready_plan() {
        let mut sm = PrepareStateMachine::new(Some(64));
        sm.apply(PrepareEvent::Prepare {
            spec: spec(16),
            policy: ExecutionPolicy::Eager,
        });
        let ready = sm.state().clone();
        let effects = sm.apply(PrepareEvent::Run { spec: spec(0) });
        assert!(matches!(effects.as_slice(), [PrepareEffect::Reject(_)]));
        assert_eq!(*sm.state(), ready);

        let effects_over = sm.apply(PrepareEvent::Run { spec: spec(65) });
        assert!(matches!(effects_over.as_slice(), [PrepareEffect::Reject(_)]));
        assert_eq!(*sm.state(), ready);
    }

    #[test]
    fn replacing_plan_drops_previous_before_allocating() {
        let mut sm = PrepareStateMachine::new(Some(200));
        sm.apply(PrepareEvent::Prepare {
            spec: spec(16),
            policy: ExecutionPolicy::Eager,
        });
        let effects = sm.apply(PrepareEvent::Prepare {
            spec: spec(32),
            policy: ExecutionPolicy::PreferGraph,
        });
        assert_eq!(
            effects,
            vec![
                PrepareEffect::DropPreviousPlan,
                PrepareEffect::AllocateBuffers(spec(32)),
                PrepareEffect::CaptureGraph(spec(32)),
            ]
        );
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }

        fn random_spec(&mut self, max_token_len: usize) -> InferenceSpec {
            let token_count = match self.gen_range(8) {
                0 => 0,                  // invalid: zero tokens
                1 => max_token_len + 1,  // invalid: exceeds max_token_len
                2 => max_token_len + 17, // invalid: far over limit
                _ => 1 + self.gen_range(max_token_len),
            };
            let image_layout = match self.gen_range(3) {
                0 => None,
                1 => Some(ImageLayout::Nhwc),
                _ => Some(ImageLayout::Nchw),
            };
            InferenceSpec {
                token_count,
                image_layout,
            }
        }

        fn random_policy(&mut self) -> ExecutionPolicy {
            match self.gen_range(3) {
                0 => ExecutionPolicy::Eager,
                1 => ExecutionPolicy::PreferGraph,
                _ => ExecutionPolicy::RequireGraph,
            }
        }

        fn random_event(&mut self, max_token_len: usize) -> PrepareEvent {
            match self.gen_range(10) {
                0..=2 => PrepareEvent::Prepare {
                    spec: self.random_spec(max_token_len),
                    policy: self.random_policy(),
                },
                3..=5 => PrepareEvent::Run {
                    spec: self.random_spec(max_token_len),
                },
                6 => PrepareEvent::CaptureSucceeded,
                7 => PrepareEvent::CaptureFailed {
                    reason: format!("synthetic capture failure #{}", self.gen_range(100)),
                },
                8 => PrepareEvent::Invalidate,
                _ => PrepareEvent::Clear,
            }
        }
    }

    #[test]
    fn stateful_pbt_100k_random_sequences_preserve_all_invariants() {
        const SEQUENCES: u64 = 2_000;
        const STEPS_PER_SEQ: usize = 50;
        const MAX_TOKEN_LEN: usize = 32;

        let mut total_steps = 0usize;
        for seed in 0..SEQUENCES {
            let mut rng = SplitMix64(seed.wrapping_add(0xA5A5_5A5A_1234_5678));
            let mut sm = PrepareStateMachine::new(Some(MAX_TOKEN_LEN));
            let mut live_plans: i32 = 0;
            let mut last_generation: u64 = 0;

            for step_idx in 0..STEPS_PER_SEQ {
                let prev_state = sm.state().clone();
                let had_live_plan = prev_state.has_live_plan();
                let event = rng.random_event(MAX_TOKEN_LEN);
                let effects = sm.apply(event.clone());
                let next_state = sm.state().clone();
                total_steps += 1;

                // Apply resource-accounting oracle to verify live plan count is always 0 or 1.
                for effect in &effects {
                    match effect {
                        PrepareEffect::DropPreviousPlan => live_plans -= 1,
                        PrepareEffect::AllocateBuffers(_) => live_plans += 1,
                        _ => {}
                    }
                    assert!(
                        live_plans == 0 || live_plans == 1,
                        "seed={seed} step={step_idx} event={event:?}: live_plans={live_plans} (2x leak or double-drop!)"
                    );
                }
                assert_eq!(
                    live_plans == 1,
                    next_state.has_live_plan(),
                    "seed={seed} step={step_idx} event={event:?}: oracle live_plans={live_plans} disagrees with state={next_state:?}"
                );

                // Invariant 1: RequireGraph capture failure NEVER degrades to Eager.
                if matches!(
                    (&prev_state, &event),
                    (
                        PrepareState::Capturing {
                            policy: ExecutionPolicy::RequireGraph,
                            ..
                        },
                        PrepareEvent::CaptureFailed { .. }
                    )
                ) {
                    assert!(
                        !effects
                            .iter()
                            .any(|e| matches!(e, PrepareEffect::FallbackEager { .. })),
                        "seed={seed} step={step_idx}: RequireGraph emitted FallbackEager!"
                    );
                    assert!(
                        !matches!(
                            next_state,
                            PrepareState::Ready {
                                mode: ExecutionMode::Eager,
                                ..
                            }
                        ),
                        "seed={seed} step={step_idx}: RequireGraph degraded to Ready(Eager)!"
                    );
                    assert!(
                        effects.iter().any(|e| matches!(e, PrepareEffect::Reject(_))),
                        "seed={seed} step={step_idx}: RequireGraph failure must emit Reject!"
                    );
                }

                // Invariant 2: Replacing a live plan ALWAYS drops before allocating.
                let alloc_pos = effects
                    .iter()
                    .position(|e| matches!(e, PrepareEffect::AllocateBuffers(_)));
                if let Some(alloc_idx) = alloc_pos {
                    if had_live_plan {
                        let drop_idx = effects
                            .iter()
                            .position(|e| matches!(e, PrepareEffect::DropPreviousPlan))
                            .expect("replacing live plan must emit DropPreviousPlan");
                        assert!(
                            drop_idx < alloc_idx,
                            "seed={seed} step={step_idx}: DropPreviousPlan ({drop_idx}) must precede AllocateBuffers ({alloc_idx})"
                        );
                    }
                    // Generation strictly advances on every new allocation.
                    let current_gen = match next_state {
                        PrepareState::Ready { generation, .. }
                        | PrepareState::Capturing { generation, .. } => generation,
                        _ => panic!("AllocateBuffers must land in Ready or Capturing"),
                    };
                    assert!(current_gen > last_generation);
                    last_generation = current_gen;
                }

                // Invariant 3: Rejecting an invalid spec preserves cached Ready plan untouched.
                let invalid_spec = match &event {
                    PrepareEvent::Prepare { spec, .. } | PrepareEvent::Run { spec } => {
                        spec.token_count == 0 || spec.token_count > MAX_TOKEN_LEN
                    }
                    _ => false,
                };
                if invalid_spec {
                    assert!(
                        matches!(effects.as_slice(), [PrepareEffect::Reject(_)]),
                        "seed={seed} step={step_idx}: invalid spec must only emit Reject, got {effects:?}"
                    );
                    assert_eq!(
                        next_state, prev_state,
                        "seed={seed} step={step_idx}: invalid spec mutated cached state!"
                    );
                }

                // Invariant 4: ExecutePlan only fires for matching Ready spec and generation.
                for effect in &effects {
                    if let PrepareEffect::ExecutePlan(gen_id) = effect {
                        let PrepareEvent::Run { spec: req_spec } = &event else {
                            panic!("ExecutePlan emitted outside Run event");
                        };
                        match &next_state {
                            PrepareState::Ready {
                                spec: cached_spec,
                                generation,
                                ..
                            } => {
                                assert_eq!(cached_spec, req_spec);
                                assert_eq!(generation, gen_id);
                            }
                            other => panic!("ExecutePlan emitted in non-Ready state {other:?}"),
                        }
                    }
                }
            }
        }
        assert_eq!(total_steps, (SEQUENCES as usize) * STEPS_PER_SEQ);
    }

    #[test]
    fn drive_run_sync_failure_rolls_back_and_allows_retry() {
        let mut sm = PrepareStateMachine::new(Some(64));
        sm.drive_run::<String>(
            spec(16),
            || Ok(()),
            |_| {
                Ok(PreparationStatus::Ready {
                    mode: ExecutionMode::Graph,
                    fallback_reason: None,
                })
            },
            |reason| reason,
        )
        .unwrap();
        let ready = sm.state().clone();

        let err = sm
            .drive_run::<String>(
                spec(32),
                || Err("sync failed".into()),
                |_| panic!("build_plan must not run when drop_previous fails"),
                |reason| reason,
            )
            .unwrap_err();
        assert_eq!(err, "sync failed");
        assert_eq!(*sm.state(), ready);

        sm.drive_run::<String>(
            spec(32),
            || Ok(()),
            |_| {
                Ok(PreparationStatus::Ready {
                    mode: ExecutionMode::Graph,
                    fallback_reason: None,
                })
            },
            |reason| reason,
        )
        .unwrap();
        assert!(matches!(
            sm.state(),
            PrepareState::Ready {
                spec: s,
                mode: ExecutionMode::Graph,
                ..
            } if *s == spec(32)
        ));
    }

    #[test]
    fn drive_run_build_failure_after_drop_clears_and_allows_retry() {
        let mut sm = PrepareStateMachine::new(Some(64));
        sm.drive_run::<String>(
            spec(16),
            || Ok(()),
            |_| {
                Ok(PreparationStatus::Ready {
                    mode: ExecutionMode::Graph,
                    fallback_reason: None,
                })
            },
            |reason| reason,
        )
        .unwrap();

        let err = sm
            .drive_run::<String>(
                spec(32),
                || Ok(()),
                |_| Err("capture boom".into()),
                |reason| reason,
            )
            .unwrap_err();
        assert_eq!(err, "capture boom");
        assert_eq!(*sm.state(), PrepareState::Empty);

        sm.drive_run::<String>(
            spec(32),
            || Ok(()),
            |_| {
                Ok(PreparationStatus::Ready {
                    mode: ExecutionMode::Eager,
                    fallback_reason: Some("fallback".into()),
                })
            },
            |reason| reason,
        )
        .unwrap();
        assert!(matches!(
            sm.state(),
            PrepareState::Ready {
                spec: s,
                mode: ExecutionMode::Eager,
                ..
            } if *s == spec(32)
        ));
    }
}
