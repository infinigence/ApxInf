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
}
