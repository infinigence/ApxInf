//! Host-facing identity of one MiniMax-H3 family.
//!
//! The shared scaffolding is one implementation, but a message or an environment variable still has
//! to name the family that emitted it, so each family passes its own profile instead of the shared
//! code hard-coding a name.

/// What differs between the families on host-facing surfaces: the label of messages and the
/// environment variables a deployment sets.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FamilyProfile {
    /// Name used in host messages: `MiniMax-H3` or `MiniMax-H3-Image`.
    pub label: &'static str,
    /// Environment variable that selects text-encoder page-locking: `0`/`off`, `1`/`on` or unset.
    pub text_pin_env: &'static str,
}
