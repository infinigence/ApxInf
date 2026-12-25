//! Runtime precision policy for the exact Qwen3.5-35B-A3B implementation.
//!
//! These choices describe execution, not the on-disk checkpoint.  The same
//! ModelOpt NVFP4 checkpoint can therefore run its expert weights with BF16
//! activations (W4A16) or runtime-quantized NVFP4 activations (W4A4), and can
//! keep the target model's K/V cache in BF16, FP16, or FP8-E4M3.

use std::fmt;
use std::str::FromStr;

/// Activation precision used by the base model's NVFP4 MoE experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen35MoeActivation {
    /// Keep activations in BF16 and consume the static NVFP4 weights as W4A16.
    Bf16,
    /// Quantize activations at runtime and use the SM110 W4A4 expert kernels.
    #[default]
    Nvfp4,
}

impl Qwen35MoeActivation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

impl fmt::Display for Qwen35MoeActivation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for Qwen35MoeActivation {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            _ => Err(format!(
                "unsupported Qwen3.5 MoE activation `{value}`; use bf16 or nvfp4"
            )),
        }
    }
}

/// Storage precision used by the base target model's ten full-attention K/V caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen35KvCacheDType {
    /// Preserve normalized/rotated K and V as BF16 and execute FA2 attention.
    #[default]
    Bf16,
    /// Store numerically converted IEEE half K/V and execute half FA2 attention.
    Fp16,
    /// Quantize K and V with the checkpoint's fixed scales when appending them.
    Fp8,
    /// Compute an independent FP8 scale for each token, KV head, and K/V tensor.
    Fp8Dynamic,
}

impl Qwen35KvCacheDType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Fp8Dynamic => "fp8_dynamic",
        }
    }

    pub const fn tensor_dtype(self) -> apxinf_core::DType {
        match self {
            Self::Bf16 => apxinf_core::DType::BF16,
            Self::Fp16 => apxinf_core::DType::F16,
            Self::Fp8 | Self::Fp8Dynamic => apxinf_core::DType::F8E4M3,
        }
    }
}

impl fmt::Display for Qwen35KvCacheDType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for Qwen35KvCacheDType {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "fp16" | "f16" => Ok(Self::Fp16),
            "fp8" | "f8e4m3" => Ok(Self::Fp8),
            "fp8_dynamic" => Ok(Self::Fp8Dynamic),
            _ => Err(format!(
                "unsupported Qwen3.5 KV-cache dtype `{value}`; use bf16, fp16, fp8 or fp8_dynamic"
            )),
        }
    }
}

/// Storage precision of the separate MTP draft layer's K/V cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen35DraftKvCacheDType {
    /// Preserve the existing checkpoint-compatible unit-scale E4M3 path.
    #[default]
    Fp8,
    /// Preserve normalized and rotated draft K/V in BF16.
    Bf16,
    /// Store numerically converted IEEE half K/V for the MTP draft layer.
    Fp16,
}

impl Qwen35DraftKvCacheDType {
    pub const fn is_half(self) -> bool {
        matches!(self, Self::Bf16 | Self::Fp16)
    }
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
        }
    }

    pub const fn tensor_dtype(self) -> apxinf_core::DType {
        match self {
            Self::Fp8 => apxinf_core::DType::F8E4M3,
            Self::Bf16 => apxinf_core::DType::BF16,
            Self::Fp16 => apxinf_core::DType::F16,
        }
    }
}

impl fmt::Display for Qwen35DraftKvCacheDType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for Qwen35DraftKvCacheDType {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "fp8" | "f8e4m3" => Ok(Self::Fp8),
            "bf16" => Ok(Self::Bf16),
            "fp16" | "f16" => Ok(Self::Fp16),
            _ => Err(format!(
                "unsupported Qwen3.5 draft KV-cache dtype `{value}`; use fp8, bf16 or fp16"
            )),
        }
    }
}

/// Dense activation and unquantized operand storage. Quantized payloads are unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen35ActivationStorage {
    #[default]
    Bf16,
    Fp16,
}
impl Qwen35ActivationStorage {
    pub const fn tensor_dtype(self) -> apxinf_core::DType {
        match self {
            Self::Bf16 => apxinf_core::DType::BF16,
            Self::Fp16 => apxinf_core::DType::F16,
        }
    }
}
impl FromStr for Qwen35ActivationStorage {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "fp16" | "f16" => Ok(Self::Fp16),
            _ => Err("activation storage must be bf16 or fp16".into()),
        }
    }
}

/// Complete load-time execution policy for Qwen3.5-35B-A3B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen35ExecutionOptions {
    pub activation_storage: Qwen35ActivationStorage,
    pub moe_activation: Qwen35MoeActivation,
    pub kv_cache: Qwen35KvCacheDType,
    pub draft_kv_cache: Qwen35DraftKvCacheDType,
}

impl Qwen35ExecutionOptions {
    pub(super) fn scalar_variant(variant: Option<&str>) -> Result<Self, String> {
        match variant {
            None | Some("auto" | "bf16") => Ok(Self::default()),
            Some("fp8_dynamic") => Ok(Self {
                kv_cache: Qwen35KvCacheDType::Fp8Dynamic,
                ..Self::default()
            }),
            Some("fp16") => Ok(Self {
                activation_storage: Qwen35ActivationStorage::Fp16,
                kv_cache: Qwen35KvCacheDType::Fp16,
                // Match the shared precision policy. Scalar generation allocates no draft.
                draft_kv_cache: Qwen35DraftKvCacheDType::Fp16,
                moe_activation: Qwen35MoeActivation::Nvfp4,
            }),
            Some(other) => Err(format!("unsupported 35B model variant {other}")),
        }
    }

    pub fn validate(self) -> Result<(), String> {
        if self.activation_storage == Qwen35ActivationStorage::Fp16
            && (self.kv_cache != Qwen35KvCacheDType::Fp16
                || self.draft_kv_cache != Qwen35DraftKvCacheDType::Fp16
                || self.moe_activation != Qwen35MoeActivation::Nvfp4)
        {
            return Err(
                "FP16 activation storage requires FP16 target/draft KV and the NVFP4 MoE path"
                    .into(),
            );
        }

        if self.draft_kv_cache == Qwen35DraftKvCacheDType::Bf16
            && self.kv_cache != Qwen35KvCacheDType::Bf16
        {
            return Err("Qwen3.6 BF16 draft KV currently requires BF16 target KV".into());
        }
        if self.draft_kv_cache == Qwen35DraftKvCacheDType::Fp16
            && self.kv_cache != Qwen35KvCacheDType::Fp16
        {
            return Err("Qwen3.6 FP16 draft KV currently requires FP16 target KV".into());
        }
        Ok(())
    }

    /// The fixed Thor profile requires the validated Edge NVFP4 kernels and
    /// enough room for the largest captured verifier shape.
    fn supports_thor_decode_graphs(self, device: usize, capacity: usize) -> bool {
        #[cfg(not(any(feature = "cuda", feature = "cuda")))]
        {
            let _ = (device, capacity);
            false
        }
        #[cfg(any(feature = "cuda", feature = "cuda"))]
        {
            apxinf_cuda_new::fused_routed_moe_available()
                && device == 0
                && capacity >= super::MAX_BATCH_ROWS
                && self.moe_activation == Qwen35MoeActivation::Nvfp4
        }
    }

    pub fn uses_thor_dynamic_fp8_decode(self, device: usize, capacity: usize) -> bool {
        self.kv_cache == Qwen35KvCacheDType::Fp8Dynamic
            && self.supports_thor_decode_graphs(device, capacity)
    }

    /// BF16 target KV uses the same proven Thor capture boundary as the
    /// explicit Graph path, without selecting the dynamic-FP8-only kernels.
    pub fn uses_thor_bf16_decode_graphs(self, device: usize, sm: u32, capacity: usize) -> bool {
        matches!(
            self.kv_cache,
            Qwen35KvCacheDType::Bf16 | Qwen35KvCacheDType::Fp16
        ) && matches!(sm, 101 | 110)
            && self.supports_thor_decode_graphs(device, capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_precision_values() {
        assert_eq!("bf16".parse(), Ok(Qwen35MoeActivation::Bf16));
        assert_eq!("nvfp4".parse(), Ok(Qwen35MoeActivation::Nvfp4));
        assert_eq!("bf16".parse(), Ok(Qwen35KvCacheDType::Bf16));
        assert_eq!("fp16".parse(), Ok(Qwen35KvCacheDType::Fp16));
        assert_eq!("fp8".parse(), Ok(Qwen35KvCacheDType::Fp8));
        assert_eq!("fp8_dynamic".parse(), Ok(Qwen35KvCacheDType::Fp8Dynamic));
        assert_eq!("bf16".parse(), Ok(Qwen35DraftKvCacheDType::Bf16));
        assert_eq!("fp16".parse(), Ok(Qwen35DraftKvCacheDType::Fp16));
        assert!("fp8_dynamic".parse::<Qwen35DraftKvCacheDType>().is_err());
    }

    #[test]
    fn defaults_preserve_the_current_runtime() {
        assert_eq!(
            Qwen35ExecutionOptions::default(),
            Qwen35ExecutionOptions {
                activation_storage: super::Qwen35ActivationStorage::Bf16,
                moe_activation: Qwen35MoeActivation::Nvfp4,
                kv_cache: Qwen35KvCacheDType::Bf16,
                draft_kv_cache: Qwen35DraftKvCacheDType::Fp8,
            }
        );
    }

    #[test]
    fn bf16_draft_requires_bf16_target() {
        let mut options = Qwen35ExecutionOptions {
            activation_storage: super::Qwen35ActivationStorage::Bf16,
            draft_kv_cache: Qwen35DraftKvCacheDType::Bf16,
            ..Default::default()
        };
        assert!(options.validate().is_ok());
        options.kv_cache = Qwen35KvCacheDType::Fp8Dynamic;
        assert!(options.validate().is_err());
    }

    #[test]
    fn fp16_draft_requires_fp16_target() {
        let mut options = Qwen35ExecutionOptions {
            activation_storage: super::Qwen35ActivationStorage::Bf16,
            kv_cache: Qwen35KvCacheDType::Fp16,
            draft_kv_cache: Qwen35DraftKvCacheDType::Fp16,
            ..Default::default()
        };
        assert!(options.validate().is_ok());
        options.kv_cache = Qwen35KvCacheDType::Bf16;
        assert!(options.validate().is_err());
    }
    #[test]
    fn full_half_storage_requires_half_banks_and_native_moe() {
        let valid = Qwen35ExecutionOptions {
            activation_storage: Qwen35ActivationStorage::Fp16,
            kv_cache: Qwen35KvCacheDType::Fp16,
            draft_kv_cache: Qwen35DraftKvCacheDType::Fp16,
            moe_activation: Qwen35MoeActivation::Nvfp4,
        };
        assert!(valid.validate().is_ok());
        for kv_cache in [Qwen35KvCacheDType::Bf16, Qwen35KvCacheDType::Fp8Dynamic] {
            assert!(Qwen35ExecutionOptions { kv_cache, ..valid }
                .validate()
                .is_err());
        }
        assert!(Qwen35ExecutionOptions {
            draft_kv_cache: Qwen35DraftKvCacheDType::Fp8,
            ..valid
        }
        .validate()
        .is_err());
        assert!(Qwen35ExecutionOptions {
            moe_activation: Qwen35MoeActivation::Bf16,
            ..valid
        }
        .validate()
        .is_err());
        assert_eq!("fp16".parse(), Ok(Qwen35ActivationStorage::Fp16));
    }

    #[test]
    fn scalar_variants_bind_activation_and_kv_together() {
        for name in [None, Some("auto"), Some("bf16")] {
            assert_eq!(
                Qwen35ExecutionOptions::scalar_variant(name),
                Ok(Qwen35ExecutionOptions::default())
            );
        }
        let half = Qwen35ExecutionOptions::scalar_variant(Some("fp16")).unwrap();
        half.validate().unwrap();
        assert_eq!(half.activation_storage, Qwen35ActivationStorage::Fp16);
        assert_eq!(half.kv_cache, Qwen35KvCacheDType::Fp16);
        let dynamic = Qwen35ExecutionOptions::scalar_variant(Some("fp8_dynamic")).unwrap();
        assert_eq!(dynamic.activation_storage, Qwen35ActivationStorage::Bf16);
        assert_eq!(dynamic.kv_cache, Qwen35KvCacheDType::Fp8Dynamic);
        assert!(Qwen35ExecutionOptions::scalar_variant(Some("fp8")).is_err());
    }
}
