use apxinf_core::{DType, Device, Error, Result, Tensor};
use std::ops::Range;

use crate::ffi::abi::gemm as abi;
use crate::{CudaBuffer, CudaContext};

/// Caller-managed version of an immutable GEMM weight allocation.
///
/// A version is meaningful together with the weight tensor's allocation
/// identity. Supplying it asserts that the allocation's contents will not be
/// changed while a prepared execution using that version is alive. Increment
/// the version before preparing again after changing the contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightVersion(u64);

impl WeightVersion {
    pub const fn new(version: u64) -> Self {
        Self(version)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug)]
pub struct GemmPolicy {
    /// Accumulation precision is part of the GEMM key, not a candidate detail.
    pub accumulation_dtype: DType,
    /// Provider-neutral numerical behavior required by the caller.
    pub numerics: GemmNumerics,
    pub workspace_limit: usize,
    pub online_tune: bool,
    pub allow_fallback: bool,
    pub graph_safe: bool,
    pub deterministic: bool,
    /// None uses the context's hardware/toolkit directory; Some("") disables disk caching.
    pub cache_dir: Option<String>,
}

impl Default for GemmPolicy {
    fn default() -> Self {
        Self {
            accumulation_dtype: DType::F32,
            numerics: GemmNumerics::Default,
            workspace_limit: 256 * 1024 * 1024,
            online_tune: true,
            allow_fallback: true,
            graph_safe: true,
            // cublasLt-native-fp8+custom-epilogue and cublasLt-native-nvfp4 are
            // both registered deterministic=false (adapters/gemm/candidates.cpp),
            // so with this at false the FP8 attention projections are free to
            // return different bits on identical inputs. Setting
            // APXINF_GEMM_DETERMINISTIC restricts the candidate set to the
            // implementations that promise bit-reproducibility (cutlass-fp8,
            // cutlass-nvfp4-blockscaled).
            deterministic: std::env::var_os("APXINF_GEMM_DETERMINISTIC").is_some(),
            cache_dir: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GemmNumerics {
    #[default]
    Default,
    /// Preserve the established shared-cuBLAS BF16 reduction path. This is a
    /// semantic constraint; native dispatch still owns the provider choice.
    LegacyCublas,
    /// NK BF16 GEMM+bias with ordered BF16 pair products, round-to-odd FP32
    /// pair/accumulator sums, then one FP32 bias addition and BF16 output.
    PairwiseBf16Odd,
}

/// Parameters common to the GEMM semantic operators.
///
/// Additional operands belong to their semantic operator Args instead of this
/// common contract, so invalid fused combinations cannot be expressed.
pub struct GemmArgs<'a> {
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    /// Canonical row-major output `[M, N]`. GEMM mutates this tensor.
    pub out: &'a mut Tensor,
    pub quantization: GemmQuantization<'a>,
    pub weight_layout: GemmWeightLayout,
    pub alpha: f32,
    pub output_scale: f32,
    pub policy: GemmPolicy,
    /// Explicit opt-in for candidate-specific prepared-weight caching.
    ///
    /// `None` means the weight may change between launches, so candidates
    /// must not retain a transformed copy. The token never replaces allocation
    /// identity: both the tensor address and this version identify a prepared
    /// weight.
    pub weight_version: Option<WeightVersion>,
    pub repacked_weight: Option<&'a super::RepackedWeight>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GemmWeightLayout {
    #[default]
    Kn,
    /// Physical checkpoint layout `[N, K]`, used by W8A8 and packed NVFP4.
    OutputMajor,
    /// Backend-prepared NVFP4 code/scale blocks. Construct with
    /// `GemmArgs::prepared_weight_only`; tensor extents stay logical [N,K/2].
    Nvfp4N128K64,
    /// Physical `[K, 2N]` projection with each gate tile immediately followed
    /// by the matching up tile. The tile width is an operand-layout property;
    /// candidates decide whether they support the requested width.
    GateUpPairs { pair_width: usize },
}

/// Quantization contract for the operands supplied to one GEMM call.
///
/// Inputs in the FP8 and W8A8 variants are already quantized. Dynamic
/// quantization is intentionally not represented until a candidate can perform
/// it as part of the operation.
#[derive(Clone, Copy)]
pub enum GemmQuantization<'a> {
    /// Ordinary floating-point GEMM. FP8 is excluded because its scale
    /// semantics must be explicit.
    None,
    /// Pre-quantized FP8 inputs with per-row A scales and per-channel B scales.
    Fp8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
    },
    /// Pre-quantized INT8 inputs with per-row A scales and per-channel B scales.
    W8A8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
    },
    /// FP8 inputs whose values already include the intended scaling.
    /// This supports existing FP8 kernels which do not consume scale tensors.
    Fp8UnitScale,
    /// Weight-only block quantization: BF16 A and packed E2M1 B [N,K/2].
    /// Scales are canonical row-major E4M3 [N,K/block_size]; global_scale is
    /// device F32 [1], applied after the FP32 dot. A is never requantized.
    /// The current native baseline requires SM101/110, N%128=0 and K%64=0;
    /// unsupported devices/geometries fail candidate selection without writes.
    BlockScaledWeight {
        block_scales: &'a Tensor,
        global_scale: &'a Tensor,
        block_size: u32,
    },
    /// Pre-quantized NVFP4 inputs: both operands are packed E2M1 and carry one
    /// unsigned-E4M3 scale per `block_size` elements along K.
    ///
    /// Any per-tensor scale a checkpoint stores alongside the block scales
    /// (ModelOpt's `weight_scale_2` and `input_scale`) multiplies the whole
    /// projection, so it belongs in `alpha` rather than in this contract:
    /// `alpha = input_scale * weight_scale_2`. Keeping it out of the Spec is
    /// also what lets one tuned recipe serve every layer.
    ///
    /// The scale tensors must already be in the layout the candidate expects,
    /// which is not a plain `[rows, K/block_size]` array. Building them is a
    /// load-time responsibility, not a per-call one.
    Nvfp4 {
        a_block_scales: &'a Tensor,
        b_block_scales: &'a Tensor,
        block_size: u32,
    },
}

impl<'a> GemmArgs<'a> {
    /// BF16 A [M,K] times checkpoint-order packed E2M1 B [N,K/2].
    /// No caller-side activation quantization or provider-specific packing.
    pub fn weight_only_block_quantized(
        a: &'a Tensor,
        b: &'a Tensor,
        block_scales: &'a Tensor,
        global_scale: &'a Tensor,
        out: &'a mut Tensor,
    ) -> Self {
        let mut args = Self::new(a, b, out);
        args.quantization = GemmQuantization::BlockScaledWeight {
            block_scales,
            global_scale,
            block_size: 16,
        };
        args.weight_layout = GemmWeightLayout::OutputMajor;
        args
    }

    /// BF16 GEMM using a shared, load-time prepared NVFP4 representation.
    /// Preparation never quantizes A; device global_scale stays live.
    pub fn prepared_weight_only(
        a: &'a Tensor,
        weight: &'a super::PreparedBlockScaledWeight,
        global_scale: &'a Tensor,
        out: &'a mut Tensor,
    ) -> Self {
        let mut args = Self::weight_only_block_quantized(
            a,
            &weight.qweight,
            &weight.block_scales,
            global_scale,
            out,
        );
        args.weight_layout = GemmWeightLayout::Nvfp4N128K64;
        args
    }

    /// Create a GEMM with canonical contiguous row-major inputs:
    /// `a=[M,K]`, `b=[K,N]`, and `out=[M,N]`.
    pub fn new(a: &'a Tensor, b: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            a,
            b,
            out,
            quantization: GemmQuantization::None,
            weight_layout: GemmWeightLayout::Kn,
            alpha: 1.0,
            output_scale: 1.0,
            policy: GemmPolicy::default(),
            weight_version: None,
            repacked_weight: None,
        }
    }

    /// Construct a GEMM whose quantized operands carry one scale per A row
    /// and B output channel. The operand dtype selects FP8 versus INT8 while
    /// the public entry point remains format-neutral.
    pub fn row_channel_quantized(
        a: &'a Tensor,
        row_scales: &'a Tensor,
        b: &'a Tensor,
        channel_scales: &'a Tensor,
        out: &'a mut Tensor,
    ) -> Self {
        let (quantization, accumulation_dtype) = if a.dtype() == DType::I8 {
            (
                GemmQuantization::W8A8 {
                    row_scales,
                    channel_scales,
                },
                DType::I32,
            )
        } else {
            (
                GemmQuantization::Fp8 {
                    row_scales,
                    channel_scales,
                },
                DType::F32,
            )
        };
        let policy = GemmPolicy {
            accumulation_dtype,
            ..GemmPolicy::default()
        };
        Self {
            a,
            b,
            out,
            quantization,
            weight_layout: GemmWeightLayout::Kn,
            alpha: 1.0,
            output_scale: 1.0,
            policy,
            weight_version: None,
            repacked_weight: None,
        }
    }

    /// Assert that `b` is immutable for the lifetime of prepared executions
    /// created from these arguments and attach its caller-managed version.
    /// This does not permit packing in place; use `with_repacked_weight` to opt
    /// into implementations requiring a prepared physical weight layout.
    pub fn with_immutable_weight(mut self, version: WeightVersion) -> Self {
        self.weight_version = Some(version);
        self
    }

    /// Consume a W8A8 checkpoint weight stored physically as `[N, K]`.
    pub fn with_output_major_weight(mut self) -> Self {
        self.weight_layout = GemmWeightLayout::OutputMajor;
        self
    }

    /// Use model-owned layout state. All consumers of B must use this state.
    pub fn with_repacked_weight(mut self, weight: &'a super::RepackedWeight) -> Self {
        self.repacked_weight = Some(weight);
        self.weight_version = Some(WeightVersion::new(0));
        self
    }

    /// NVFP4 GEMM over packed E2M1 operands with per-block E4M3 scales.
    ///
    /// `alpha` carries the product of the per-tensor scales; pass 1.0 when the
    /// operands are already absolutely scaled.
    pub fn block_quantized(
        a: &'a Tensor,
        a_block_scales: &'a Tensor,
        b: &'a Tensor,
        b_block_scales: &'a Tensor,
        block_size: u32,
        alpha: f32,
        out: &'a mut Tensor,
    ) -> Self {
        Self {
            a,
            b,
            out,
            quantization: GemmQuantization::Nvfp4 {
                a_block_scales,
                b_block_scales,
                block_size,
            },
            weight_layout: GemmWeightLayout::OutputMajor,
            alpha,
            output_scale: 1.0,
            policy: GemmPolicy::default(),
            weight_version: None,
            repacked_weight: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Semantic {
    Gemm = 0,
    GemmBiasGelu = 1,
    GemmGeglu = 2,
    GemmBias = 3,
    GemmBiasResidual = 4,
    GemmSwiGlu = 5,
    GemmGeluExact = 6,
    GemmRelu2 = 7,
}

#[cfg(test)]
impl Semantic {
    /// Every public L3 operator semantic that must be documented in
    /// `cuda-operator.md`.
    pub(crate) const ALL: &'static [Self] = &[
        Self::Gemm,
        Self::GemmBias,
        Self::GemmBiasGelu,
        Self::GemmGeglu,
        Self::GemmBiasResidual,
        Self::GemmSwiGlu,
        Self::GemmGeluExact,
        Self::GemmRelu2,
    ];

    /// Stable identifier used by the operator catalog's machine-readable
    /// markers. Keep this exhaustive so adding a semantic requires choosing a
    /// documentation identifier.
    pub(crate) const fn doc_id(self) -> &'static str {
        match self {
            Self::Gemm => "gemm",
            Self::GemmBias => "gemm_bias",
            Self::GemmBiasGelu => "gemm_bias_gelu",
            Self::GemmGeglu => "gemm_geglu",
            Self::GemmBiasResidual => "gemm_bias_residual",
            Self::GemmSwiGlu => "gemm_swiglu",
            Self::GemmGeluExact => "gemm_gelu_exact",
            Self::GemmRelu2 => "gemm_relu2",
        }
    }
}

pub(crate) struct Normalized {
    pub spec: abi::Spec,
    pub policy: GemmPolicy,
    pub bindings: abi::Bindings,
    pub storage: Vec<CudaBuffer>,
    pub repacked_weight: Option<super::RepackedWeight>,
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

pub(crate) fn dtype(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3 => Ok(3),
        DType::I8 => Ok(4),
        DType::I32 => Ok(5),
        DType::E2M1Pair => Ok(6),
    }
}

fn required_bytes(dtype: DType, shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |bytes, dimension| {
            bytes.checked_mul(*dimension)
        })
        .ok_or_else(|| invalid("GEMM size overflow"))
}

const MAX_RECORDED_ALIGNMENT: usize = 256;

fn alignment_class(ptr: *const std::ffi::c_void) -> u32 {
    let address = ptr as usize;
    if address == 0 {
        0
    } else {
        (1usize
            << address
                .trailing_zeros()
                .min(MAX_RECORDED_ALIGNMENT.trailing_zeros())) as u32
    }
}

fn checked_device_range(ptr: *mut std::ffi::c_void, len: usize) -> Result<Range<usize>> {
    let start = ptr as usize;
    if len != 0 && start == 0 {
        return Err(invalid("GEMM storage has a null device pointer"));
    }
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("GEMM storage address range overflow"))?;
    Ok(start..end)
}

fn reject_output_overlap(
    output: &CudaBuffer,
    output_bytes: usize,
    input: &CudaBuffer,
    input_bytes: usize,
    input_name: &str,
) -> Result<()> {
    let output = checked_device_range(output.ptr(), output_bytes)?;
    let input = checked_device_range(input.ptr(), input_bytes)?;
    if output.start < input.end && input.start < output.end {
        return Err(invalid(format!(
            "GEMM output storage overlaps read-only {input_name} storage"
        )));
    }
    Ok(())
}

pub(crate) fn tensor_storage(
    ctx: &CudaContext,
    tensor: &Tensor,
    expected_dtype: DType,
    expected_shape: &[usize],
) -> Result<CudaBuffer> {
    if tensor.device() != Device::Cuda(ctx.device_id())
        || tensor.dtype() != expected_dtype
        || tensor.shape().dims() != expected_shape
    {
        return Err(invalid("GEMM tensor device/dtype/shape mismatch"));
    }
    let expected_bytes = required_bytes(expected_dtype, expected_shape)?;
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.len() < expected_bytes {
        return Err(invalid("GEMM storage is too small"));
    }
    let dtype_alignment = expected_dtype.size_in_bytes();
    if (buffer.ptr() as usize) % dtype_alignment != 0 {
        return Err(invalid(format!(
            "GEMM tensor storage is not aligned to its {}-byte dtype",
            dtype_alignment
        )));
    }
    Ok(buffer)
}

pub(crate) fn normalize<'a>(
    ctx: &CudaContext,
    args: GemmArgs<'a>,
    semantic: Semantic,
    bias: Option<&Tensor>,
) -> Result<Normalized> {
    normalize_fused(ctx, args, semantic, bias, None)
}

pub(crate) fn normalize_bias_residual<'a>(
    ctx: &CudaContext,
    args: GemmArgs<'a>,
    bias: Option<&'a Tensor>,
    residual: &'a Tensor,
) -> Result<Normalized> {
    normalize_fused(ctx, args, Semantic::GemmBiasResidual, bias, Some(residual))
}

fn normalize_fused<'a>(
    ctx: &CudaContext,
    args: GemmArgs<'a>,
    semantic: Semantic,
    bias: Option<&Tensor>,
    residual: Option<&Tensor>,
) -> Result<Normalized> {
    if semantic == Semantic::GemmGeluExact
        && (args.a.dtype() != DType::BF16
            || args.b.dtype() != DType::BF16
            || args.out.dtype() != DType::BF16
            || !matches!(args.quantization, GemmQuantization::None)
            || args.weight_layout != GemmWeightLayout::Kn
            || args.alpha != 1.0
            || args.output_scale != 1.0)
    {
        return Err(invalid(
            "exact staged GELU GEMM requires BF16, KN weights, no quantization and unit scales",
        ));
    }
    if semantic == Semantic::GemmRelu2
        && (args.a.dtype() != DType::BF16
            || args.b.dtype() != DType::BF16
            || args.out.dtype() != DType::BF16
            || !matches!(args.quantization, GemmQuantization::None)
            || !matches!(
                args.weight_layout,
                GemmWeightLayout::Kn | GemmWeightLayout::OutputMajor
            )
            || args.alpha != 1.0
            || args.output_scale != 1.0)
    {
        return Err(invalid(
            "staged relu2 GEMM requires BF16, KN or output-major weights, no quantization and unit scales",
        ));
    }
    let a_shape = args.a.shape().dims();
    let b_shape = args.b.shape().dims();
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(invalid("GEMM requires rank-2 tensors"));
    }
    let nvfp4 = matches!(args.quantization, GemmQuantization::Nvfp4 { .. });
    let weight_only = matches!(
        args.quantization,
        GemmQuantization::BlockScaledWeight { .. }
    );
    let (output_major, gate_up_pair_width) = match args.weight_layout {
        GemmWeightLayout::Kn => (false, None),
        GemmWeightLayout::OutputMajor | GemmWeightLayout::Nvfp4N128K64 => (true, None),
        GemmWeightLayout::GateUpPairs { pair_width } => (false, Some(pair_width)),
    };
    if args.weight_layout == GemmWeightLayout::Nvfp4N128K64
        && (!weight_only || b_shape[0] % 128 != 0 || a_shape[1] % 64 != 0)
    {
        return Err(invalid(
            "prepared NVFP4 layout requires weight-only GEMM, N%128=0 and K%64=0",
        ));
    }
    // Public storage is deliberately canonical and candidate-independent.
    // Candidates may transpose or pack internally while preparing an execution.
    //
    // NVFP4 is the one contract whose canonical storage is not `A=[M,K]`,
    // `B=[K,N]`: both operands are packed two-values-per-byte along K, and the
    // weight is stored `[N, K/2]`. That is how the checkpoint already stores it
    // and what the block-scaled kernel consumes, so demanding the usual [K,N]
    // orientation would force a transpose that buys nothing.
    let (m, k) = if nvfp4 {
        (a_shape[0], a_shape[1] * 2)
    } else {
        (a_shape[0], a_shape[1])
    };
    let (weight_k, n) = if nvfp4 {
        (b_shape[1] * 2, b_shape[0])
    } else if weight_only {
        (
            b_shape[1]
                .checked_mul(2)
                .ok_or_else(|| invalid("packed weight K overflow"))?,
            b_shape[0],
        )
    } else if output_major {
        (b_shape[1], b_shape[0])
    } else {
        (b_shape[0], b_shape[1])
    };
    if k != weight_k
        || m == 0
        || n == 0
        || k == 0
        || m > i32::MAX as usize
        || n > i32::MAX as usize
        || k > i32::MAX as usize
    {
        return Err(invalid("invalid GEMM dimensions"));
    }
    if matches!(semantic, Semantic::GemmGeglu | Semantic::GemmSwiGlu) && n % 2 != 0 {
        return Err(invalid("gated GEMM requires an even projection width"));
    }
    if (semantic == Semantic::GemmSwiGlu) != gate_up_pair_width.is_some() {
        return Err(invalid(
            "gate/up-pair weight layout is required only by GEMM+SwiGLU",
        ));
    }
    if semantic == Semantic::GemmSwiGlu
        && (gate_up_pair_width != Some(256)
            || args.a.dtype() != DType::BF16
            || args.b.dtype() != DType::BF16
            || args.out.dtype() != DType::BF16
            || n % 512 != 0
            || args.alpha != 1.0
            || args.output_scale != 1.0)
    {
        return Err(invalid(
            "pair-interleaved SwiGLU requires BF16, 256-column gate/up pairs, and unit scales",
        ));
    }
    if !args.alpha.is_finite() || !args.output_scale.is_finite() || args.output_scale <= 0.0 {
        return Err(invalid("invalid GEMM scales"));
    }
    if args.policy.numerics == GemmNumerics::LegacyCublas
        && (semantic != Semantic::Gemm
            || !matches!(args.quantization, GemmQuantization::None)
            || args.weight_layout != GemmWeightLayout::Kn
            || args.a.dtype() != DType::BF16
            || args.b.dtype() != DType::BF16
            || args.out.dtype() != DType::BF16
            || args.alpha != 1.0
            || args.output_scale != 1.0)
    {
        return Err(invalid(
            "legacy cuBLAS numerics require unit-scale canonical BF16 GEMM",
        ));
    }
    if args.policy.numerics == GemmNumerics::PairwiseBf16Odd
        && (semantic != Semantic::GemmBias
            || !matches!(args.quantization, GemmQuantization::None)
            || args.weight_layout != GemmWeightLayout::OutputMajor
            || args.a.dtype() != DType::BF16
            || args.b.dtype() != DType::BF16
            || args.out.dtype() != DType::BF16
            || k % 2 != 0
            || ((m as u64 + 7) / 8) * ((n as u64 + 15) / 16) > i32::MAX as u64
            || args.alpha != 1.0
            || args.output_scale != 1.0)
    {
        return Err(invalid(
            "pairwise BF16 numerics requires unit-scale NK BF16 GEMM+bias and even K",
        ));
    }
    let needs_bias = matches!(semantic, Semantic::GemmBias | Semantic::GemmBiasGelu);
    let allows_bias = needs_bias || semantic == Semantic::GemmBiasResidual;
    if (bias.is_some() && !allows_bias) || (bias.is_none() && needs_bias) {
        return Err(invalid("fused operands do not match the semantic operator"));
    }
    let needs_residual = semantic == Semantic::GemmBiasResidual;
    if residual.is_some() != needs_residual {
        return Err(invalid("fused operands do not match the semantic operator"));
    }
    let (quantization, row_scales, channel_scales) = match args.quantization {
        GemmQuantization::None => {
            if matches!(args.a.dtype(), DType::F8E4M3 | DType::I8)
                || args.a.dtype() != args.b.dtype()
            {
                return Err(invalid(
                    "plain GEMM requires matching non-quantized input dtypes",
                ));
            }
            (0, None, None)
        }
        GemmQuantization::Fp8UnitScale => {
            if args.a.dtype() != DType::F8E4M3 || args.b.dtype() != DType::F8E4M3 {
                return Err(invalid("unit-scale FP8 GEMM requires two FP8 tensors"));
            }
            (1, None, None)
        }
        GemmQuantization::Fp8 {
            row_scales,
            channel_scales,
        } => {
            if args.a.dtype() != DType::F8E4M3 || args.b.dtype() != DType::F8E4M3 {
                return Err(invalid("scaled FP8 GEMM requires two FP8 tensors"));
            }
            (2, Some(row_scales), Some(channel_scales))
        }
        GemmQuantization::W8A8 {
            row_scales,
            channel_scales,
        } => {
            if args.a.dtype() != DType::I8
                || args.b.dtype() != DType::I8
                || args.out.dtype() != DType::BF16
                || !matches!(
                    semantic,
                    Semantic::Gemm | Semantic::GemmBias | Semantic::GemmBiasGelu
                )
                || k > 131071
            {
                return Err(invalid("invalid W8A8 GEMM contract"));
            }
            (3, Some(row_scales), Some(channel_scales))
        }
        GemmQuantization::BlockScaledWeight { block_size, .. } => {
            if !matches!(args.a.dtype(), DType::BF16 | DType::F16)
                || args.b.dtype() != DType::E2M1Pair
                || args.out.dtype() != args.a.dtype()
                || args.policy.accumulation_dtype != DType::F32
                || semantic != Semantic::Gemm
                || !output_major
                || block_size != 16
                || k % 16 != 0
                || args.repacked_weight.is_some()
            {
                return Err(invalid("weight-only GEMM requires BF16 A/output, packed output-major B, F32 accumulation and block size 16"));
            }
            (5, None, None)
        }
        GemmQuantization::Nvfp4 {
            a_block_scales,
            b_block_scales,
            block_size,
        } => {
            if args.a.dtype() != DType::E2M1Pair || args.b.dtype() != DType::E2M1Pair {
                return Err(invalid("NVFP4 GEMM requires two packed E2M1 tensors"));
            }
            if a_block_scales.dtype() != DType::F8E4M3 || b_block_scales.dtype() != DType::F8E4M3 {
                // The kernel reads these as unsigned E4M3. For the non-negative
                // values a scale tensor holds, that encoding is bit-identical
                // to signed E4M3, so the checkpoint bytes pass through as-is.
                return Err(invalid("NVFP4 block scales must be E4M3"));
            }
            if block_size == 0 || k % block_size as usize != 0 {
                return Err(invalid("NVFP4 K must be a multiple of the block size"));
            }
            if semantic != Semantic::Gemm {
                return Err(invalid("NVFP4 is implemented only for plain GEMM"));
            }
            (4, None, None)
        }
    };
    let has_row_channel_scales = matches!(quantization, 2 | 3);
    let plain_output_major = output_major && quantization == 0;
    if (output_major && !plain_output_major && !matches!(quantization, 3 | 4 | 5))
        || (nvfp4 && !output_major)
    {
        return Err(invalid(
            "output-major GEMM weights require plain, W8A8, or NVFP4 operands",
        ));
    }
    if matches!(semantic, Semantic::GemmGeglu | Semantic::GemmSwiGlu) && has_row_channel_scales {
        return Err(invalid("scaled gated GEMM is unsupported"));
    }
    if semantic == Semantic::GemmBiasResidual
        && (quantization != 1 || args.out.dtype() != DType::F16)
    {
        return Err(invalid(
            "GEMM+bias+residual requires unit-scale FP8 inputs and F16 output",
        ));
    }

    let mut storage = vec![
        tensor_storage(ctx, args.a, args.a.dtype(), a_shape)?,
        tensor_storage(ctx, args.b, args.b.dtype(), b_shape)?,
    ];
    let output_width = if matches!(semantic, Semantic::GemmGeglu | Semantic::GemmSwiGlu) {
        n / 2
    } else {
        n
    };
    let output_buffer = tensor_storage(ctx, args.out, args.out.dtype(), &[m, output_width])?;
    let output_bytes = required_bytes(args.out.dtype(), &[m, output_width])?;
    reject_output_overlap(
        &output_buffer,
        output_bytes,
        &storage[0],
        required_bytes(args.a.dtype(), a_shape)?,
        "A",
    )?;
    reject_output_overlap(
        &output_buffer,
        output_bytes,
        &storage[1],
        required_bytes(args.b.dtype(), b_shape)?,
        "B",
    )?;
    let mut bindings = abi::Bindings {
        a: storage[0].ptr(),
        b: storage[1].ptr(),
        b_version: args.weight_version.map_or(0, WeightVersion::get),
        b_is_immutable: u32::from(args.weight_version.is_some()),
        bias: std::ptr::null(),
        residual: std::ptr::null(),
        a_scales: std::ptr::null(),
        b_scales: std::ptr::null(),
        a_block_scales: std::ptr::null(),
        b_block_scales: std::ptr::null(),
        output: output_buffer.ptr(),
        stream: ctx.stream().handle(),
        alpha: args.alpha,
        output_scale: args.output_scale,
    };

    // Block-scale storage is validated by byte length rather than by shape:
    // the candidate's atom layout pads the logical [rows, K/block] grid up to
    // tile boundaries, so the caller-visible shape is an opaque buffer.
    let mut sf_vec_size = 0u32;
    if let GemmQuantization::Nvfp4 {
        a_block_scales,
        b_block_scales,
        block_size,
    } = args.quantization
    {
        sf_vec_size = block_size;
        for (tensor, slot) in [(a_block_scales, 0), (b_block_scales, 1)] {
            let dims = tensor.shape().dims().to_vec();
            let buffer = tensor_storage(ctx, tensor, DType::F8E4M3, &dims)?;
            let bytes = required_bytes(DType::F8E4M3, &dims)?;
            reject_output_overlap(
                &output_buffer,
                output_bytes,
                &buffer,
                bytes,
                if slot == 0 {
                    "A block scale"
                } else {
                    "B block scale"
                },
            )?;
            if slot == 0 {
                bindings.a_block_scales = buffer.ptr();
            } else {
                bindings.b_block_scales = buffer.ptr();
            }
            storage.push(buffer);
        }
    }

    if let GemmQuantization::BlockScaledWeight {
        block_scales,
        global_scale,
        block_size,
    } = args.quantization
    {
        sf_vec_size = block_size;
        for (tensor, dtype, shape, name) in [
            (
                block_scales,
                DType::F8E4M3,
                vec![n, k / block_size as usize],
                "B block scale",
            ),
            (global_scale, DType::F32, vec![1], "B global scale"),
        ] {
            let buffer = tensor_storage(ctx, tensor, dtype, &shape)?;
            reject_output_overlap(
                &output_buffer,
                output_bytes,
                &buffer,
                required_bytes(dtype, &shape)?,
                name,
            )?;
            if dtype == DType::F32 {
                // Quantization contract determines the meaning of this scale
                // binding: scalar for weight-only, channel vector for W8A8.
                bindings.b_scales = buffer.ptr().cast();
            } else {
                bindings.b_block_scales = buffer.ptr();
            }
            storage.push(buffer);
        }
    }

    let projection_dtype = if has_row_channel_scales {
        args.out.dtype()
    } else if args.a.dtype() == DType::F8E4M3 {
        if args.out.dtype() == DType::F16 {
            DType::F16
        } else {
            // BF16 and F32 both have a wider exponent range than F16. Using
            // F16 here can turn a finite result into infinity before the
            // requested output conversion.
            DType::F32
        }
    } else {
        args.a.dtype()
    };
    // Static-FP8 model weights deliberately keep bias in FP16. A fused
    // FP8-output epilogue may use an F32 projection buffer internally, but
    // that implementation detail must not change the public bias contract.
    let bias_dtype = if semantic == Semantic::GemmBiasGelu
        && args.a.dtype() == DType::F8E4M3
        && args.out.dtype() == DType::F8E4M3
    {
        DType::F16
    } else {
        projection_dtype
    };
    for (tensor, expected_dtype, expected_shape, slot, name) in [
        (bias, bias_dtype, vec![n], 0, "bias"),
        (residual, projection_dtype, vec![m, n], 1, "residual"),
        (row_scales, DType::F32, vec![m], 2, "row scale"),
        (channel_scales, DType::F32, vec![n], 3, "channel scale"),
    ] {
        if let Some(tensor) = tensor {
            let buffer = tensor_storage(ctx, tensor, expected_dtype, &expected_shape)?;
            reject_output_overlap(
                &output_buffer,
                output_bytes,
                &buffer,
                required_bytes(expected_dtype, &expected_shape)?,
                name,
            )?;
            match slot {
                0 => bindings.bias = buffer.ptr(),
                1 => bindings.residual = buffer.ptr(),
                2 => bindings.a_scales = buffer.ptr().cast(),
                _ => bindings.b_scales = buffer.ptr().cast(),
            }
            storage.push(buffer);
        }
    }
    storage.push(output_buffer);

    let mut policy = args.policy.clone();
    if policy.cache_dir.is_none() {
        policy.cache_dir = ctx.recipe_cache_dir().map(str::to_owned);
    }
    Ok(Normalized {
        spec: abi::Spec {
            version: 10,
            semantic: semantic as u32,
            a_dtype: dtype(args.a.dtype())?,
            b_dtype: dtype(args.b.dtype())?,
            accumulation_dtype: dtype(args.policy.accumulation_dtype)?,
            output_dtype: dtype(args.out.dtype())?,
            quantization,
            b_layout: if args.repacked_weight.is_some() {
                // Model-owned state starts canonical and is committed in place
                // during the first preparation.
                0
            } else {
                match args.weight_layout {
                    GemmWeightLayout::Kn => 0,
                    GemmWeightLayout::OutputMajor => 1,
                    GemmWeightLayout::Nvfp4N128K64 => 6,
                    GemmWeightLayout::GateUpPairs { .. } => 2,
                }
            },
            numerics: match args.policy.numerics {
                GemmNumerics::Default => 0,
                GemmNumerics::LegacyCublas => 1,
                GemmNumerics::PairwiseBf16Odd => 2,
            },
            b_is_immutable: bindings.b_is_immutable,
            a_alignment: alignment_class(bindings.a),
            b_alignment: alignment_class(bindings.b),
            bias_alignment: alignment_class(bindings.bias),
            residual_alignment: alignment_class(bindings.residual),
            a_scales_alignment: alignment_class(bindings.a_scales.cast::<std::ffi::c_void>()),
            b_scales_alignment: alignment_class(bindings.b_scales.cast::<std::ffi::c_void>()),
            output_alignment: alignment_class(bindings.output.cast_const()),
            a_block_scales_alignment: alignment_class(bindings.a_block_scales),
            b_block_scales_alignment: alignment_class(bindings.b_block_scales),
            sf_vec_size,
            m: m as i64,
            n: n as i64,
            k: k as i64,
            // Only the unit/non-unit distinction selects a candidate, so two
            // calls that differ only by scale share one tuned recipe.
            alpha_is_unit: u32::from(args.alpha == 1.0),
            output_scale_is_unit: u32::from(args.output_scale == 1.0),
        },
        repacked_weight: args.repacked_weight.cloned(),
        policy,
        bindings,
        storage,
    })
}

#[cfg(test)]
mod safety_tests {
    use super::checked_device_range;

    #[test]
    fn device_range_rejects_address_overflow() {
        let ptr = (usize::MAX - 3) as *mut std::ffi::c_void;
        assert!(checked_device_range(ptr, 8).is_err());
    }

    #[test]
    fn device_range_rejects_non_empty_null_pointer() {
        assert!(checked_device_range(std::ptr::null_mut(), 1).is_err());
    }
}
