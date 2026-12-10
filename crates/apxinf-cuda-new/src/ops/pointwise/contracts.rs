use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::ffi::abi::pointwise as abi;
use crate::{CudaBuffer, CudaContext};

/// Which element-wise operation the bindings describe. See
/// `pointwise_types.h` for the binding table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseSemantic {
    /// `input [rows, 2 * cols]` -> `output [rows, cols]`.
    Geglu,
    BiasActivation,
    EulerUpdate,
    Swiglu,
    AddInto,
    SwigluRowwiseE4m3,
    /// Elementwise multiplication with one output rounding.
    Multiply,
    /// `input [rows, cols]`, `bias [2 * cols]` (scale then shift)
    /// -> `output [rows, cols]`.
    Affine,
    /// `input [rows, cols]` (value), `secondary [rows, cols]` (gate)
    /// -> `output [rows, cols]`: `value * sigmoid(gate)`.
    GluSeparate,
    /// `input [rows, 2 * cols]` (a then b), optional `secondary [rows, 2 * cols]`
    /// -> `output [rows, cols]`: `tanh(a) * sigmoid(b)` with the secondary added
    /// element-wise to both halves first.
    TanhSigmoidGate,
}

impl PointwiseSemantic {
    fn code(self) -> u32 {
        match self {
            Self::Geglu => 0,
            Self::BiasActivation => 1,
            Self::EulerUpdate => 2,
            Self::Swiglu => 3,
            Self::AddInto => 4,
            Self::SwigluRowwiseE4m3 => 5,
            Self::Multiply => 6,
            Self::Affine => 7,
            Self::GluSeparate => 8,
            Self::TanhSigmoidGate => 9,
        }
    }

    fn reads_secondary(self) -> bool {
        matches!(
            self,
            Self::EulerUpdate | Self::Multiply | Self::GluSeparate | Self::TanhSigmoidGate
        )
    }

    fn may_have_bias(self) -> bool {
        matches!(
            self,
            Self::BiasActivation | Self::Affine | Self::SwigluRowwiseE4m3
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseActivation {
    None,
    Gelu,
    Silu,
    GeluExact,
    /// BF16 tanh GELU using a staged F32 exp2 table/polynomial approximation.
    GeluTanhExp2,
    Relu,
    Mish,
    Tanh,
    LeakyRelu,
    Sigmoid,
    /// Fixed 0.01 negative slope; `negative_slope` is ignored.
    LeakyReluOnePercent,
    /// `relu(x)^2` (Primer / Nemotron squared-ReLU MLP).
    ReluSquared,
}

impl PointwiseActivation {
    fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Gelu => 1,
            Self::Silu => 2,
            Self::GeluExact => 3,
            Self::GeluTanhExp2 => 11,
            Self::Relu => 4,
            Self::Mish => 5,
            Self::Tanh => 6,
            Self::LeakyRelu => 7,
            Self::Sigmoid => 8,
            Self::LeakyReluOnePercent => 9,
            Self::ReluSquared => 10,
        }
    }
}

/// Element-wise operation over a contiguous `[rows, cols]` activation, where
/// `cols` is the *output* width.
pub struct PointwiseArgs<'a> {
    pub semantic: PointwiseSemantic,
    pub input: &'a Tensor,
    /// Euler-update velocity or elementwise multiplier.
    pub secondary: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
    /// One F32 scale per row for dynamic rowwise quantization.
    pub scales: Option<&'a mut Tensor>,
    /// Logical, unpadded SwiGLU width. Zero means the physical output width.
    pub logical_cols: usize,
    pub activation: PointwiseActivation,
    /// Only meaningful for [`PointwiseSemantic::BiasActivation`]: round
    /// `input + bias` to the tensor dtype before the activation evaluates.
    pub bias_rounding: bool,
    /// [`PointwiseActivation::LeakyRelu`] negative slope; unused elsewhere.
    pub negative_slope: f32,
    pub dt: f32,
    pub output_scale: f32,
}

impl<'a> PointwiseArgs<'a> {
    pub fn new(semantic: PointwiseSemantic, input: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            semantic,
            input,
            secondary: None,
            bias: None,
            out,
            scales: None,
            logical_cols: 0,
            activation: PointwiseActivation::None,
            bias_rounding: false,
            negative_slope: 0.1,
            dt: 0.0,
            output_scale: 1.0,
        }
    }
}

pub(crate) struct Normalized {
    pub spec: abi::Spec,
    pub bindings: abi::Bindings,
    pub storage: Vec<CudaBuffer>,
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

fn input_dtype_code(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        _ => Err(invalid("Pointwise input currently supports F16 and BF16")),
    }
}

fn output_dtype_code(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3 => Ok(3),
        _ => Err(invalid(
            "Pointwise output currently supports F16, BF16, and E4M3",
        )),
    }
}

fn alignment_of(pointer: usize) -> u32 {
    if pointer == 0 {
        return 256;
    }
    (1usize << pointer.trailing_zeros().min(8)) as u32
}

fn storage_ranges_overlap(
    left: usize,
    left_bytes: usize,
    right: usize,
    right_bytes: usize,
) -> Result<bool> {
    let left_end = left
        .checked_add(left_bytes)
        .ok_or_else(|| invalid("Pointwise input storage address range overflow"))?;
    let right_end = right
        .checked_add(right_bytes)
        .ok_or_else(|| invalid("Pointwise output storage address range overflow"))?;
    Ok(left < right_end && right < left_end)
}

fn tensor_storage(
    ctx: &CudaContext,
    tensor: &Tensor,
    dtype: DType,
    elements: usize,
) -> Result<CudaBuffer> {
    if tensor.device() != Device::Cuda(ctx.device_id()) || tensor.dtype() != dtype {
        return Err(invalid("Pointwise tensor device/dtype mismatch"));
    }
    if tensor.shape().numel() != elements {
        return Err(invalid(format!(
            "Pointwise tensor element count mismatch: expected {elements}, got {} for shape {:?}",
            tensor.shape().numel(),
            tensor.shape().dims()
        )));
    }
    let expected = elements
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| invalid("Pointwise size overflow"))?;
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.len() < expected || (buffer.ptr() as usize) % dtype.size_in_bytes() != 0 {
        return Err(invalid("Pointwise tensor storage is invalid"));
    }
    Ok(buffer)
}

pub(crate) fn normalize(ctx: &CudaContext, args: PointwiseArgs<'_>) -> Result<Normalized> {
    let semantic = args.semantic;
    let dims = args.out.shape().dims();
    if dims.len() != 2 {
        return Err(invalid("Pointwise output must be rank 2 [rows, cols]"));
    }
    let (rows, cols) = (dims[0], dims[1]);
    if rows == 0 || cols == 0 {
        return Err(invalid("Pointwise output must be non-empty"));
    }
    let rows_abi = i32::try_from(rows)
        .map_err(|_| invalid("Pointwise row count exceeds the CUDA kernel range"))?;
    let cols_abi = i32::try_from(cols)
        .map_err(|_| invalid("Pointwise column count exceeds the CUDA kernel range"))?;
    let input_dtype = args.input.dtype();
    if input_dtype == DType::F32
        && !matches!(
            semantic,
            PointwiseSemantic::EulerUpdate | PointwiseSemantic::Multiply
        )
    {
        return Err(invalid(
            "F32 pointwise supports only EulerUpdate and Multiply",
        ));
    }
    let strict_elementwise = semantic == PointwiseSemantic::Multiply
        || (semantic == PointwiseSemantic::EulerUpdate && input_dtype == DType::F32);
    if strict_elementwise && args.input.shape() != args.out.shape() {
        return Err(invalid(
            "Pointwise elementwise input/output shapes must match",
        ));
    }
    let output_dtype = args.out.dtype();
    let input_dims = args.input.shape().dims();
    if input_dims.len() != 2 || input_dims[0] != rows {
        return Err(invalid(
            "Pointwise input and output must be rank-2 tensors with matching rows",
        ));
    }
    let input_cols = input_dims[1];
    let logical_cols = if args.logical_cols == 0 {
        cols
    } else {
        args.logical_cols
    };
    let quantized_geglu = matches!(semantic, PointwiseSemantic::Geglu)
        && input_dtype == DType::F16
        && output_dtype == DType::F8E4M3;
    let quantized_swiglu = matches!(semantic, PointwiseSemantic::SwigluRowwiseE4m3)
        && input_dtype == DType::BF16
        && output_dtype == DType::F8E4M3;
    if !quantized_geglu && !quantized_swiglu && input_dtype != output_dtype {
        return Err(invalid(
            "Pointwise input/output dtypes must match except for quantized GeGLU/SwiGLU",
        ));
    }
    match semantic {
        PointwiseSemantic::Geglu | PointwiseSemantic::Swiglu if input_cols != 2 * cols => {
            return Err(invalid(
                "Pointwise gated activation input width must be twice the output width",
            ));
        }
        PointwiseSemantic::TanhSigmoidGate if input_cols != 2 * cols => {
            return Err(invalid(
                "Pointwise tanh-sigmoid-gate input width must be twice the output width",
            ));
        }
        PointwiseSemantic::BiasActivation
        | PointwiseSemantic::EulerUpdate
        | PointwiseSemantic::Multiply
        | PointwiseSemantic::AddInto
        | PointwiseSemantic::Affine
        | PointwiseSemantic::GluSeparate
            if input_cols != cols =>
        {
            return Err(invalid("Pointwise input/output width mismatch"));
        }
        PointwiseSemantic::SwigluRowwiseE4m3
            if logical_cols == 0
                || input_cols < 2 * logical_cols
                || cols < logical_cols
                || !quantized_swiglu =>
        {
            return Err(invalid(
                "Pointwise rowwise SwiGLU quantization shape or dtype mismatch",
            ));
        }
        _ => {}
    }
    if matches!(
        semantic,
        PointwiseSemantic::Swiglu | PointwiseSemantic::AddInto
    ) && input_dtype != DType::BF16
    {
        return Err(invalid("Pointwise SwiGLU/add-into currently require BF16"));
    }
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid("Pointwise size overflow"))?;
    if quantized_geglu {
        i32::try_from(count)
            .map_err(|_| invalid("F16-to-E4M3 GeGLU element count exceeds kernel range"))?;
    }
    let input_count = rows
        .checked_mul(input_cols)
        .ok_or_else(|| invalid("Pointwise size overflow"))?;

    if !args.dt.is_finite() || !args.negative_slope.is_finite() {
        return Err(invalid("Pointwise dt/negative_slope must be finite"));
    }
    if !(args.output_scale.is_finite() && args.output_scale > 0.0) {
        return Err(invalid(
            "Pointwise output_scale must be finite and positive",
        ));
    }
    if !quantized_geglu && args.output_scale != 1.0 {
        return Err(invalid(
            "Pointwise output_scale is only supported for F16-to-E4M3 GeGLU",
        ));
    }
    if quantized_geglu && cols % 2 != 0 {
        return Err(invalid("F16-to-E4M3 GeGLU requires an even output width"));
    }
    if args.bias.is_some() && !semantic.may_have_bias() {
        return Err(invalid("Pointwise semantic does not take a bias"));
    }
    if args.secondary.is_some() && !semantic.reads_secondary() {
        return Err(invalid(
            "Pointwise semantic does not take a secondary input",
        ));
    }
    if args.scales.is_some() != matches!(semantic, PointwiseSemantic::SwigluRowwiseE4m3) {
        return Err(invalid(
            "Pointwise scales binding is required only for rowwise SwiGLU quantization",
        ));
    }
    if args.activation == PointwiseActivation::GeluTanhExp2
        && (args.input.dtype() != DType::BF16
            || args.out.dtype() != DType::BF16
            || args.bias.is_some()
            || args.input.numel() > i32::MAX as usize)
    {
        return Err(invalid(
            "GeluTanhExp2 requires unbiased BF16 input/output, at most INT32_MAX elements",
        ));
    }
    if args.activation != PointwiseActivation::None
        && !matches!(semantic, PointwiseSemantic::BiasActivation)
    {
        return Err(invalid("Pointwise semantic does not take an activation"));
    }
    if matches!(semantic, PointwiseSemantic::BiasActivation)
        && args.bias.is_none()
        && args.activation == PointwiseActivation::None
    {
        return Err(invalid("Pointwise bias-activation is a no-op"));
    }
    if matches!(semantic, PointwiseSemantic::Affine) && args.bias.is_none() {
        return Err(invalid("Pointwise affine requires a scale/shift bias"));
    }
    if args.bias_rounding && !matches!(semantic, PointwiseSemantic::BiasActivation) {
        return Err(invalid(
            "Pointwise bias rounding is only supported for bias-activation",
        ));
    }

    let mut storage = Vec::new();

    let input_buffer = tensor_storage(ctx, args.input, input_dtype, input_count)?;
    let input = input_buffer.ptr() as *const std::ffi::c_void;
    let input_alignment = alignment_of(input_buffer.ptr() as usize);
    storage.push(input_buffer);

    let (secondary, secondary_alignment) = match args.secondary {
        Some(tensor) => {
            if strict_elementwise && tensor.shape() != args.input.shape() {
                return Err(invalid(
                    "Pointwise elementwise inputs must have identical shapes",
                ));
            }
            let buffer = tensor_storage(ctx, tensor, input_dtype, count)?;
            let pointer = buffer.ptr() as *const std::ffi::c_void;
            let alignment = alignment_of(buffer.ptr() as usize);
            storage.push(buffer);
            (pointer, alignment)
        }
        None if semantic.reads_secondary()
            && semantic != PointwiseSemantic::TanhSigmoidGate => {
            return Err(invalid("Pointwise semantic requires a secondary input"))
        }
        None => (std::ptr::null(), 256),
    };

    let (bias, bias_alignment) = match args.bias {
        Some(tensor) => {
            let bias_elements = if matches!(semantic, PointwiseSemantic::SwigluRowwiseE4m3) {
                logical_cols
                    .checked_mul(2)
                    .ok_or_else(|| invalid("Pointwise SwiGLU bias size overflow"))?
            } else if matches!(semantic, PointwiseSemantic::Affine) {
                cols.checked_mul(2)
                    .ok_or_else(|| invalid("Pointwise affine bias size overflow"))?
            } else {
                cols
            };
            let buffer = tensor_storage(ctx, tensor, input_dtype, bias_elements)?;
            let pointer = buffer.ptr() as *const std::ffi::c_void;
            let alignment = alignment_of(buffer.ptr() as usize);
            storage.push(buffer);
            (pointer, alignment)
        }
        None => (std::ptr::null(), 256),
    };

    let output_buffer = tensor_storage(ctx, args.out, output_dtype, count)?;
    let output = output_buffer.ptr() as *mut std::ffi::c_void;
    let output_alignment = alignment_of(output_buffer.ptr() as usize);
    if strict_elementwise {
        let bytes = count
            .checked_mul(input_dtype.size_in_bytes())
            .ok_or_else(|| invalid("Pointwise storage size overflow"))?;
        for source in [input as usize, secondary as usize] {
            if source != output as usize
                && storage_ranges_overlap(source, bytes, output as usize, bytes)?
            {
                return Err(invalid(
                    "Pointwise elementwise operation rejects partially overlapping output",
                ));
            }
        }
    }
    if quantized_geglu {
        if input_alignment < 4 || output_alignment < 2 {
            return Err(invalid(
                "F16-to-E4M3 GeGLU requires 4-byte input and 2-byte output alignment",
            ));
        }
        let input_bytes = input_count
            .checked_mul(input_dtype.size_in_bytes())
            .ok_or_else(|| invalid("Pointwise input storage size overflow"))?;
        let output_bytes = count
            .checked_mul(output_dtype.size_in_bytes())
            .ok_or_else(|| invalid("Pointwise output storage size overflow"))?;
        if storage_ranges_overlap(
            input as usize,
            input_bytes,
            output_buffer.ptr() as usize,
            output_bytes,
        )? {
            return Err(invalid(
                "F16-to-E4M3 GeGLU input and output storage must not overlap",
            ));
        }
    }
    storage.push(output_buffer);

    let scales = match args.scales {
        Some(tensor) => {
            let buffer = tensor_storage(ctx, tensor, DType::F32, rows)?;
            let pointer = buffer.ptr() as *mut std::ffi::c_void;
            storage.push(buffer);
            pointer
        }
        None => std::ptr::null_mut(),
    };

    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        semantic: semantic.code(),
        dtype: input_dtype_code(input_dtype)?,
        output_dtype: output_dtype_code(output_dtype)?,
        activation: args.activation.code(),
        has_bias: u32::from(!bias.is_null()),
        bias_rounding: u32::from(args.bias_rounding),
        input_alignment,
        secondary_alignment,
        bias_alignment,
        output_alignment,
        rows: i64::from(rows_abi),
        cols: i64::from(cols_abi),
        input_cols: i64::try_from(input_cols)
            .map_err(|_| invalid("Pointwise input width exceeds i64"))?,
        logical_cols: i64::try_from(logical_cols)
            .map_err(|_| invalid("Pointwise logical width exceeds i64"))?,
        output_scale_is_unit: u32::from(args.output_scale == 1.0),
    };

    let bindings = abi::Bindings {
        input,
        secondary,
        bias,
        output,
        scales,
        stream: ctx.stream().handle() as abi::CudaStream,
        dt: args.dt,
        negative_slope: args.negative_slope,
        output_scale: args.output_scale,
    };

    Ok(Normalized {
        spec,
        bindings,
        storage,
    })
}

#[cfg(test)]
mod activation_abi_regression {
    use super::PointwiseActivation as A;

    #[test]
    fn vision_activation_keeps_existing_codes_and_uses_a_new_value() {
        // These are stable native ABI values, not Rust enum discriminants.
        let codes = [
            A::None,
            A::Gelu,
            A::Silu,
            A::GeluExact,
            A::Relu,
            A::Mish,
            A::Tanh,
            A::LeakyRelu,
            A::Sigmoid,
            A::LeakyReluOnePercent,
            A::ReluSquared,
            A::GeluTanhExp2,
        ]
        .map(A::code);
        assert_eq!(codes, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    }
}
