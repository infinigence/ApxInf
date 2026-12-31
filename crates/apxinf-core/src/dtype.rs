/// Supported data types for tensor elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    /// NVIDIA/CUDA FP8 E4M3 finite-number encoding.
    F8E4M3,
    /// Signed 8-bit integer storage used by pre-quantized GEMM operands.
    I8,
    /// Signed 32-bit integer accumulation/output storage.
    I32,
    /// Signed 64-bit integer storage for INT64-encoded quantization scales.
    ///
    /// `aclnnQuantMatmulV4` consumes the FP8 per-channel weight scale in the
    /// `npu_trans_quant_param` bit layout when no per-token scale is supplied.
    I64,
    /// A byte holding two FP4 E2M1 values, low nibble first.
    ///
    /// The element *is* the byte pair, so a tensor of this dtype carries the
    /// physical shape `[.., K/2]` while the mathematical operand it encodes has
    /// width `K`. Keeping the packing in the dtype rather than in a separate
    /// logical-shape field means every existing size and stride computation
    /// stays correct without a second notion of shape.
    E2M1Pair,
    /// An 8-bit exponent-only float (OCP MX block scale): the byte stores
    /// `exponent + 127` and decodes to `2^exponent`.
    ///
    /// Used as the block-scale dtype of MXFP4/MXFP8 operands
    /// (`aclnnDynamicMxQuant` / `aclnnQuantMatmulV5`); one byte per 32-element
    /// block, so an `[N, K]` operand carries `[N, K/32]` scale bytes.
    E8M0,
}

impl DType {
    /// Size of one element in bytes.
    pub fn size_in_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::F8E4M3 => 1,
            DType::I8 => 1,
            DType::I32 => 4,
            DType::I64 => 8,
            DType::E2M1Pair => 1,
            DType::E8M0 => 1,
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DType::F32 => write!(f, "f32"),
            DType::F16 => write!(f, "f16"),
            DType::BF16 => write!(f, "bf16"),
            DType::F8E4M3 => write!(f, "f8_e4m3"),
            DType::I8 => write!(f, "i8"),
            DType::I32 => write!(f, "i32"),
            DType::I64 => write!(f, "i64"),
            DType::E2M1Pair => write!(f, "e2m1_pair"),
            DType::E8M0 => write!(f, "e8m0"),
        }
    }
}
