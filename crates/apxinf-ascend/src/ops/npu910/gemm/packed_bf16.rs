//! GEMM and GeGLU operations for ND and prepacked NZ weights.

use std::ffi::{c_void, CStr};

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};

use crate::runtime::acl_tensor::{self, AclTensor};
use crate::runtime::ffi::{acl, aclnn};

use crate::runtime::execution::context::AscendNewContext;

// ── Policy / quantization types ───────────────────────────────────────

/// GEMM tactic policy (simplified — no autotuning on Ascend).
#[derive(Clone, Debug)]
pub struct GemmPolicy {
    pub accumulation_dtype: apxinf_core::DType,
    pub workspace_limit: usize,
    pub online_tune: bool,
    pub allow_fallback: bool,
    pub graph_safe: bool,
    pub deterministic: bool,
    pub cache_dir: Option<String>,
}

impl Default for GemmPolicy {
    fn default() -> Self {
        Self {
            accumulation_dtype: apxinf_core::DType::F32,
            workspace_limit: 256 * 1024 * 1024,
            online_tune: false,
            allow_fallback: true,
            graph_safe: true,
            deterministic: false,
            cache_dir: None,
        }
    }
}

/// Weight version tag for immutable-weight caching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightVersion(u64);

impl WeightVersion {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
    pub fn get(&self) -> u64 {
        self.0
    }
}

/// Quantization mode for GEMM (only `None` is implemented for BF16).
#[derive(Clone, Debug)]
pub enum GemmQuantization<'a> {
    None,
    Fp8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
    },
    W8A8 {
        row_scales: &'a Tensor,
        channel_scales: &'a Tensor,
    },
    Fp8UnitScale,
    Nvfp4 {
        a_block_scales: &'a Tensor,
        b_block_scales: &'a Tensor,
        block_size: u32,
    },
}

impl Default for GemmQuantization<'_> {
    fn default() -> Self {
        Self::None
    }
}

// ── Args structs ──────────────────────────────────────────────────────

/// Arguments for a plain GEMM: `out = a @ b`.
pub struct GemmArgs<'a> {
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub out: &'a mut Tensor,
    pub quantization: GemmQuantization<'a>,
    pub alpha: f32,
    pub output_scale: f32,
    pub policy: GemmPolicy,
    pub weight_version: Option<WeightVersion>,
    pub transpose_rhs: bool,
}

impl<'a> GemmArgs<'a> {
    pub fn new(a: &'a Tensor, b: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            a,
            b,
            out,
            quantization: GemmQuantization::None,
            alpha: 1.0,
            output_scale: 1.0,
            policy: GemmPolicy::default(),
            weight_version: None,
            transpose_rhs: false,
        }
    }

    pub fn with_immutable_weight(self, version: WeightVersion) -> Self {
        Self {
            weight_version: Some(version),
            ..self
        }
    }

    /// Read a contiguous [N, K] weight as the logical RHS [K, N].
    pub fn with_transposed_rhs(mut self) -> Self {
        self.transpose_rhs = true;
        self
    }
}

/// Arguments for fused GEMM + GeGLU.
pub struct GemmGegluArgs<'a> {
    pub gemm: GemmArgs<'a>,
}

// ── Implementations ───────────────────────────────────────────────────

/// BF16 RHS with 16×16 FRACTAL_NZ storage and a logical [K, N] shape.
#[derive(Debug)]
pub struct Bf16NzWeight {
    storage: Tensor,
    logical_shape: Shape,
    physical_dims: [i64; 4],
}

impl Bf16NzWeight {
    /// The NZ path is validated on the Ascend 910B family.
    pub fn supported(ctx: &AscendNewContext) -> bool {
        ctx.ensure_context();
        let name = unsafe { acl::aclrtGetSocName() };
        !name.is_null()
            && unsafe { CStr::from_ptr(name) }.to_bytes().starts_with(b"Ascend910B")
    }

    /// Convert an immutable weight before inference or graph capture.
    pub fn pack(ctx: &AscendNewContext, weight: &Tensor) -> Result<Self> {
        let &[k, n] = weight.shape().dims() else {
            return Err(Error::Other("BF16 NZ packing requires a matrix".into()));
        };
        if weight.dtype() != DType::BF16
            || weight.device() != Device::Npu(ctx.device_id())
            || k == 0
            || n == 0
            || k % 16 != 0
            || n % 16 != 0
            || acl_tensor::is_in_session()
        {
            return Err(Error::Other(
                "BF16 NZ packing requires an aligned device matrix outside a session".into(),
            ));
        }

        let physical_dims = [(n / 16) as i64, (k / 16) as i64, 16, 16];
        let storage = ctx.allocate_output(
            Shape::new(vec![n / 16, k / 16, 16, 16]),
            DType::BF16,
        )?;
        let packed = Self {
            storage,
            logical_shape: weight.shape().clone(),
            physical_dims,
        };
        let src = AclTensor::from_device_with_storage(
            device_ptr(weight)?,
            weight.shape(),
            DType::BF16,
            &[k as i64, n as i64],
        );
        let dst = packed.descriptor()?;
        acl_tensor::run_op(
            |ws, exec| unsafe {
                aclnn::aclnnNpuFormatCastGetWorkspaceSize(src.raw(), dst.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnNpuFormatCast(ws, size, exec, stream) },
            ctx.raw_stream(),
            "aclnnNpuFormatCast",
        )
        .map_err(Error::Other)?;
        ctx.inner().synchronize_stream().map_err(Error::Other)?;
        Ok(packed)
    }

    pub fn logical_shape(&self) -> &Shape {
        &self.logical_shape
    }

    pub fn storage_ptr(&self) -> usize {
        self.storage
            .storage()
            .as_gpu()
            .expect("NZ device weight")
            .ptr()
    }

    fn descriptor(&self) -> Result<AclTensor> {
        Ok(AclTensor::from_device_with_format(
            device_ptr(&self.storage)?,
            &self.logical_shape,
            DType::BF16,
            &self.physical_dims,
            aclnn::aclFormat::ACL_FORMAT_FRACTAL_NZ,
        ))
    }
}

enum MatmulWeight<'a> {
    Nd(&'a Tensor),
    TransposedNd(&'a Tensor, Shape),
    Nz(&'a Bf16NzWeight),
}

impl MatmulWeight<'_> {
    fn shape(&self) -> &Shape {
        match self {
            Self::Nd(weight) => weight.shape(),
            Self::TransposedNd(_, logical_shape) => logical_shape,
            Self::Nz(weight) => weight.logical_shape(),
        }
    }
}

fn matmul_weight<'a>(
    ctx: &AscendNewContext,
    args: &GemmArgs<'a>,
    geglu: bool,
) -> Result<MatmulWeight<'a>> {
    if !args.transpose_rhs {
        return Ok(MatmulWeight::Nd(args.b));
    }
    let ([m, k], [n, physical_k]) = (args.a.shape().dims(), args.b.shape().dims()) else {
        return Err(Error::Other("Transposed RHS GEMM requires matrices".into()));
    };
    let output_width = if geglu { *n / 2 } else { *n };
    if k != physical_k
        || (geglu && *n % 2 != 0)
        || args.a.dtype() != DType::BF16
        || args.b.dtype() != DType::BF16
        || args.out.dtype() != DType::BF16
        || [args.a, args.b, &*args.out]
            .iter()
            .any(|tensor| tensor.device() != Device::Npu(ctx.device_id()))
        || args.out.shape().dims() != [*m, output_width]
    {
        return Err(Error::Other("Transposed RHS GEMM shape/dtype/device mismatch".into()));
    }
    Ok(MatmulWeight::TransposedNd(args.b, Shape::new(vec![*k, *n])))
}

/// Plain GEMM via `aclnnMatmul`.
pub fn gemm(ctx: &AscendNewContext, args: GemmArgs<'_>) -> Result<()> {
    let weight = matmul_weight(ctx, &args, false)?;
    matmul(ctx, args.a, weight, args.out)
}

/// Plain BF16 GEMM with a prepacked FRACTAL_NZ right-hand operand.
pub fn gemm_weight_nz(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Bf16NzWeight,
    out: &mut Tensor,
) -> Result<()> {
    let a_dims = a.shape().dims();
    let b_dims = b.logical_shape().dims();
    if a.dtype() != DType::BF16
        || out.dtype() != DType::BF16
        || a.device() != b.storage.device()
        || out.device() != b.storage.device()
        || a.device() != Device::Npu(ctx.device_id())
        || a_dims.len() != 2
        || a_dims[1] != b_dims[0]
        || out.shape().dims() != [a_dims[0], b_dims[1]]
    {
        return Err(Error::Other(
            "BF16 NZ GEMM shape/dtype/device mismatch".into(),
        ));
    }
    #[cfg(feature = "910b-bf16")]
    if a_dims == [951, 16384]
        && b_dims == [16384, 2048]
        && try_packed_gemm_910b(ctx, a, b, out, aclrtlaunch_apxinf_prefix_down_910b)?
    {
        return Ok(());
    }
    #[cfg(feature = "910b-bf16")]
    if a_dims == [50, 1024]
        && b_dims == [1024, 2560]
        && try_packed_gemm_910b(ctx, a, b, out, aclrtlaunch_apxinf_action_qkv_910b)?
    {
        return Ok(());
    }
    matmul(ctx, a, MatmulWeight::Nz(b), out)
}

/// Whether the backend can use the fixed-shape packed action kernels on this device.
pub fn action_weight_nz_supported(_ctx: &AscendNewContext) -> bool {
    #[cfg(feature = "910b-bf16")]
    {
        _ctx.ensure_context();
        super::super::supports_910b4_1_kernels()
    }
    #[cfg(not(feature = "910b-bf16"))]
    false
}

/// Run the fixed-shape action MLP with a packed BF16 GeGLU activation.
pub fn try_action_mlp_weight_nz(
    _ctx: &AscendNewContext,
    _a: &Tensor,
    _gate_up: &Bf16NzWeight,
    _down: &Bf16NzWeight,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "910b-bf16")]
    return action_mlp_910b(_ctx, _a, _gate_up, _down);
    #[cfg(not(feature = "910b-bf16"))]
    Ok(None)
}

#[cfg(feature = "910b-bf16")]
fn action_mlp_910b(
    ctx: &AscendNewContext,
    a: &Tensor,
    gate_up: &Bf16NzWeight,
    down: &Bf16NzWeight,
) -> Result<Option<Tensor>> {
    extern "C" {
        fn aclrtlaunch_apxinf_action_gate_up_packed_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            input: *mut c_void,
            weight: *mut c_void,
            output: *mut c_void,
        ) -> u32;
        fn aclrtlaunch_apxinf_action_geglu_nz_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            input: *mut c_void,
            output: *mut c_void,
        ) -> u32;
        fn aclrtlaunch_apxinf_action_down_nz_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            input: *mut c_void,
            weight: *mut c_void,
            output: *mut c_void,
        ) -> u32;
    }

    if a.shape().dims() != [50, 1024]
        || gate_up.logical_shape().dims() != [1024, 8192]
        || down.logical_shape().dims() != [4096, 1024]
        || [a, &gate_up.storage, &down.storage].iter().any(|tensor| {
            tensor.dtype() != DType::BF16 || tensor.device() != Device::Npu(ctx.device_id())
        })
        || !super::super::supports_910b4_1_kernels()
    {
        return Ok(None);
    }

    let a_ptr = device_ptr(a)?;
    let weight_ptr = device_ptr(&gate_up.storage)?;
    let down_ptr = device_ptr(&down.storage)?;
    if [a_ptr, weight_ptr, down_ptr].iter().any(|ptr| *ptr == 0 || ptr % 32 != 0) {
        return Ok(None);
    }

    let gate_up_out = ctx.allocate_output(Shape::new(vec![512, 64, 16]), DType::BF16)?;
    let activation = ctx.allocate_output(Shape::new(vec![256, 4, 16, 16]), DType::BF16)?;
    let out = ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
    let gate_up_ptr = device_ptr(&gate_up_out)? as *mut c_void;
    let activation_ptr = device_ptr(&activation)? as *mut c_void;
    let out_ptr = device_ptr(&out)? as *mut c_void;
    let status = unsafe {
        aclrtlaunch_apxinf_action_gate_up_packed_910b(
            20,
            ctx.raw_stream(),
            a_ptr as *mut c_void,
            weight_ptr as *mut c_void,
            gate_up_ptr,
        )
    };
    acl::check(status as i32, "BF16 packed action gate/up projection").map_err(Error::Other)?;
    let status = unsafe {
        aclrtlaunch_apxinf_action_geglu_nz_910b(40, ctx.raw_stream(), gate_up_ptr, activation_ptr)
    };
    acl::check(status as i32, "BF16 packed action GeGLU").map_err(Error::Other)?;
    let status = unsafe {
        aclrtlaunch_apxinf_action_down_nz_910b(
            16,
            ctx.raw_stream(),
            activation_ptr,
            down_ptr as *mut c_void,
            out_ptr,
        )
    };
    acl::check(status as i32, "BF16 packed action down projection").map_err(Error::Other)?;
    if !acl_tensor::is_in_session() {
        ctx.inner().synchronize_stream().map_err(Error::Other)?;
    }
    Ok(Some(out))
}

/// Pair the columns of a packed BF16 gate/up weight for the fixed prefix MLP.
pub fn pack_prefix_gate_up_pairs(
    _ctx: &AscendNewContext,
    _weight: &Bf16NzWeight,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "910b-bf16")]
    {
        _ctx.ensure_context();
        if _weight.logical_shape().dims() != [2048, 32768]
            || _weight.storage.device() != Device::Npu(_ctx.device_id())
            || acl_tensor::is_in_session()
            || !super::super::supports_910b4_1_kernels()
        {
            return Ok(None);
        }
        extern "C" {
            fn aclrtlaunch_apxinf_prefix_pair_gate_up_910b(
                blocks: u32,
                stream: acl::aclrtStream,
                source: *mut c_void,
                paired: *mut c_void,
            ) -> u32;
        }
        let paired = _ctx.allocate_output(
            Shape::new(vec![2048, 2048, 16]),
            DType::BF16,
        )?;
        let status = unsafe {
            aclrtlaunch_apxinf_prefix_pair_gate_up_910b(
                40,
                _ctx.raw_stream(),
                device_ptr(&_weight.storage)? as *mut c_void,
                device_ptr(&paired)? as *mut c_void,
            )
        };
        acl::check(status as i32, "pair BF16 prefix gate/up weights").map_err(Error::Other)?;
        _ctx.inner().synchronize_stream().map_err(Error::Other)?;
        Ok(Some(paired))
    }
    #[cfg(not(feature = "910b-bf16"))]
    Ok(None)
}

/// Run bias-free residual RMSNorm and the fixed-shape MLP with packed activations.
pub fn try_prefix_residual_mlp_weight_nz(
    _ctx: &AscendNewContext,
    _input: &Tensor,
    _residual: &Tensor,
    _scale: &Tensor,
    _eps: f32,
    _gate_up: &Tensor,
    _down: &Bf16NzWeight,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "910b-bf16")]
    return prefix_mlp_910b(_ctx, _input, _residual, _scale, _eps, _gate_up, _down);
    #[cfg(not(feature = "910b-bf16"))]
    Ok(None)
}

#[cfg(feature = "910b-bf16")]
fn prefix_mlp_910b(
    ctx: &AscendNewContext,
    input: &Tensor,
    residual: &Tensor,
    scale: &Tensor,
    eps: f32,
    gate_up: &Tensor,
    down: &Bf16NzWeight,
) -> Result<Option<(Tensor, Tensor)>> {
    extern "C" {
        fn aclrtlaunch_apxinf_prefix_add_rms_norm_zn_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            input: *mut c_void,
            residual: *mut c_void,
            scale: *mut c_void,
            hidden: *mut c_void,
            packed: *mut c_void,
            eps: f32,
        ) -> u32;
        fn aclrtlaunch_apxinf_prefix_gate_up_geglu_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            input: *mut c_void,
            weight: *mut c_void,
            scratch: *mut c_void,
            output: *mut c_void,
        ) -> u32;
        fn aclrtlaunch_apxinf_prefix_down_packed_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            input: *mut c_void,
            weight: *mut c_void,
            output: *mut c_void,
        ) -> u32;
    }

    if input.shape().dims() != [951, 2048]
        || residual.shape() != input.shape()
        || scale.shape().dims() != [2048]
        || gate_up.shape().dims() != [2048, 2048, 16]
        || down.logical_shape().dims() != [16384, 2048]
        || [input, residual, scale, gate_up, &down.storage].iter().any(|tensor| {
            tensor.dtype() != DType::BF16 || tensor.device() != Device::Npu(ctx.device_id())
        })
        || !super::super::supports_910b4_1_kernels()
    {
        return Ok(None);
    }

    let input_ptr = device_ptr(input)?;
    let residual_ptr = device_ptr(residual)?;
    let scale_ptr = device_ptr(scale)?;
    let weight_ptr = device_ptr(gate_up)?;
    let down_ptr = device_ptr(&down.storage)?;
    if [input_ptr, residual_ptr, scale_ptr, weight_ptr, down_ptr].iter().any(|ptr| *ptr == 0 || ptr % 32 != 0) {
        return Ok(None);
    }

    let hidden = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    let normalized = ctx.allocate_output(Shape::new(vec![128, 960, 16]), DType::BF16)?;
    let hidden_ptr = device_ptr(&hidden)? as *mut c_void;
    let normalized_ptr = device_ptr(&normalized)? as *mut c_void;
    // Two physical staging tiles per Cube core, as defined in prefix_gate_up_layout.h.
    let scratch = ctx.allocate_output(Shape::new(vec![20, 2, 160, 192]), DType::BF16)?;
    let activated = ctx.allocate_output(Shape::new(vec![1024, 960, 16]), DType::BF16)?;
    let out = ctx.allocate_output(Shape::new(vec![951, 2048]), DType::BF16)?;
    let scratch_ptr = device_ptr(&scratch)? as *mut c_void;
    let activation_ptr = device_ptr(&activated)? as *mut c_void;
    let out_ptr = device_ptr(&out)? as *mut c_void;
    let status = unsafe {
        aclrtlaunch_apxinf_prefix_add_rms_norm_zn_910b(
            40,
            ctx.raw_stream(),
            input_ptr as *mut c_void,
            residual_ptr as *mut c_void,
            scale_ptr as *mut c_void,
            hidden_ptr,
            normalized_ptr,
            eps,
        )
    };
    acl::check(status as i32, "BF16 prefix residual RMSNorm with zN output").map_err(Error::Other)?;
    let status = unsafe {
        aclrtlaunch_apxinf_prefix_gate_up_geglu_910b(
            20,
            ctx.raw_stream(),
            normalized_ptr,
            weight_ptr as *mut c_void,
            scratch_ptr,
            activation_ptr,
        )
    };
    acl::check(status as i32, "BF16 prefix gate/up with GeGLU").map_err(Error::Other)?;
    let status = unsafe {
        aclrtlaunch_apxinf_prefix_down_packed_910b(
            20,
            ctx.raw_stream(),
            activation_ptr,
            down_ptr as *mut c_void,
            out_ptr,
        )
    };
    acl::check(status as i32, "BF16 packed prefix down projection").map_err(Error::Other)?;
    if !acl_tensor::is_in_session() {
        ctx.inner().synchronize_stream().map_err(Error::Other)?;
    }
    Ok(Some((hidden, out)))
}

/// Run both fixed-shape vision projections with an internal packed GELU activation.
pub fn try_vision_mlp_weight_nz(
    _ctx: &AscendNewContext,
    _a: &Tensor,
    _fc1: &Bf16NzWeight,
    _bias: &Tensor,
    _fc2: &Bf16NzWeight,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "910b-bf16")]
    return vision_mlp_910b(_ctx, _a, _fc1, _bias, _fc2);
    #[cfg(not(feature = "910b-bf16"))]
    Ok(None)
}

#[cfg(feature = "910b-bf16")]
fn vision_mlp_910b(
    ctx: &AscendNewContext,
    a: &Tensor,
    fc1: &Bf16NzWeight,
    bias: &Tensor,
    fc2: &Bf16NzWeight,
) -> Result<Option<Tensor>> {
    const BLOCKS: u32 = 20;
    extern "C" {
        fn aclrtlaunch_apxinf_vision_fc1_gelu_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            a: *mut c_void,
            b: *mut c_void,
            bias: *mut c_void,
            scratch: *mut c_void,
            out: *mut c_void,
        ) -> u32;
        fn aclrtlaunch_apxinf_vision_fc2_nz_910b(
            blocks: u32,
            stream: acl::aclrtStream,
            a: *mut c_void,
            b: *mut c_void,
            out: *mut c_void,
        ) -> u32;
    }

    let inputs = [a, &fc1.storage, bias, &fc2.storage];
    if a.shape().dims() != [768, 1152]
        || fc1.logical_shape().dims() != [1152, 4304]
        || fc2.logical_shape().dims() != [4304, 1152]
        || bias.shape().dims() != [4304]
        || inputs.iter().any(|t| {
            t.dtype() != DType::BF16 || t.device() != Device::Npu(ctx.device_id())
        })
        || !super::super::supports_910b4_1_kernels()
    {
        return Ok(None);
    }

    let mut pointers = [0; 4];
    for (tensor, pointer) in inputs.into_iter().zip(&mut pointers) {
        *pointer = device_ptr(tensor)?;
        if *pointer == 0 || *pointer % 32 != 0 {
            return Ok(None);
        }
    }

    let activation = ctx.allocate_output(Shape::new(vec![269, 48, 16, 16]), DType::BF16)?;
    let out = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
    let activation_ptr = device_ptr(&activation)? as *mut c_void;
    let out_ptr = device_ptr(&out)? as *mut c_void;
    // Two 128×256 BF16 staging slots per Cube core.
    let scratch = ctx.allocate_output(
        Shape::new(vec![BLOCKS as usize, 2, 128, 256]),
        DType::BF16,
    )?;
    let status = unsafe {
        aclrtlaunch_apxinf_vision_fc1_gelu_910b(
            BLOCKS,
            ctx.raw_stream(),
            pointers[0] as *mut c_void,
            pointers[1] as *mut c_void,
            pointers[2] as *mut c_void,
            device_ptr(&scratch)? as *mut c_void,
            activation_ptr,
        )
    };
    acl::check(status as i32, "BF16 packed GEMM bias GELU").map_err(Error::Other)?;
    let status = unsafe {
        aclrtlaunch_apxinf_vision_fc2_nz_910b(
            BLOCKS,
            ctx.raw_stream(),
            activation_ptr,
            pointers[3] as *mut c_void,
            out_ptr,
        )
    };
    acl::check(status as i32, "BF16 packed vision down projection").map_err(Error::Other)?;
    if !acl_tensor::is_in_session() {
        ctx.inner().synchronize_stream().map_err(Error::Other)?;
    }
    Ok(Some(out))
}

#[cfg(feature = "910b-bf16")]
type PackedGemmLaunch =
    unsafe extern "C" fn(u32, acl::aclrtStream, *mut c_void, *mut c_void, *mut c_void) -> u32;

#[cfg(feature = "910b-bf16")]
fn try_packed_gemm_910b(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Bf16NzWeight,
    out: &Tensor,
    launch: PackedGemmLaunch,
) -> Result<bool> {
    let stream = ctx.raw_stream();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let a_ptr = device_ptr(a)?;
    let b_ptr = device_ptr(&b.storage)?;
    let out_ptr = device_ptr(out)?;
    let out_end = out_ptr + out.size_in_bytes();
    if [a_ptr, b_ptr, out_ptr].iter().any(|ptr| *ptr == 0 || ptr % 32 != 0)
        || (a_ptr < out_end && out_ptr < a_ptr + a.size_in_bytes())
        || (b_ptr < out_end && out_ptr < b_ptr + b.storage.size_in_bytes())
    {
        return Ok(false);
    }
    let status = unsafe {
        launch(
            20,
            stream,
            a_ptr as *mut c_void,
            b_ptr as *mut c_void,
            out_ptr as *mut c_void,
        )
    };
    acl::check(status as i32, "BF16 packed projection").map_err(Error::Other)?;
    if !acl_tensor::is_in_session() {
        ctx.inner().synchronize_stream().map_err(Error::Other)?;
    }
    Ok(true)
}

#[cfg(feature = "910b-bf16")]
extern "C" {
    fn aclrtlaunch_apxinf_action_qkv_910b(
        blocks: u32,
        stream: acl::aclrtStream,
        a: *mut c_void,
        b: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_prefix_gate_up_910b(
        blocks: u32,
        stream: acl::aclrtStream,
        a: *mut c_void,
        b: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_prefix_down_910b(
        blocks: u32,
        stream: acl::aclrtStream,
        a: *mut c_void,
        b: *mut c_void,
        output: *mut c_void,
    ) -> u32;
}

fn matmul(
    ctx: &AscendNewContext,
    a: &Tensor,
    weight: MatmulWeight<'_>,
    out: &Tensor,
) -> Result<()> {
    #[cfg(feature = "910b-bf16")]
    if let MatmulWeight::Nz(b) = &weight {
        if a.shape().dims() == [951, 2048]
            && b.logical_shape().dims() == [2048, 32768]
            && try_packed_gemm_910b(ctx, a, b, out, aclrtlaunch_apxinf_prefix_gate_up_910b)?
        {
            return Ok(());
        }
    }
    let dtype = a.dtype();
    let acl_a = AclTensor::from_device(device_ptr(a)?, a.shape(), dtype);
    let acl_out = AclTensor::from_device(device_ptr(out)?, out.shape(), dtype);
    type Plan = unsafe extern "C" fn(
        *const aclnn::aclTensor,
        *const aclnn::aclTensor,
        *mut aclnn::aclTensor,
        i8,
        *mut u64,
        *mut *mut aclnn::aclOpExecutor,
    ) -> aclnn::aclnnStatus;
    type Execute = unsafe extern "C" fn(
        *mut c_void,
        u64,
        *mut aclnn::aclOpExecutor,
        acl::aclrtStream,
    ) -> aclnn::aclnnStatus;
    let (acl_b, plan, execute, name): (_, Plan, Execute, _) = match weight {
        MatmulWeight::Nd(b) => (
            AclTensor::from_device(device_ptr(b)?, b.shape(), dtype),
            aclnn::aclnnMatmulGetWorkspaceSize,
            aclnn::aclnnMatmul,
            "aclnnMatmul",
        ),
        MatmulWeight::TransposedNd(b, logical_shape) => {
            let k = logical_shape.dims()[0] as i64;
            let n = logical_shape.dims()[1] as i64;
            (
                AclTensor::from_device_strided(
                    device_ptr(b)?,
                    &[k, n],
                    &[1, k],
                    dtype,
                    &[n, k],
                    aclnn::aclFormat::ACL_FORMAT_ND,
                ),
                aclnn::aclnnMatmulGetWorkspaceSize,
                aclnn::aclnnMatmul,
                "aclnnMatmul (transposed RHS)",
            )
        }
        MatmulWeight::Nz(b) => (
            b.descriptor()?,
            aclnn::aclnnMatmulWeightNzGetWorkspaceSize,
            aclnn::aclnnMatmulWeightNz,
            "aclnnMatmulWeightNz",
        ),
    };

    acl_tensor::run_op(
        |ws, exec| unsafe { plan(acl_a.raw(), acl_b.raw(), acl_out.raw(), 0, ws, exec) },
        |ws, size, exec, stream| unsafe { execute(ws, size, exec, stream) },
        ctx.raw_stream(),
        name,
    )
    .map_err(Error::Other)
}

/// GEMM followed by GeGLU. The GEMM produces [M, 2N], then GeGLU reduces it to [M, N].
pub fn gemm_geglu(ctx: &AscendNewContext, args: GemmGegluArgs<'_>) -> Result<()> {
    let weight = matmul_weight(ctx, &args.gemm, true)?;
    matmul_geglu(ctx, args.gemm.a, weight, args.gemm.out)
}

/// GEMM with prepacked NZ weights, followed by GeGLU.
pub fn gemm_geglu_weight_nz(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Bf16NzWeight,
    out: &mut Tensor,
) -> Result<()> {
    let a_dims = a.shape().dims();
    let b_dims = b.logical_shape().dims();
    if a.dtype() != DType::BF16
        || out.dtype() != DType::BF16
        || a.device() != b.storage.device()
        || out.device() != b.storage.device()
        || a.device() != Device::Npu(ctx.device_id())
        || a_dims.len() != 2
        || a_dims[1] != b_dims[0]
        || out.shape().dims() != [a_dims[0], b_dims[1] / 2]
    {
        return Err(Error::Other(
            "BF16 NZ GEMM+GeGLU shape/dtype/device mismatch".into(),
        ));
    }
    matmul_geglu(ctx, a, MatmulWeight::Nz(b), out)
}

fn matmul_geglu(
    ctx: &AscendNewContext,
    a: &Tensor,
    weight: MatmulWeight<'_>,
    out: &Tensor,
) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = a.dtype();
    let a_dims = a.shape().dims();
    let b_dims = weight.shape().dims();
    let m = a_dims[a_dims.len() - 2];
    let n = b_dims[b_dims.len() - 1];
    let gemm_out_shape = Shape::new(vec![m, n]);
    let geglu_out_shape = Shape::new(vec![m, n / 2]);
    let gemm_out = ctx.allocate_output(gemm_out_shape.clone(), dtype)?;
    matmul(ctx, a, weight, &gemm_out)?;

    #[cfg(feature = "910b-bf16")]
    if try_geglu_910b(ctx, &gemm_out, out)? {
        return Ok(());
    }

    // Run GeGLU: input [M, 2N] → out [M, N], out_gelu [M, N]
    let out_ptr = device_ptr(out)?;
    // Allocate a throwaway out_gelu tensor (we only need the main output)
    let out_gelu = ctx.allocate_output(geglu_out_shape.clone(), dtype)?;
    let out_gelu_ptr = device_ptr(&out_gelu)?;

    let acl_input = AclTensor::from_device(device_ptr(&gemm_out)?, &gemm_out_shape, dtype);
    let acl_out = crate::runtime::acl_tensor::AclTensor::from_device(out_ptr, &geglu_out_shape, dtype);
    let acl_out_gelu = crate::runtime::acl_tensor::AclTensor::from_device(out_gelu_ptr, &geglu_out_shape, dtype);

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeGluGetWorkspaceSize(
                acl_input.raw(),
                1, // dim=1 (split along last dim)
                0, // approximate=0 (tanh)
                acl_out.raw(),
                acl_out_gelu.raw(),
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnGeGlu(ws, ws_size, exec, s)
        },
        stream,
        "aclnnGeGlu",
    )
    .map_err(|e| Error::Other(format!("gemm_geglu geglu: {e}")))?;

    Ok(())
}

#[cfg(feature = "910b-bf16")]
fn try_geglu_910b(ctx: &AscendNewContext, input: &Tensor, out: &Tensor) -> Result<bool> {
    let &[rows, width] = out.shape().dims() else {
        return Ok(false);
    };
    if !matches!((rows, width), (50, 4096) | (951, 16384))
        || input.shape().dims() != [rows, 2 * width]
        || [input, out]
            .iter()
            .any(|t| t.dtype() != DType::BF16 || t.device() != Device::Npu(ctx.device_id()))
        || !super::super::supports_910b4_1_kernels()
    {
        return Ok(false);
    }
    let input_ptr = device_ptr(input)?;
    let out_ptr = device_ptr(out)?;
    if [input_ptr, out_ptr].iter().any(|ptr| *ptr == 0 || ptr % 32 != 0)
        || (input_ptr < out_ptr + out.size_in_bytes()
            && out_ptr < input_ptr + input.size_in_bytes())
    {
        return Ok(false);
    }
    let stream = ctx.raw_stream();
    let status = unsafe {
        aclrtlaunch_apxinf_geglu_910b(
            40,
            stream,
            input_ptr as *mut c_void,
            out_ptr as *mut c_void,
            rows as u32,
            width as u32,
        )
    };
    acl::check(status as i32, "BF16 GeGLU").map_err(Error::Other)?;
    if !acl_tensor::is_in_session() {
        let status = unsafe { acl::aclrtSynchronizeStream(stream) };
        acl::check(status, "synchronize BF16 GeGLU").map_err(Error::Other)?;
    }
    Ok(true)
}

#[cfg(feature = "910b-bf16")]
extern "C" {
    fn aclrtlaunch_apxinf_geglu_910b(
        blocks: u32,
        stream: acl::aclrtStream,
        input: *mut c_void,
        output: *mut c_void,
        rows: u32,
        width: u32,
    ) -> u32;
}

// ── Helpers ───────────────────────────────────────────────────────────

fn device_ptr(tensor: &Tensor) -> Result<usize> {
    match tensor.storage() {
        apxinf_core::Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Other(format!(
            "expected NPU tensor, got {:?}",
            tensor.device()
        ))),
    }
}
