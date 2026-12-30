//! Attention operations — FAS (FlashAttentionScore).
//!
//! Uses `aclnnFlashAttentionScore` for general attention.
//! PFA (PromptFlashAttention) has no compiled kernels on 950PR (CANN 9.1.0),
//! but FAS has 1428+ tiling key variants available.
//!
//! Key requirement: softmaxMaxOut/softmaxSumOut must be [batch, heads, seq, 8] FP32.

use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

// ── Args structs ──────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct AttentionPolicy {
    pub workspace_limit: usize,
    pub online_tune: bool,
    pub allow_fallback: bool,
    pub graph_safe: bool,
    pub deterministic: bool,
    pub cache_dir: Option<String>,
}

impl Default for AttentionPolicy {
    fn default() -> Self {
        Self {
            workspace_limit: 256 * 1024 * 1024,
            online_tune: false,
            allow_fallback: true,
            graph_safe: true,
            deterministic: false,
            cache_dir: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMask {
    None,
    Causal,
}

pub struct AttentionArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub out: &'a mut Tensor,
    pub mask: AttentionMask,
    pub scale: f32,
    pub output_scale: f32,
    pub policy: AttentionPolicy,
}

impl<'a> AttentionArgs<'a> {
    pub fn new(query: &'a Tensor, key: &'a Tensor, value: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            query,
            key,
            value,
            out,
            mask: AttentionMask::None,
            scale: 0.0, // 0 = auto (1/sqrt(head_dim))
            output_scale: 1.0,
            policy: AttentionPolicy::default(),
        }
    }
}

// ── Implementation ────────────────────────────────────────────────────

/// Attention via `aclnnFlashAttentionScore`.
///
/// Input layout: BSND (B=batch, S=seq, N=heads, D=head_dim).
/// FAS on 950PR supports head_dim=72 natively (no padding needed).
///
/// Required softmax output tensors:
/// - softmaxMaxOut: [batch, heads, seq, 8] FP32
/// - softmaxSumOut: [batch, heads, seq, 8] FP32
/// - softmaxOutOut: same shape as Q (optional, can be NULL)
pub fn attention(ctx: &AscendNewContext, args: AttentionArgs<'_>) -> Result<()> {
    attention_impl(ctx, args, None)
}

/// Use a device-resident [query rows, key rows] boolean mask (true hides a key).
/// Keep this buffer alive through graph replay and update its contents between requests.
pub fn attention_with_padding_mask(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    mask: &crate::runtime::execution::buffer::AscendBuffer,
) -> Result<()> {
    attention_impl(ctx, args, Some(mask))
}

fn attention_impl(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    mask: Option<&crate::runtime::execution::buffer::AscendBuffer>,
) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.query.dtype();

    let q_dims = args.query.shape().dims();
    let kv_dims = args.key.shape().dims();

    // Parse Q shape: [batch, seq, heads, head_dim] (BSND layout)
    let (batch, seq_len, n_heads, head_dim) = match q_dims.len() {
        4 => (q_dims[0], q_dims[1], q_dims[2], q_dims[3]),
        3 => (1, q_dims[0], q_dims[1], q_dims[2]), // [seq, heads, dim] → B=1
        _ => return Err(Error::Other(format!(
            "attention: unexpected Q rank {}, dims={:?}", q_dims.len(), q_dims
        ))),
    };
    let n_kv_heads = match kv_dims.len() {
        4 => kv_dims[2],
        3 => kv_dims[1],
        _ => return Err(Error::Other(format!(
            "attention: unexpected K rank {}, dims={:?}", kv_dims.len(), kv_dims
        ))),
    };

    let scale_value = if args.scale > 0.0 {
        args.scale as f64
    } else {
        1.0 / (head_dim as f64).sqrt()
    };

    // sparseMode: 0=none, 2=causal
    let sparse_mode = match args.mask {
        AttentionMask::None => 0i64,
        AttentionMask::Causal => 2i64,
    };

    // Create ACL tensors for Q, K, V, Out
    let acl_q = acl_tensor(args.query, dtype);
    let acl_k = acl_tensor(args.key, dtype);
    let acl_v = acl_tensor(args.value, dtype);
    let acl_out = acl_tensor(args.out, dtype);

    // Allocate softmax output buffers
    // softmaxMaxOut and softmaxSumOut: [batch, heads, seq, 8] FP32
    let sm_elem_count = batch * n_heads * seq_len * 8;
    let sm_bytes = sm_elem_count * 4; // FP32 = 4 bytes
    let sm_max_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros_session_aware(sm_bytes, ctx.device_id())?;
    let sm_sum_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros_session_aware(sm_bytes, ctx.device_id())?;

    let sm_shape = Shape::new(vec![batch, n_heads, seq_len, 8]);
    let acl_sm_max = crate::runtime::acl_tensor::AclTensor::from_device(
        sm_max_buf.raw_ptr(), &sm_shape, DType::F32,
    );
    let acl_sm_sum = crate::runtime::acl_tensor::AclTensor::from_device(
        sm_sum_buf.raw_ptr(), &sm_shape, DType::F32,
    );

    let acl_mask = if let Some(mask) = mask {
        let key_rows = kv_dims[kv_dims.len() - 3];
        if mask.device_id() != ctx.device_id() || mask.size() != seq_len * key_rows {
            return Err(Error::Other("FlashAttentionScore: invalid padding mask binding".into()));
        }
        Some(crate::runtime::acl_tensor::AclTensor::from_device_bool(
            mask.raw_ptr(), seq_len, key_rows,
        ))
    } else {
        None
    };

    let layout = std::ffi::CString::new("BSND").unwrap();

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnFlashAttentionScoreGetWorkspaceSize(
                acl_q.raw(),
                acl_k.raw(),
                acl_v.raw(),
                std::ptr::null(), // realShift
                std::ptr::null(), // dropMask
                std::ptr::null(), // paddingMask
                acl_mask.as_ref().map_or(std::ptr::null(), |mask| mask.raw()), // attenMask
                std::ptr::null(), // prefix
                scale_value,
                1.0,              // keepProb
                seq_len as i64,   // preTokens
                seq_len as i64,   // nextTokens
                n_heads as i64,   // headNum
                layout.as_ptr(),  // inputLayout
                0,                // innerPrecise
                sparse_mode,      // sparseMode
                acl_sm_max.raw(), // softmaxMaxOut
                acl_sm_sum.raw(), // softmaxSumOut
                std::ptr::null(), // softmaxOutOut (optional)
                acl_out.raw(),    // attentionOutOut
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnFlashAttentionScore(ws, ws_size, exec, s)
        },
        stream,
        "aclnnFlashAttentionScore",
    )
    .map_err(|e| Error::Other(format!("attention: {e}")))?;

    Ok(())
}

/// Prepared unmasked BF16 MQA for 50 tokens, 8 query heads and 1001 KV rows.
#[derive(Clone)]
pub struct Bf16Mqa910b {
    device_id: usize,
}

impl Bf16Mqa910b {
    const QUERY: [usize; 4] = [1, 50, 8, 256];
    const KV: [usize; 4] = [1, 1001, 1, 256];
    const ALIGNED_KV: [usize; 4] = [1, 1024, 1, 256];
    #[cfg(feature = "910b-bf16")]
    const PREFIX_ROWS: usize = 951;
    const ROWS: usize = Self::QUERY[1] * Self::QUERY[2];
    const KEYS: usize = Self::KV[1];

    /// Select the specialized path before graph capture.
    pub fn prepare(ctx: &AscendNewContext) -> Result<Option<Self>> {
        #[cfg(feature = "910b-bf16")]
        {
            ctx.ensure_context();
            if super::super::supports_910b4_1_kernels() {
                return Ok(Some(Self {
                    device_id: ctx.device_id(),
                }));
            }
        }
        let _ = ctx;
        Ok(None)
    }

    /// Reserve aligned caches for the fixed prefix/suffix geometry. The
    /// suffix is overwritten by RoPE and the remaining rows stay zero.
    pub fn try_reserve_aligned_kv(
        &self,
        ctx: &AscendNewContext,
        key: &Tensor,
        value: &Tensor,
        valid_rows: usize,
    ) -> Result<Option<(Tensor, Tensor)>> {
        #[cfg(feature = "910b-bf16")]
        {
            let shape = key.shape().dims();
            if ctx.device_id() == self.device_id
                && valid_rows == Self::KEYS
                && (shape == [Self::PREFIX_ROWS, Self::KV[3]]
                    || shape == [Self::PREFIX_ROWS, 1, Self::KV[3]])
                && value.shape() == key.shape()
                && [key, value].into_iter().all(|t| {
                    t.dtype() == DType::BF16
                        && t.device() == apxinf_core::Device::Npu(self.device_id)
                })
            {
                let shape = Shape::new(vec![Self::ALIGNED_KV[1], Self::KV[3]]);
                let cache_k = ctx.allocate_output(shape.clone(), DType::BF16)?;
                let cache_v = ctx.allocate_output(shape, DType::BF16)?;
                let status = unsafe {
                    aclrtlaunch_apxinf_action_reserve_aligned_kv_910b(
                        (Self::ALIGNED_KV[1] / 32) as u32,
                        ctx.raw_stream(),
                        device_ptr(key)? as *mut _,
                        device_ptr(value)? as *mut _,
                        device_ptr(&cache_k)? as *mut _,
                        device_ptr(&cache_v)? as *mut _,
                    )
                };
                crate::runtime::ffi::acl::check(status as i32, "reserve aligned BF16 action KV")
                    .map_err(Error::Other)?;
                if !crate::runtime::acl_tensor::is_in_session() {
                    ctx.inner().synchronize_stream().map_err(Error::Other)?;
                }
                return Ok(Some((cache_k, cache_v)));
            }
        }
        let _ = (ctx, key, value, valid_rows);
        Ok(None)
    }

    pub fn storage_rows(&self, valid_rows: usize, available_rows: usize) -> usize {
        if valid_rows == Self::KEYS && available_rows == Self::ALIGNED_KV[1] {
            available_rows
        } else {
            valid_rows
        }
    }

    pub fn matches(&self, args: &AttentionArgs<'_>) -> bool {
        args.key.shape().dims() == Self::KV && self.matches_with_valid_rows(args, Self::KEYS)
    }

    pub fn matches_with_valid_rows(&self, args: &AttentionArgs<'_>, valid_rows: usize) -> bool {
        valid_rows == Self::KEYS
            && args.mask == AttentionMask::None
            && (args.scale == 0.0 || args.scale == 0.0625)
            && args.output_scale == 1.0
            && args.query.shape().dims() == Self::QUERY
            && args.out.shape().dims() == Self::QUERY
            && (args.key.shape().dims() == Self::KV || args.key.shape().dims() == Self::ALIGNED_KV)
            && args.value.shape() == args.key.shape()
            && [args.query, args.key, args.value, &*args.out]
                .into_iter()
                .all(|t| t.dtype() == DType::BF16
                    && t.device() == apxinf_core::Device::Npu(self.device_id))
    }

    pub fn run(&self, ctx: &AscendNewContext, args: AttentionArgs<'_>) -> Result<()> {
        if !self.matches(&args) {
            return Err(Error::Other("BF16 MQA shape/dtype/device mismatch".into()));
        }
        self.run_with_valid_rows(ctx, args, Self::KEYS)
    }

    pub fn run_with_valid_rows(
        &self,
        ctx: &AscendNewContext,
        args: AttentionArgs<'_>,
        valid_rows: usize,
    ) -> Result<()> {
        if ctx.device_id() != self.device_id || !self.matches_with_valid_rows(&args, valid_rows) {
            return Err(Error::Other("BF16 MQA shape/dtype/device mismatch".into()));
        }

        #[cfg(feature = "910b-bf16")]
        return self.run_910b(ctx, args, None);
        #[cfg(not(feature = "910b-bf16"))]
        Err(Error::Other("BF16 MQA requires the 910B kernel feature".into()))
    }

    #[cfg(feature = "910b-bf16")]
    pub fn run_with_prefix_mask(
        &self,
        ctx: &AscendNewContext,
        args: AttentionArgs<'_>,
        valid_prefix: &crate::runtime::execution::buffer::AscendBuffer,
    ) -> Result<()> {
        if ctx.device_id() != self.device_id
            || !self.matches_with_valid_rows(&args, Self::KEYS)
            || args.key.shape().dims() != Self::ALIGNED_KV
            || valid_prefix.device_id() != ctx.device_id()
            || valid_prefix.size() != 4
        {
            return Err(Error::Other("invalid BF16 action MQA prefix mask binding".into()));
        }
        self.run_910b(ctx, args, Some(valid_prefix))
    }

    #[cfg(feature = "910b-bf16")]
    fn run_910b(
        &self,
        ctx: &AscendNewContext,
        args: AttentionArgs<'_>,
        valid_prefix: Option<&crate::runtime::execution::buffer::AscendBuffer>,
    ) -> Result<()> {
        use super::super::gemm::{gemm, GemmArgs};
        use crate::runtime::ffi::acl;
        use std::ffi::c_void;

        // All queries use the same KV head. Flatten token and head without a copy.
        let query_shape = Shape::new(vec![Self::ROWS, Self::QUERY[3]]);
        let storage_rows = args.key.shape().dims()[1];
        let kv_shape = Shape::new(vec![storage_rows, Self::KV[3]]);
        let score_shape = Shape::new(vec![Self::ROWS, storage_rows]);
        let query = args.query.reshape(query_shape.clone())?;
        let key = args.key.reshape(kv_shape.clone())?;
        let value = args.value.reshape(kv_shape)?;
        let mut out = args.out.reshape(query_shape)?;
        let mut scores = ctx.allocate_output(score_shape.clone(), DType::BF16)?;
        let probabilities = ctx.allocate_output(score_shape, DType::BF16)?;
        gemm(ctx, GemmArgs::new(&query, &key, &mut scores).with_transposed_rhs())?;

        let stream = ctx.raw_stream();
        let launch_softmax = if storage_rows == Self::ALIGNED_KV[1] {
            aclrtlaunch_apxinf_action_aligned_softmax_910b
        } else {
            aclrtlaunch_apxinf_action_scaled_softmax_910b
        };
        let blocks = (Self::ROWS / 16) as u32;
        let scores_ptr = device_ptr(&scores)? as *mut c_void;
        let probabilities_ptr = device_ptr(&probabilities)? as *mut c_void;
        let status = unsafe {
            if let Some(valid_prefix) = valid_prefix {
                aclrtlaunch_apxinf_action_dynamic_softmax_910b(
                    blocks, stream, scores_ptr, probabilities_ptr, valid_prefix.raw_ptr() as *mut c_void,
                )
            } else {
                launch_softmax(blocks, stream, scores_ptr, probabilities_ptr)
            }
        };
        acl::check(status as i32, "BF16 action scaled softmax").map_err(Error::Other)?;
        if !crate::runtime::acl_tensor::is_in_session() {
            ctx.inner().synchronize_stream().map_err(Error::Other)?;
        }

        gemm(ctx, GemmArgs::new(&probabilities, &value, &mut out))
    }
}

#[cfg(feature = "910b-bf16")]
extern "C" {
    fn aclrtlaunch_apxinf_action_reserve_aligned_kv_910b(
        blocks: u32,
        stream: crate::runtime::ffi::acl::aclrtStream,
        prefix_k: *mut std::ffi::c_void,
        prefix_v: *mut std::ffi::c_void,
        cache_k: *mut std::ffi::c_void,
        cache_v: *mut std::ffi::c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_action_dynamic_softmax_910b(
        blocks: u32,
        stream: crate::runtime::ffi::acl::aclrtStream,
        scores: *mut std::ffi::c_void,
        probabilities: *mut std::ffi::c_void,
        valid_prefix: *mut std::ffi::c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_action_aligned_softmax_910b(
        blocks: u32,
        stream: crate::runtime::ffi::acl::aclrtStream,
        scores: *mut std::ffi::c_void,
        probabilities: *mut std::ffi::c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_action_scaled_softmax_910b(
        blocks: u32,
        stream: crate::runtime::ffi::acl::aclrtStream,
        scores: *mut std::ffi::c_void,
        probabilities: *mut std::ffi::c_void,
    ) -> u32;
}

// ── Helpers ───────────────────────────────────────────────────────────

fn device_ptr(tensor: &Tensor) -> Result<usize> {
    match tensor.storage() {
        Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Other(format!(
            "expected NPU tensor, got {:?}",
            tensor.device()
        ))),
    }
}

fn acl_tensor(tensor: &Tensor, dtype: apxinf_core::DType) -> crate::runtime::acl_tensor::AclTensor {
    crate::runtime::acl_tensor::AclTensor::from_device(
        device_ptr(tensor).unwrap_or(0),
        tensor.shape(),
        dtype,
    )
}
