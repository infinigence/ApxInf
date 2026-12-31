use std::ffi::{c_char, c_void};
use std::ptr::null;

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::runtime::{
    acl_tensor::{run_op, AclIntArray, AclTensor},
    execution::AscendNewContext,
    ffi::{
        acl::aclrtStream,
        aclnn::{aclIntArray, aclOpExecutor, aclTensor, aclnnStatus},
    },
};

use super::super::gemm::{device_ptr, validate_bindings};

extern "C" {
    fn aclrtlaunch_apxinf_vision_attention_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        out: *mut c_void,
    ) -> i32;

    fn aclnnFlashAttentionVarLenScoreGetWorkspaceSize(
        query: *const aclTensor,
        key: *const aclTensor,
        value: *const aclTensor,
        real_shift: *const aclTensor,
        drop_mask: *const aclTensor,
        padding_mask: *const aclTensor,
        attention_mask: *const aclTensor,
        prefix: *const aclIntArray,
        query_ends: *const aclIntArray,
        kv_ends: *const aclIntArray,
        scale: f64,
        keep_prob: f64,
        pre_tokens: i64,
        next_tokens: i64,
        heads: i64,
        layout: *mut c_char,
        inner_precise: i64,
        sparse_mode: i64,
        softmax_max: *const aclTensor,
        softmax_sum: *const aclTensor,
        softmax_out: *const aclTensor,
        out: *const aclTensor,
        workspace_size: *mut u64,
        executor: *mut *mut aclOpExecutor,
    ) -> aclnnStatus;

    fn aclnnFlashAttentionVarLenScore(
        workspace: *mut c_void,
        workspace_size: u64,
        executor: *mut aclOpExecutor,
        stream: aclrtStream,
    ) -> aclnnStatus;
}

use super::PackedSelfAttentionScratch;

const VISION_BLOCKS: usize = 20;
const VISION_SLOTS: usize = 2;
const VISION_TILE_ROWS: usize = 96;
const VISION_SCORE_PITCH: usize = 320;
const VISION_ENDS: [i64; 3] = [308, 588, 868];

/// Unmasked BF16 self-attention over independent sequences packed in [T,N,D].
/// Each entry in `ends` is a cumulative token count. On Ascend 910B4-1 the
/// call enqueues one attention operation and returns true.
pub fn try_packed_self_attention_bf16(
    ctx: &AscendNewContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    ends: &[i64],
    out: &mut Tensor,
) -> Result<bool> {
    let mut scratch = PackedSelfAttentionScratch::default();
    try_packed_self_attention_bf16_with_scratch(ctx, q, k, v, ends, out, &mut scratch)
}

/// Packed self-attention that reuses caller-owned handoff storage between calls.
pub fn try_packed_self_attention_bf16_with_scratch(
    ctx: &AscendNewContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    ends: &[i64],
    out: &mut Tensor,
    scratch: &mut PackedSelfAttentionScratch,
) -> Result<bool> {
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }

    let &[tokens, heads, width] = q.shape().dims() else {
        return Err(Error::Contract("packed self-attention requires TND"));
    };
    if !(1..=1_048_576).contains(&tokens)
        || !(1..=256).contains(&heads)
        || !(1..=768).contains(&width)
        || ends.len() > 2048
        || ends.last() != Some(&(tokens as i64))
        || ends.first().is_none_or(|&end| end <= 0)
        || ends.windows(2).any(|pair| pair[0] >= pair[1])
        || [q, k, v, &*out]
            .iter()
            .any(|tensor| tensor.dtype() != DType::BF16 || tensor.shape() != q.shape())
    {
        return Err(Error::Contract("invalid packed self-attention layout"));
    }
    validate_bindings(ctx, &[q, k, v], &[out])?;
    if tokens == 868 && heads == 16 && width == 64 && ends == VISION_ENDS {
        if let [Ok(qp), Ok(kp), Ok(vp), Ok(op)] = [q, k, v, &*out].map(device_ptr) {
            if [qp, kp, vp, op].iter().all(|ptr| ptr % 32 == 0) {
                if scratch.vision.is_none() {
                    let shape = Shape::from((
                        VISION_BLOCKS,
                        VISION_SLOTS,
                        VISION_TILE_ROWS,
                        VISION_SCORE_PITCH,
                    ));
                    scratch.vision = Some((
                        ctx.allocate_output(shape.clone(), DType::F32)?,
                        ctx.allocate_output(shape, DType::BF16)?,
                    ));
                }
                let (scores, probabilities) = scratch.vision.as_ref().unwrap();
                let sp = device_ptr(scores)?;
                let pp = device_ptr(probabilities)?;
                if sp % 32 == 0 && pp % 32 == 0 {
                    let status = unsafe {
                        aclrtlaunch_apxinf_vision_attention_bf16_910b(
                            VISION_BLOCKS as u32,
                            ctx.raw_stream(),
                            qp as *mut c_void,
                            kp as *mut c_void,
                            vp as *mut c_void,
                            sp as *mut c_void,
                            pp as *mut c_void,
                            op as *mut c_void,
                        )
                    };
                    if status != 0 {
                        return Err(Error::Other(format!(
                            "native vision BF16 attention launch failed ({status})"
                        )));
                    }
                    return Ok(true);
                }
            }
        }
    }

    // The ACLNN caller uses [T,N,8] descriptors for the statistics.
    let stats_shape = Shape::from((tokens, heads, 8));
    let max = ctx.allocate_output(stats_shape.clone(), DType::F32)?;
    let sum = ctx.allocate_output(stats_shape, DType::F32)?;
    let descriptor = |tensor: &Tensor| {
        let desc = AclTensor::from_device(device_ptr(tensor)?, tensor.shape(), tensor.dtype());
        if desc.raw().is_null() {
            return Err(Error::Contract(
                "could not describe packed self-attention tensor",
            ));
        }
        Ok(desc)
    };
    let [q, k, v, out, max, sum] = [q, k, v, &*out, &max, &sum].map(descriptor);
    let (q, k, v, out, max, sum) = (q?, k?, v?, out?, max?, sum?);
    let sequences = AclIntArray::new(ends);
    if sequences.raw().is_null() {
        return Err(Error::Contract("could not describe packed sequence ends"));
    }
    let mut layout = *b"TND\0";
    let scale = 1.0 / (width as f64).sqrt();
    run_op(
        |ws, exec| unsafe {
            aclnnFlashAttentionVarLenScoreGetWorkspaceSize(
                q.raw(),
                k.raw(),
                v.raw(),
                null(), // real shift
                null(), // dropout mask
                null(), // padding mask
                null(), // attention mask
                null(), // sparse prefix
                sequences.raw(),
                sequences.raw(),
                scale,
                1.0,           // keep probability
                tokens as i64, // pre tokens (unused without a mask)
                tokens as i64, // next tokens
                heads as i64,
                layout.as_mut_ptr().cast(),
                0, // inner precise
                0, // sparse mode
                max.raw(),
                sum.raw(),
                null(), // reserved softmax output
                out.raw(),
                ws,
                exec,
            )
        },
        |ws, size, exec, stream| unsafe { aclnnFlashAttentionVarLenScore(ws, size, exec, stream) },
        ctx.raw_stream(),
        "aclnnFlashAttentionVarLenScore",
    )
    .map_err(Error::Other)?;
    Ok(true)
}
