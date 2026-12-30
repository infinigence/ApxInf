use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::super::{gemm::device_ptr, supports_910b4_1_kernels};
use super::{AttentionArgs, AttentionVisibility};

const TOKENS: usize = 528;
const TOKENS_384: usize = 384;
const TOKENS_320: usize = 320;
const KEYS_SUFFIX: usize = 384;
const HEADS: usize = 8;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const TILE_ROWS: usize = 48;
const TILE_ROWS_384: usize = 64;
const BLOCKS: usize = 20;
const SLOTS: usize = 4;
const MAX_TASKS: usize = 5;
const MAX_TASKS_384: usize = 3;
const SLOTS_320: usize = 2;
const MAX_TASKS_320: usize = 2;

type Launch = unsafe extern "C" fn(
    u32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
) -> i32;

extern "C" {
    fn aclrtlaunch_apxinf_prefill_attention_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        mask: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        output: *mut c_void,
        causal: i32,
    ) -> i32;

    fn aclrtlaunch_apxinf_prefill_attention_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        mask: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        output: *mut c_void,
        causal: i32,
    ) -> i32;

    fn aclrtlaunch_apxinf_prefill_attention_320_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        mask: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        output: *mut c_void,
        causal: i32,
    ) -> i32;
}

/// Called after validation of the masked BSND bindings.
pub(super) fn try_enqueue(
    ctx: &AscendNewContext,
    args: &AttentionArgs<'_>,
    visibility: &AttentionVisibility,
) -> Result<bool> {
    let (tokens, key_tokens, tile_rows, slots, max_tasks, launch): (
        usize,
        usize,
        usize,
        usize,
        usize,
        Launch,
    ) = match (args.query.shape().dims(), args.key.shape().dims()) {
        ([1, TOKENS, HEADS, HEAD_DIM], [1, TOKENS, KV_HEADS, HEAD_DIM]) => (
            TOKENS,
            TOKENS,
            TILE_ROWS,
            SLOTS,
            MAX_TASKS,
            aclrtlaunch_apxinf_prefill_attention_bf16_910b,
        ),
        ([1, TOKENS_384, HEADS, HEAD_DIM], [1, TOKENS_384, KV_HEADS, HEAD_DIM]) => (
            TOKENS_384,
            TOKENS_384,
            TILE_ROWS_384,
            SLOTS,
            MAX_TASKS_384,
            aclrtlaunch_apxinf_prefill_attention_384_bf16_910b,
        ),
        ([1, TOKENS_320, HEADS, HEAD_DIM], [1, KEYS_SUFFIX, KV_HEADS, HEAD_DIM]) => (
            TOKENS_320,
            KEYS_SUFFIX,
            TILE_ROWS_384,
            SLOTS_320,
            MAX_TASKS_320,
            aclrtlaunch_apxinf_prefill_attention_320_bf16_910b,
        ),
        _ => return Ok(false),
    };
    if args.value.shape() != args.key.shape()
        || args.out.shape() != args.query.shape()
        || !matches!(args.scale, 0.0 | 0.0625)
    {
        return Ok(false);
    }
    if [args.query, args.key, args.value, &*args.out]
        .iter()
        .any(|tensor| tensor.dtype() != DType::BF16)
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !supports_910b4_1_kernels() {
        return Ok(false);
    }

    let bias = visibility.device_bias();
    if bias.dtype() != DType::F32
        || bias.device() != apxinf_core::Device::Npu(ctx.device_id())
        || bias.shape().dims() != [1, 1, args.query.shape().dims()[1], key_tokens]
    {
        return Ok(false);
    }
    let inputs = [args.query, args.key, args.value, bias, &*args.out];
    let mut addresses = [std::ptr::null_mut(); 5];
    for (address, tensor) in addresses.iter_mut().zip(inputs) {
        let ptr = device_ptr(tensor)?;
        if ptr % 32 != 0 {
            return Ok(false);
        }
        *address = ptr as *mut c_void;
    }
    let [q, k, v, mask, out] = addresses;
    let scores = ctx.allocate_output(
        Shape::from((BLOCKS, slots, tile_rows, key_tokens)),
        DType::F32,
    )?;
    let probabilities = ctx.allocate_output(
        Shape::from((BLOCKS, max_tasks, tile_rows, key_tokens)),
        DType::BF16,
    )?;
    let scores_ptr = device_ptr(&scores)?;
    let probabilities_ptr = device_ptr(&probabilities)?;
    if scores_ptr % 32 != 0 || probabilities_ptr % 32 != 0 {
        return Ok(false);
    }
    let causal = i32::from(if tokens == TOKENS_320 {
        visibility.causal_suffix()
    } else {
        visibility.prefix_causal_valid().is_some()
    });
    let status = unsafe {
        launch(
            BLOCKS as u32,
            ctx.raw_stream(),
            q,
            k,
            v,
            mask,
            scores_ptr as *mut c_void,
            probabilities_ptr as *mut c_void,
            out,
            causal,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "native prefill BF16 attention launch failed ({status})"
        )));
    }
    Ok(true)
}
