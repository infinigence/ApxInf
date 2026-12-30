use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::super::{gemm::device_ptr, supports_910b4_1_kernels};
use super::{AttentionArgs, AttentionVisibility};

const QUERIES: usize = 16;
const HEADS: usize = 8;
const HEADS_PER_CUBE: usize = 2;
const HEAD_DIM: usize = 256;
const KV_HEADS: usize = 2;
const PACKED_DIMS: [usize; 4] = [KV_HEADS, HEAD_DIM / 16, 512, 16];
const PACKED_DIMS_448: [usize; 4] = [KV_HEADS, HEAD_DIM / 16, 384, 16];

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
    *mut c_void,
    *mut c_void,
) -> i32;

extern "C" {
    fn aclrtlaunch_apxinf_short_gqa_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        mask: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        output: *mut c_void,
        nz_k: *mut c_void,
        nz_v: *mut c_void,
    ) -> i32;

    fn aclrtlaunch_apxinf_short_gqa_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        mask: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        output: *mut c_void,
        nz_k: *mut c_void,
        nz_v: *mut c_void,
    ) -> i32;
}

/// Called after validation of the masked BSND bindings.
pub(super) fn try_enqueue(
    ctx: &AscendNewContext,
    args: &AttentionArgs<'_>,
    visibility: &AttentionVisibility,
    packed_key: Option<&Tensor>,
    packed_value: Option<&Tensor>,
) -> Result<bool> {
    let (keys, packed_dims, launch) = match args.key.shape().dims() {
        [1, 544, KV_HEADS, HEAD_DIM] => (
            544usize,
            PACKED_DIMS,
            aclrtlaunch_apxinf_short_gqa_bf16_910b as Launch,
        ),
        [1, 464, KV_HEADS, HEAD_DIM] => (
            464usize,
            PACKED_DIMS_448,
            aclrtlaunch_apxinf_short_gqa_448_bf16_910b as Launch,
        ),
        _ => return Ok(false),
    };
    if args.query.shape().dims() != [1, QUERIES, HEADS, HEAD_DIM]
        || args.value.shape() != args.key.shape()
        || args.out.shape() != args.query.shape()
        || !matches!(args.scale, 0.0 | 0.0625)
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
        || bias.shape().dims() != [1, 1, QUERIES, keys]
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
    let (nz_k, nz_v) = match (packed_key, packed_value) {
        (None, None) => (std::ptr::null_mut(), std::ptr::null_mut()),
        (Some(key), Some(value)) => {
            if key.shape().dims() != packed_dims
                || value.shape().dims() != packed_dims
                || key.dtype() != DType::BF16
                || value.dtype() != DType::BF16
            {
                return Ok(false);
            }
            let (kp, vp) = (device_ptr(key)?, device_ptr(value)?);
            if kp % 32 != 0 || vp % 32 != 0 {
                return Ok(false);
            }
            (kp as *mut c_void, vp as *mut c_void)
        }
        _ => return Ok(false),
    };
    let scratch = Shape::from((HEADS, QUERIES, keys));
    let scores = ctx.allocate_output(scratch.clone(), DType::F32)?;
    let probabilities = ctx.allocate_output(scratch, DType::BF16)?;
    let ptr = |tensor: &Tensor| -> Result<*mut c_void> { Ok(device_ptr(tensor)? as *mut c_void) };
    let status = unsafe {
        launch(
            (HEADS / HEADS_PER_CUBE) as u32,
            ctx.raw_stream(),
            q,
            k,
            v,
            mask,
            ptr(&scores)?,
            ptr(&probabilities)?,
            out,
            nz_k,
            nz_v,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "native short BF16 grouped attention launch failed ({status})"
        )));
    }
    Ok(true)
}
