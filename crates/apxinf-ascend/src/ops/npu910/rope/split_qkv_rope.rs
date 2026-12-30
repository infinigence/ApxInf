use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::super::gemm::{device_ptr, validate_bindings};

extern "C" {
    fn aclrtlaunch_apxinf_split_qkv_rope_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        qkv: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        query: *mut c_void,
        key: *mut c_void,
        value: *mut c_void,
    ) -> u32;
}

/// Split a BF16 QKV projection into TND tensors and apply FP32 half-layout
/// rotation to Q and K. The sine table repeats its first half and the kernel
/// applies the half-rotation sign.
pub fn try_split_qkv_rope_bf16(
    ctx: &AscendNewContext,
    qkv: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Option<[Tensor; 3]>> {
    if qkv.shape().dims() != [868, 3072]
        || cos.shape().dims() != [868, 1, 64]
        || sin.shape() != cos.shape()
        || qkv.dtype() != DType::BF16
        || cos.dtype() != DType::F32
        || sin.dtype() != DType::F32
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }

    let inputs = [qkv, cos, sin];
    let [qkv_ptr, cos_ptr, sin_ptr] = inputs.map(device_ptr);
    let (qkv_ptr, cos_ptr, sin_ptr) = (qkv_ptr?, cos_ptr?, sin_ptr?);
    if [qkv_ptr, cos_ptr, sin_ptr].iter().any(|ptr| ptr % 32 != 0) {
        return Ok(None);
    }

    let shape = (868, 16, 64).into();
    let query = ctx.allocate_output(shape, DType::BF16)?;
    let key = ctx.allocate_output(query.shape().clone(), DType::BF16)?;
    let value = ctx.allocate_output(query.shape().clone(), DType::BF16)?;
    validate_bindings(ctx, &inputs, &[&query, &key, &value])?;
    let status = unsafe {
        aclrtlaunch_apxinf_split_qkv_rope_bf16_910b(
            40,
            ctx.raw_stream(),
            qkv_ptr as *mut c_void,
            cos_ptr as *mut c_void,
            sin_ptr as *mut c_void,
            device_ptr(&query)? as *mut c_void,
            device_ptr(&key)? as *mut c_void,
            device_ptr(&value)? as *mut c_void,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B split QKV and RoPE launch failed: {status}"
        )));
    }
    Ok(Some([query, key, value]))
}
