use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::super::gemm::{device_ptr, validate_bindings};

extern "C" {
    fn aclrtlaunch_apxinf_packed_qkv_rms_partial_rope_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        packed: *mut c_void,
        q_weight: *mut c_void,
        k_weight: *mut c_void,
        cos: *mut c_void,
        signed_sin: *mut c_void,
        query: *mut c_void,
        gate: *mut c_void,
        key: *mut c_void,
        value: *mut c_void,
        eps: f32,
        tokens: u32,
    ) -> u32;
}

/// Split the [query, gate, key, value] BF16 projection, normalize Q and K in
/// FP32 and round them to BF16 before partial RoPE. Gate and value keep
/// their projection bits. K and V are written to the supplied cache views.
pub fn try_packed_qkv_rms_partial_rope_bf16(
    ctx: &AscendNewContext,
    packed: &Tensor,
    [q_weight, k_weight]: [&Tensor; 2],
    [cos, signed_sin]: [&Tensor; 2],
    [key, value]: [&mut Tensor; 2],
    eps: f32,
) -> Result<Option<[Tensor; 2]>> {
    let &[tokens, 5120] = packed.shape().dims() else {
        return Ok(None);
    };
    if !matches!(tokens, 16 | 320 | 384 | 448 | 528)
        || [packed, &*key, &*value]
            .iter()
            .any(|t| t.dtype() != DType::BF16)
        || key.shape().dims() != [tokens, 2, 256]
        || value.shape() != key.shape()
        || [q_weight, k_weight]
            .iter()
            .any(|t| t.shape().dims() != [256] || t.dtype() != DType::F32)
        || cos.shape().dims() != [tokens, 1, 64]
        || signed_sin.shape() != cos.shape()
        || cos.dtype() != DType::F32
        || signed_sin.dtype() != DType::F32
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }
    let inputs = [packed, q_weight, k_weight, cos, signed_sin];
    let [packed_ptr, q_weight_ptr, k_weight_ptr, cos_ptr, sin_ptr, key_ptr, value_ptr] =
        [packed, q_weight, k_weight, cos, signed_sin, &*key, &*value].map(device_ptr);
    let (packed_ptr, q_weight_ptr, k_weight_ptr, cos_ptr, sin_ptr, key_ptr, value_ptr) = (
        packed_ptr?,
        q_weight_ptr?,
        k_weight_ptr?,
        cos_ptr?,
        sin_ptr?,
        key_ptr?,
        value_ptr?,
    );
    if [
        packed_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_ptr,
        sin_ptr,
        key_ptr,
        value_ptr,
    ]
    .iter()
    .any(|ptr| ptr % 32 != 0)
    {
        return Ok(None);
    }

    let query = ctx.allocate_output((tokens, 8, 256).into(), DType::BF16)?;
    let gate = ctx.allocate_output((tokens, 2048).into(), DType::BF16)?;
    validate_bindings(ctx, &inputs, &[&query, &gate, key, value])?;
    let status = unsafe {
        aclrtlaunch_apxinf_packed_qkv_rms_partial_rope_bf16_910b(
            if tokens == 16 { 16 } else { 40 },
            ctx.raw_stream(),
            packed_ptr as *mut c_void,
            q_weight_ptr as *mut c_void,
            k_weight_ptr as *mut c_void,
            cos_ptr as *mut c_void,
            sin_ptr as *mut c_void,
            device_ptr(&query)? as *mut c_void,
            device_ptr(&gate)? as *mut c_void,
            key_ptr as *mut c_void,
            value_ptr as *mut c_void,
            eps,
            tokens as u32,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B packed QKV RMS and partial RoPE launch failed: {status}"
        )));
    }
    Ok(Some([query, gate]))
}
