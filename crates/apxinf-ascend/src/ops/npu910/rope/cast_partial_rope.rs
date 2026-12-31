use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_cast_partial_rope_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        query: *mut c_void,
        key: *mut c_void,
        cos: *mut c_void,
        signed_sin: *mut c_void,
        query_out: *mut c_void,
        key_out: *mut c_void,
        tokens: u32,
    ) -> u32;
}

/// Round normalized Q/K to BF16, rotate the first 64 channels in FP32, and
/// write separate BF16 outputs. The sine table already carries the half-rotation sign.
pub fn try_cast_partial_rope_bf16(
    ctx: &AscendNewContext,
    query: &Tensor,
    key: &Tensor,
    cos: &Tensor,
    signed_sin: &Tensor,
    key_out: &mut Tensor,
) -> Result<Option<Tensor>> {
    let &[tokens, 8, 256] = query.shape().dims() else {
        return Ok(None);
    };
    if !matches!(tokens, 16 | 384 | 448 | 528)
        || key.shape().dims() != [tokens, 2, 256]
        || key_out.shape() != key.shape()
        || cos.shape().dims() != [tokens, 1, 64]
        || signed_sin.shape() != cos.shape()
        || key_out.dtype() != DType::BF16
        || [query, key, cos, signed_sin]
            .iter()
            .any(|t| t.dtype() != DType::F32)
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }

    let address = |tensor: &Tensor| {
        tensor
            .storage()
            .as_gpu()
            .map(|handle| handle.ptr())
            .ok_or(Error::Contract("partial RoPE requires device storage"))
    };
    let inputs = [query, key, cos, signed_sin];
    let [q, k, c, s] = inputs.map(address);
    let (q, k, c, s, k_out) = (q?, k?, c?, s?, address(key_out)?);
    if [q, k, c, s, k_out].iter().any(|ptr| ptr % 32 != 0) {
        return Ok(None);
    }

    let output = ctx.allocate_output(query.shape().clone(), DType::BF16)?;
    super::super::gemm::validate_bindings(ctx, &inputs, &[&output, key_out])?;
    let status = unsafe {
        aclrtlaunch_apxinf_cast_partial_rope_bf16_910b(
            if tokens == 16 { 16 } else { 40 },
            ctx.raw_stream(),
            q as *mut c_void,
            k as *mut c_void,
            c as *mut c_void,
            s as *mut c_void,
            address(&output)? as *mut c_void,
            k_out as *mut c_void,
            tokens as u32,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B cast and partial RoPE launch failed: {status}"
        )));
    }
    Ok(Some(output))
}
