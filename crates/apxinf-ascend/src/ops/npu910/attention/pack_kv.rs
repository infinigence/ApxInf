use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::super::{gemm::device_ptr, supports_910b4_1_kernels};

type Launch = unsafe extern "C" fn(
    u32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> i32;

extern "C" {
    fn aclrtlaunch_apxinf_pack_attention_kv_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        key: *mut c_void,
        value: *mut c_void,
        key_packed: *mut c_void,
        value_packed: *mut c_void,
    ) -> i32;

    fn aclrtlaunch_apxinf_pack_attention_kv_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        key: *mut c_void,
        value: *mut c_void,
        key_packed: *mut c_void,
        value_packed: *mut c_void,
    ) -> i32;
}

/// Pack the first 512 prompt rows of a dense [544, 2, 256] K/V cache into the
/// FRACTAL_NZ panel layout [2, 16, 512, 16] consumed by the short Action GQA
/// kernel. Unsupported devices or shapes are a no-op; the attention dispatch
/// then keeps its dense Nd2Nz path.
pub fn pack_prompt_kv_bf16(
    ctx: &AscendNewContext,
    key: &Tensor,
    value: &Tensor,
    key_packed: &Tensor,
    value_packed: &Tensor,
) -> Result<()> {
    if !supports_910b4_1_kernels() {
        return Ok(());
    }
    let (blocks, launch) = match (
        key.shape().dims(),
        key_packed.shape().dims(),
    ) {
        ([544, 2, 256], [2, 16, 512, 16]) => (32u32, aclrtlaunch_apxinf_pack_attention_kv_bf16_910b as Launch),
        ([464, 2, 256], [2, 16, 384, 16]) => (24u32, aclrtlaunch_apxinf_pack_attention_kv_448_bf16_910b as Launch),
        _ => return Ok(()),
    };
    if value.shape() != key.shape()
        || value_packed.shape() != key_packed.shape()
        || [key, value, key_packed, value_packed]
            .iter()
            .any(|tensor| tensor.dtype() != DType::BF16)
    {
        return Ok(());
    }
    ctx.ensure_context();
    let ptr = |tensor: &Tensor| -> Result<*mut c_void> {
        let address = device_ptr(tensor)?;
        if address % 32 != 0 {
            return Err(Error::Contract("unaligned attention KV pack binding"));
        }
        Ok(address as *mut c_void)
    };
    let status = unsafe {
        launch(
            blocks,
            ctx.raw_stream(),
            ptr(key)?,
            ptr(value)?,
            ptr(key_packed)?,
            ptr(value_packed)?,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B attention KV pack launch failed ({status})"
        )));
    }
    Ok(())
}
