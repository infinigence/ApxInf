use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::{HEADS, WIDTH};

extern "C" {
    fn aclrtlaunch_apxinf_delta_qkv_l2_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        qkv: *mut c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        rows: u32,
        eps: f32,
    ) -> u32;
}

/// Split convolved [rows, 3, 16, 128] BF16 QKV into contiguous Q, K, V
/// matrices and apply the FP32 L2 normalization to Q and K.
pub fn try_split_l2_qkv_bf16(
    ctx: &AscendNewContext,
    qkv: &Tensor,
    query: &mut Tensor,
    key: &mut Tensor,
    value: &mut Tensor,
    eps: f32,
) -> Result<bool> {
    let &[rows, columns] = qkv.shape().dims() else {
        return Ok(false);
    };
    let tnd = [rows, HEADS, WIDTH];
    if rows == 0
        || rows > u32::MAX as usize
        || columns != 3 * HEADS * WIDTH
        || !eps.is_finite()
        || eps <= 0.0
        || query.shape().dims() != tnd
        || key.shape().dims() != tnd
        || value.shape().dims() != tnd
        || [qkv, &*query, &*key, &*value]
            .iter()
            .any(|t| t.dtype() != DType::BF16 || t.device() != Device::Npu(ctx.device_id()))
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let ptr = |tensor: &Tensor| -> Result<usize> {
        let address = tensor
            .storage()
            .as_gpu()
            .map(|handle| handle.ptr())
            .filter(|&ptr| ptr != 0 && ptr % 32 == 0)
            .ok_or(Error::Contract("invalid 910B delta QKV storage"))?;
        Ok(address)
    };
    let (qkv_ptr, query_ptr, key_ptr, value_ptr) =
        (ptr(qkv)?, ptr(query)?, ptr(key)?, ptr(value)?);
    let qkv_end = qkv_ptr + qkv.size_in_bytes();
    let outputs = [(query_ptr, query.size_in_bytes()), (key_ptr, key.size_in_bytes()), (value_ptr, value.size_in_bytes())];
    for (index, &(out, bytes)) in outputs.iter().enumerate() {
        if out < qkv_end && qkv_ptr < out + bytes {
            return Ok(false);
        }
        for &(other, other_bytes) in &outputs[..index] {
            if out < other + other_bytes && other < out + bytes {
                return Ok(false);
            }
        }
    }
    let status = unsafe {
        aclrtlaunch_apxinf_delta_qkv_l2_bf16_910b(
            40,
            ctx.raw_stream(),
            qkv_ptr as *mut c_void,
            query_ptr as *mut c_void,
            key_ptr as *mut c_void,
            value_ptr as *mut c_void,
            rows as u32,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta QKV L2 launch failed: {status}"
        )));
    }
    Ok(true)
}

extern "C" {
    fn aclrtlaunch_apxinf_delta_conv_l2_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        padded: *mut c_void,
        tap0: *mut c_void,
        tap1: *mut c_void,
        tap2: *mut c_void,
        tap3: *mut c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_delta_conv_l2_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        padded: *mut c_void,
        tap0: *mut c_void,
        tap1: *mut c_void,
        tap2: *mut c_void,
        tap3: *mut c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        eps: f32,
    ) -> u32;
}

/// Fuse the four-tap causal convolution, SiLU and L2 normalization into the
/// contiguous TND Q, K, V buffers for the P448 CANN chunk rule.
pub fn try_conv_l2_qkv_bf16(
    ctx: &AscendNewContext,
    padded: &Tensor,
    taps: &[Tensor],
    query: &mut Tensor,
    key: &mut Tensor,
    value: &mut Tensor,
    eps: f32,
) -> Result<bool> {
    const CHANNELS: usize = 6144;
    let [tap0, tap1, tap2, tap3] = taps else {
        return Ok(false);
    };
    let rows = match padded.shape().dims() {
        [451, CHANNELS] => 448usize,
        [387, CHANNELS] => 384usize,
        _ => return Ok(false),
    };
    let tnd = [rows, HEADS, WIDTH];
    if padded.shape().dims() != [rows + 3, CHANNELS]
        || padded.dtype() != DType::BF16
        || taps.iter().any(|tap| {
            tap.dtype() != DType::F32 || tap.shape().dims() != [1, CHANNELS]
        })
        || !eps.is_finite()
        || eps <= 0.0
        || query.shape().dims() != tnd
        || key.shape().dims() != tnd
        || value.shape().dims() != tnd
        || [padded, tap0, tap1, tap2, tap3, &*query, &*key, &*value]
            .iter()
            .any(|t| t.device() != Device::Npu(ctx.device_id()))
        || [&*query, &*key, &*value]
            .iter()
            .any(|t| t.dtype() != DType::BF16)
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let ptr = |tensor: &Tensor| -> Result<usize> {
        let address = tensor
            .storage()
            .as_gpu()
            .map(|handle| handle.ptr())
            .filter(|&ptr| ptr != 0 && ptr % 32 == 0)
            .ok_or(Error::Contract("invalid 910B delta conv L2 storage"))?;
        Ok(address)
    };
    let (padded_ptr, t0, t1, t2, t3, q, k, v) = (
        ptr(padded)?,
        ptr(tap0)?,
        ptr(tap1)?,
        ptr(tap2)?,
        ptr(tap3)?,
        ptr(&*query)?,
        ptr(&*key)?,
        ptr(&*value)?,
    );
    let overlaps = |a: usize, a_bytes: usize, b: usize, b_bytes: usize| {
        a < b + b_bytes && b < a + a_bytes
    };
    let outputs = [
        (q, query.size_in_bytes()),
        (k, key.size_in_bytes()),
        (v, value.size_in_bytes()),
    ];
    let inputs = [
        (padded_ptr, padded.size_in_bytes()),
        (t0, tap0.size_in_bytes()),
        (t1, tap1.size_in_bytes()),
        (t2, tap2.size_in_bytes()),
        (t3, tap3.size_in_bytes()),
    ];
    for (index, &(out, out_bytes)) in outputs.iter().enumerate() {
        for &(input, input_bytes) in &inputs {
            if overlaps(out, out_bytes, input, input_bytes) {
                return Ok(false);
            }
        }
        for &(other, other_bytes) in &outputs[..index] {
            if overlaps(out, out_bytes, other, other_bytes) {
                return Ok(false);
            }
        }
    }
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
        f32,
    ) -> u32;
    let launch: Launch = if rows == 448 {
        aclrtlaunch_apxinf_delta_conv_l2_448_bf16_910b
    } else {
        aclrtlaunch_apxinf_delta_conv_l2_384_bf16_910b
    };
    let status = unsafe {
        launch(
            40,
            ctx.raw_stream(),
            padded_ptr as *mut c_void,
            t0 as *mut c_void,
            t1 as *mut c_void,
            t2 as *mut c_void,
            t3 as *mut c_void,
            q as *mut c_void,
            k as *mut c_void,
            v as *mut c_void,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta conv L2 launch failed: {status}"
        )));
    }
    Ok(true)
}
