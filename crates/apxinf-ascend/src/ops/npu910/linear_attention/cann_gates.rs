use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::HEADS;

extern "C" {
    fn aclrtlaunch_apxinf_delta_cann_gates_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        ab: *mut c_void,
        dt_bias: *mut c_void,
        negative_decay: *mut c_void,
        beta: *mut c_void,
        log_decay: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_delta_cann_gates_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        ab: *mut c_void,
        dt_bias: *mut c_void,
        negative_decay: *mut c_void,
        beta: *mut c_void,
        log_decay: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_delta_cann_gates_320_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        ab: *mut c_void,
        dt_bias: *mut c_void,
        negative_decay: *mut c_void,
        beta: *mut c_void,
        log_decay: *mut c_void,
    ) -> u32;
}

const PROJECTED: usize = 2 * HEADS;

/// Compute BF16 beta and FP32 log decay from the packed [448, 32] gate
/// projection. Returns false for unsupported layouts so callers keep the
/// composed path.
pub fn try_cann_gates_bf16(
    ctx: &AscendNewContext,
    ab: &Tensor,
    dt_bias: &Tensor,
    negative_decay: &Tensor,
    beta: &mut Tensor,
    log_decay: &mut Tensor,
) -> Result<bool> {
    let &[rows, projected] = ab.shape().dims() else {
        return Ok(false);
    };
    if !matches!(rows, 320 | 384 | 448)
        || projected != PROJECTED
        || dt_bias.shape().dims() != [HEADS]
        || negative_decay.shape().dims() != [HEADS]
        || beta.shape().dims() != [rows, HEADS]
        || log_decay.shape().dims() != [rows, HEADS]
        || ab.dtype() != DType::BF16
        || dt_bias.dtype() != DType::F32
        || negative_decay.dtype() != DType::F32
        || beta.dtype() != DType::BF16
        || log_decay.dtype() != DType::F32
    {
        return Ok(false);
    }
    let device = Device::Npu(ctx.device_id());
    if [ab, dt_bias, negative_decay, &*beta, &*log_decay]
        .iter()
        .any(|tensor| tensor.device() != device)
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let address = |tensor: &Tensor| -> Result<usize> {
        let address = tensor
            .storage()
            .as_gpu()
            .map(|handle| handle.ptr())
            .filter(|&ptr| ptr != 0 && ptr % 32 == 0)
            .ok_or(Error::Contract("invalid 910B delta gate storage"))?;
        if tensor.size_in_bytes() > tensor.storage().as_gpu().map_or(0, |h| h.len()) {
            return Err(Error::Contract("short 910B delta gate storage"));
        }
        Ok(address)
    };
    let (ab_ptr, bias_ptr, decay_ptr, beta_ptr, log_ptr) = (
        address(ab)?,
        address(dt_bias)?,
        address(negative_decay)?,
        address(&*beta)?,
        address(&*log_decay)?,
    );
    let overlaps = |a: usize, a_bytes: usize, b: usize, b_bytes: usize| {
        a < b + b_bytes && b < a + a_bytes
    };
    for (out_ptr, out_bytes) in [
        (beta_ptr, beta.size_in_bytes()),
        (log_ptr, log_decay.size_in_bytes()),
    ] {
        for (in_ptr, in_bytes) in [
            (ab_ptr, ab.size_in_bytes()),
            (bias_ptr, dt_bias.size_in_bytes()),
            (decay_ptr, negative_decay.size_in_bytes()),
        ] {
            if overlaps(out_ptr, out_bytes, in_ptr, in_bytes) {
                return Ok(false);
            }
        }
    }
    if overlaps(beta_ptr, beta.size_in_bytes(), log_ptr, log_decay.size_in_bytes()) {
        return Ok(false);
    }
    type Launch = unsafe extern "C" fn(
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> u32;
    let launch: Launch = if rows == 448 {
        aclrtlaunch_apxinf_delta_cann_gates_bf16_910b
    } else if rows == 384 {
        aclrtlaunch_apxinf_delta_cann_gates_384_bf16_910b
    } else {
        aclrtlaunch_apxinf_delta_cann_gates_320_bf16_910b
    };
    let status = unsafe {
        launch(
            (rows / 16) as u32,
            ctx.raw_stream(),
            ab_ptr as *mut c_void,
            bias_ptr as *mut c_void,
            decay_ptr as *mut c_void,
            beta_ptr as *mut c_void,
            log_ptr as *mut c_void,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta CANN gate launch failed: {status}"
        )));
    }
    Ok(true)
}
