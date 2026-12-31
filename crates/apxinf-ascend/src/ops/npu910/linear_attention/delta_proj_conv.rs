use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::{HEADS, WIDTH};

const ROWS: usize = 384;
const ROWS_320: usize = 320;
const HIDDEN: usize = 2048;
const CHANNELS: usize = 6144;
const PROJECTED: usize = 2 * HEADS;

extern "C" {
    fn aclrtlaunch_apxinf_delta_ab_conv_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        ab_weight: *mut c_void,
        ab_out: *mut c_void,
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
    fn aclrtlaunch_apxinf_delta_ab_conv_320_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        ab_weight: *mut c_void,
        ab_out: *mut c_void,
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
    fn aclrtlaunch_apxinf_delta_proj_conv_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        padded: *mut c_void,
        tap0: *mut c_void,
        tap1: *mut c_void,
        tap2: *mut c_void,
        tap3: *mut c_void,
        z_weight: *mut c_void,
        ab_weight: *mut c_void,
        gate_out: *mut c_void,
        ab_out: *mut c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        eps: f32,
    ) -> u32;
}

/// Fuse one 384-row DeltaNet layer's in_proj_z + in_proj_ab projections with
/// the causal convolution + SiLU + L2 QKV normalization. The cube half and
/// vector half read disjoint inputs, so a single mixed kernel hides the
/// projections under the convolution.
#[allow(clippy::too_many_arguments)]
pub fn try_delta_proj_conv_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    padded: &Tensor,
    taps: &[Tensor],
    z_weight_ptr: usize,
    z_weight_shape: [usize; 2],
    ab_weight_ptr: usize,
    ab_weight_shape: [usize; 2],
    gate: &mut Tensor,
    ab: &mut Tensor,
    query: &mut Tensor,
    key: &mut Tensor,
    value: &mut Tensor,
    eps: f32,
) -> Result<bool> {
    let [tap0, tap1, tap2, tap3] = taps else {
        return Ok(false);
    };
    let tnd = [ROWS, HEADS, WIDTH];
    if input.shape().dims() != [ROWS, HIDDEN]
        || padded.shape().dims() != [ROWS + 3, CHANNELS]
        || z_weight_shape != [HIDDEN, HIDDEN]
        || ab_weight_shape != [HIDDEN, PROJECTED]
        || z_weight_ptr == 0
        || ab_weight_ptr == 0
        || z_weight_ptr % 32 != 0
        || ab_weight_ptr % 32 != 0
        || taps
            .iter()
            .any(|tap| tap.dtype() != DType::F32 || tap.shape().dims() != [1, CHANNELS])
        || !eps.is_finite()
        || eps <= 0.0
        || gate.shape().dims() != [ROWS, HIDDEN]
        || ab.shape().dims() != [ROWS, PROJECTED]
        || query.shape().dims() != tnd
        || key.shape().dims() != tnd
        || value.shape().dims() != tnd
        || [
            input, padded, tap0, tap1, tap2, tap3, &*gate, &*ab, &*query, &*key, &*value,
        ]
        .iter()
        .any(|tensor| tensor.device() != Device::Npu(ctx.device_id()))
        || [input, padded, &*gate, &*ab, &*query, &*key, &*value]
            .iter()
            .any(|tensor| tensor.dtype() != DType::BF16)
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let address = |tensor: &Tensor| -> Result<usize> {
        let handle = tensor
            .storage()
            .as_gpu()
            .filter(|handle| handle.ptr() != 0 && handle.ptr() % 32 == 0)
            .ok_or(Error::Contract("invalid 910B delta projection storage"))?;
        if tensor.size_in_bytes() > handle.len() {
            return Err(Error::Contract("short 910B delta projection storage"));
        }
        Ok(handle.ptr())
    };
    let (input_ptr, padded_ptr, t0, t1, t2, t3) = (
        address(input)?,
        address(padded)?,
        address(tap0)?,
        address(tap1)?,
        address(tap2)?,
        address(tap3)?,
    );
    let (gate_ptr, ab_ptr, q, k, v) = (
        address(&*gate)?,
        address(&*ab)?,
        address(&*query)?,
        address(&*key)?,
        address(&*value)?,
    );
    let overlaps =
        |a: usize, a_bytes: usize, b: usize, b_bytes: usize| a < b + b_bytes && b < a + a_bytes;
    let outputs = [
        (gate_ptr, gate.size_in_bytes()),
        (ab_ptr, ab.size_in_bytes()),
        (q, query.size_in_bytes()),
        (k, key.size_in_bytes()),
        (v, value.size_in_bytes()),
    ];
    let inputs = [
        (input_ptr, input.size_in_bytes()),
        (padded_ptr, padded.size_in_bytes()),
        (t0, tap0.size_in_bytes()),
        (t1, tap1.size_in_bytes()),
        (t2, tap2.size_in_bytes()),
        (t3, tap3.size_in_bytes()),
        (
            z_weight_ptr,
            z_weight_shape[0] * z_weight_shape[1] * DType::BF16.size_in_bytes(),
        ),
        (
            ab_weight_ptr,
            ab_weight_shape[0] * ab_weight_shape[1] * DType::BF16.size_in_bytes(),
        ),
    ];
    for (index, &(out, out_bytes)) in outputs.iter().enumerate() {
        for &(source, source_bytes) in &inputs {
            if overlaps(out, out_bytes, source, source_bytes) {
                return Ok(false);
            }
        }
        for &(other, other_bytes) in &outputs[..index] {
            if overlaps(out, out_bytes, other, other_bytes) {
                return Ok(false);
            }
        }
    }
    let status = unsafe {
        aclrtlaunch_apxinf_delta_proj_conv_384_bf16_910b(
            20,
            ctx.raw_stream(),
            input_ptr as *mut c_void,
            padded_ptr as *mut c_void,
            t0 as *mut c_void,
            t1 as *mut c_void,
            t2 as *mut c_void,
            t3 as *mut c_void,
            z_weight_ptr as *mut c_void,
            ab_weight_ptr as *mut c_void,
            gate_ptr as *mut c_void,
            ab_ptr as *mut c_void,
            q as *mut c_void,
            k as *mut c_void,
            v as *mut c_void,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta projection/conv launch failed: {status}"
        )));
    }
    Ok(true)
}

/// Fuse one 384-row DeltaNet layer's BF16 in_proj_ab projection with the causal
/// convolution + SiLU + L2 QKV normalization. The cube half (five blocks) and
/// vector half (forty sub-blocks) read disjoint inputs, so one mixed launch
/// hides the projection under the convolution.
#[allow(clippy::too_many_arguments)]
pub fn try_delta_ab_conv_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    padded: &Tensor,
    taps: &[Tensor],
    ab_weight_ptr: usize,
    ab_weight_shape: [usize; 2],
    ab: &mut Tensor,
    query: &mut Tensor,
    key: &mut Tensor,
    value: &mut Tensor,
    eps: f32,
) -> Result<bool> {
    let [tap0, tap1, tap2, tap3] = taps else {
        return Ok(false);
    };
    let rows = match input.shape().dims() {
        [ROWS, HIDDEN] => ROWS,
        [ROWS_320, HIDDEN] => ROWS_320,
        _ => return Ok(false),
    };
    let tnd = [rows, HEADS, WIDTH];
    if padded.shape().dims() != [rows + 3, CHANNELS]
        || ab_weight_shape != [HIDDEN, PROJECTED]
        || ab_weight_ptr == 0
        || ab_weight_ptr % 32 != 0
        || taps
            .iter()
            .any(|tap| tap.dtype() != DType::F32 || tap.shape().dims() != [1, CHANNELS])
        || !eps.is_finite()
        || eps <= 0.0
        || ab.shape().dims() != [rows, PROJECTED]
        || query.shape().dims() != tnd
        || key.shape().dims() != tnd
        || value.shape().dims() != tnd
        || [
            input, padded, tap0, tap1, tap2, tap3, &*ab, &*query, &*key, &*value,
        ]
        .iter()
        .any(|tensor| tensor.device() != Device::Npu(ctx.device_id()))
        || [input, padded, &*ab, &*query, &*key, &*value]
            .iter()
            .any(|tensor| tensor.dtype() != DType::BF16)
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let address = |tensor: &Tensor| -> Result<usize> {
        let handle = tensor
            .storage()
            .as_gpu()
            .filter(|handle| handle.ptr() != 0 && handle.ptr() % 32 == 0)
            .ok_or(Error::Contract("invalid 910B delta AB projection storage"))?;
        if tensor.size_in_bytes() > handle.len() {
            return Err(Error::Contract("short 910B delta AB projection storage"));
        }
        Ok(handle.ptr())
    };
    let (input_ptr, padded_ptr, t0, t1, t2, t3) = (
        address(input)?,
        address(padded)?,
        address(tap0)?,
        address(tap1)?,
        address(tap2)?,
        address(tap3)?,
    );
    let (ab_ptr, q, k, v) = (
        address(&*ab)?,
        address(&*query)?,
        address(&*key)?,
        address(&*value)?,
    );
    let overlaps =
        |a: usize, a_bytes: usize, b: usize, b_bytes: usize| a < b + b_bytes && b < a + a_bytes;
    let outputs = [
        (ab_ptr, ab.size_in_bytes()),
        (q, query.size_in_bytes()),
        (k, key.size_in_bytes()),
        (v, value.size_in_bytes()),
    ];
    let inputs = [
        (input_ptr, input.size_in_bytes()),
        (padded_ptr, padded.size_in_bytes()),
        (t0, tap0.size_in_bytes()),
        (t1, tap1.size_in_bytes()),
        (t2, tap2.size_in_bytes()),
        (t3, tap3.size_in_bytes()),
        (
            ab_weight_ptr,
            ab_weight_shape[0] * ab_weight_shape[1] * DType::BF16.size_in_bytes(),
        ),
    ];
    for (index, &(out, out_bytes)) in outputs.iter().enumerate() {
        for &(source, source_bytes) in &inputs {
            if overlaps(out, out_bytes, source, source_bytes) {
                return Ok(false);
            }
        }
        for &(other, other_bytes) in &outputs[..index] {
            if overlaps(out, out_bytes, other, other_bytes) {
                return Ok(false);
            }
        }
    }
    type AbLaunch = unsafe extern "C" fn(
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
        *mut c_void,
        *mut c_void,
        f32,
    ) -> u32;
    let launch: AbLaunch = if rows == ROWS {
        aclrtlaunch_apxinf_delta_ab_conv_384_bf16_910b
    } else {
        aclrtlaunch_apxinf_delta_ab_conv_320_bf16_910b
    };
    let status = unsafe {
        launch(
            20,
            ctx.raw_stream(),
            input_ptr as *mut c_void,
            ab_weight_ptr as *mut c_void,
            ab_ptr as *mut c_void,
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
            "910B BF16 delta AB projection/conv launch failed: {status}"
        )));
    }
    Ok(true)
}
