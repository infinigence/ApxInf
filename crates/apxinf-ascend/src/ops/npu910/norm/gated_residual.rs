use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::execution::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_gated_residual_adaptive_rms_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        gate: *mut c_void,
        scale: *mut c_void,
        shift: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_action_adarms_pair_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        gate0: *mut c_void,
        scale0: *mut c_void,
        shift0: *mut c_void,
        gate1: *mut c_void,
        scale1: *mut c_void,
        shift1: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_action_adarms_initial_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        gate: *mut c_void,
        scale0: *mut c_void,
        shift0: *mut c_void,
        scale1: *mut c_void,
        shift1: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;
}

fn valid_action_row_inputs(
    ctx: &AscendNewContext,
    rows: &[&Tensor],
    gates: &[&Tensor],
    affines: &[&Tensor],
    eps: f32,
) -> Result<bool> {
    const ROWS: usize = 16;
    const WIDTH: usize = 1024;
    if rows
        .iter()
        .any(|x| x.dtype() != DType::BF16 || x.shape().dims() != [ROWS, WIDTH])
        || gates
            .iter()
            .any(|x| x.dtype() != DType::BF16 || x.shape().dims() != [1, WIDTH])
        || affines
            .iter()
            .any(|x| x.dtype() != DType::F32 || x.shape().dims() != [1, WIDTH])
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    ctx.ensure_context();
    Ok(super::super::supports_910b4_1_kernels())
}

fn action_row_address(ctx: &AscendNewContext, tensor: &Tensor) -> Result<*mut c_void> {
    match tensor.storage() {
        Storage::Gpu { handle, device }
            if *device == Device::Npu(ctx.device_id())
                && handle.ptr() != 0
                && handle.ptr() % 32 == 0
                && handle.len() >= tensor.size_in_bytes() =>
        {
            Ok(handle.ptr() as *mut c_void)
        }
        _ => Err(Error::Contract("invalid 910B action AdaRMS storage")),
    }
}

/// Two chained Action gated-residual adaptive-RMS stages in one AIV launch.
/// Stage 0 outputs feed stage 1 in UB with the same BF16 rounding points.
pub fn try_action_adarms_pair_bf16(
    ctx: &AscendNewContext,
    residual: &Tensor,
    update: &Tensor,
    gate0: &Tensor,
    [scale0, shift0]: [&Tensor; 2],
    gate1: &Tensor,
    [scale1, shift1]: [&Tensor; 2],
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    const ROWS: u32 = 16;
    const WIDTH: usize = 1024;
    if !valid_action_row_inputs(
        ctx,
        &[residual, update],
        &[gate0, gate1],
        &[scale0, shift0, scale1, shift1],
        eps,
    )? {
        return Ok(None);
    }
    let hidden = ctx.allocate_output((ROWS as usize, WIDTH).into(), DType::BF16)?;
    let normalized = ctx.allocate_output((ROWS as usize, WIDTH).into(), DType::BF16)?;
    let status = unsafe {
        aclrtlaunch_apxinf_action_adarms_pair_bf16_910b(
            ROWS,
            ctx.raw_stream(),
            action_row_address(ctx, residual)?,
            action_row_address(ctx, update)?,
            action_row_address(ctx, gate0)?,
            action_row_address(ctx, scale0)?,
            action_row_address(ctx, shift0)?,
            action_row_address(ctx, gate1)?,
            action_row_address(ctx, scale1)?,
            action_row_address(ctx, shift1)?,
            action_row_address(ctx, &hidden)?,
            action_row_address(ctx, &normalized)?,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 Action paired AdaRMS launch failed: {status}"
        )));
    }
    Ok(Some((hidden, normalized)))
}

/// Action input AdaRMS chained with layer 0's gated residual and post-RMS.
pub fn try_action_adarms_initial_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    gate: &Tensor,
    [scale0, shift0]: [&Tensor; 2],
    [scale1, shift1]: [&Tensor; 2],
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    const ROWS: u32 = 16;
    const WIDTH: usize = 1024;
    if !valid_action_row_inputs(
        ctx,
        &[input],
        &[gate],
        &[scale0, shift0, scale1, shift1],
        eps,
    )? {
        return Ok(None);
    }
    let hidden = ctx.allocate_output((ROWS as usize, WIDTH).into(), DType::BF16)?;
    let normalized = ctx.allocate_output((ROWS as usize, WIDTH).into(), DType::BF16)?;
    let status = unsafe {
        aclrtlaunch_apxinf_action_adarms_initial_bf16_910b(
            ROWS,
            ctx.raw_stream(),
            action_row_address(ctx, input)?,
            action_row_address(ctx, gate)?,
            action_row_address(ctx, scale0)?,
            action_row_address(ctx, shift0)?,
            action_row_address(ctx, scale1)?,
            action_row_address(ctx, shift1)?,
            action_row_address(ctx, &hidden)?,
            action_row_address(ctx, &normalized)?,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 Action initial AdaRMS launch failed: {status}"
        )));
    }
    Ok(Some((hidden, normalized)))
}

/// Return the BF16 gated residual and its adaptive RMS normalization.
/// The gate and FP32 affine parameters each broadcast one row. Scale is
/// the effective RMS weight, including any caller-defined offset.
pub fn try_gated_residual_adaptive_rms_bf16(
    ctx: &AscendNewContext,
    residual: &Tensor,
    update: &Tensor,
    gate: &Tensor,
    [scale, shift]: [&Tensor; 2],
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    const ROWS: usize = 16;
    const WIDTH: usize = 1024;
    if [residual, update]
        .iter()
        .any(|x| x.dtype() != DType::BF16 || x.shape().dims() != [ROWS, WIDTH])
        || gate.dtype() != DType::BF16
        || gate.shape().dims() != [1, WIDTH]
        || [scale, shift]
            .iter()
            .any(|x| x.dtype() != DType::F32 || x.shape().dims() != [1, WIDTH])
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }
    let expected = Device::Npu(ctx.device_id());
    let address = |tensor: &Tensor| match tensor.storage() {
        Storage::Gpu { handle, device }
            if *device == expected
                && handle.ptr() != 0
                && handle.ptr() % 32 == 0
                && handle.len() >= tensor.size_in_bytes() =>
        {
            Ok(handle.ptr() as *mut c_void)
        }
        _ => Err(Error::Contract("invalid 910B gated residual RMS storage")),
    };
    let hidden = ctx.allocate_output((ROWS, WIDTH).into(), DType::BF16)?;
    let normalized = ctx.allocate_output((ROWS, WIDTH).into(), DType::BF16)?;
    let status = unsafe {
        aclrtlaunch_apxinf_gated_residual_adaptive_rms_bf16_910b(
            ROWS as u32,
            ctx.raw_stream(),
            address(residual)?,
            address(update)?,
            address(gate)?,
            address(scale)?,
            address(shift)?,
            address(&hidden)?,
            address(&normalized)?,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 gated residual adaptive RMS launch failed: {status}"
        )));
    }
    Ok(Some((hidden, normalized)))
}
