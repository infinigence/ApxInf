use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_swiglu_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        gate: *mut c_void,
        up: *mut c_void,
        output: *mut c_void,
        elements: u32,
    ) -> u32;
}

pub fn swiglu_bf16(
    ctx: &AscendNewContext,
    gate: &Tensor,
    up: &Tensor,
    output: &mut Tensor,
) -> Result<()> {
    let elements = u32::try_from(gate.shape().numel())
        .map_err(|_| Error::Contract("SwiGLU input is too large"))?;
    if elements == 0
        || elements % 2048 != 0
        || [gate, up, output]
            .iter()
            .any(|t| t.dtype() != DType::BF16 || t.shape() != gate.shape())
    {
        return Err(Error::Contract("incompatible BF16 SwiGLU operands"));
    }
    let address = |tensor: &Tensor| {
        if tensor.device() != Device::Npu(ctx.device_id()) {
            return Err(Error::Contract(
                "SwiGLU operands must be on the context's NPU",
            ));
        }
        match tensor.storage() {
            Storage::Gpu { handle, .. } => Ok(handle.ptr() as *mut c_void),
            _ => Err(Error::Contract("SwiGLU operands require device storage")),
        }
    };
    let (gate, up, out) = (address(gate)?, address(up)?, address(output)?);
    let bytes = output.size_in_bytes();
    if [gate, up]
        .iter()
        .any(|ptr| (*ptr as usize).abs_diff(out as usize) < bytes)
    {
        return Err(Error::Contract("SwiGLU output overlaps an input"));
    }
    let status = unsafe {
        aclrtlaunch_apxinf_swiglu_bf16_910b(
            (elements / 2048).min(40),
            ctx.raw_stream(),
            gate,
            up,
            out,
            elements,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 SwiGLU launch failed: {status}"
        )));
    }
    Ok(())
}
