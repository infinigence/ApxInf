use std::ffi::c_void;

use apxinf_core::{Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::{chunked::LARGE_CHUNK_SIZE, qkv_pack::TOKENS, to_npu, HEADS};

const _: () = assert!(TOKENS == 528 && LARGE_CHUNK_SIZE == 48 && HEADS == 16);

extern "C" {
    fn aclrtlaunch_apxinf_delta_projected_gates_910b(
        blocks: u32,
        stream: *mut c_void,
        ab: *mut c_void,
        dt_bias: *mut c_void,
        negative_decay: *mut c_void,
        transpose_offsets: *mut c_void,
        beta: *mut c_void,
        cumulative: *mut c_void,
        exp_cumulative: *mut c_void,
        outgoing_decay: *mut c_void,
    ) -> u32;
}

pub(super) struct Inputs {
    pub ab: usize,
    pub dt_bias: usize,
    pub negative_decay: usize,
}

pub(super) fn prepare_transpose_offsets(ctx: &AscendNewContext) -> Result<Tensor> {
    let offsets: Vec<_> = (0..HEADS)
        .flat_map(|head| {
            (0..LARGE_CHUNK_SIZE).map(move |row| ((row * HEADS + head) * size_of::<f32>()) as i32)
        })
        .collect();
    let offsets = Tensor::from_i32((HEADS, LARGE_CHUNK_SIZE), &offsets)?;
    ctx.retain_output(&to_npu(&offsets, ctx.device_id())?)
}

pub(super) fn enqueue(
    ctx: &AscendNewContext,
    inputs: Inputs,
    offsets: usize,
    beta: usize,
    cumulative: usize,
    exp_cumulative: usize,
    outgoing_decay: usize,
) -> Result<()> {
    let status = unsafe {
        aclrtlaunch_apxinf_delta_projected_gates_910b(
            (2 * TOKENS / LARGE_CHUNK_SIZE) as u32,
            ctx.raw_stream(),
            inputs.ab as *mut c_void,
            inputs.dt_bias as *mut c_void,
            inputs.negative_decay as *mut c_void,
            offsets as *mut c_void,
            beta as *mut c_void,
            cumulative as *mut c_void,
            exp_cumulative as *mut c_void,
            outgoing_decay as *mut c_void,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B delta projected gate launch failed: {status}"
        )));
    }
    Ok(())
}
