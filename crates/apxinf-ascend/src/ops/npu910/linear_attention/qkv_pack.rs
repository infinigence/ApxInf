use std::ffi::c_void;

use apxinf_core::{Error, Result};

use crate::runtime::execution::AscendNewContext;

use super::{chunked::LARGE_CHUNK_SIZE, query_scale, HEADS, WIDTH};

pub(super) const TOKENS: usize = 528;
// The native kernel's row copies assume whole 32-byte DMA blocks.
const _: () = assert!(LARGE_CHUNK_SIZE == 48 && HEADS == 16 && WIDTH == 128);

extern "C" {
    fn aclrtlaunch_apxinf_pack_delta_qkv_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        qkv: *mut c_void,
        beta: *mut c_void,
        cumulative: *mut c_void,
        exp_cumulative: *mut c_void,
        outgoing_decay: *mut c_void,
        gram_input: *mut c_void,
        key: *mut c_void,
        weighted_value: *mut c_void,
        exp_weighted_key: *mut c_void,
        incoming_query: *mut c_void,
        outgoing_key: *mut c_void,
        tap0: *mut c_void,
        tap1: *mut c_void,
        tap2: *mut c_void,
        tap3: *mut c_void,
        eps: f32,
        query_scale: f32,
        gate_input: *mut c_void,
        gate_weight: *mut c_void,
        gate_output: *mut c_void,
    ) -> u32;
}

#[derive(Clone, Copy)]
pub(super) struct GateProjection {
    pub input: usize,
    pub weight: usize,
    pub output: usize,
}

pub(super) struct Buffers {
    pub qkv: usize,
    pub beta: usize,
    pub cumulative: usize,
    pub exp_cumulative: usize,
    pub outgoing_decay: usize,
    pub gram_input: usize,
    pub key: usize,
    pub weighted_value: usize,
    pub exp_weighted_key: usize,
    pub incoming_query: usize,
    pub outgoing_key: usize,
}

pub(super) fn enqueue(
    ctx: &AscendNewContext,
    buffers: Buffers,
    taps: Option<[usize; 4]>,
    eps: f32,
    gate: Option<GateProjection>,
) -> Result<()> {
    let [tap0, tap1, tap2, tap3] = taps.unwrap_or([0; 4]).map(|ptr| ptr as *mut c_void);
    let (gate_input, gate_weight, gate_output) = gate.map_or(
        (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ),
        |gate| {
            (
                gate.input as *mut c_void,
                gate.weight as *mut c_void,
                gate.output as *mut c_void,
            )
        },
    );
    let status = unsafe {
        aclrtlaunch_apxinf_pack_delta_qkv_bf16_910b(
            20,
            ctx.raw_stream(),
            buffers.qkv as *mut c_void,
            buffers.beta as *mut c_void,
            buffers.cumulative as *mut c_void,
            buffers.exp_cumulative as *mut c_void,
            buffers.outgoing_decay as *mut c_void,
            buffers.gram_input as *mut c_void,
            buffers.key as *mut c_void,
            buffers.weighted_value as *mut c_void,
            buffers.exp_weighted_key as *mut c_void,
            buffers.incoming_query as *mut c_void,
            buffers.outgoing_key as *mut c_void,
            tap0,
            tap1,
            tap2,
            tap3,
            eps,
            query_scale(),
            gate_input,
            gate_weight,
            gate_output,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta QKV pack launch failed: {status}"
        )));
    }
    Ok(())
}
