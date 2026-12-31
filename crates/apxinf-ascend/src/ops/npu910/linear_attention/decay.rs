use std::ffi::c_void;

use apxinf_core::{Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::{chunked::LARGE_CHUNK_SIZE, qkv_pack::TOKENS, to_npu, HEADS};

const _: () = assert!(TOKENS == 528 && LARGE_CHUNK_SIZE == 48 && HEADS == 16);

extern "C" {
    fn aclrtlaunch_apxinf_delta_chunk_decay_910b(
        blocks: u32,
        stream: *mut c_void,
        cumulative: *mut c_void,
        causal: *mut c_void,
        negative_strict_lower: *mut c_void,
        identity: *mut c_void,
        transpose_offsets: *mut c_void,
        gram_products: *mut c_void,
        scores: *mut c_void,
        inverse: *mut c_void,
    ) -> u32;
}

pub(super) struct Buffers {
    pub cumulative: usize,
    pub causal: usize,
    pub negative_strict_lower: usize,
    pub identity: usize,
    pub transpose_offsets: usize,
    pub gram_products: usize,
    pub scores: usize,
    pub inverse: usize,
}

pub(super) fn prepare_transpose_offsets(ctx: &AscendNewContext) -> Result<Tensor> {
    let rows = LARGE_CHUNK_SIZE;
    let offsets: Vec<_> = (0..rows)
        .flat_map(|col| (0..rows).map(move |row| ((row * rows + col) * size_of::<f32>()) as i32))
        .collect();
    let offsets = Tensor::from_i32((rows, rows), &offsets)?;
    ctx.retain_output(&to_npu(&offsets, ctx.device_id())?)
}

pub(super) fn enqueue(ctx: &AscendNewContext, buffers: Buffers) -> Result<()> {
    let status = unsafe {
        aclrtlaunch_apxinf_delta_chunk_decay_910b(
            40,
            ctx.raw_stream(),
            buffers.cumulative as *mut c_void,
            buffers.causal as *mut c_void,
            buffers.negative_strict_lower as *mut c_void,
            buffers.identity as *mut c_void,
            buffers.transpose_offsets as *mut c_void,
            buffers.gram_products as *mut c_void,
            buffers.scores as *mut c_void,
            buffers.inverse as *mut c_void,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B delta chunk decay launch failed: {status}"
        )));
    }
    Ok(())
}
