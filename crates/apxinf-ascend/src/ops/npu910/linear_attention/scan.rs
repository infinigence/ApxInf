use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Shape};

use crate::runtime::execution::AscendNewContext;

use super::{
    chunked::{transpose, LARGE_CHUNK_SIZE},
    describe,
    qkv_pack::TOKENS,
    StreamOps, HEADS, WIDTH,
};

const CHUNKS: usize = TOKENS / LARGE_CHUNK_SIZE;
const STATE_BYTES: usize = HEADS * WIDTH * WIDTH * size_of::<f32>();
const VECTOR_BYTES: usize = HEADS * LARGE_CHUNK_SIZE * WIDTH * size_of::<f32>();
const DECAY_BYTES: usize = HEADS * LARGE_CHUNK_SIZE * size_of::<f32>();
const STATE_UPDATE_BLOCKS: u32 = (2 * HEADS) as u32;
const _: () = assert!(CHUNKS == 11 && LARGE_CHUNK_SIZE == 48 && HEADS == 16 && WIDTH == 128);

extern "C" {
    fn aclrtlaunch_apxinf_delta_state_scan_910b(
        blocks: u32,
        stream: *mut c_void,
        prev_state: *mut c_void,
        projection: *mut c_void,
        decay: *mut c_void,
        update_and_output: *mut c_void,
    ) -> u32;
}

pub(super) struct Buffers {
    pub outgoing_key: usize,
    pub transformed_key: usize,
    pub residuals: usize,
    pub exp_cumulative: usize,
    pub states: usize,
    pub products: usize,
    pub state_projection: usize,
    pub predictions: usize,
}

pub(super) fn enqueue(ctx: &AscendNewContext, stream: &StreamOps, buffers: Buffers) -> Result<()> {
    let states_shape = Shape::from(((CHUNKS - 1) * HEADS, WIDTH, WIDTH));
    let suffix = Shape::from(((CHUNKS - 1) * HEADS, LARGE_CHUNK_SIZE, WIDTH));
    let tensor = |ptr, shape: &Shape| describe(ptr, shape, DType::F32);
    let state = |ptr| tensor(ptr, &(HEADS, WIDTH, WIDTH).into());

    // For incoming state S, the residual is V - W*S and the next state is
    // d*S + E^T*(V - W*S). Batch U = E^T*V and P = E^T*W before
    // the scan, then advance with d*S + (U - P*S). All products are FP32.
    let states = tensor(buffers.states, &states_shape)?;
    stream.matmul(
        &transpose(
            buffers.outgoing_key,
            (CHUNKS - 1) * HEADS,
            LARGE_CHUNK_SIZE,
            WIDTH,
        )?,
        &tensor(buffers.residuals, &suffix)?,
        &states,
    )?;
    let product_groups = (CHUNKS - 2) * HEADS;
    stream.matmul(
        &transpose(
            buffers.outgoing_key + VECTOR_BYTES,
            product_groups,
            LARGE_CHUNK_SIZE,
            WIDTH,
        )?,
        &tensor(
            buffers.transformed_key + VECTOR_BYTES,
            &(product_groups, LARGE_CHUNK_SIZE, WIDTH).into(),
        )?,
        &tensor(buffers.products, &(product_groups, WIDTH, WIDTH).into())?,
    )?;

    // U[0] is already final. Overwrite each subsequent U[i] with the state
    // entering tile i+1. Both batched products are rebuilt on every replay.
    let projection = state(buffers.state_projection)?;
    for chunk in 1..CHUNKS - 1 {
        let previous = buffers.states + (chunk - 1) * STATE_BYTES;
        stream.matmul(
            &state(buffers.products + (chunk - 1) * STATE_BYTES)?,
            &state(previous)?,
            &projection,
        )?;
        let status = unsafe {
            aclrtlaunch_apxinf_delta_state_scan_910b(
                STATE_UPDATE_BLOCKS,
                ctx.raw_stream(),
                previous as *mut c_void,
                buffers.state_projection as *mut c_void,
                (buffers.exp_cumulative + chunk * DECAY_BYTES) as *mut c_void,
                (buffers.states + chunk * STATE_BYTES) as *mut c_void,
            )
        };
        if status != 0 {
            return Err(Error::Other(format!(
                "910B delta state scan launch failed: {status}"
            )));
        }
    }

    let predictions = tensor(buffers.predictions, &suffix)?;
    stream.matmul(
        &tensor(buffers.transformed_key + VECTOR_BYTES, &suffix)?,
        &states,
        &predictions,
    )?;
    stream.add_scaled_inplace(
        &tensor(buffers.residuals + VECTOR_BYTES, &suffix)?,
        &predictions,
        -1.0,
    )
}
