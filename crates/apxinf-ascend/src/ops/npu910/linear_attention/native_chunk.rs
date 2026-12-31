//! Chip-local 16-block MIX chunked gated delta rule with fused gated RMS
//! readout for the 384-row P448 prefill path and its 320-row cached-prefix
//! suffix path.

use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::{transfers::to_npu, AscendNewContext};

use super::{HEADS, WIDTH};

pub(super) const TOKENS: usize = 384;
pub(super) const TOKENS_SUFFIX: usize = 320;
const CHUNK: usize = 64;
const HEAD_SCRATCH_BYTES: usize = 376_832;
const TOTAL_SCRATCH_BYTES: usize = HEADS * HEAD_SCRATCH_BYTES;

const _: () = assert!(HEADS == 16 && WIDTH == 128 && TOKENS % CHUNK == 0);
const _: () = assert!(TOKENS_SUFFIX % CHUNK == 0);
const _: () = assert!(HEAD_SCRATCH_BYTES % 256 == 0);

type ChunkLaunch = unsafe extern "C" fn(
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
    *mut c_void,
    *mut c_void,
    *mut c_void,
    f32,
) -> u32;

extern "C" {
    fn aclrtlaunch_apxinf_chunk_gated_delta_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        beta: *mut c_void,
        log_decay: *mut c_void,
        gate: *mut c_void,
        weight: *mut c_void,
        causal: *mut c_void,
        neg_strict_lower: *mut c_void,
        identity: *mut c_void,
        transpose_offsets: *mut c_void,
        scratch: *mut c_void,
        state: *mut c_void,
        out: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_chunk_gated_delta_320_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        beta: *mut c_void,
        log_decay: *mut c_void,
        gate: *mut c_void,
        weight: *mut c_void,
        causal: *mut c_void,
        neg_strict_lower: *mut c_void,
        identity: *mut c_void,
        transpose_offsets: *mut c_void,
        scratch: *mut c_void,
        state: *mut c_void,
        out: *mut c_void,
        eps: f32,
    ) -> u32;
}

/// Pre-uploaded 64x64 masks and per-head GM workspace shared by the native
/// chunked gated delta kernels.
struct ChunkWorkspace {
    causal: Tensor,
    neg_strict_lower: Tensor,
    identity: Tensor,
    transpose_offsets: Tensor,
    scratch: Tensor,
}

impl ChunkWorkspace {
    fn prepare(ctx: &AscendNewContext) -> Result<Self> {
        crate::ops::validate_device(ctx)?;
        let upload_mask = |element: fn(usize, usize) -> f32| -> Result<Tensor> {
            let values: Vec<_> = (0..CHUNK)
                .flat_map(|row| (0..CHUNK).map(move |col| element(row, col)))
                .collect();
            let mask = Tensor::from_f32((CHUNK, CHUNK), &values)?;
            ctx.retain_output(&to_npu(&mask, ctx.device_id())?)
        };
        let offsets: Vec<i32> = (0..CHUNK)
            .flat_map(|col| {
                (0..CHUNK).map(move |row| ((row * CHUNK + col) * size_of::<f32>()) as i32)
            })
            .collect();
        let transpose_offsets = ctx.retain_output(&to_npu(
            &Tensor::from_i32((CHUNK, CHUNK), &offsets)?,
            ctx.device_id(),
        )?)?;
        let scratch = ctx.allocate_output(Shape::new(vec![TOTAL_SCRATCH_BYTES]), DType::I8)?;
        Ok(Self {
            causal: upload_mask(|row, col| u8::from(row >= col) as f32)?,
            neg_strict_lower: upload_mask(|row, col| -(u8::from(row > col) as f32))?,
            identity: upload_mask(|row, col| u8::from(row == col) as f32)?,
            transpose_offsets,
            scratch,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue(
        &self,
        ctx: &AscendNewContext,
        tokens: usize,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        state: Option<&Tensor>,
        eps: f32,
        output: &mut Tensor,
    ) -> Result<bool> {
        let tnd = [tokens, HEADS, WIDTH];
        let gates = [tokens, HEADS];
        let state_shape = [HEADS, WIDTH, WIDTH];
        let device = Device::Npu(ctx.device_id());
        if query.shape().dims() != tnd
            || key.shape().dims() != tnd
            || value.shape().dims() != tnd
            || gate.shape().dims() != tnd
            || output.shape().dims() != tnd
            || beta.shape().dims() != gates
            || log_decay.shape().dims() != gates
            || weight.shape().dims() != [WIDTH]
            || !eps.is_finite()
            || eps <= 0.0
            || query.dtype() != DType::BF16
            || key.dtype() != DType::BF16
            || value.dtype() != DType::BF16
            || beta.dtype() != DType::BF16
            || log_decay.dtype() != DType::F32
            || gate.dtype() != DType::BF16
            || weight.dtype() != DType::BF16
            || output.dtype() != DType::BF16
            || state.is_some_and(|tensor| {
                tensor.shape().dims() != state_shape || tensor.dtype() != DType::F32
            })
        {
            return Ok(false);
        }
        ctx.ensure_context();
        if !super::super::supports_910b4_1_kernels() {
            return Ok(false);
        }
        let extent =
            |tensor: &Tensor, shape: &[usize], dtype: DType| -> Result<Option<(usize, usize)>> {
                if tensor.device() != device {
                    return Ok(None);
                }
                let Storage::Gpu {
                    handle,
                    device: storage_device,
                } = tensor.storage()
                else {
                    return Ok(None);
                };
                if *storage_device != device {
                    return Ok(None);
                }
                let bytes = shape
                    .iter()
                    .try_fold(dtype.size_in_bytes(), |acc, &d| acc.checked_mul(d))
                    .ok_or(Error::Contract("native chunk delta size overflow"))?;
                let ptr = handle.ptr();
                if ptr == 0 || ptr % 32 != 0 || handle.len() < bytes {
                    return Ok(None);
                }
                let Some(end) = ptr.checked_add(bytes) else {
                    return Ok(None);
                };
                Ok(Some((ptr, end)))
            };
        let (Some(q), Some(k), Some(v), Some(b), Some(g), Some(z), Some(w), Some(o)) = (
            extent(query, &tnd, DType::BF16)?,
            extent(key, &tnd, DType::BF16)?,
            extent(value, &tnd, DType::BF16)?,
            extent(beta, &gates, DType::BF16)?,
            extent(log_decay, &gates, DType::F32)?,
            extent(gate, &tnd, DType::BF16)?,
            extent(weight, &[WIDTH], DType::BF16)?,
            extent(output, &tnd, DType::BF16)?,
        ) else {
            return Ok(false);
        };
        let state_extent = match state {
            Some(tensor) => match extent(tensor, &state_shape, DType::F32)? {
                Some(extent) => Some(extent),
                None => return Ok(false),
            },
            None => None,
        };
        let mask_shape = [CHUNK, CHUNK];
        let (Some(causal), Some(lower), Some(identity), Some(offsets), Some(scratch)) = (
            extent(&self.causal, &mask_shape, DType::F32)?,
            extent(&self.neg_strict_lower, &mask_shape, DType::F32)?,
            extent(&self.identity, &mask_shape, DType::F32)?,
            extent(&self.transpose_offsets, &mask_shape, DType::I32)?,
            extent(&self.scratch, &[TOTAL_SCRATCH_BYTES], DType::I8)?,
        ) else {
            return Ok(false);
        };
        let overlaps = |x: (usize, usize), y: (usize, usize)| x.0 < y.1 && y.0 < x.1;
        for src in [
            q, k, v, b, g, z, w, causal, lower, identity, offsets, scratch,
        ] {
            if overlaps(o, src) {
                return Ok(false);
            }
        }
        if let Some(state) = state_extent {
            if overlaps(o, state) {
                return Ok(false);
            }
            for src in [q, k, v, b, g, z, w] {
                if overlaps(state, src) {
                    return Ok(false);
                }
            }
        }
        let state_ptr = state_extent.map_or(std::ptr::null_mut(), |(ptr, _)| ptr as *mut c_void);
        let launch: ChunkLaunch = if tokens == TOKENS {
            aclrtlaunch_apxinf_chunk_gated_delta_384_bf16_910b
        } else {
            aclrtlaunch_apxinf_chunk_gated_delta_320_bf16_910b
        };
        let status = unsafe {
            launch(
                HEADS as u32,
                ctx.raw_stream(),
                q.0 as *mut c_void,
                k.0 as *mut c_void,
                v.0 as *mut c_void,
                b.0 as *mut c_void,
                g.0 as *mut c_void,
                z.0 as *mut c_void,
                w.0 as *mut c_void,
                causal.0 as *mut c_void,
                lower.0 as *mut c_void,
                identity.0 as *mut c_void,
                offsets.0 as *mut c_void,
                scratch.0 as *mut c_void,
                state_ptr,
                o.0 as *mut c_void,
                eps,
            )
        };
        if status != 0 {
            return Err(Error::Other(format!(
                "910B BF16 native chunk gated delta {tokens} launch failed: {status}"
            )));
        }
        Ok(true)
    }
}

/// Pre-uploaded masks and per-head GM workspace for the native 384-row
/// chunked gated delta kernel.
pub(super) struct NativeChunk384 {
    workspace: ChunkWorkspace,
}

impl NativeChunk384 {
    pub(super) fn prepare(ctx: &AscendNewContext) -> Result<Self> {
        Ok(Self {
            workspace: ChunkWorkspace::prepare(ctx)?,
        })
    }

    /// Run the 384-row recurrence and readout. `state_out` optionally captures
    /// the FP32 state after chunk 0 for a cached-prefix seed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_with_readout(
        &self,
        ctx: &AscendNewContext,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        state_out: Option<&Tensor>,
        eps: f32,
        output: &mut Tensor,
    ) -> Result<bool> {
        self.workspace.enqueue(
            ctx,
            TOKENS,
            query,
            key,
            value,
            beta,
            log_decay,
            gate,
            weight,
            state_out,
            eps,
            output,
        )
    }
}

/// Pre-uploaded masks and per-head GM workspace for the native 320-row
/// cached-prefix suffix kernel.
pub(super) struct NativeChunk320 {
    workspace: ChunkWorkspace,
}

impl NativeChunk320 {
    pub(super) fn prepare(ctx: &AscendNewContext) -> Result<Self> {
        Ok(Self {
            workspace: ChunkWorkspace::prepare(ctx)?,
        })
    }

    /// Run the five suffix chunks from the cached FP32 prefix state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_with_readout(
        &self,
        ctx: &AscendNewContext,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        initial_state: &Tensor,
        eps: f32,
        output: &mut Tensor,
    ) -> Result<bool> {
        self.workspace.enqueue(
            ctx,
            TOKENS_SUFFIX,
            query,
            key,
            value,
            beta,
            log_decay,
            gate,
            weight,
            Some(initial_state),
            eps,
            output,
        )
    }
}
