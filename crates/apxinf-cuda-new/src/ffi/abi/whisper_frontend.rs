use std::ffi::c_void;

pub(crate) use super::types::CudaStream;
pub(crate) use super::types::Runtime;

#[repr(C)]
pub(crate) struct FramesBindings {
    pub waveform: *const c_void,
    pub hann: *const c_void,
    pub frames: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct PowerBindings {
    pub re: *const c_void,
    pub im: *const c_void,
    pub power: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct LogMelBindings {
    pub spec: *const c_void,
    pub out_f16: *mut c_void,
    pub max_scratch: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_frames_launch(
        runtime: Runtime,
        n_samples: i64,
        n_fft: i64,
        hop: i64,
        pad: i64,
        frames: i64,
        bindings: *const FramesBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_power_launch(
        runtime: Runtime,
        count: i64,
        bindings: *const PowerBindings,
    ) -> i32;

    pub(crate) fn apxinf_magnitude_spectrum_launch(
        runtime: Runtime,
        count: i64,
        bindings: *const PowerBindings,
    ) -> i32;

    pub(crate) fn apxinf_log_clamp_f32_launch(
        runtime: Runtime,
        count: i64,
        floor_value: f32,
        bindings: *const PowerBindings,
    ) -> i32;

    pub(crate) fn apxinf_tanh_bf16_launch(
        runtime: Runtime,
        count: i64,
        bindings: *const PowerBindings,
    ) -> i32;

    pub(crate) fn apxinf_temporal_statistics_bf16_launch(
        runtime: Runtime,
        rows: i64,
        cols: i64,
        bindings: *const PowerBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_log_mel_launch(
        runtime: Runtime,
        rows: i64,
        cols: i64,
        bindings: *const LogMelBindings,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct AddBindings {
    pub a: *const c_void,
    pub b: *const c_void,
    pub out: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct ScaleBindings {
    pub x: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_add_launch(
        runtime: Runtime,
        count: i64,
        bindings: *const AddBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_scale_launch(
        runtime: Runtime,
        count: i64,
        scale: f32,
        bindings: *const ScaleBindings,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct QkvSplitBindings {
    pub qkv: *const c_void,
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_qkv_split_launch(
        runtime: Runtime,
        tokens: i64,
        embed: i64,
        bindings: *const QkvSplitBindings,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct GatherBindings {
    pub table: *const c_void,
    pub ids: *const c_void,
    pub out: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct ArgmaxBindings {
    pub logits: *const c_void,
    pub index: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_gather_launch(
        runtime: Runtime,
        tokens: i64,
        hidden: i64,
        vocab: i64,
        bindings: *const GatherBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_argmax_launch(
        runtime: Runtime,
        count: i64,
        bindings: *const ArgmaxBindings,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct QkvSplitScaleBindings {
    pub qkv: *const c_void,
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct QkvSplitScaleAppendBindings {
    pub qkv: *const c_void,
    pub q: *mut c_void,
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub cache_k: *mut c_void,
    pub cache_v: *mut c_void,
    pub position: *const c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct AddLayerNormBindings {
    pub a: *const c_void,
    pub b: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub hidden: *mut c_void,
    pub normalized: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct GemvBindings {
    pub w: *const c_void,
    pub x: *const c_void,
    pub out: *mut c_void,
    pub bias: *const c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_qkv_split_scale_launch(
        runtime: Runtime,
        tokens: i64,
        embed: i64,
        q_scale: f32,
        bindings: *const QkvSplitScaleBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_qkv_split_scale_append_launch(
        runtime: Runtime,
        tokens: i64,
        embed: i64,
        q_scale: f32,
        row_elems: i64,
        capacity: i64,
        bindings: *const QkvSplitScaleAppendBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_add_layer_norm_launch(
        runtime: Runtime,
        rows: i64,
        cols: i64,
        eps: f32,
        bindings: *const AddLayerNormBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_gemv_launch(
        runtime: Runtime,
        kdim: i64,
        n: i64,
        bindings: *const GemvBindings,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct CrossAttnBindings {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub out: *mut c_void,
    pub acc_partial: *mut c_void,
    pub ml_partial: *mut c_void,
    pub layout: i32,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct CrossAttnReorderBindings {
    pub src: *const c_void,
    pub dst: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_cross_attn_decode_launch(
        runtime: Runtime,
        kv_tokens: i64,
        heads: i64,
        head_dim: i64,
        bindings: *const CrossAttnBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_cross_attn_reorder_launch(
        runtime: Runtime,
        kv_tokens: i64,
        heads: i64,
        head_dim: i64,
        bindings: *const CrossAttnReorderBindings,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct DecodeAdvanceBindings {
    pub pos_ids: *mut c_void,
    pub ordered: *const c_void,
    pub layers: i64,
    pub index: *const c_void,
    pub ctrl: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_decode_advance_launch(
        runtime: Runtime,
        handle: u64,
        eos: i32,
        bindings: *const DecodeAdvanceBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_while_graph_create(
        runtime: Runtime,
        parent_out: *mut *mut c_void,
        body_out: *mut *mut c_void,
        handle_out: *mut u64,
    ) -> i32;

    pub(crate) fn apxinf_whisper_graph_audit(
        graph: *mut c_void,
        nodes_out: *mut i64,
        memcpy_out: *mut i64,
    ) -> i32;
}

#[repr(C)]
pub(crate) struct EmbedAddBindings {
    pub table: *const c_void,
    pub ids: *const c_void,
    pub positions: *const c_void,
    pub pos_ids: *const c_void,
    pub out: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct EmbedAddLayerNormBindings {
    pub table: *const c_void,
    pub ids: *const c_void,
    pub positions: *const c_void,
    pub pos_ids: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub hidden: *mut c_void,
    pub normalized: *mut c_void,
    pub stream: CudaStream,
}

#[repr(C)]
pub(crate) struct ArgmaxAdvanceBindings {
    pub logits: *const c_void,
    pub bias: *const c_void,
    pub index: *mut c_void,
    pub pos_ids: *mut c_void,
    pub ordered: *const c_void,
    pub layers: i64,
    pub ctrl: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_whisper_embed_add_launch(
        runtime: Runtime,
        tokens: i64,
        hidden: i64,
        vocab: i64,
        position_rows: i64,
        bindings: *const EmbedAddBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_embed_add_layer_norm_launch(
        runtime: Runtime,
        tokens: i64,
        hidden: i64,
        vocab: i64,
        position_rows: i64,
        eps: f32,
        bindings: *const EmbedAddLayerNormBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_argmax_advance_launch(
        runtime: Runtime,
        handle: u64,
        eos: i32,
        count: i64,
        bindings: *const ArgmaxAdvanceBindings,
    ) -> i32;

    pub(crate) fn apxinf_whisper_geometry() -> WhisperGeometry;
}

/// Compiled kernel geometry, mirroring `apxinf_whisper_geometry_t` in
/// `native/include/apxinf_cuda/whisper_shape.h`. The model crate compares this
/// against its own constants at load, so a checkpoint whose config disagrees
/// with the linked kernels is rejected instead of silently truncating.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WhisperGeometry {
    pub d_model: i64,
    pub encoder_layers: i64,
    pub decoder_layers: i64,
    pub heads: i64,
    pub head_dim: i64,
    pub enc_frames: i64,
    pub max_target_positions: i64,
    pub cross_splits: i64,
    pub samples: i64,
    pub n_fft: i64,
    pub hop: i64,
    pub mels: i64,
    pub frames: i64,
    pub vocab: i64,
    pub frontend_version: u32,
}
