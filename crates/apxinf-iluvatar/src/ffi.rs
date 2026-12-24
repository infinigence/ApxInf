//! Declare the C ABI once for native CoreX SDK builds and hosts without CoreX.

use std::ffi::c_void;

use apxinf_core::{Error, Result};

const NOT_COMPILED: i32 = -1;
pub(crate) const DTYPE_BF16: i32 = 1;

macro_rules! iluvatar_abi {
    ($( fn $name:ident($($arg:ident: $ty:ty),* $(,)?); )*) => {
        #[cfg(apxinf_iluvatar_runtime)]
        extern "C" {
            $( pub(crate) fn $name($($arg: $ty),*) -> i32; )*
        }

        $(
            #[cfg(not(apxinf_iluvatar_runtime))]
            #[allow(unused_variables, clippy::too_many_arguments)]
            pub(crate) unsafe fn $name($($arg: $ty),*) -> i32 {
                NOT_COMPILED
            }
        )*
    };
}

iluvatar_abi! {
    fn apxinf_iluvatar_device_count(count: *mut i32);
    fn apxinf_iluvatar_set_device(device: i32);
    fn apxinf_iluvatar_stream_create(stream: *mut *mut c_void);
    fn apxinf_iluvatar_stream_destroy(stream: *mut c_void);
    fn apxinf_iluvatar_stream_synchronize(stream: *mut c_void);
    fn apxinf_iluvatar_malloc(ptr: *mut *mut c_void, bytes: u64, stream_ordered: i32, stream: *mut c_void);
    fn apxinf_iluvatar_free(ptr: *mut c_void, stream_ordered: i32, stream: *mut c_void);
    fn apxinf_iluvatar_memcpy_htod(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void);
    fn apxinf_iluvatar_memcpy_dtoh(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void);
    fn apxinf_iluvatar_memcpy_dtod(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void);
    fn apxinf_iluvatar_error_string(code: i32, buf: *mut u8, len: i32);
    fn apxinf_iluvatar_blas_create(handle: *mut *mut c_void, stream: *mut c_void);
    fn apxinf_iluvatar_blas_destroy(handle: *mut c_void);
    fn apxinf_iluvatar_infer_create(handle: *mut *mut c_void, stream: *mut c_void);
    fn apxinf_iluvatar_infer_destroy(handle: *mut c_void);
    fn apxinf_iluvatar_gemm(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
    );
    fn apxinf_iluvatar_graph_capture_begin(stream: *mut c_void);
    fn apxinf_iluvatar_graph_capture_end(stream: *mut c_void, exec: *mut *mut c_void, nodes: *mut i32);
    fn apxinf_iluvatar_graph_launch(exec: *mut c_void, stream: *mut c_void);
    fn apxinf_iluvatar_graph_destroy(exec: *mut c_void);
    fn apxinf_iluvatar_rms_norm(
        dtype: i32,
        x: *const c_void,
        weight: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i64,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_layer_norm(
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_ada_rms_norm(
        x: *const c_void,
        style: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_bias_residual(
        projection: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        hidden: *mut c_void,
        rows: i64,
        cols: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_bias_residual_rms_norm(
        projection: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_bias_residual_layer_norm(
        projection: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        norm_weight: *const c_void,
        norm_bias: *const c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_ada_gate_residual_rms_norm(
        projection: *const c_void,
        residual: *const c_void,
        gate_style: *const c_void,
        norm_style: *const c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_bias_activation(
        x: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        activation: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_geglu(
        gate_up: *const c_void,
        y: *mut c_void,
        rows: i64,
        inner: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_euler_update(
        state: *const c_void,
        velocity: *const c_void,
        y: *mut c_void,
        count: i64,
        dt: f32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_embedding(
        table: *const c_void,
        ids: *const c_void,
        y: *mut c_void,
        tokens: i32,
        width: i32,
        vocab: u32,
        scale_by_sqrt_width: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_add_position(
        projection: *const c_void,
        bias: *const c_void,
        position: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        tokens_per_view: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_rgb_to_patches(
        images: *const c_void,
        patches: *mut c_void,
        views: i32,
        image_size: i32,
        patch_size: i32,
        nhwc: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_split_qkv_rope(
        qkv: *const c_void,
        bias: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        theta: f32,
        position_offset: i32,
        kv_row_offset: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_split_qkv_bias(
        qkv: *const c_void,
        bias: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        tokens: i32,
        width: i32,
        stream: *mut c_void,
    );
    fn apxinf_iluvatar_native_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        lse: *mut c_void,
        infer_handle: *mut c_void,
        batch: i32,
        q_tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_tokens: i32,
        kv_batch_stride: i64,
        kv_token_stride: i64,
        q_token_stride: i64,
        scale: f32,
        query_start: i32,
        stream: *mut c_void,
    );
}

/// Turn a shim status into a `Result`, naming the operation that failed.
pub(crate) fn check(op: &str, status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Other(format!(
        "apxinf-iluvatar: {op} failed: {}",
        describe(status)
    )))
}

fn describe(status: i32) -> String {
    if status == NOT_COMPILED {
        return "apxinf-iluvatar was built without CoreX (rebuild with CoreX clang++ available)"
            .into();
    }
    let mut buf = [0u8; 256];
    // SAFETY: the shim writes at most `len` bytes, NUL-terminated.
    unsafe { apxinf_iluvatar_error_string(status, buf.as_mut_ptr(), buf.len() as i32) };
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    format!("{} (status {status})", String::from_utf8_lossy(&buf[..end]))
}
