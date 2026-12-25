//! The C ABI exported by `kernels/apxinf_hip.hip`.
//!
//! Each function is declared once, through [`hip_abi!`]. With the ROCm runtime
//! compiled in it becomes an `extern "C"` import; without it, a stub returning
//! [`NOT_COMPILED`]. One declaration means the two builds cannot drift apart,
//! and the stub build never references a symbol that would fail to link.

use std::ffi::c_void;

use apxinf_core::{Error, Result};

/// Status the stub ABI returns when the crate was built without ROCm.
pub(crate) const NOT_COMPILED: i32 = -1;

/// Mirrors `kInvalidArgument` in `kernels/common.h`: an argument the shim
/// rejects, as opposed to a runtime or library failure. A caller that has
/// another way to do the work can treat it as "not available here".
pub(crate) const INVALID_ARGUMENT: i32 = 200_000;

/// Shim dtype codes. Mirror `kDTypeF32` / `kDTypeBF16` in the device code.
pub(crate) const DTYPE_F32: i32 = 0;
pub(crate) const DTYPE_BF16: i32 = 1;

/// Mirror of `kNoCkInstance`: a Composable Kernel dispatcher found no
/// instance for the arguments (wrong device architecture or shape).
pub(crate) const NO_CK_INSTANCE: i32 = 200_001;

macro_rules! hip_abi {
    ($( fn $name:ident($($arg:ident: $ty:ty),* $(,)?); )*) => {
        #[cfg(apxinf_hip_runtime)]
        extern "C" {
            $( pub(crate) fn $name($($arg: $ty),*) -> i32; )*
        }

        $(
            #[cfg(not(apxinf_hip_runtime))]
            #[allow(unused_variables, clippy::too_many_arguments)]
            pub(crate) unsafe fn $name($($arg: $ty),*) -> i32 {
                NOT_COMPILED
            }
        )*
    };
}

hip_abi! {
    fn apxinf_hip_device_count(count: *mut i32);
    fn apxinf_hip_set_device(device: i32);
    fn apxinf_hip_device_info(
        device: i32,
        arch: *mut u8,
        arch_len: i32,
        name: *mut u8,
        name_len: i32,
        warp_size: *mut i32,
        compute_units: *mut i32,
        total_memory: *mut u64,
        memory_pools: *mut i32,
    );
    fn apxinf_hip_stream_create(stream: *mut *mut c_void);
    fn apxinf_hip_stream_destroy(stream: *mut c_void);
    fn apxinf_hip_stream_synchronize(stream: *mut c_void);
    fn apxinf_hip_stream_query(stream: *mut c_void);
    fn apxinf_hip_malloc(ptr: *mut *mut c_void, bytes: u64, stream_ordered: i32, stream: *mut c_void);
    fn apxinf_hip_free(ptr: *mut c_void, stream_ordered: i32, stream: *mut c_void);
    fn apxinf_hip_memcpy_htod(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void);
    fn apxinf_hip_memcpy_dtoh(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void);
    fn apxinf_hip_memcpy_dtod(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void);
    fn apxinf_hip_error_string(code: i32, buf: *mut u8, len: i32);

    fn apxinf_hip_blas_create(handle: *mut *mut c_void, stream: *mut c_void);
    fn apxinf_hip_blas_destroy(handle: *mut c_void);
    fn apxinf_hip_rocblas_create(handle: *mut *mut c_void, stream: *mut c_void);
    fn apxinf_hip_rocblas_destroy(handle: *mut c_void);
    fn apxinf_hip_rocblas_gemm_bf16(
        handle: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        solution_index: i32,
    );
    fn apxinf_hip_rocblas_gemm_strided_c_bf16(
        handle: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        c_stride: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        solution_index: i32,
    );
    fn apxinf_hip_gemm(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
    );
    fn apxinf_hip_gemm_strided_c(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        c_stride: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
    );
    fn apxinf_hip_rocblas_gemm_batched_strided_a_bf16(
        handle: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        a_stride: i32,
        a_array: *const c_void,
        b_array: *const c_void,
        c_array: *mut c_void,
        count: i32,
        solution_index: i32,
    );
    fn apxinf_hip_gemm_batched(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        a_array: *const c_void,
        b_array: *const c_void,
        c_array: *mut c_void,
        count: i32,
    );
    fn apxinf_hip_gemm_batched_strided_a(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        a_stride: i32,
        a_array: *const c_void,
        b_array: *const c_void,
        c_array: *mut c_void,
        count: i32,
    );
    // `apxinf_hip_gemm` with the activation stored k-major (column-major
    // [m, k], leading dimension `lda >= m`) instead of m-major; see the C++
    // comment for why one shape wants it.
    fn apxinf_hip_gemm_nt(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        lda: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
    );

    fn apxinf_hip_blaslt_create(handle: *mut *mut c_void, stream: *mut c_void);
    fn apxinf_hip_blaslt_destroy(handle: *mut c_void);
    fn apxinf_hip_blaslt_set_tactic(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        epilogue: i32,
        blob: *const u8,
        len: i32,
    );
    // Returns a size rather than a status: the byte length of a serialized
    // `hipblasLtMatmulAlgo_t`, so Rust never hard-codes the C++ layout. On a
    // build without hipBLASLt it returns 0, which reads as "no tactic can be
    // set".
    fn apxinf_hip_blaslt_tactic_bytes();
    fn apxinf_hip_library_versions(rocm: *mut i32, blaslt: *mut i32);
    fn apxinf_hip_gemm_tune(
        lt_handle: *mut c_void,
        blas_handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        b: *const c_void,
        epilogue: i32,
        bias: *const c_void,
        blas_ms: *mut f64,
        lt_ms: *mut f64,
        blob: *mut u8,
        blob_len: i32,
        worst_relative_l2: *mut f64,
    );
    fn apxinf_hip_gemm_lt(
        handle: *mut c_void,
        dtype: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        epilogue: i32,
        bias: *const c_void,
    );

    fn apxinf_hip_graph_capture_begin(stream: *mut c_void);
    fn apxinf_hip_graph_capture_end(stream: *mut c_void, exec: *mut *mut c_void, nodes: *mut i32);
    fn apxinf_hip_graph_launch(exec: *mut c_void, stream: *mut c_void);
    fn apxinf_hip_graph_destroy(exec: *mut c_void);

    fn apxinf_hip_silu(dtype: i32, x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
    fn apxinf_hip_binary(
        dtype: i32,
        op: i32,
        a: *const c_void,
        b: *const c_void,
        y: *mut c_void,
        n: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_scale(
        dtype: i32,
        x: *const c_void,
        y: *mut c_void,
        n: i64,
        factor: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_rms_norm(
        dtype: i32,
        x: *const c_void,
        weight: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i64,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_rope(
        dtype: i32,
        x: *const c_void,
        y: *mut c_void,
        seq: i32,
        heads: i32,
        head_dim: i32,
        theta: f32,
        pos_offset: u32,
        stream: *mut c_void,
    );
    fn apxinf_hip_embedding(
        element_bytes: i32,
        table: *const c_void,
        ids: *const c_void,
        y: *mut c_void,
        n_ids: i64,
        dim: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_attention(
        dtype: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        q_len: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        kv_len: i32,
        kv_offset: i32,
        scale: f32,
        stream: *mut c_void,
    );

    // `native` operators: BF16 only, outputs written in place. `bias` and
    // similar optional operands may be null.
    fn apxinf_hip_native_layer_norm(
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    // The qkv-fold variant: `y` is `[rows, cols + 8]`, the normalized columns
    // at row stride `cols + 8` plus the ones-row pad V8 (1.0 then seven
    // zeros) that the qkv GEMM's padded K dimension consumes.
    fn apxinf_hip_native_layer_norm_qkv(
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_ada_layer_norm(
        x: *const c_void,
        style: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_ada_rms_norm(
        x: *const c_void,
        style: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        style_offset: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_bias_residual(
        projection: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        hidden: *mut c_void,
        rows: i64,
        cols: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_bias_residual_rms_norm(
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
    fn apxinf_hip_native_bias_residual_layer_norm(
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
    // The qkv-fold variant: `normalized` is `[rows, cols + 8]`, the normalized
    // columns at row stride `cols + 8` plus the ones-row pad V8 that the next
    // block's qkv GEMM consumes.
    fn apxinf_hip_native_add_position_layer_norm_qkv(
        projection: *const c_void,
        position: *const c_void,
        norm_weight: *const c_void,
        norm_bias: *const c_void,
        positioned: *mut c_void,
        normalized: *mut c_void,
        rows: i64,
        cols: i32,
        tokens_per_view: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_bias_residual_layer_norm_qkv(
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
    fn apxinf_hip_native_bias_residual_ada_layer_norm(
        projection: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        style: *const c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: i64,
        cols: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_ada_gate_residual_rms_norm(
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
    fn apxinf_hip_native_pack_w32_n2(
        src: *const c_void,
        dst: *mut c_void,
        k: i32,
        n: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_pack_w32_gate_up(
        src: *const c_void,
        dst: *mut c_void,
        k: i32,
        inner: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_m10_w32_gate_up_silu(
        a: *const c_void,
        b_pack: *const c_void,
        out: *mut c_void,
        k: i32,
        inner: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_pack_128x32(
        src: *const c_void,
        dst: *mut c_void,
        k: i32,
        n: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_gemm_bias_gelu_2lds(
        a: *const c_void,
        b_pack: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        m: i32,
        k: i32,
        n: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_pack_gate_up_128x32(
        src: *const c_void,
        dst: *mut c_void,
        k: i32,
        inner: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_gemm_gate_up_silu_2lds(
        a: *const c_void,
        b_pack: *const c_void,
        out: *mut c_void,
        m: i32,
        k: i32,
        inner: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_m10_w32_gemm(
        a: *const c_void,
        b_pack: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        k: i32,
        n: i32,
        k_split: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_ada_gate_residual_rms_norm_768_splitk_at(
        partials: *const c_void,
        k_split: i32,
        bias: *const c_void,
        residual: *const c_void,
        gate_style: *const c_void,
        norm_style: *const c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        gate_offset: i32,
        norm_offset: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_rms_norm_per_head(
        x: *const c_void,
        weight: *const c_void,
        head_weight: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        head_dim: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_ada_gate_residual_rms_norm_at(
        projection: *const c_void,
        residual: *const c_void,
        gate_style: *const c_void,
        norm_style: *const c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: i64,
        cols: i32,
        gate_offset: i32,
        norm_offset: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_bias_activation(
        x: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        activation: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_geglu(
        gate_up: *const c_void,
        y: *mut c_void,
        rows: i64,
        inner: i32,
        stream: *mut c_void,
    );
    // `apxinf_hip_native_geglu` with the output stored k-major
    // (`y^T[inner, stride]`, first `rows` entries of each strip), for
    // `apxinf_hip_gemm_nt`. `stride` must be a multiple of 16 and >= rows:
    // 32-B-aligned strips keep the transposed stores off misaligned-sector
    // read-modify-write.
    fn apxinf_hip_native_geglu_transposed(
        gate_up: *const c_void,
        yt: *mut c_void,
        rows: i64,
        inner: i32,
        stride: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_euler_update_masked(
        state: *const c_void,
        velocity: *const c_void,
        mask: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i64,
        dt: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_euler_update(
        state: *const c_void,
        velocity: *const c_void,
        y: *mut c_void,
        count: i64,
        dt: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_rtc_approx_euler(
        x: *const c_void,
        v: *const c_void,
        target: *const c_void,
        mask: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i64,
        dt: f32,
        guidance_scale: *const c_void,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_column_mask(
        x: *const c_void,
        mask: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_pooled_query(
        x: *const c_void,
        valid: *const c_void,
        y: *mut c_void,
        tokens: i64,
        slots: i32,
        width: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_bias_gated_residual(
        residual: *const c_void,
        gate: *const c_void,
        projection: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        gate_offset: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_gated_residual(
        residual: *const c_void,
        gate: *const c_void,
        projection: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        gate_offset: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_embedding(
        table: *const c_void,
        ids: *const c_void,
        y: *mut c_void,
        tokens: i32,
        width: i32,
        vocab: u32,
        scale_by_sqrt_width: i32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_gather_rows_concat(
        first: *const c_void,
        second: *const c_void,
        indices: *const c_void,
        y: *mut c_void,
        rows: i32,
        cols_each: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_gather_rows_concat_and_pool(
        first: *const c_void,
        second: *const c_void,
        indices: *const c_void,
        valid: *const c_void,
        gathered: *mut c_void,
        query: *mut c_void,
        tokens: i32,
        slots: i32,
        cols_each: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_gather_rows(
        input: *const c_void,
        indices: *const c_void,
        y: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_scatter_rows(
        destination: *mut c_void,
        indices: *const c_void,
        source: *const c_void,
        rows: i32,
        cols: i32,
        accumulate: i32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_copy_columns(
        src: *const c_void,
        dst: *mut c_void,
        rows: i32,
        src_cols: i32,
        dst_cols: i32,
        dst_col: i32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_packed_silu_mul(
        x: *const c_void,
        y: *mut c_void,
        rows: i64,
        inner: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_silu_mul(
        gate: *const c_void,
        up: *const c_void,
        y: *mut c_void,
        count: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_add_position(
        projection: *const c_void,
        bias: *const c_void,
        position: *const c_void,
        y: *mut c_void,
        rows: i64,
        cols: i32,
        tokens_per_view: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_rgb_to_patches(
        images: *const c_void,
        patches: *mut c_void,
        views: i32,
        image_size: i32,
        patch_size: i32,
        nhwc: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_split_qkv_rope(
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
        use_trig_table: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_split_qkv_rope_at_pos(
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
        position_offset_ptr: *const c_void,
        kv_row_offset: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_split_qkv_bias(
        qkv: *const c_void,
        bias: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        tokens: i32,
        width: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_split_qkv_widths(
        qkv: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        tokens: i64,
        qw: i32,
        kw: i32,
        vw: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_copy_rows_strided(
        src: *const c_void,
        dst: *mut c_void,
        rows: i64,
        cols: i32,
        src_row_stride: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_split_qkv_axial_rope(
        qkv: *const c_void,
        bias: *const c_void,
        positions: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        theta: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_ck_attention_supported(
        dtype: i32,
        head_dim: i32,
        query_start: i32,
        q_tokens: i32,
        kv_tokens: i32,
    );
    fn apxinf_hip_ck_attention_lse(
        dtype: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        lse: *mut c_void,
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
    fn apxinf_hip_ck_attention(
        dtype: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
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
    fn apxinf_hip_ck_attention_splitkv(
        dtype: i32,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        batch: i32,
        q_tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_tokens: i32,
        kv_batch_stride: i64,
        kv_token_stride: i64,
        num_splits: i32,
        lse_acc: *mut c_void,
        o_acc: *mut c_void,
        scale: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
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
    fn apxinf_hip_native_attention_masked_tiled_lse(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        lse: *mut c_void,
        is_image: *const c_void,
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
        past_only: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_attention_masked_tiled(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        is_image: *const c_void,
        valid_key: *const c_void,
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
        past_only: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_attention_masked_lse(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        lse: *mut c_void,
        is_image: *const c_void,
        valid_key: *const c_void,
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
    fn apxinf_hip_native_wmma_masked(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        is_image: *const c_void,
        q_tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_tokens: i32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_prep_text_attn_meta(
        is_image: *const c_void,
        meta: *mut c_void,
        tokens: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_wmma_masked_precomputed(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        is_image: *const c_void,
        meta: *const c_void,
        q_tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_tokens: i32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_wmma_unmasked_d72(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        batch: i32,
        q_tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        kv_tokens: i32,
        kv_batch_stride: i64,
        kv_token_stride: i64,
        q_token_stride: i64,
        scale: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_causal_lse(
        q: *const c_void,
        k: *const c_void,
        lse: *mut c_void,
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
        is_image: *const c_void,
        q_row0: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_attention_masked_lse_past(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        lse: *mut c_void,
        is_image: *const c_void,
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
        past_only: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_act_self_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        token_stride: i64,
        v_token_stride: i64,
        stream: *mut c_void,
    );
    // act cross attention: block flash-decoding pair. scratch must hold
    // chunks*heads*rows*(2*128+2) F32 elements, chunks = ceil(keys/32). q is
    // the projection output: the kernel applies the per-head RMS itself.
    fn apxinf_hip_native_act_cross_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scratch: *mut c_void,
        rows: i32,
        keys: i32,
        heads: i32,
        dim: i32,
        q_row_stride: i64,
        kv_stride: i64,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_act_self_attention_mrope(
        qkv: *const c_void,
        table: *const c_void,
        out: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        qkv_stride: i64,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_act_cross_reset_counters(
        scratch: *mut c_void,
        rows: i32,
        keys: i32,
        heads: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_act_cross_attention_single(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scratch: *mut c_void,
        rows: i32,
        keys: i32,
        heads: i32,
        dim: i32,
        q_row_stride: i64,
        kv_stride: i64,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_act_cross_attention_single_splitk4(
        q_partials: *const c_void,
        q_bias: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scratch: *mut c_void,
        keys: i32,
        kv_stride: i64,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_ctx_kv_norm_pack_w32(
        raw_k: *const c_void,
        raw_v: *const c_void,
        kv_pack_all: *mut c_void,
        layers: i32,
        keys: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_act_cross_w32_splitk4(
        q_partials: *const c_void,
        q_bias: *const c_void,
        kv_pack: *const c_void,
        out: *mut c_void,
        keys: i32,
        eps: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_merge_attention(
        o0: *const c_void,
        l0: *const c_void,
        o1: *const c_void,
        l1: *const c_void,
        o2: *const c_void,
        l2: *const c_void,
        n: i32,
        out: *mut c_void,
        rows: i64,
        heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_pooling_attention_biased(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        q_bias: *const c_void,
        k_bias: *const c_void,
        v_bias: *const c_void,
        out: *mut c_void,
        valid_key: *const c_void,
        batch: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_tokens: i32,
        kv_batch_stride: i64,
        kv_token_stride: i64,
        scale: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_attention_masked(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        is_image: *const c_void,
        valid_key: *const c_void,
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
    fn apxinf_hip_folded_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scratch: *mut c_void,
        q_rows: i32,
        kv_tokens: i32,
        kv_row_stride: i64,
        scale: f32,
        gap_start: i32,
        gap_end: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_folded_wide_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scratch: *mut c_void,
        q_rows: i32,
        kv_tokens: i32,
        kv_row_stride: i64,
        scale: f32,
        gap_start: i32,
        gap_end: i32,
        rows_per_block: i32,
        splits: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_prefix_wmma_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        q_rows: i32,
        kv_tokens: i32,
        kv_row_stride: i64,
        scale: f32,
        gap_start: i32,
        gap_end: i32,
        variant: i32,
        stream: *mut c_void,
    );
    fn apxinf_hip_prefix_wmma_attention_masked(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        q_rows: i32,
        kv_tokens: i32,
        kv_row_stride: i64,
        scale: f32,
        gap_pair: *const c_void,
        stream: *mut c_void,
    );
    fn apxinf_hip_folded_attention_masked(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scratch: *mut c_void,
        q_rows: i32,
        kv_tokens: i32,
        kv_row_stride: i64,
        scale: f32,
        gap_pair: *const c_void,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_apply_mrope(
        input: *const c_void,
        output: *mut c_void,
        positions: *const c_void,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        section_h: i32,
        section_w: i32,
        theta: f32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_apply_vision_2d(
        input: *const c_void,
        output: *mut c_void,
        positions: *const c_void,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        theta: f32,
        stream: *mut c_void,
    );

    fn apxinf_hip_native_rms_norm_apply_mrope_qk(
        q: *const c_void,
        q_weight: *const c_void,
        q_out: *mut c_void,
        k: *const c_void,
        k_weight: *const c_void,
        k_out: *mut c_void,
        positions: *const c_void,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        eps: f32,
        theta: f32,
        section_h: i32,
        section_w: i32,
        q_row_stride: i64,
        k_row_stride: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_mrope_sincos_table(
        positions: *const c_void,
        table: *mut c_void,
        tokens: i32,
        head_dim: i32,
        section_h: i32,
        section_w: i32,
        theta: f32,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_rms_norm_apply_mrope_qk_table(
        q: *const c_void,
        q_weight: *const c_void,
        q_out: *mut c_void,
        k: *const c_void,
        k_weight: *const c_void,
        k_out: *mut c_void,
        table: *const c_void,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        eps: f32,
        section_h: i32,
        section_w: i32,
        q_row_stride: i64,
        k_row_stride: i64,
        stream: *mut c_void,
    );
    fn apxinf_hip_native_rms_norm_apply_mrope_qk_table_strided_k_out(
        q: *const c_void,
        q_weight: *const c_void,
        q_out: *mut c_void,
        k: *const c_void,
        k_weight: *const c_void,
        k_out: *mut c_void,
        table: *const c_void,
        tokens: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        eps: f32,
        section_h: i32,
        section_w: i32,
        q_row_stride: i64,
        k_row_stride: i64,
        k_out_stride: i64,
        stream: *mut c_void,
    );
}

/// Turn a shim status into a `Result`, naming the operation that failed.
pub(crate) fn check(op: &str, status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Other(format!(
        "apxinf-hip: {op} failed: {}",
        describe(status)
    )))
}

fn describe(status: i32) -> String {
    if status == NOT_COMPILED {
        return "apxinf-hip was built without ROCm".into();
    }
    let mut buf = [0u8; 256];
    // SAFETY: the shim writes at most `len` bytes, NUL-terminated.
    unsafe { apxinf_hip_error_string(status, buf.as_mut_ptr(), buf.len() as i32) };
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    format!("{} (status {status})", String::from_utf8_lossy(&buf[..end]))
}
