use std::ffi::c_void;

extern "C" {
    pub(crate) fn launch_rope(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        rotate: u32,
        vector_core_num: u32,
    ) -> i32;
    pub(crate) fn launch_qkv_bias_v2_b(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_qkv_bias(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_rope_v2(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        rotate: u32,
        blocks: u32,
    ) -> i32;
}
