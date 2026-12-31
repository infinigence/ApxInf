use std::ffi::c_void;

extern "C" {
    pub(crate) fn launch_geglu(
        stream: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_geglu_v2_b(
        stream: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_pointwise(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        y: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        mode: u32,
    ) -> i32;
    pub(crate) fn launch_fused_bias_gelu(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        blocks: u32,
    ) -> i32;

}
