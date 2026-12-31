use std::ffi::c_void;

extern "C" {
    pub(crate) fn launch_adarms(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> i32;
    pub(crate) fn launch_adarms_gate(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> i32;

}
