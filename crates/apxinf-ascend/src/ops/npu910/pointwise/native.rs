use std::ffi::c_void;

extern "C" {
    #[cfg(apxinf_910b4_action_euler)]
    pub(crate) fn aclrtlaunch_pi05_action_euler(
        blocks: u32,
        stream: *mut c_void,
        state: *mut c_void,
        velocity: *mut c_void,
        bias: *mut c_void,
        output: *mut c_void,
        dt: f32,
    ) -> i32;
    #[cfg(apxinf_910b4_geglu_vector)]
    pub(crate) fn launch_action_geglu_tiled(stream: *mut c_void, input: *mut c_void, output: *mut c_void);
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
    #[cfg(apxinf_910b4_geglu_vector)]
    pub(crate) fn launch_geglu_vector(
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
