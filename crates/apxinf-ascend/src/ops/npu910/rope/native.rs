use std::ffi::c_void;

extern "C" {
    #[cfg(apxinf_910b4_overlap_qkv)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_overlap_qkv(
        blocks: u32,
        stream: *mut c_void,
        activation: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_vision_qkv_cube)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_vision_qkv_cube(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_rope_vector)]
    pub(in crate::ops::npu910) fn launch_pi05_action_rope_packed_value(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        packed_value: *mut c_void,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_rope_vector)]
    pub(in crate::ops::npu910) fn launch_pi05_prefix_rope_packed_value(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        packed_value: *mut c_void,
        clear_dense_tail: bool,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_rope_vector)]
    pub(in crate::ops::npu910) fn launch_pi05_pack_prefix_value(
        stream: *mut c_void,
        value: *mut c_void,
        packed_value: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_rope_vector)]
    pub(crate) fn launch_rope_vector(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        blocks: u32,
    ) -> i32;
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
    #[cfg(apxinf_910b4_vision_qkv_bias_vector)]
    pub(crate) fn aclrtlaunch_pi05_vision_qkv_bias_vector(
        blocks: u32,
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
    ) -> i32;
    #[cfg(not(apxinf_910b4_vision_qkv_bias_vector))]
    pub(crate) fn launch_vision_qkv_bias_batched(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        blocks: u32,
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
