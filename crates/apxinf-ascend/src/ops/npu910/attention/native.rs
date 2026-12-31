use std::ffi::c_void;

extern "C" {
    #[cfg(apxinf_910b4_vision_attention)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_vision_attention(
        blocks: u32,
        stream: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        scores: *mut c_void,
        probabilities: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_small_mqa_pv)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_padded_small_mqa_pv(
        blocks: u32,
        stream: *mut c_void,
        probabilities: *mut c_void,
        packed_value: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_small_mqa_qk)]
    pub(crate) fn aclrtlaunch_pi05_padded_small_mqa_qk(
        blocks: u32,
        stream: *mut c_void,
        query: *mut c_void,
        key: *mut c_void,
        logits: *mut c_void,
    ) -> i32;
    pub(crate) fn launch_small_mqa_scaled_softmax(
        stream: *mut c_void,
        logits: *mut c_void,
        probs: *mut c_void,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_padded_small_mqa_dynamic_softmax(
        stream: *mut c_void,
        logits: *mut c_void,
        probabilities: *mut c_void,
        valid_prefix: *mut c_void,
        blocks: u32,
    ) -> i32;

    pub(crate) fn launch_padded_small_mqa_scaled_softmax(
        stream: *mut c_void,
        logits: *mut c_void,
        probs: *mut c_void,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_small_mqa_softmax_vector)]
    pub(crate) fn launch_padded_small_mqa_scaled_softmax_vector(
        stream: *mut c_void,
        logits: *mut c_void,
        probs: *mut c_void,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_init_padded_small_mqa_cache(
        stream: *mut c_void,
        key: *mut c_void,
        value: *mut c_void,
    ) -> i32;

}
