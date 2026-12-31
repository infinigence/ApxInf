use std::ffi::c_void;

extern "C" {
    #[cfg(apxinf_910b4_action_attention_output)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_action_attention_output(
        blocks: u32,
        stream: *mut c_void,
        activation: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_vision_out_cube)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_vision_out_cube(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_language_down)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_language_down(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        slots: *mut c_void,
        out: *mut c_void,
    ) -> i32;
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_vision_fc2(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        slots: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_language_gate_up_geglu(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        slots: *mut c_void,
        activated: *mut c_void,
        partial_maxima: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_quantize_rounded_geglu(
        blocks: u32,
        stream: *mut c_void,
        activated: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        partial_maxima: *mut c_void,
    ) -> i32;
    pub(in crate::ops::npu910) fn aclrtlaunch_pi05_vision_fc1_cube(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        output: *mut c_void,
    ) -> i32;
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    #[cfg(apxinf_910b4_action_gate_up)]
    pub(crate) fn launch_action_gate_up_bf16(
        stream: *mut c_void,
        activation: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
        tile_major: bool,
    );
    #[cfg(apxinf_910b4_action_down)]
    pub(crate) fn launch_pi05_action_down_split_k(
        stream: *mut c_void,
        activation: *mut c_void,
        weight: *mut c_void,
        partials: *mut c_void,
    );
    #[cfg(apxinf_910b4_action_down)]
    pub(crate) fn launch_pi05_action_down_merge_norm(
        stream: *mut c_void,
        partials: *mut c_void,
        residual: *mut c_void,
        gate: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    );
    pub(crate) fn launch_geglu_dynamic_quant(
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    pub(crate) fn launch_geglu_dynamic_quant_vector(
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_geglu_quant_vector)]
    pub(crate) fn launch_geglu_paired_dynamic_quant_vector(
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_language_dynamic_quant)]
    pub(crate) fn launch_language_dynamic_quant(
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
    );
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    pub(crate) fn launch_vision_gelu_quant(
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
    );
    #[cfg(apxinf_910b4_vision_gelu_quant)]
    pub(crate) fn launch_vision_gelu_quant_padded(
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
    );

}
