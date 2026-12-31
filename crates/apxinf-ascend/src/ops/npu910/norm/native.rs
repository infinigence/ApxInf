use std::ffi::c_void;

extern "C" {
    #[cfg(apxinf_910b4_action_input_norm)]
    pub(crate) fn aclrtlaunch_pi05_action_input_norm(
        blocks: u32,
        stream: *mut c_void,
        projection: *mut c_void,
        bias: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> i32;
    #[cfg(apxinf_910b4_vision_add_layer_norm)]
    pub(crate) fn launch_vision_add_layer_norm(
        stream: *mut c_void,
        input: *mut c_void,
        residual: *mut c_void,
        bias: *mut c_void,
        weight: *mut c_void,
        norm_bias: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    );
    #[cfg(apxinf_910b4_add_rms_dynamic_quant_vector)]
    pub(crate) fn aclrtlaunch_pi05_add_rms_dynamic_quant_vector(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        residual: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        eps: f32,
    ) -> i32;
    #[cfg(not(apxinf_910b4_add_rms_dynamic_quant_vector))]
    pub(crate) fn launch_add_rms_dynamic_quant(
        stream: *mut c_void,
        input: *mut c_void,
        residual: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    #[cfg(apxinf_910b4_add_rounded_rms_norm_vector)]
    pub(crate) fn aclrtlaunch_pi05_add_rounded_rms_norm_vector(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        residual: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: u32,
        eps: f32,
    ) -> i32;
    #[cfg(not(apxinf_910b4_add_rounded_rms_norm_vector))]
    pub(crate) fn launch_add_rounded_rms_norm(
        stream: *mut c_void,
        input: *mut c_void,
        residual: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        rows: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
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
    #[cfg(apxinf_910b4_adarms_gate_vector)]
    pub(crate) fn launch_adarms_gate_vector(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        out: *mut c_void,
        eps: f32,
    ) -> i32;

}
