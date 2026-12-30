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
        blocks: u32,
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
        blocks: u32,
    ) -> i32;

    pub(crate) fn launch_adarms_gate_cast(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        out: *mut c_void,
        codes: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;

    pub(crate) fn launch_adarms_gate_quant(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        out: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;

}

extern "C" {
    pub(crate) fn launch_adarms_cast_codes_only_reg(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        codes: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_adarms_gate_cast_norm_reg(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        norm_out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_adarms_cast_codes_reg(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        norm_out: *mut c_void,
        codes: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_adarms_gate_cast_reg(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        norm_out: *mut c_void,
        codes: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    pub(crate) fn launch_adarms_gate_cast_codes_v2(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate_style: *mut c_void,
        style: *mut c_void,
        hidden: *mut c_void,
        codes: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    /// gate + residual + RMSNorm fold (BF16 action prologue).
        pub(crate) fn launch_gate_residual_rms(
        stream: *mut c_void,
        x: *mut c_void,
        residual: *mut c_void,
        gate: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
}
