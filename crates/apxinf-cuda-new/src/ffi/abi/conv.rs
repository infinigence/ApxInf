use std::ffi::c_void;

use crate::ffi::abi::types::CudaStream;

unsafe extern "C" {
    pub(crate) fn apxinf_conv_im2col(
        input: *const c_void,
        columns: *mut c_void,
        channels: i64,
        height: i64,
        width: i64,
        kernel_h: i64,
        kernel_w: i64,
        stride_h: i64,
        stride_w: i64,
        pad_h: i64,
        pad_w: i64,
        out_h: i64,
        out_w: i64,
        stream: CudaStream,
    ) -> i32;

    pub(crate) fn apxinf_conv_depthwise_conv2d(
        input: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        channels: i64,
        height: i64,
        width: i64,
        kernel_h: i64,
        kernel_w: i64,
        stream: CudaStream,
    ) -> i32;
}
