//! Select the Ascend operator implementation at build time.
#[cfg(not(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4")))]
mod npu910;
#[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
mod npu950;

#[cfg(not(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4")))]
pub use npu910::*;
#[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
pub use npu950::*;

/// Check that the selected native kernels match the bound device.
pub fn validate_device(ctx: &crate::runtime::execution::AscendNewContext) -> apxinf_core::Result<()> {
    let expected = if cfg!(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4")) {
        "Ascend950"
    } else if cfg!(apxinf_910b1) {
        "Ascend910B1"
    } else if cfg!(feature = "910b-bf16") {
        "Ascend910B4-1"
    } else {
        "Ascend910B"
    };
    ctx.ensure_context();
    let chip = unsafe { crate::runtime::ffi::acl::aclrtGetSocName() };
    let name = if chip.is_null() {
        "<unknown>".into()
    } else {
        unsafe { std::ffi::CStr::from_ptr(chip) }.to_string_lossy()
    };
    if name.starts_with(expected) {
        Ok(())
    } else {
        Err(apxinf_core::Error::Other(format!(
            "Ascend kernels require {expected}, found {name}"
        )))
    }
}
