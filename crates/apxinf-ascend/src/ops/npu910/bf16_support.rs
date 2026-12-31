#[cfg(feature = "910b-bf16")]
pub(super) fn supports_910b4_1_kernels() -> bool {
    let soc = unsafe { crate::runtime::ffi::acl::aclrtGetSocName() };
    let expected: &[u8] = if cfg!(apxinf_910b1) {
        b"Ascend910B1"
    } else {
        b"Ascend910B4-1"
    };
    !soc.is_null() && unsafe { std::ffi::CStr::from_ptr(soc) }.to_bytes() == expected
}
