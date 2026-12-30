pub(super) fn supports_910b4_1_kernels() -> bool {
    let soc = unsafe { crate::runtime::ffi::acl::aclrtGetSocName() };
    !soc.is_null() && unsafe { std::ffi::CStr::from_ptr(soc) }.to_bytes() == b"Ascend910B4-1"
}
