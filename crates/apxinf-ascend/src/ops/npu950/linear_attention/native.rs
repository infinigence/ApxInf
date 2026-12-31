use std::ffi::{c_char, c_void};

use crate::runtime::ffi::acl::aclrtStream;
use crate::runtime::ffi::aclnn::{aclOpExecutor, aclTensor, aclnnStatus};
use apxinf_core::{Error, Result};

type Workspace = unsafe extern "C" fn(
    query: *const aclTensor,
    key: *const aclTensor,
    value: *const aclTensor,
    beta: *const aclTensor,
    initial_state: *const aclTensor,
    lengths: *const aclTensor,
    log_decay: *const aclTensor,
    scale: f32,
    output: *const aclTensor,
    final_state: *const aclTensor,
    workspace_bytes: *mut u64,
    executor: *mut *mut aclOpExecutor,
) -> aclnnStatus;
type Execute =
    unsafe extern "C" fn(*mut c_void, u64, *mut aclOpExecutor, aclrtStream) -> aclnnStatus;

pub(super) struct Operators {
    pub(super) workspace: Workspace,
    pub(super) execute: Execute,
    _library: Library,
}

impl Operators {
    pub(super) fn resolve() -> Result<Self> {
        // CANN releases that support the other 950 operators may lack this
        // pair. Resolve it at preparation so that existing models still load.
        let handle =
            unsafe { libc::dlopen(c"libopapi.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        let library = Library(std::ptr::NonNull::new(handle).ok_or(Error::UnsupportedOp(
            "CANN ChunkGatedDeltaRule requires libopapi.so",
        ))?);
        let workspace = library.symbol(c"aclnnChunkGatedDeltaRuleGetWorkspaceSize".as_ptr())?;
        let execute = library.symbol(c"aclnnChunkGatedDeltaRule".as_ptr())?;
        // The two names are the fixed CANN ABI declared above.
        Ok(unsafe {
            Self {
                workspace: std::mem::transmute::<*mut c_void, Workspace>(workspace),
                execute: std::mem::transmute::<*mut c_void, Execute>(execute),
                _library: library,
            }
        })
    }
}

struct Library(std::ptr::NonNull<c_void>);

impl Library {
    fn symbol(&self, name: *const c_char) -> Result<*mut c_void> {
        let address = unsafe { libc::dlsym(self.0.as_ptr(), name) };
        if address.is_null() {
            return Err(Error::UnsupportedOp("CANN ChunkGatedDeltaRule"));
        }
        Ok(address)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}
