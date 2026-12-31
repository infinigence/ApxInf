//! Process-owned CANN device contexts and per-runtime inference streams.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::runtime::ffi::acl::{self, aclrtContext, aclrtStream};
use crate::runtime::ffi::aclnn;

struct DeviceContext(aclrtContext);
// ACL contexts can be bound from any host thread.
unsafe impl Send for DeviceContext {}

#[derive(Default)]
struct Runtime {
    initialized: bool,
    devices: HashMap<i32, DeviceContext>,
}

// ACLNN's process-wide execution cache retains kernel handles associated
// with their device context. Keep contexts alive across model unload/reload
// and let process exit release them. Individual streams remain RAII-owned.
static RUNTIME: LazyLock<Mutex<Runtime>> = LazyLock::new(|| Mutex::new(Runtime::default()));

/// Restore the sole known device context for legacy callers with no binding.
/// Model-facing calls bind their own context explicitly.
pub fn restore_context() -> bool {
    let mut current = std::ptr::null_mut();
    if unsafe { acl::aclrtGetCurrentContext(&mut current) } == 0 && !current.is_null() {
        return true;
    }
    let runtime = RUNTIME.lock().unwrap();
    runtime.devices.len() == 1
        && runtime
            .devices
            .values()
            .next()
            .is_some_and(|context| unsafe { acl::aclrtSetCurrentContext(context.0) == 0 })
}

/// One inference stream on the process-owned context for a device.
pub struct AscendContext {
    device_id: i32,
    context: aclrtContext,
    stream: aclrtStream,
}

// ACL allows a stream and its context to be used from a bound host thread.
unsafe impl Send for AscendContext {}

impl AscendContext {
    pub fn new(device_id: usize) -> Result<Self, String> {
        let device_id = i32::try_from(device_id).map_err(|_| "Ascend device ID exceeds I32")?;
        let mut runtime = RUNTIME.lock().unwrap();
        if !runtime.initialized {
            if std::env::var_os("ASCEND_OPP_PATH").is_none() {
                std::env::set_var("ASCEND_OPP_PATH", "/usr/local/Ascend/cann-9.1.0/opp");
            }
            acl::check(unsafe { acl::aclInit(std::ptr::null()) }, "aclInit")?;
            if let Err(error) =
                aclnn::check(unsafe { aclnn::aclnnInit(std::ptr::null()) }, "aclnnInit")
            {
                unsafe { acl::aclFinalize() };
                return Err(error);
            }
            runtime.initialized = true;
        }
        let context = if let Some(context) = runtime.devices.get(&device_id) {
            context.0
        } else {
            acl::check(unsafe { acl::aclrtSetDevice(device_id) }, "aclrtSetDevice")?;
            let mut context = std::ptr::null_mut();
            acl::check(
                unsafe { acl::aclrtCreateContext(&mut context, device_id) },
                "aclrtCreateContext",
            )?;
            runtime.devices.insert(device_id, DeviceContext(context));
            context
        };
        drop(runtime);
        acl::check(
            unsafe { acl::aclrtSetCurrentContext(context) },
            "aclrtSetCurrentContext",
        )?;
        let mut stream = std::ptr::null_mut();
        acl::check(
            unsafe { acl::aclrtCreateStream(&mut stream) },
            "aclrtCreateStream",
        )?;
        Ok(Self {
            device_id,
            context,
            stream,
        })
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn raw_context(&self) -> aclrtContext {
        self.context
    }

    pub fn raw_stream(&self) -> aclrtStream {
        self.stream
    }

    pub fn bind(&self) -> Result<(), String> {
        acl::check(
            unsafe { acl::aclrtSetCurrentContext(self.context) },
            "aclrtSetCurrentContext",
        )
    }

    pub fn synchronize_stream(&self) -> Result<(), String> {
        self.bind()?;
        acl::check(
            unsafe { acl::aclrtSynchronizeStream(self.stream) },
            "aclrtSynchronizeStream",
        )
    }

    pub fn synchronize_device(&self) -> Result<(), String> {
        self.bind()?;
        acl::check(
            unsafe { acl::aclrtSynchronizeDevice() },
            "aclrtSynchronizeDevice",
        )
    }
}

impl Drop for AscendContext {
    fn drop(&mut self) {
        if self.bind().is_ok() {
            unsafe { acl::aclrtDestroyStream(self.stream) };
        }
    }
}

/// Query the number of available NPU devices. Requires ACL to be initialized.
pub fn device_count() -> Result<u32, String> {
    let mut count = 0;
    acl::check(
        unsafe { acl::aclrtGetDeviceCount(&mut count) },
        "aclrtGetDeviceCount",
    )?;
    Ok(count)
}
