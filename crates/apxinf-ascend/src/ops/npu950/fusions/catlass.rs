//! Private, bounded BF16 specializations; unsupported shapes use ACLNN.
use crate::ops::npu950::rope::RopeArgs;
use crate::runtime::execution::context::AscendNewContext;
use apxinf_core::{DType, Device, Error, Result, Tensor};
use std::ffi::{c_char, c_void, CStr};

extern "C" {
    fn aclrtGetLastError(level: i32) -> i32;
    fn aclrtGetSocName() -> *const c_char;
    fn launch_pointwise(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        y: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        mode: u32,
    ) -> i32;
    fn launch_adarms(
        stream: *mut c_void,
        x: *mut c_void,
        style: *mut c_void,
        out: *mut c_void,
        rows: u32,
        cols: u32,
        eps: f32,
        blocks: u32,
    ) -> i32;
    fn launch_rope(
        stream: *mut c_void,
        x: *mut c_void,
        cos: *mut c_void,
        sin: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        rows: u32,
        qh: u32,
        kh: u32,
        dim: u32,
        rotate: u32,
        vector_core_num: u32,
    ) -> i32;
}

/// `launch_geglu` lives in the separately built Catlass kernel library.
#[cfg(apxinf_catlass_gemm)]
type ActionGegluFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

/// `launch_add_rmsnorm` lives in the separately built Catlass kernel library.
#[cfg(apxinf_catlass_gemm)]
type ActionAddRmsFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    f32,
) -> i32;

/// `launch_action_gateup_gemm` lives in the separately built Catlass kernel
/// `launch_action_gateup_gemm` lives in the separately built Catlass kernel
/// library.  Load it lazily so the benchmark binary carries no runtime
/// dependency on the build directory.
#[cfg(apxinf_catlass_gemm)]
type ActionGateupFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_gateup_launcher() -> Result<ActionGateupFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionGateupFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_gateup_gemm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionGateupFn>(
                address,
            ))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

/// `launch_vision_fc_gemm` is the SigLIP vision MLP fc1 basic Catlass GEMM
/// ([768,1152] @ [1152,4304] + bias), sharing the action gate/up kernel shape.
#[cfg(apxinf_catlass_gemm)]
type VisionFcFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn vision_fc_launcher() -> Result<VisionFcFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<VisionFcFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_vision_fc_gemm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, VisionFcFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass vision fc GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

/// SigLIP vision MLP fc1: `out = a @ b + bias` for the fixed
/// [768,1152] @ [1152,4304] projection.
#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_vision_fc(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<bool> {
    if !supported(ctx, &[a, b, bias, out])
        || a.shape().dims() != [768, 1152]
        || b.shape().dims() != [1152, 4304]
        || bias.numel() != 4304
        || out.shape().dims() != [768, 4304]
    {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match vision_fc_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a)?,
            ptr(b)?,
            ptr(bias)?,
            ptr(out)?,
            768,
            4304,
            1152,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass vision fc GEMM launch failed: {code}"
        )));
    }
    Ok(true)
}

/// `launch_action_gateup_geglu` fuses the dual gate/up GEMM with GeGLU.
#[cfg(apxinf_catlass_gemm)]
type ActionGateupGegluFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_gateup_geglu_launcher() -> Result<ActionGateupGegluFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionGateupGegluFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_gateup_geglu").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionGateupGegluFn>(
                address,
            ))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
fn action_geglu_launcher() -> Result<ActionGegluFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionGegluFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_geglu").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionGegluFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass GeGLU kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
fn action_add_rms_launcher() -> Result<ActionAddRmsFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionAddRmsFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_add_rmsnorm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionAddRmsFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass add+RMSNorm kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

pub(crate) fn validate_device() -> Result<()> {
    let name = unsafe { aclrtGetSocName() };
    if name.is_null()
        || !unsafe { CStr::from_ptr(name) }
            .to_bytes()
            .starts_with(b"Ascend910B")
    {
        return Err(Error::Other(
            "910b-fusions requires an Ascend910B device; build with ascend for other devices"
                .into(),
        ));
    }
    Ok(())
}
fn supported(ctx: &AscendNewContext, tensors: &[&Tensor]) -> bool {
    tensors
        .iter()
        .all(|t| t.dtype() == DType::BF16 && t.device() == Device::Npu(ctx.device_id()))
}
fn ptr(t: &Tensor) -> Result<*mut c_void> {
    crate::ops::npu950::gemm::device_ptr(t).map(|p| p as *mut c_void)
}
fn status(code: i32) -> Result<()> {
    // ACL_RT_THREAD_LEVEL = 0; enqueue stays asynchronous.
    let code = if code == 0 {
        unsafe { aclrtGetLastError(0) }
    } else {
        code
    };
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Other(format!("910B fusion launch failed: {code}")))
    }
}
fn rows_1024(x: &Tensor) -> Option<u32> {
    let dims = x.shape().dims();
    if dims.last() != Some(&1024) || x.numel() == 0 {
        return None;
    }
    u32::try_from(x.numel() / 1024)
        .ok()
        .filter(|r| *r <= u32::MAX / 1024)
}
pub(super) fn try_adarms(
    ctx: &AscendNewContext,
    x: &Tensor,
    style: &Tensor,
    out: &Tensor,
    eps: f32,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    // Modulation may contain a third gate segment; AdaRMS reads only the first two.
    if !supported(ctx, &[x, style, out])
        || x.shape() != out.shape()
        || !(style.numel() == 2048 || style.numel() == 3072)
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(false);
    }
    status(unsafe {
        launch_adarms(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(style)?,
            ptr(out)?,
            rows,
            1024,
            eps,
            24,
        )
    })?;
    Ok(true)
}
pub(super) fn try_gate(
    ctx: &AscendNewContext,
    x: &Tensor,
    style: &Tensor,
    residual: &Tensor,
    out: &Tensor,
) -> Result<bool> {
    let Some(rows) = rows_1024(x) else {
        return Ok(false);
    };
    if !supported(ctx, &[x, style, residual, out])
        || x.shape() != out.shape()
        || x.shape() != residual.shape()
        || style.numel() != 3072
    {
        return Ok(false);
    }
    status(unsafe {
        launch_pointwise(
            ctx.raw_stream(),
            ptr(x)?,
            ptr(style)?,
            ptr(residual)?,
            ptr(out)?,
            rows,
            1024,
            1,
        )
    })?;
    Ok(true)
}
pub(super) fn supports_rope(ctx: &AscendNewContext, a: &RopeArgs<'_>) -> bool {
    let d = a.qkv.shape().dims();
    if !supported(ctx, &[a.qkv, a.q, a.k, a.v])
        || d.len() != 2
        || d[0] == 0
        || a.head_dim != 256
        || a.q_heads == 0
        || a.kv_heads == 0
    {
        return false;
    }
    let Some(heads) = a
        .kv_heads
        .checked_mul(2)
        .and_then(|k| a.q_heads.checked_add(k))
    else {
        return false;
    };
    if heads > 16 || d[1] != heads * 256 || d[0] > u32::MAX as usize / (heads * 256) {
        return false;
    }
    let Some(kv_rows) = a.kv_output_offset.checked_add(d[0]) else {
        return false;
    };
    let Some(kv_elements) = kv_rows
        .checked_mul(a.kv_heads)
        .and_then(|n| n.checked_mul(256))
    else {
        return false;
    };
    a.q.numel() == d[0] * a.q_heads * 256
        && a.k.numel() >= kv_elements
        && a.v.numel() >= kv_elements
}
/// Caller has checked supports_rope and holds cached cos/sin buffers alive.
pub(super) fn enqueue_rope(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    cos: usize,
    sin: usize,
) -> Result<()> {
    let offset = a.kv_output_offset * a.kv_heads * 256 * 2;
    status(unsafe {
        launch_rope(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut _,
            sin as *mut _,
            ptr(a.q)?,
            (crate::ops::npu950::gemm::device_ptr(a.k)? + offset) as *mut _,
            (crate::ops::npu950::gemm::device_ptr(a.v)? + offset) as *mut _,
            a.qkv.shape().dims()[0] as u32,
            a.q_heads as u32,
            a.kv_heads as u32,
            256,
            1,
            super::device_vector_core_num(ctx.device_id())?,
        )
    })
}

/// `launch_qkv_split_rope` writes split q/k/v and applies RoPE in one kernel.
#[cfg(apxinf_catlass_gemm)]
type QkvSplitRopeFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn qkv_split_rope_launcher() -> Result<QkvSplitRopeFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<QkvSplitRopeFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_qkv_split_rope").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, QkvSplitRopeFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass QKV split+RoPE kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_qkv_rope(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    cos: usize,
    sin: usize,
    offsets: usize,
) -> Result<bool> {
    let d = a.qkv.shape().dims();
    if !supported(ctx, &[a.qkv, a.q, a.k, a.v])
        || d.len() != 2
        || d[0] == 0
        // The fused kernel is launch-bound for the 50-row action shape.
        // For the 951-row language shape the vendor SplitV+RoPE pair is
        // several times faster than this per-row serial kernel.
        || d[0] > 64
        || a.head_dim == 0
        || a.head_dim > 256
        || a.q_heads == 0
        || a.kv_heads == 0
    {
        return Ok(false);
    }
    let Some(heads) = a
        .kv_heads
        .checked_mul(2)
        .and_then(|k| a.q_heads.checked_add(k))
    else {
        return Ok(false);
    };
    let Some(width) = heads.checked_mul(a.head_dim) else {
        return Ok(false);
    };
    if width > 4096 || d[1] != width || d[0] > u32::MAX as usize / width {
        return Ok(false);
    }
    let Some(kv_rows) = a.kv_output_offset.checked_add(d[0]) else {
        return Ok(false);
    };
    let Some(kv_elements) = kv_rows
        .checked_mul(a.kv_heads)
        .and_then(|n| n.checked_mul(a.head_dim))
    else {
        return Ok(false);
    };
    if a.q.numel() != d[0] * a.q_heads * a.head_dim
        || a.k.numel() < kv_elements
        || a.v.numel() < kv_elements
    {
        return Ok(false);
    }
    let offset = a.kv_output_offset * a.kv_heads * a.head_dim * 2;
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match qkv_split_rope_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut c_void,
            sin as *mut c_void,
            offsets as *mut c_void,
            ptr(a.q)?,
            (crate::ops::npu950::gemm::device_ptr(a.k)? + offset) as *mut c_void,
            (crate::ops::npu950::gemm::device_ptr(a.v)? + offset) as *mut c_void,
            d[0] as u32,
            a.q_heads as u32,
            a.kv_heads as u32,
            a.head_dim as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass QKV split+RoPE launch failed: {code}"
        )));
    }
    Ok(true)
}

/// `launch_action_qkv_mx_split_rope` fuses the action MX W4A4 QKV GEMM
/// (F32 bias), SplitQKV, RoPE and the Q pre-scale into one mixed kernel.
#[cfg(apxinf_catlass_gemm)]
type ActionQkvMxSplitRopeFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_action_qkv_mx_split_rope(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    k_ptr: usize,
    v_ptr: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows != 50
        || k != 1024
        || n != 2560
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(bias, DType::F32)
        || !on_dev(q, DType::BF16)
        || cos == 0
        || sin == 0
        || k_ptr == 0
        || v_ptr == 0
    {
        return Ok(false);
    }
    if a_codes.shape().dims() != [2 * rows, k / 2]
        || a_scales.shape().dims() != [2 * rows, k / 32]
        || b_codes.shape().dims() != [n, k / 2]
        || b_scales.shape().dims() != [n, k / 32]
        || bias.numel() != n
        || q.shape().dims() != [rows, 8, 256]
    {
        return Ok(false);
    }
    let launch: ActionQkvMxSplitRopeFn =
        match catlass_simple_launcher("launch_action_qkv_mx_split_rope") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(bias)?,
            cos as *mut c_void,
            sin as *mut c_void,
            ptr(q)?,
            k_ptr as *mut c_void,
            v_ptr as *mut c_void,
            rows as u32,
            n as u32,
            k as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action QKV MX split+RoPE launch failed: {code}"
        )));
    }
    Ok(true)
}

/// `launch_euler_update` fuses out = state + dt * velocity into one kernel.
#[cfg(apxinf_catlass_gemm)]
type EulerUpdateFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    f32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn euler_update_launcher() -> Result<EulerUpdateFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<EulerUpdateFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_euler_update").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, EulerUpdateFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass Euler update kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

/// Fused `out = state + dt * velocity` for contiguous BF16 tensors whose
/// element count is a multiple of the kernel tile.
#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_euler_update(
    ctx: &AscendNewContext,
    state: &Tensor,
    velocity: &Tensor,
    out: &Tensor,
    dt: f32,
) -> Result<bool> {
    const TILE: usize = 160;
    if !supported(ctx, &[state, velocity, out])
        || state.shape() != velocity.shape()
        || state.shape() != out.shape()
    {
        return Ok(false);
    }
    let n = state.numel();
    if n == 0 || n % TILE != 0 || n > u32::MAX as usize {
        return Ok(false);
    }
    let chunks = n / TILE;
    let blocks = chunks.clamp(1, 40) as u32;
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match euler_update_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(state)?,
            ptr(velocity)?,
            ptr(out)?,
            n as u32,
            dt,
            blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass Euler update launch failed: {code}"
        )));
    }
    Ok(true)
}

#[cfg(apxinf_catlass_gemm)]
pub(super) fn try_geglu(
    ctx: &AscendNewContext,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let dims = input.shape().dims();
    if !supported(ctx, &[input, output])
        || dims.len() != 2
        || !matches!(dims[1], 8192 | 32768)
        || dims[0] == 0
        || dims[0] > 4096
        || output.shape().dims() != [dims[0], dims[1] / 2]
        || input.numel() > u32::MAX as usize
    {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_geglu_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    status(unsafe {
        launch(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(output)?,
            dims[0] as u32,
            (dims[1] / 2) as u32,
            40,
        )
    })?;
    Ok(true)
}

/// BF16 in-place residual add + RMS norm for the fixed [50,1024] action
/// expert shape.  Replaces aclnnInplaceAddRmsNorm (~5.9 us/call).
#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_add_rms(
    ctx: &AscendNewContext,
    x1: &Tensor,
    x2: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<bool> {
    let dims = x1.shape().dims();
    if !supported(ctx, &[x1, x2, weight])
        || dims != [50, 1024]
        || x2.shape().dims() != dims
        || weight.numel() != 1024
    {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_add_rms_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(x1)?,
            ptr(x2)?,
            ptr(weight)?,
            50,
            1024,
            eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action add+RMSNorm launch failed: {code}"
        )));
    }
    Ok(true)
}

/// BF16 action-expert gate/up: `out = a @ b + bias` for the fixed
/// [50,1024] @ [1024,8192] projection.  Catlass is ~21% faster than the
/// vendor fused matmul on this shape (round-0024 probe).
#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_gateup(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<bool> {
    if !supported(ctx, &[a, b, bias, out])
        || a.shape().dims() != [50, 1024]
        || b.shape().dims() != [1024, 8192]
        || out.shape().dims() != [50, 8192]
        || bias.numel() != 8192
    {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_gateup_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a)?,
            ptr(b)?,
            ptr(bias)?,
            ptr(out)?,
            50,
            8192,
            1024,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action gate/up GEMM launch failed: {code}"
        )));
    }
    Ok(true)
}

/// `launch_action_qkv_gemm` is the 64x64-task Catlass basic GEMM specialization
/// for the action QKV projection ([50,1024] @ [1024,2560]).
#[cfg(apxinf_catlass_gemm)]
type ActionQkvFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_qkv_launcher() -> Result<ActionQkvFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionQkvFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_qkv_gemm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionQkvFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass action QKV GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

/// BF16 action-expert QKV projection: `out = a @ b` for the fixed
/// [50,1024] @ [1024,2560] shape.  No bias (Gemma QKV has none).
#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_qkv(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<bool> {
    let tensors: Vec<&Tensor> = bias.map_or_else(|| vec![a, b, out], |w| vec![a, b, w, out]);
    if !supported(ctx, &tensors)
        || a.shape().dims() != [50, 1024]
        || b.shape().dims() != [1024, 2560]
        || out.shape().dims() != [50, 2560]
        || bias.is_some_and(|w| w.numel() != 2560)
    {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_qkv_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let bias_ptr = match bias {
        Some(w) => ptr(w)?,
        None => std::ptr::null_mut(),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a)?,
            ptr(b)?,
            bias_ptr,
            ptr(out)?,
            50,
            2560,
            1024,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action QKV GEMM launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fused PI0.5 action gate/up GEMM + GeGLU: `out = gate * gelu(up)` for the
/// fixed [50,1024] @ [1024,8192] projection, without the [50,8192]
/// intermediate or the separate GeGLU launch.
#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_gateup_geglu(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<bool> {
    if !supported(ctx, &[a, b, bias, out])
        || a.shape().dims() != [50, 1024]
        || b.shape().dims() != [1024, 8192]
        || bias.numel() != 8192
        || out.shape().dims() != [50, 4096]
    {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_gateup_geglu_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a)?,
            ptr(b)?,
            ptr(bias)?,
            ptr(out)?,
            50,
            4096,
            1024,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action gate/up+GeGLU launch failed: {code}"
        )));
    }
    Ok(true)
}

/// BF16 split-K action-expert down GEMM with fused multiply gate.
/// The fixed PI0.5 action projection is [50,4096] @ [4096,1024] * gate.
/// qkv/output stay on the vendor fused-matmul path: round-0026 measured them
/// faster there, while split-K only wins for the down shape.
#[cfg(apxinf_catlass_gemm)]
type ActionSplitkFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_splitk_launcher() -> Result<ActionSplitkFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionSplitkFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_splitk_gemm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionSplitkFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass split-K GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_splitk(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    out: &Tensor,
) -> Result<bool> {
    let ad = a.shape().dims();
    let bd = b.shape().dims();
    let od = out.shape().dims();
    if !supported(ctx, &[a, b, out]) || ad.len() != 2 || bd.len() != 2 || od.len() != 2 {
        return Ok(false);
    }
    let (m, k, n) = (ad[0], ad[1], bd[1]);
    if m != 50 || od != [50, n] || bd[0] != k {
        return Ok(false);
    }
    let supported_shape = matches!((k, n), (4096, 1024));
    if !supported_shape {
        return Ok(false);
    }
    if let Some(bias) = bias {
        if bias.numel() != n {
            return Ok(false);
        }
    }
    let gate_n = match gate {
        Some(gate) => {
            let gd = gate.shape().dims();
            if gd == od {
                0u32
            } else if gd == [1, n] || gd == [n] {
                n as u32
            } else {
                return Ok(false);
            }
        }
        None => 0u32,
    };
    if bias.is_some() && gate.is_some() {
        return Ok(false);
    }
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_splitk_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let bias_ptr = match bias {
        Some(bias) => ptr(bias)?,
        None => std::ptr::null_mut(),
    };
    let gate_ptr = match gate {
        Some(gate) => ptr(gate)?,
        None => std::ptr::null_mut(),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a)?,
            ptr(b)?,
            bias_ptr,
            gate_ptr,
            ptr(out)?,
            m as u32,
            n as u32,
            k as u32,
            gate_n,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action split-K GEMM launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Split-K down GEMM with the residual add + RMSNorm folded into the reduce
/// epilogue.  `residual` is updated in place with the BF16 residual sum and
/// `out` receives the normalised BF16 rows.  Falls back via `Ok(false)`.
#[cfg(apxinf_catlass_gemm)]
type ActionSplitkNormFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    f32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_splitk_norm_launcher() -> Result<ActionSplitkNormFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;

    static LAUNCHER: OnceLock<Option<ActionSplitkNormFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_splitk_norm_gemm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionSplitkNormFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass split-K norm GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_splitk_norm(
    ctx: &AscendNewContext,
    a: &Tensor,
    b: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    out: &Tensor,
    eps: f32,
) -> Result<bool> {
    let ad = a.shape().dims();
    let bd = b.shape().dims();
    let od = out.shape().dims();
    if !supported(ctx, &[a, b, gate, residual, norm_weight, out])
        || !((ad == [50, 4096] && bd == [4096, 1024])
            || (ad == [50, 2048] && bd == [2048, 1024]))
        || od != [50, 1024]
        || residual.shape().dims() != [50, 1024]
        || norm_weight.numel() != 1024
    {
        return Ok(false);
    }
    let gate_n = {
        let gd = gate.shape().dims();
        if gd == od {
            0u32
        } else if gd == [1, 1024] || gd == [1024] {
            1024u32
        } else {
            return Ok(false);
        }
    };
    // Catlass kernel library unavailable on this host (toolkit/runtime
    // drift can make the .so unloadable): degrade to the aclnn path
    // instead of failing inference.
    let launch = match action_splitk_norm_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a)?,
            ptr(b)?,
            ptr(gate)?,
            ptr(residual)?,
            ptr(norm_weight)?,
            ptr(out)?,
            50,
            1024,
            ad[1] as u32,
            gate_n,
            eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action split-K norm GEMM launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Fused MXFP4 W4A4 gate/up GEMM + GeGLU + activation MX quant. Operates on
/// already-quantized activation codes/scales (produced by the fused upstream
/// norm/GeGLU chain) and writes down-projection activation codes/scales.
#[cfg(apxinf_catlass_gemm)]
type MxGeGluQuantFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn mx_geglu_quant_launcher() -> Result<MxGeGluQuantFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<MxGeGluQuantFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_mx_geglu_quant").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, MxGeGluQuantFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass MX GeGLU kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_mx_geglu_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    let cols = n / 2;
    if rows == 0
        || k == 0
        || k % 64 != 0
        || n == 0
        || n % 2 != 0
        || cols == 0
        || cols % 128 != 0
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(out_codes, DType::E2M1Pair)
        || !on_dev(out_scales, DType::E8M0)
    {
        return Ok(false);
    }
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    let ocd = out_codes.shape().dims();
    let osd = out_scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || ocd.len() != 2
        || ocd[0] < rows
        || ocd[1] != cols / 2
        || osd != [ocd[0], cols / 32]
    {
        return Ok(false);
    }
    if rows <= 128 && bias.is_none() {
        return Ok(false);
    }
    if let Some(b) = bias {
        if b.dtype() != DType::F32 || b.device() != dev || b.numel() != n {
            return Ok(false);
        }
    }
    let launch = match mx_geglu_quant_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let bias_ptr = match bias {
        Some(b) => ptr(b)?,
        None => std::ptr::null_mut(),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(out_codes)?,
            ptr(out_scales)?,
            bias_ptr,
            rows as u32,
            n as u32,
            k as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass MX GeGLU+quant launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Plain MXFP4 W4A4 GEMM (CatLASS) writing a BF16 [rows, n] result, with
/// optional F32 [n] bias. Returns Ok(false) when unavailable/unsupported so
/// callers keep the aclnnQuantMatmulV5 fallback.
#[cfg(apxinf_catlass_gemm)]
type MxGemmPlainFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn mx_gemm_plain_launcher() -> Result<MxGemmPlainFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<MxGemmPlainFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_mx_gemm_plain").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, MxGemmPlainFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass MX plain GEMM kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_mx_gemm_plain(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows == 0
        || k == 0
        || k % 64 != 0
        || n == 0
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(out, DType::BF16)
    {
        return Ok(false);
    }
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || out.shape().dims() != [rows, n]
    {
        return Ok(false);
    }
    if let Some(b) = bias {
        if b.dtype() != DType::F32 || b.device() != dev || b.numel() != n {
            return Ok(false);
        }
    }
    let launch = match mx_gemm_plain_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let bias_ptr = match bias {
        Some(b) => ptr(b)?,
        None => std::ptr::null_mut(),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(out)?,
            bias_ptr,
            rows as u32,
            n as u32,
            k as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass MX plain GEMM launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Fused BF16 action-attention PV GEMM + MXFP4 quant (CatLASS kernel).
#[cfg(apxinf_catlass_gemm)]
type ActionAttnPvQuantFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_attn_pv_quant_launcher() -> Result<ActionAttnPvQuantFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<ActionAttnPvQuantFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_attn_pv_quant").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionAttnPvQuantFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass PV quant kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_attn_pv_quant(
    ctx: &AscendNewContext,
    probs: &Tensor,
    v: &Tensor,
    attn_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor| t.device() == dev;
    if !on_dev(probs)
        || !on_dev(v)
        || !on_dev(attn_out)
        || !on_dev(codes)
        || !on_dev(scales)
        || probs.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || attn_out.dtype() != DType::BF16
        || probs.shape().dims() != [400, 1001]
        || v.numel() != 1001 * 256
        || attn_out.numel() != 400 * 256
        || codes.numel() < 51200
        || scales.numel() < 3200
    {
        return Ok(false);
    }
    let launch = match action_attn_pv_quant_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(probs)?,
            ptr(v)?,
            ptr(attn_out)?,
            ptr(codes)?,
            ptr(scales)?,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action PV quant launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Fully fused BF16 action MQA chain: QK + softmax + PV + MX quant.
#[cfg(apxinf_catlass_gemm)]
type ActionAttnFusedFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_action_attn_fused(
    ctx: &AscendNewContext,
    q_ptr: usize,
    k_ptr: usize,
    probs: &Tensor,
    v: &Tensor,
    attn_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    partial: &Tensor,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor| t.device() == dev;
    if !on_dev(probs)
        || !on_dev(v)
        || !on_dev(attn_out)
        || !on_dev(codes)
        || !on_dev(scales)
        || probs.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || attn_out.dtype() != DType::BF16
        || probs.shape().dims() != [400, 1001]
        || v.numel() != 1001 * 256
        || attn_out.numel() != 400 * 256
        || codes.numel() < 51200
        || scales.numel() < 3200
        || !on_dev(partial)
        || partial.dtype() != DType::F32
        || partial.numel() != 4 * 400 * 256
    {
        return Ok(false);
    }
    let launch: ActionAttnFusedFn =
        match catlass_simple_launcher("launch_action_attn_fused") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            q_ptr as *mut c_void,
            k_ptr as *mut c_void,
            ptr(probs)?,
            ptr(v)?,
            std::ptr::null_mut(), // fused quant path discards attn_out
            ptr(codes)?,
            ptr(scales)?,
            ptr(partial)?,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action fused attention launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Fused MXFP4 action GEMM + gate-add-RMSNorm + activation MX quant.
#[cfg(apxinf_catlass_gemm)]
type MxGemmGateNormQuantFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    f32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn mx_gemm_gate_norm_quant_launcher() -> Result<MxGemmGateNormQuantFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<MxGemmGateNormQuantFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_mx_gemm_gate_norm_quant").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, MxGemmGateNormQuantFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass MX gate-norm kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_mx_gemm_gate_norm_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows == 0
        || k == 0
        || k % 64 != 0
        || n != 1024
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(proj, DType::BF16)
        || !on_dev(gate, DType::BF16)
        || !on_dev(residual, DType::BF16)
        || !on_dev(gamma, DType::BF16)
        || !on_dev(hidden_out, DType::BF16)
        || !on_dev(codes, DType::E2M1Pair)
        || !on_dev(scales, DType::E8M0)
    {
        return Ok(false);
    }
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    let ocd = codes.shape().dims();
    let osd = scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || proj.numel() != rows * n
        || gate.numel() != rows * n
        || residual.numel() != rows * n
        || gamma.numel() != n
        || hidden_out.numel() != rows * n
        || ocd.len() != 2
        || ocd[0] < rows
        || ocd[1] != n / 2
        || osd != [ocd[0], n / 32]
    {
        return Ok(false);
    }
    let launch = match mx_gemm_gate_norm_quant_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(proj)?,
            ptr(gate)?,
            ptr(residual)?,
            ptr(gamma)?,
            ptr(hidden_out)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            n as u32,
            k as u32,
            eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass MX gate-norm quant launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fused MXFP4 action GEMM + gate-add-RMSNorm + activation MX quant.
#[cfg(apxinf_catlass_gemm)]
type MxGemmGateNormQuantNormFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    f32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn mx_gemm_gate_norm_quant_norm_launcher() -> Result<MxGemmGateNormQuantNormFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<MxGemmGateNormQuantNormFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_mx_gemm_gate_norm_quant_norm").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, MxGemmGateNormQuantNormFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass MX gate-norm kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_mx_gemm_gate_norm_quant_norm(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    norm_out: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows == 0
        || k == 0
        || k % 64 != 0
        || n != 1024
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(proj, DType::BF16)
        || !on_dev(gate, DType::BF16)
        || !on_dev(residual, DType::BF16)
        || !on_dev(gamma, DType::BF16)
        || !on_dev(hidden_out, DType::BF16)
        || !on_dev(codes, DType::E2M1Pair)
        || !on_dev(scales, DType::E8M0)
        || !on_dev(norm_out, DType::BF16)
    {
        return Ok(false);
    }
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    let ocd = codes.shape().dims();
    let osd = scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || proj.numel() != rows * n
        || gate.numel() != rows * n
        || residual.numel() != rows * n
        || gamma.numel() != n
        || hidden_out.numel() != rows * n
        || ocd.len() != 2
        || ocd[0] < rows
        || ocd[1] != n / 2
        || osd != [ocd[0], n / 32]
        || norm_out.numel() != rows * n
    {
        return Ok(false);
    }
    let launch = match mx_gemm_gate_norm_quant_norm_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(proj)?,
            ptr(gate)?,
            ptr(residual)?,
            ptr(gamma)?,
            ptr(hidden_out)?,
            ptr(codes)?,
            ptr(scales)?,
            ptr(norm_out)?,
            rows as u32,
            n as u32,
            k as u32,
            eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass MX gate-norm quant norm launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Fused MXFP4 language GEMM + residual-add-RMSNorm + activation MX quant.
#[cfg(apxinf_catlass_gemm)]
type MxGemmAddRmsNormQuantFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    f32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn mx_gemm_add_rmsnorm_quant_launcher() -> Result<MxGemmAddRmsNormQuantFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<MxGemmAddRmsNormQuantFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_mx_gemm_add_rmsnorm_quant").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, MxGemmAddRmsNormQuantFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass MX add-norm kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_mx_gemm_add_rmsnorm_quant(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    eps: f32,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows == 0
        || (k != 2048 && k < 8192)
        || n != 2048
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(residual, DType::BF16)
        || !on_dev(gamma, DType::BF16)
        || !on_dev(hidden_out, DType::BF16)
        || !on_dev(codes, DType::E2M1Pair)
        || !on_dev(scales, DType::E8M0)
    {
        return Ok(false);
    }
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    let ocd = codes.shape().dims();
    let osd = scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || residual.numel() != rows * n
        || gamma.numel() != n
        || hidden_out.numel() != rows * n
        || ocd.len() != 2
        || ocd[0] < rows
        || ocd[1] != n / 2
        || osd != [ocd[0], n / 32]
    {
        return Ok(false);
    }
    let launch = match mx_gemm_add_rmsnorm_quant_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(residual)?,
            ptr(gamma)?,
            ptr(hidden_out)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            n as u32,
            k as u32,
            eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass MX add-norm quant launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Fused MXFP4 action gate_up GEMM + GeGLU + activation MX quant.
#[cfg(apxinf_catlass_gemm)]
type ActionGateupGeGluMxFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_gateup_geglu_mx_launcher() -> Result<ActionGateupGeGluMxFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<ActionGateupGeGluMxFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_gateup_geglu_quant").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionGateupGeGluMxFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass action gate_up GeGLU kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_action_gateup_geglu_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    scratch: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows == 0
        || rows > 56
        || k != 1024
        || n != 8192
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(bias, DType::F32)
        || !on_dev(scratch, DType::BF16)
        || !on_dev(out_codes, DType::E2M1Pair)
        || !on_dev(out_scales, DType::E8M0)
    {
        return Ok(false);
    }
    let cols = n / 2;
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    let ocd = out_codes.shape().dims();
    let osd = out_scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || bias.numel() != n
        || scratch.numel() != rows * n
        || ocd.len() != 2
        || ocd[0] < rows
        || ocd[1] != cols / 2
        || osd != [ocd[0], cols / 32]
    {
        return Ok(false);
    }
    let launch = match action_gateup_geglu_mx_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(bias)?,
            ptr(scratch)?,
            ptr(out_codes)?,
            ptr(out_scales)?,
            rows as u32,
            n as u32,
            k as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action gate_up GeGLU MX launch failed: {code}"
        )));
    }
    Ok(true)
}


/// Native row-wise BF16 -> MXFP4 activation quant (direct-ASC CatLASS lib).
#[cfg(apxinf_catlass_gemm)]
type DynamicMxQuantFastFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, u32, u32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn dynamic_mx_quant_fast_launcher() -> Result<DynamicMxQuantFastFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<DynamicMxQuantFastFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() { return None; }
        let symbol = CString::new("launch_dynamic_mx_quant_fast").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() { None }
        else { Some(std::mem::transmute::<*mut c_void, DynamicMxQuantFastFn>(address)) }
    });
    launcher.ok_or_else(|| Error::Other(format!(
        "cannot load Catlass dynamic Mx quant kernel library {}",
        env!("APXINF_CATLASS_GEMM_SO")
    )))
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_dynamic_mx_quant_fast(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
) -> Result<bool> {
    let launch = match dynamic_mx_quant_fast_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let blocks = if rows <= 64 {
        rows.div_ceil(4).clamp(1, 56)
    } else {
        rows.min(56).max(1)
    } as u32;
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(input)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            cols as u32,
            blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass dynamic Mx quant launch failed: {code}"
        )));
    }
    Ok(true)
}






/// Fused Vision MXFP4 QKV GEMM + BF16 bias + SplitV (direct-ASC CatLASS).
#[cfg(apxinf_catlass_gemm)]
type VisionQkvSplitMxFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, u32, u32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_vision_qkv_split_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    weights_codes: &Tensor,
    weights_scales: &Tensor,
    bias: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: usize,
    kdim: usize,
    n: usize,
) -> Result<bool> {
    let launch: VisionQkvSplitMxFn =
        match catlass_simple_launcher("launch_vision_qkv_split_mx") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?, ptr(a_scales)?, ptr(weights_codes)?, ptr(weights_scales)?,
            ptr(bias)?, ptr(q)?, ptr(k)?, ptr(v)?,
            rows as u32, n as u32, kdim as u32, 1152, 1152,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass vision QKV split MX launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Direct-ASC first-layer action RMSNorm + MXFP4 quant.
#[cfg(apxinf_catlass_gemm)]
type DitRmsnormMxQuantFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, f32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_dit_rmsnorm_mx_quant(
    ctx: &AscendNewContext,
    input: &Tensor,
    gamma: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    let launch: DitRmsnormMxQuantFn =
        match catlass_simple_launcher("launch_dit_rmsnorm_mx_quant") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let code = unsafe {
        launch(
            ctx.raw_stream(), ptr(input)?, ptr(gamma)?, ptr(codes)?, ptr(scales)?,
            rows as u32, cols as u32, eps,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!("Catlass RMSNorm MX quant launch failed: {code}")));
    }
    Ok(true)
}

/// Direct-ASC Vision fused residual-add + LayerNorm + MX quant.
#[cfg(apxinf_catlass_gemm)]
type LayernormMxQuantCatFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, f32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_layernorm_mx_quant_cat(
    ctx: &AscendNewContext,
    x1: &Tensor,
    x2: Option<&Tensor>,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    hidden_out: Option<&Tensor>,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    let launch: LayernormMxQuantCatFn =
        match catlass_simple_launcher("launch_layernorm_mx_quant_cat") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let x2p = match x2 { Some(t) => ptr(t)?, None => std::ptr::null_mut() };
    let biasp = match pbias { Some(t) => ptr(t)?, None => std::ptr::null_mut() };
    let houtp = match hidden_out { Some(t) => ptr(t)?, None => std::ptr::null_mut() };
    let blocks = rows.div_ceil(7).clamp(1, 56) as u32;
    let code = unsafe {
        launch(
            ctx.raw_stream(), ptr(x1)?, x2p, biasp, ptr(gamma)?, ptr(beta)?,
            houtp, ptr(codes)?, ptr(scales)?, rows as u32, cols as u32, eps, blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass layernorm MX quant launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fused Vision MXFP4 GEMM + residual-add + LayerNorm + MX quant.
#[cfg(apxinf_catlass_gemm)]
type VisionGemmLnFn = unsafe extern "C" fn(
    *mut c_void, i32,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, u32, f32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_vision_gemm_layernorm_mx_quant(
    ctx: &AscendNewContext,
    variant: i32,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    proj_hidden: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
) -> Result<bool> {
    let launch: VisionGemmLnFn =
        match catlass_simple_launcher("launch_vit_gemm_layernorm_mx_quant") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    if rows == 0 || rows > 768 || rows % 2 != 0 || k == 0 || k % 64 != 0
        || a_codes.dtype() != DType::E2M1Pair
        || a_scales.dtype() != DType::E8M0
        || b_codes.dtype() != DType::E2M1Pair
        || b_scales.dtype() != DType::E8M0
        || residual.dtype() != DType::BF16
        || gamma.dtype() != DType::BF16
        || beta.dtype() != DType::BF16
        || proj_hidden.dtype() != DType::BF16
        || codes.dtype() != DType::E2M1Pair
        || scales.dtype() != DType::E8M0
        || residual.shape().dims() != [rows, 1152]
        || proj_hidden.shape().dims() != [rows, 1152]
        || gamma.numel() != 1152
        || beta.numel() != 1152
        || codes.size_in_bytes() < rows * 1152 / 2
        || scales.size_in_bytes() < rows * 1152 / 32
    {
        return Ok(false);
    }
    let biasp = match bias {
        Some(t) => {
            if t.dtype() != DType::F32 || t.numel() != 1152 { return Ok(false); }
            ptr(t)?
        }
        None => std::ptr::null_mut(),
    };
    let pbiasp = match pbias {
        Some(t) => {
            if t.dtype() != DType::BF16 || t.numel() != 1152 { return Ok(false); }
            ptr(t)?
        }
        None => std::ptr::null_mut(),
    };
    let code = unsafe {
        launch(ctx.raw_stream(), variant,
            ptr(a_codes)?, ptr(a_scales)?, ptr(b_codes)?, ptr(b_scales)?,
            biasp, ptr(residual)?, pbiasp, ptr(gamma)?, ptr(beta)?,
            ptr(proj_hidden)?, ptr(codes)?, ptr(scales)?,
            rows as u32, 1152u32, k as u32, 1e-6f32)
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass vision fused GEMM+LayerNorm launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fused language-prefix MXFP4 QKV GEMM + split + RoPE.
#[cfg(apxinf_catlass_gemm)]
type LanguageQkvMxRopeFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_language_qkv_mx_split_rope(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    cos: usize,
    sin: usize,
    q: &Tensor,
    k_ptr: usize,
    v_ptr: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    let launch: LanguageQkvMxRopeFn =
        match catlass_simple_launcher("launch_language_qkv_mx_split_rope") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    if rows < 128 || k != 2048 || n != 2560
        || a_codes.dtype() != DType::E2M1Pair
        || a_scales.dtype() != DType::E8M0
        || b_codes.dtype() != DType::E2M1Pair
        || b_scales.dtype() != DType::E8M0
        || q.shape().dims() != [rows, 8, 256]
        || cos == 0 || sin == 0 || k_ptr == 0 || v_ptr == 0
    {
        return Ok(false);
    }
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?, ptr(a_scales)?, ptr(b_codes)?, ptr(b_scales)?,
            cos as *mut c_void, sin as *mut c_void,
            ptr(q)?, k_ptr as *mut c_void, v_ptr as *mut c_void,
            rows as u32, n as u32, k as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass language QKV MX split+RoPE launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Direct-ASC copies of the GeGLU and vision-GELU MX-quant kernels.
#[cfg(apxinf_catlass_gemm)]
type GegluMxQuantCatFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, u32, u32, u32,
) -> i32;
/// Fused vision MXFP4 fc1 GEMM + bias + GELU + pad + MX quant.
#[cfg(apxinf_catlass_gemm)]
type VitFc1GemmGeluMxFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ops::npu950) fn try_vit_fc1_gemm_gelu_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<bool> {
    let launch: VitFc1GemmGeluMxFn =
        match catlass_simple_launcher("launch_vit_fc1_gemm_gelu_mx") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let dev = Device::Npu(ctx.device_id());
    let on_dev = |t: &Tensor, dt: DType| t.dtype() == dt && t.device() == dev;
    if rows == 0
        || rows > 768
        || rows % 256 != 0
        || k == 0
        || k % 64 != 0
        || n != 4304
        || !on_dev(a_codes, DType::E2M1Pair)
        || !on_dev(a_scales, DType::E8M0)
        || !on_dev(b_codes, DType::E2M1Pair)
        || !on_dev(b_scales, DType::E8M0)
        || !on_dev(bias, DType::F32)
        || !on_dev(codes, DType::E2M1Pair)
        || !on_dev(scales, DType::E8M0)
    {
        return Ok(false);
    }
    let acd = a_codes.shape().dims();
    let asd = a_scales.shape().dims();
    let bcd = b_codes.shape().dims();
    let bsd = b_scales.shape().dims();
    if acd.len() != 2
        || acd[0] < rows
        || acd[1] != k / 2
        || asd != [acd[0], k / 32]
        || bcd != [n, k / 2]
        || bsd != [n, k / 32]
        || bias.numel() != n
        || codes.size_in_bytes() < rows * 4352 / 2
        || scales.size_in_bytes() < rows * 4352 / 32
    {
        return Ok(false);
    }
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a_codes)?,
            ptr(a_scales)?,
            ptr(b_codes)?,
            ptr(b_scales)?,
            ptr(bias)?,
            ptr(codes)?,
            ptr(scales)?,
            rows as u32,
            n as u32,
            k as u32,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass vit fc1 fused GEMM+GELU launch failed: {code}"
        )));
    }
    Ok(true)
}

#[cfg(apxinf_catlass_gemm)]
type VitGeluMxQuantCatFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, u32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn catlass_simple_launcher<T: Copy>(symbol: &str) -> Result<T> {
    use std::ffi::CString;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO"))
            .map_err(|_| Error::Other("invalid catlass library path".into()))?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return Err(Error::Other("cannot load catlass library".into()));
        }
        let sym = CString::new(symbol)
            .map_err(|_| Error::Other("invalid catlass symbol".into()))?;
        let address = dlsym(handle, sym.as_ptr());
        if address.is_null() {
            return Err(Error::Other(format!("missing catlass symbol {symbol}")));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&address))
    }
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_geglu_mx_quant_cat(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    blocks: u32,
) -> Result<bool> {
    let launch: GegluMxQuantCatFn = match catlass_simple_launcher("launch_geglu_mx_quant_cat") {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe {
        launch(ctx.raw_stream(), ptr(input)?, ptr(codes)?, ptr(scales)?,
               rows as u32, cols as u32, blocks)
    };
    if code != 0 {
        return Err(Error::Other(format!("Catlass MX GeGLU quant launch failed: {code}")));
    }
    Ok(true)
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_vit_gelu_pad_mx_quant_cat(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    blocks: u32,
) -> Result<bool> {
    let launch: VitGeluMxQuantCatFn =
        match catlass_simple_launcher("launch_vit_gelu_pad_mx_quant_cat") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let code = unsafe {
        launch(ctx.raw_stream(), ptr(input)?, ptr(codes)?, ptr(scales)?,
               rows as u32, blocks)
    };
    if code != 0 {
        return Err(Error::Other(format!("Catlass vit GELU quant launch failed: {code}")));
    }
    Ok(true)
}

#[cfg(apxinf_catlass_gemm)]
type ActionQkSoftmaxFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_qk_softmax(
    ctx: &AscendNewContext,
    q_ptr: usize,
    k_ptr: usize,
    out: &Tensor,
) -> Result<bool> {
    let launch: ActionQkSoftmaxFn =
        match catlass_simple_launcher("launch_action_qk_softmax") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            q_ptr as *mut c_void,
            k_ptr as *mut c_void,
            ptr(out)?,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass action QK softmax launch failed: {code}"
        )));
    }
    Ok(true)
}

#[cfg(apxinf_catlass_gemm)]
type LanguageQkvRopeFn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, u32, u32, u32, u32, u32, u32,
) -> i32;

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_language_qkv_rope(
    ctx: &AscendNewContext,
    a: &RopeArgs<'_>,
    cos: usize,
    sin: usize,
) -> Result<bool> {
    let d = a.qkv.shape().dims();
    if !supported(ctx, &[a.qkv, a.q, a.k, a.v])
        || d.len() != 2
        || d[0] <= 64
        || d[0] > u32::MAX as usize / (16 * 256)
        || a.head_dim != 256
        || a.q_heads == 0
        || a.kv_heads == 0
        || a.q_heads + 2 * a.kv_heads > 16
        || d[1] != (a.q_heads + 2 * a.kv_heads) * a.head_dim
    {
        return Ok(false);
    }
    let launch: LanguageQkvRopeFn =
        match catlass_simple_launcher("launch_language_qkv_split_rope") {
            Ok(f) => f,
            Err(_) => return Ok(false),
        };
    let offset = a.kv_output_offset * a.kv_heads * a.head_dim * 2;
    let blocks = super::device_vector_core_num(ctx.device_id())?;
    let code = unsafe {
        launch(
            ctx.raw_stream(),
            ptr(a.qkv)?,
            cos as *mut c_void,
            sin as *mut c_void,
            ptr(a.q)?,
            (crate::ops::npu950::gemm::device_ptr(a.k)? + offset) as *mut c_void,
            (crate::ops::npu950::gemm::device_ptr(a.v)? + offset) as *mut c_void,
            d[0] as u32,
            a.q_heads as u32,
            a.kv_heads as u32,
            a.head_dim as u32,
            1,
            blocks,
        )
    };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass language QKV split+RoPE launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fully fused action-expert layer (5 stages in one mixed kernel).
#[cfg(apxinf_catlass_gemm)]
#[repr(C)]
pub(in crate::ops::npu950) struct ActionLayerFusedArgs {
    pub in_codes: *mut c_void,
    pub in_scales: *mut c_void,
    pub qkv_b: *mut c_void,
    pub qkv_bs: *mut c_void,
    pub qkv_bias: *mut c_void,
    pub cos: *mut c_void,
    pub sin: *mut c_void,
    pub q_out: *mut c_void,
    pub k_write: *mut c_void,
    pub v_write: *mut c_void,
    pub k_base: *mut c_void,
    pub v_base: *mut c_void,
    pub probs: *mut c_void,
    pub partial: *mut c_void,
    pub attn_codes: *mut c_void,
    pub attn_scales: *mut c_void,
    pub output_b: *mut c_void,
    pub output_bs: *mut c_void,
    pub attention_gate: *mut c_void,
    pub residual: *mut c_void,
    pub post_gamma: *mut c_void,
    pub hidden1: *mut c_void,
    pub out_codes: *mut c_void,
    pub out_scales: *mut c_void,
    pub gateup_b: *mut c_void,
    pub gateup_bs: *mut c_void,
    pub gateup_bias: *mut c_void,
    pub gateup_scratch: *mut c_void,
    pub gateup_out_codes: *mut c_void,
    pub gateup_out_scales: *mut c_void,
    pub down_b: *mut c_void,
    pub down_bs: *mut c_void,
    pub mlp_gate: *mut c_void,
    pub next_gamma: *mut c_void,
    pub hidden2: *mut c_void,
    pub down_out_codes: *mut c_void,
    pub down_out_scales: *mut c_void,
    pub norm_out: *mut c_void,
    pub eps: f32,
}

#[cfg(apxinf_catlass_gemm)]
type ActionLayerFusedFn =
    unsafe extern "C" fn(*mut c_void, *const ActionLayerFusedArgs) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn action_layer_fused_launcher() -> Result<ActionLayerFusedFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<ActionLayerFusedFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_action_layer_fused").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, ActionLayerFusedFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass action layer fused kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_action_layer_fused(
    ctx: &AscendNewContext,
    args: &ActionLayerFusedArgs,
) -> Result<bool> {
    let launch = match action_layer_fused_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe { launch(ctx.raw_stream(), args) };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass fused action layer launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fully fused vision layer post-attention chain (quant + outproj/norm2 +
/// fc1/GELU/quant + fc2/norm1/quant in one mixed kernel).
#[cfg(apxinf_catlass_gemm)]
#[repr(C)]
pub(in crate::ops::npu950) struct VisionLayerPostFusedArgs {
    pub attention: *mut c_void,
    pub residual: *mut c_void,
    pub attn_codes: *mut c_void,
    pub attn_scales: *mut c_void,
    pub out_b: *mut c_void,
    pub out_bs: *mut c_void,
    pub out_pbias: *mut c_void,
    pub norm2_gamma: *mut c_void,
    pub norm2_beta: *mut c_void,
    pub hidden1: *mut c_void,
    pub fc1_in_codes: *mut c_void,
    pub fc1_in_scales: *mut c_void,
    pub fc1_b: *mut c_void,
    pub fc1_bs: *mut c_void,
    pub fc1_bias: *mut c_void,
    pub fc1_out_codes: *mut c_void,
    pub fc1_out_scales: *mut c_void,
    pub fc2_b: *mut c_void,
    pub fc2_bs: *mut c_void,
    pub fc2_bias: *mut c_void,
    pub next_gamma: *mut c_void,
    pub next_beta: *mut c_void,
    pub hidden2: *mut c_void,
    pub next_out_codes: *mut c_void,
    pub next_out_scales: *mut c_void,
    pub eps: f32,
}

#[cfg(apxinf_catlass_gemm)]
type VisionLayerPostFusedFn =
    unsafe extern "C" fn(*mut c_void, *const VisionLayerPostFusedArgs) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn vision_layer_post_fused_launcher() -> Result<VisionLayerPostFusedFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<VisionLayerPostFusedFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_vision_layer_post_fused").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, VisionLayerPostFusedFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass vision layer post fused kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_vision_layer_post_fused(
    ctx: &AscendNewContext,
    args: &VisionLayerPostFusedArgs,
) -> Result<bool> {
    let launch = match vision_layer_post_fused_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe { launch(ctx.raw_stream(), args) };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass fused vision layer launch failed: {code}"
        )));
    }
    Ok(true)
}

/// Fully fused language layer post-attention chain (quant + o_proj/norm +
/// gate_up/GeGLU/quant + down/norm in one mixed kernel).
#[cfg(apxinf_catlass_gemm)]
#[repr(C)]
pub(in crate::ops::npu950) struct LanguageLayerPostFusedArgs {
    pub attention: *mut c_void,
    pub residual: *mut c_void,
    pub post_gamma: *mut c_void,
    pub attn_codes: *mut c_void,
    pub attn_scales: *mut c_void,
    pub out_b: *mut c_void,
    pub out_bs: *mut c_void,
    pub hidden1: *mut c_void,
    pub gate_in_codes: *mut c_void,
    pub gate_in_scales: *mut c_void,
    pub gate_b: *mut c_void,
    pub gate_bs: *mut c_void,
    pub gate_out_codes: *mut c_void,
    pub gate_out_scales: *mut c_void,
    pub down_b: *mut c_void,
    pub down_bs: *mut c_void,
    pub next_gamma: *mut c_void,
    pub hidden2: *mut c_void,
    pub next_out_codes: *mut c_void,
    pub next_out_scales: *mut c_void,
    pub eps: f32,
}

#[cfg(apxinf_catlass_gemm)]
type LanguageLayerPostFusedFn =
    unsafe extern "C" fn(*mut c_void, *const LanguageLayerPostFusedArgs) -> i32;

#[cfg(apxinf_catlass_gemm)]
fn language_layer_post_fused_launcher() -> Result<LanguageLayerPostFusedFn> {
    use std::ffi::CString;
    use std::sync::OnceLock;
    extern "C" {
        fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    static LAUNCHER: OnceLock<Option<LanguageLayerPostFusedFn>> = OnceLock::new();
    let launcher = LAUNCHER.get_or_init(|| unsafe {
        let path = CString::new(env!("APXINF_CATLASS_GEMM_SO")).ok()?;
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = CString::new("launch_language_layer_post_fused").ok()?;
        let address = dlsym(handle, symbol.as_ptr());
        if address.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, LanguageLayerPostFusedFn>(address))
        }
    });
    launcher.ok_or_else(|| {
        Error::Other(format!(
            "cannot load Catlass language layer post fused kernel library {}",
            env!("APXINF_CATLASS_GEMM_SO")
        ))
    })
}

#[cfg(apxinf_catlass_gemm)]
pub(in crate::ops::npu950) fn try_language_layer_post_fused(
    ctx: &AscendNewContext,
    args: &LanguageLayerPostFusedArgs,
) -> Result<bool> {
    let launch = match language_layer_post_fused_launcher() {
        Ok(f) => f,
        Err(_) => return Ok(false),
    };
    let code = unsafe { launch(ctx.raw_stream(), args) };
    if code != 0 {
        return Err(Error::Other(format!(
            "Catlass fused language layer launch failed: {code}"
        )));
    }
    Ok(true)
}
