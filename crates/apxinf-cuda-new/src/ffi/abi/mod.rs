/// Declares native entry points that submit device work or create
/// pointer-bound native executions.
///
/// Each Rust binding refuses to run while an activation-measurement traversal
/// is active: the arena then holds synthetic addresses, so a missed operator
/// guard must fail loudly here instead of handing such an address to a kernel.
/// Size and scratch queries, destructors and runtime metadata stay in plain
/// `extern "C"` blocks.
macro_rules! device_work_abi {
    ($(
        $(#[$attr:meta])*
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?;
    )*) => {$(
        $(#[$attr])*
        #[inline]
        $vis unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
            unsafe extern "C" {
                $(#[$attr])*
                fn $name($($arg: $ty),*) $(-> $ret)?;
            }
            crate::workspace::forbid_device_work_during_measurement(stringify!($name));
            unsafe { $name($($arg),*) }
        }
    )*};
}

pub(crate) mod activation;
pub(crate) mod attention;
pub(crate) mod cache;
pub(crate) mod code2wav;
pub(crate) mod conv;
pub(crate) mod conv1d;
pub(crate) mod conv2d;
pub(crate) mod elementwise;
pub(crate) mod embedding;
pub(crate) mod gather;
pub(crate) mod gdn;
pub(crate) mod gemm;
pub(crate) mod mlp;
pub(crate) mod model;

pub(crate) mod attn;
pub(crate) mod norm;
pub(crate) mod pointwise;
pub(crate) mod prefetch;
pub(crate) mod preprocess;
pub(crate) mod qk_norm_rope;
pub(crate) mod quantization;
pub(crate) mod relative_attention;
pub(crate) mod qwen35_attention;
pub(crate) mod rope;
pub(crate) mod runtime;
pub(crate) mod sampling;
pub(crate) mod status;
pub(crate) mod tensor_metadata;
pub(crate) mod types;
pub(crate) mod volume;

pub(crate) mod whisper_frontend;

pub(crate) mod recurrence;

pub(crate) mod reduction;

pub(crate) mod moe;
pub(crate) mod graph_capture;
