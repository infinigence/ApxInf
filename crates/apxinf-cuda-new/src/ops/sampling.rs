//! Device-side token selection operators.

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::ffi::abi::{elementwise as elementwise_abi, sampling as sampling_abi, status};
use crate::{CudaBuffer, CudaContext};
use std::rc::Rc;

mod suppress;

pub use suppress::suppress_logits;

/// Caller-owned temporary storage for repeated argmax calls. Retain it until
/// queued work and any graph using it have finished; serialize its users.
/// Preparation queries native capabilities. Unsupported devices need no storage
/// and keep the original fixed launcher.
pub struct ArgmaxWorkspace {
    device: usize,
    storage: Option<Rc<CudaBuffer>>,
}

impl ArgmaxWorkspace {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let mut bytes = 0;
        unsafe {
            status::check(sampling_abi::apxinf_sampling_argmax_f16_workspace_bytes(
                ctx.device_id() as i32,
                &mut bytes,
            ))?;
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Other("argmax workspace size overflow".into()))?;
        let storage = if bytes == 0 {
            None
        } else {
            Some(Rc::new(
                CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?,
            ))
        };
        Ok(Self {
            device: ctx.device_id(),
            storage,
        })
    }
}

/// Device argmax. `remap`, when present, maps the winning local column to the
/// token id written to `index`; without it, `index` receives the column index.
/// The remapped branch preserves the legacy strided-lane tie/NaN rules.
/// Qualified prepared sessions own up to 64KiB of private scratch. Preparation
/// allocates it once; captures retain scratch and bindings. Other scopes use
/// the existing zero-workspace implementation.
pub struct ArgmaxArgs<'a> {
    pub logits: &'a Tensor,
    pub index: &'a Tensor,
    pub remap: Option<&'a Tensor>,
    pub workspace: Option<&'a ArgmaxWorkspace>,
}

impl<'a> ArgmaxArgs<'a> {
    pub fn new(logits: &'a Tensor, index: &'a Tensor) -> Self {
        Self {
            logits,
            index,
            remap: None,
            workspace: None,
        }
    }

    pub fn with_remap(mut self, remap: &'a Tensor) -> Self {
        self.remap = Some(remap);
        self
    }

    pub fn with_workspace(mut self, workspace: &'a ArgmaxWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
    }
}

fn tensor_buffer(
    ctx: &CudaContext,
    tensor: &Tensor,
    dtype: DType,
    elements: usize,
    name: &str,
) -> Result<CudaBuffer> {
    if tensor.device() != Device::Cuda(ctx.device_id())
        || tensor.dtype() != dtype
        || tensor.shape().numel() != elements
    {
        return Err(Error::Other(format!(
            "argmax {name} must contain {elements} {dtype} values on CUDA{}",
            ctx.device_id()
        )));
    }
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let required = elements
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| Error::Other(format!("argmax {name} size overflow")))?;
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "argmax {name} storage has {} bytes, need {required}",
            buffer.len()
        )));
    }
    Ok(buffer)
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct RemapExecutionKey {
    device: usize,
    stream: usize,
    count: usize,
}
struct RemapExecution {
    scratch: Option<CudaBuffer>,
}
// A captured launch owns both its private prepared scratch and live bindings.
#[allow(dead_code)]
struct RemapCaptureBindings {
    logits: CudaBuffer,
    remap: CudaBuffer,
    index: CudaBuffer,
    execution: std::rc::Rc<RemapExecution>,
}
fn prepared_remap(ctx: &CudaContext, count: usize) -> Result<Option<std::rc::Rc<RemapExecution>>> {
    use crate::workspace;
    if !workspace::has_active_session() {
        return Ok(None);
    }
    let key = RemapExecutionKey {
        device: ctx.device_id(),
        stream: ctx.stream().handle() as usize,
        count,
    };
    let execution = if let Some(hit) = workspace::lookup_execution(&key) {
        hit
    } else if workspace::may_prepare_native_resources() {
        let mut bytes = 0u64;
        unsafe {
            status::check(
                elementwise_abi::apxinf_elementwise_argmax_remap_workspace_size(
                    ctx.runtime(),
                    count as u32,
                    &mut bytes,
                ),
            )?;
        }
        if bytes == 0 {
            return Ok(None);
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Other("remapped argmax workspace overflow".into()))?;
        if bytes > 65536 {
            return Err(Error::Other(
                "remapped argmax workspace exceeds fixed budget".into(),
            ));
        }
        // Preparation only; OOM records the zero-workspace baseline choice.
        let scratch = CudaBuffer::try_alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
        let execution = std::rc::Rc::new(RemapExecution { scratch });
        workspace::store_execution(key, execution.clone());
        execution
    } else {
        return Ok(None);
    };
    workspace::use_execution(&execution)?;
    Ok(Some(execution))
}

/// Index of the largest logit, reduced on device. Input dtype is inferred from
/// `logits`; the kernel supports BF16 and FP16 storage.
pub fn argmax(ctx: &CudaContext, args: ArgmaxArgs<'_>) -> Result<()> {
    let count = args.logits.shape().numel();
    if count == 0 || count > i32::MAX as usize {
        return Err(Error::Other(
            "argmax logit count must be in 1..=i32::MAX".into(),
        ));
    }
    if args.logits.dtype() == DType::F16 {
        let logits = tensor_buffer(ctx, args.logits, DType::F16, count, "logits")?;
        let index = tensor_buffer(ctx, args.index, DType::I32, 1, "index")?;
        let remap = args
            .remap
            .map(|t| tensor_buffer(ctx, t, DType::I32, count, "remap"))
            .transpose()?;
        if let Some(workspace) = args.workspace {
            if workspace.device != ctx.device_id() {
                return Err(Error::Other("argmax workspace is on another device".into()));
            }
            if let Some(storage) = &workspace.storage {
                crate::workspace::retain_resource(storage);
                if crate::workspace::is_capturing() {
                    crate::workspace::retain_resource(&Rc::new((
                        logits.clone(),
                        index.clone(),
                        remap.clone(),
                    )));
                }
                return unsafe {
                    status::check(sampling_abi::apxinf_sampling_argmax_f16_with_workspace(
                        logits.ptr(),
                        index.ptr(),
                        count as i64,
                        remap.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
                        storage.ptr(),
                        storage.len() as u64,
                        ctx.stream().handle(),
                    ))
                };
            }
        }
        return unsafe {
            status::check(sampling_abi::apxinf_sampling_argmax_f16(
                logits.ptr(),
                index.ptr(),
                count as i64,
                remap.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
                ctx.stream().handle(),
            ))
        };
    }
    let logits = tensor_buffer(ctx, args.logits, DType::BF16, count, "logits")?;
    let index = tensor_buffer(ctx, args.index, DType::I32, 1, "index")?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    if let Some(remap) = args.remap {
        let remap = tensor_buffer(ctx, remap, DType::I32, count, "remap")?;
        if let Some(execution) = prepared_remap(ctx, count)? {
            if crate::workspace::is_capturing() {
                crate::workspace::retain_resource(&std::rc::Rc::new(RemapCaptureBindings {
                    logits: logits.clone(),
                    remap: remap.clone(),
                    index: index.clone(),
                    execution: execution.clone(),
                }));
            }
            if let Some(scratch) = &execution.scratch {
                crate::workspace::validate_capture_target(
                    ctx.device_id(),
                    ctx.stream().handle() as usize,
                )?;
                return unsafe {
                    status::check(
                        elementwise_abi::apxinf_elementwise_argmax_remap_with_workspace_bf16(
                            ctx.runtime(),
                            logits.ptr(),
                            count as u32,
                            remap.ptr(),
                            index.ptr(),
                            scratch.ptr(),
                            scratch.len() as u64,
                            ctx.stream().handle(),
                        ),
                    )
                };
            }
        }
        unsafe {
            status::check(elementwise_abi::apxinf_elementwise_argmax_remap_bf16(
                logits.ptr(),
                count as u32,
                remap.ptr(),
                index.ptr(),
                ctx.stream().handle(),
            ))
        }
    } else {
        unsafe {
            status::check(sampling_abi::apxinf_sampling_argmax(
                logits.ptr(),
                index.ptr(),
                count as i64,
                ctx.stream().handle(),
            ))
        }
    }
}

/// Persistent greedy audio state: `[valid_frames, stop_status]` starts at zero.
/// The stop status becomes 1 on EOS or 2 when no finite logit wins.
/// A stopped request emits zero as a safe placeholder, not a valid frame.
pub struct GreedyAudioArgs<'a> {
    pub logits: &'a Tensor,
    pub seen: &'a Tensor,
    pub state: &'a Tensor,
    pub token: &'a Tensor,
    pub eos: usize,
    pub min_frames_for_eos: u32,
    pub repetition_penalty: f32,
}

pub fn greedy_audio(ctx: &CudaContext, args: GreedyAudioArgs<'_>) -> Result<()> {
    let vocab = args.logits.numel();
    let audio_vocab = args.seen.numel();
    if audio_vocab == 0
        || audio_vocab >= i32::MAX as usize
        || args.min_frames_for_eos > i32::MAX as u32
        || args.eos < audio_vocab
        || args.eos >= vocab
        || vocab > i32::MAX as usize
        || !args.repetition_penalty.is_finite()
        || args.repetition_penalty <= 0.0
    {
        return Err(Error::Other("invalid greedy audio sampling profile".into()));
    }
    let logits = tensor_buffer(ctx, args.logits, DType::BF16, vocab, "audio logits")?;
    let seen = tensor_buffer(ctx, args.seen, DType::I8, audio_vocab, "audio history")?;
    let state = tensor_buffer(ctx, args.state, DType::I32, 2, "audio state")?;
    let token = tensor_buffer(ctx, args.token, DType::I32, 1, "audio token")?;
    if logits.ptr() == seen.ptr()
        || logits.ptr() == state.ptr()
        || logits.ptr() == token.ptr()
        || seen.ptr() == state.ptr()
        || seen.ptr() == token.ptr()
        || state.ptr() == token.ptr()
    {
        return Err(Error::Other("greedy audio buffers must be distinct".into()));
    }
    unsafe {
        crate::ffi::check_cuda(sampling_abi::apxinf_sampling_greedy_audio_bf16(
            logits.ptr(),
            seen.ptr(),
            state.ptr(),
            token.ptr(),
            audio_vocab as i32,
            args.eos as i32,
            args.min_frames_for_eos as i32,
            args.repetition_penalty,
            ctx.stream().handle(),
        ))
        .map_err(Error::Cuda)
    }
}

/// Store an accepted frame in its device-selected row, and publish the next
/// decode position and loop predicate. `codes` excludes reference frames.
pub fn publish_audio_frame(
    ctx: &CudaContext,
    frame: &Tensor,
    state: &Tensor,
    codes: &Tensor,
    decode: &super::attention::KvCacheDecodeMeta,
    predicate: &Tensor,
    prefill_rows: usize,
) -> Result<()> {
    let &[budget, width] = codes.shape().dims() else {
        return Err(Error::Other(
            "audio code history must be [budget, width]".into(),
        ));
    };
    if budget == 0
        || width == 0
        || width > i32::MAX as usize
        || prefill_rows == 0
        || prefill_rows
            .checked_add(budget - 1)
            .is_none_or(|end| end > decode.capacity())
    {
        return Err(Error::Other(
            "invalid audio frame publication profile".into(),
        ));
    }
    let size = budget
        .checked_mul(width)
        .ok_or_else(|| Error::Other("audio history size overflow".into()))?;
    let decode = decode.device_words()?;
    let frame = tensor_buffer(ctx, frame, DType::I32, width, "audio frame")?;
    let state = tensor_buffer(ctx, state, DType::I32, 2, "audio state")?;
    let codes = tensor_buffer(ctx, codes, DType::I32, size, "audio codes")?;
    let decode = tensor_buffer(ctx, &decode, DType::I32, 2, "audio decode words")?;
    let predicate = tensor_buffer(ctx, predicate, DType::I32, 1, "audio loop predicate")?;
    let buffers = [&frame, &state, &codes, &decode, &predicate];
    for (i, a) in buffers.iter().enumerate() {
        let start = a.ptr() as usize;
        let end = start.saturating_add(a.len());
        if start % 4 != 0
            || buffers[..i].iter().any(|b| {
                let other = b.ptr() as usize;
                start < other.saturating_add(b.len()) && other < end
            })
        {
            return Err(Error::Other(
                "audio frame publication needs aligned disjoint buffers".into(),
            ));
        }
    }
    for buffer in buffers {
        crate::workspace::retain_buffer(buffer);
    }
    ctx.stream()
        .with_current_device(|| unsafe {
            crate::ffi::check_cuda(sampling_abi::apxinf_sampling_publish_audio_frame(
                frame.ptr(),
                state.ptr(),
                codes.ptr(),
                decode.ptr(),
                predicate.ptr(),
                width as i32,
                budget as i32,
                prefill_rows as i32,
                ctx.stream().handle(),
            ))
        })
        .map_err(Error::Cuda)
}

/// Largest vocabulary the exponential-race kernel can resolve in one block.
pub const EXPONENTIAL_RACE_MAX_VOCAB: usize = 2048;

/// Largest `top_k` the kernel resolves with masked reduction passes; larger
/// values fall back to the host sampler.
pub const EXPONENTIAL_RACE_MAX_TOP_K: u32 = 128;

/// Arguments for [`exponential_race_sample`]. All tensors live on `ctx`'s
/// device; `output` receives `[sampled, adjusted_argmax, status, 0]`.
pub struct ExponentialRaceArgs<'a> {
    pub logits: &'a Tensor,
    /// One byte flag per vocabulary entry (`I8` storage, 0 or 1); flagged
    /// scores take the repetition penalty. The kernel flags the sampled token
    /// for the next step.
    pub seen: &'a Tensor,
    /// `I32` output words, at least four: `[sampled, adjusted_argmax, status,
    /// 0]`, reinterpreted as unsigned on the device.
    pub output: &'a Tensor,
    pub seed: u64,
    /// Philox counter offset; the reference advances one draw per step.
    pub step: u64,
    /// `0` disables top-k truncation.
    pub top_k: u32,
    pub temperature: f32,
    pub repetition_penalty: f32,
}

/// Device-side exponential-race sampling. Applies the repetition penalty,
/// derives the adjusted argmax, scales by temperature, truncates to the top-k
/// pivot, softmaxes with a sequential FP32 sum, and races the probabilities
/// against per-candidate Philox exponentials — reproducing the reference host
/// sampler bit for bit, including FP16 rounding boundaries. Nucleus (top_p)
/// truncation is not supported here; callers keep that path on the host.
pub fn exponential_race_sample(ctx: &CudaContext, args: ExponentialRaceArgs<'_>) -> Result<()> {
    let vocab = args.logits.shape().numel();
    if vocab == 0 || vocab > EXPONENTIAL_RACE_MAX_VOCAB {
        return Err(Error::Other(format!(
            "exponential-race vocabulary must be in 1..={EXPONENTIAL_RACE_MAX_VOCAB}"
        )));
    }
    if args.top_k > EXPONENTIAL_RACE_MAX_TOP_K {
        return Err(Error::Other(format!(
            "exponential-race top_k {} exceeds {EXPONENTIAL_RACE_MAX_TOP_K}",
            args.top_k
        )));
    }
    if args.temperature <= 0.0 {
        return Err(Error::Other(
            "exponential-race temperature must be positive".into(),
        ));
    }
    let dtype = match args.logits.dtype() {
        DType::F16 => 1u32,
        DType::BF16 => 2,
        other => {
            return Err(Error::Other(format!(
                "exponential-race logits must be F16 or BF16, got {other}"
            )));
        }
    };
    let logits = tensor_buffer(ctx, args.logits, args.logits.dtype(), vocab, "logits")?;
    // The seen-flag buffer outlives the active vocabulary: before EOS joins
    // the candidates the logits cover 1024 entries while the buffer holds all
    // GPT_AUDIO_VOCAB slots, so only require full coverage of the logits.
    let seen_count = args.seen.shape().numel();
    if seen_count < vocab {
        return Err(Error::Other(format!(
            "exponential-race seen buffer ({seen_count}) must cover the vocabulary ({vocab})"
        )));
    }
    let seen = tensor_buffer(ctx, args.seen, DType::I8, seen_count, "seen")?;
    let output = tensor_buffer(ctx, args.output, DType::I32, 4, "output")?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(sampling_abi::apxinf_sampling_exponential_race(
            logits.ptr(),
            seen.ptr(),
            output.ptr(),
            vocab as i64,
            args.seed,
            args.step,
            args.top_k,
            args.temperature,
            args.repetition_penalty,
            dtype,
            ctx.stream().handle(),
        ))
    }
}
