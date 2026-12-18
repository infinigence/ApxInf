//! GPU log-mel frontend for qwen3-asr.
//!
//! The mel transform is numerically identical to Whisper's (128 bins,
//! n_fft 400, hop 160, Slaney filters, log10, floor(max-8), (x+4)/4), so the
//! pipeline reuses the whisper native helpers: reflect-padded frames, DFT
//! via F32 GEMMs, power, filterbank, log-mel. All intermediate transforms run
//! on the effective padded waveform (`[padded_samples]`) for `valid_frames`
//! rows so reflect padding at the final frame and global-max reduction match
//! HuggingFace `Qwen3ASRFeatureExtractor` (`padding=True`, `min_length=8000`).
//! The `[valid_frames, 128]` F16 output is cast on-device into the leading rows
//! of the `[3000, 128]` BF16 mel buffer and the trailing tail rows are zeroed
//! via device memset, with zero CPU roundtrips.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::whisper_frontend::{
    frames as whisper_frames, log_mel as whisper_log_mel, power as whisper_power, to_device,
};
use apxinf_cuda_new::ops::{self, GemmArgs};
use apxinf_cuda_new::{transfers, CudaBuffer, CudaContext as Context};

use crate::cuda_qwen3_asr::config::{FRAMES, HOP, MEL_BINS, MIN_SAMPLES, SAMPLES};
use crate::cuda_qwen3_asr::weights::{DTYPE, Weights};

pub const N_FFT: usize = 400;
pub const PAD: usize = 200;
pub const BINS: usize = 201;

/// Persistent device scratch buffers for one `valid_frames` count.
///
/// Keeping these fixed-address tensors outside execution sessions lets repeated
/// eager sessions and captured CUDA Graphs avoid dynamic allocations inside the
/// frontend.
pub(crate) struct FrontendWorkspace {
    pub(crate) valid_frames: usize,
    frames: Tensor,
    re: Tensor,
    im: Tensor,
    power: Tensor,
    mel_spec: Tensor,
    mel_f16: Tensor,
}

impl FrontendWorkspace {
    pub(crate) fn alloc(ctx: &Context, valid_frames: usize) -> Result<Self> {
        if valid_frames == 0 || valid_frames > FRAMES {
            return Err(Error::Other(format!(
                "qwen3-asr frontend valid_frames {valid_frames} out of range 1..={FRAMES}"
            )));
        }
        Ok(Self {
            valid_frames,
            frames: ctx.allocate_output(Shape::new(vec![valid_frames, N_FFT]), DType::F32)?,
            re: ctx.allocate_output(Shape::new(vec![valid_frames, BINS]), DType::F32)?,
            im: ctx.allocate_output(Shape::new(vec![valid_frames, BINS]), DType::F32)?,
            power: ctx.allocate_output(Shape::new(vec![valid_frames, BINS]), DType::F32)?,
            mel_spec: ctx.allocate_output(Shape::new(vec![valid_frames, MEL_BINS]), DType::F32)?,
            mel_f16: ctx.allocate_output(Shape::new(vec![valid_frames, MEL_BINS]), DType::F16)?,
        })
    }
}

pub(crate) fn ensure_workspace(
    ctx: &Context,
    ws: &mut Option<FrontendWorkspace>,
    valid_frames: usize,
) -> Result<()> {
    if ws.as_ref().map_or(true, |w| w.valid_frames != valid_frames) {
        *ws = Some(FrontendWorkspace::alloc(ctx, valid_frames)?);
    }
    Ok(())
}

fn view_rows_bf16(tensor: &Tensor, start: usize, count: usize, cols: usize) -> Result<Tensor> {
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let view = buffer
        .view(start * cols * 2, count * cols * 2)
        .map_err(|e| Error::Other(format!("frontend view_rows_bf16: {e}")))?;
    view.as_tensor(Shape::new(vec![count, cols]), DTYPE)
        .map_err(|e| Error::Other(format!("frontend view_rows_bf16 as_tensor: {e}")))
}

/// Device-resident frontend constants, uploaded once at load.
#[derive(Clone)]
pub struct Frontend {
    /// Periodic Hann window, `[400]` F32.
    hann: Tensor,
    /// Cos projection matrix `[400, 201]` F32 (GEMM b operand).
    cos_mat: Tensor,
    /// Sin projection matrix `[400, 201]` F32.
    sin_mat: Tensor,
    /// Mel filterbank `[201, 128]` F32.
    mel_filter: Tensor,
    /// F32 scratch for the log-mel global-max reduction.
    max_scratch: Tensor,
}

impl Frontend {
    pub fn load(weights: &mut Weights, ctx: &Context) -> Result<Self> {
        let mel_filter_host = weights.host_clone("frontend.mel_filter")?;
        if mel_filter_host.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "mel_filter must be F32, got {:?}",
                mel_filter_host.dtype()
            )));
        }
        if mel_filter_host.shape().dims() != [BINS, MEL_BINS] {
            return Err(Error::Other(format!(
                "mel_filter has shape {:?}, expected [{BINS}, {MEL_BINS}]",
                mel_filter_host.shape().dims()
            )));
        }
        let mel_filter = transfers::to_cuda_on(ctx, &mel_filter_host)?;

        let hann: Vec<f32> = (0..N_FFT)
            .map(|n| {
                (std::f32::consts::PI * (n as f32) / N_FFT as f32)
                    .sin()
                    .powi(2)
            })
            .collect();
        let hann = to_device(ctx, &[N_FFT], &hann)?;

        let mut cos_rows = Vec::with_capacity(N_FFT * BINS);
        let mut sin_rows = Vec::with_capacity(N_FFT * BINS);
        for j in 0..N_FFT {
            for k in 0..BINS {
                let angle = 2.0 * std::f32::consts::PI * (k as f32) * (j as f32) / N_FFT as f32;
                cos_rows.push(angle.cos());
                sin_rows.push(angle.sin());
            }
        }
        let cos_mat = to_device(ctx, &[N_FFT, BINS], &cos_rows)?;
        let sin_mat = to_device(ctx, &[N_FFT, BINS], &sin_rows)?;

        let blocks = ((FRAMES * MEL_BINS + 255) / 256).min(4096).max(1);
        let max_scratch = to_device(ctx, &[blocks + 1], &vec![0.0; blocks + 1])?;

        Ok(Self {
            hann,
            cos_mat,
            sin_mat,
            mel_filter,
            max_scratch,
        })
    }

    /// Run the frontend on a device-resident F32 waveform (`[MIN_SAMPLES..=SAMPLES]`,
    /// padded to the effective HF length) with `valid_frames` leading mel frames
    /// computed and remaining rows of `[3000, 128]` BF16 zeroed on-device.
    #[cfg(test)]
    pub fn run(&self, ctx: &Context, waveform: &Tensor, valid_frames: usize) -> Result<Tensor> {
        let mut out = ctx.allocate_output(Shape::new(vec![FRAMES, MEL_BINS]), DTYPE)?;
        let mut ws = FrontendWorkspace::alloc(ctx, valid_frames)?;
        self.run_with_workspace(ctx, waveform, valid_frames, &mut ws, &mut out)?;
        Ok(out)
    }

    /// Run the frontend entirely on-device using persistent `ws` buffers and write
    /// the `[3000, 128]` BF16 mel directly into the caller-owned `out` buffer.
    pub(crate) fn run_with_workspace(
        &self,
        ctx: &Context,
        waveform: &Tensor,
        valid_frames: usize,
        ws: &mut FrontendWorkspace,
        out: &mut Tensor,
    ) -> Result<()> {
        if waveform.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "qwen3-asr frontend expects an F32 waveform, got {:?}",
                waveform.dtype()
            )));
        }
        let n_samples = waveform.shape().numel();
        if n_samples < MIN_SAMPLES || n_samples > SAMPLES {
            return Err(Error::Other(format!(
                "qwen3-asr frontend expects {MIN_SAMPLES}..={SAMPLES} samples, got {n_samples}"
            )));
        }
        if valid_frames == 0 || valid_frames > FRAMES || valid_frames * HOP > n_samples {
            return Err(Error::Other(format!(
                "qwen3-asr frontend invalid valid_frames={valid_frames} for {n_samples} samples"
            )));
        }
        if ws.valid_frames != valid_frames {
            return Err(Error::Other(format!(
                "qwen3-asr frontend workspace valid_frames {} != {valid_frames}",
                ws.valid_frames
            )));
        }
        if waveform.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other("qwen3-asr frontend waveform is off-device".into()));
        }
        if out.shape().dims() != [FRAMES, MEL_BINS]
            || out.dtype() != DTYPE
            || out.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "qwen3-asr frontend output must be [{FRAMES}, {MEL_BINS}] {DTYPE} on CUDA, got {:?} {:?}",
                out.shape().dims(),
                out.dtype()
            )));
        }

        // 1. Reflect-pad + Hann-windowed frames: [valid_frames, 400] F32.
        whisper_frames(
            ctx,
            waveform,
            &self.hann,
            &mut ws.frames,
            N_FFT,
            HOP,
            PAD,
        )?;

        // 2. DFT projections: [valid_frames, 201] each, F32 GEMM.
        Self::gemm_f32_into(ctx, &ws.frames, &self.cos_mat, &mut ws.re)?;
        Self::gemm_f32_into(ctx, &ws.frames, &self.sin_mat, &mut ws.im)?;

        // 3. Power: [valid_frames, 201].
        whisper_power(ctx, &ws.re, &ws.im, &mut ws.power)?;

        // 4. Mel filterbank: [valid_frames, 201] @ [201, 128] -> [valid_frames, 128].
        Self::gemm_f32_into(ctx, &ws.power, &self.mel_filter, &mut ws.mel_spec)?;

        // 5. Log-mel transform + F16 cast: [valid_frames, 128].
        let mut scratch = self.max_scratch.clone();
        whisper_log_mel(ctx, &ws.mel_spec, &mut ws.mel_f16, &mut scratch)?;

        // 6. Cast valid frames F16 -> BF16 directly into `out[0..valid_frames]`,
        //    and zero any remaining frames on-device (no CPU roundtrip).
        let out_valid = view_rows_bf16(out, 0, valid_frames, MEL_BINS)?;
        ops::quantization::cast(ctx, &ws.mel_f16, &out_valid)?;
        if valid_frames < FRAMES {
            let out_tail = view_rows_bf16(out, valid_frames, FRAMES - valid_frames, MEL_BINS)?;
            ops::fill_zero(ctx, &out_tail)?;
        }
        Ok(())
    }

    fn gemm_f32_into(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
        let a_dims = a.shape().dims();
        let b_dims = b.shape().dims();
        let o_dims = out.shape().dims();
        if a_dims.len() != 2
            || b_dims.len() != 2
            || o_dims.len() != 2
            || a_dims[1] != b_dims[0]
            || o_dims != [a_dims[0], b_dims[1]]
        {
            return Err(Error::Other(format!(
                "qwen3-asr frontend gemm shape mismatch: a={a_dims:?} b={b_dims:?} out={o_dims:?}"
            )));
        }
        ops::gemm(ctx, GemmArgs::new(a, b, out))
    }
}
