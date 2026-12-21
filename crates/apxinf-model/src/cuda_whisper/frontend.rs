//! GPU log-mel frontend for the Whisper family.
//!
//! Mirrors `transformers` 4.57.3 `WhisperFeatureExtractor::
//! _torch_extract_fbank_features` on CUDA (the numerical oracle):
//!
//! 1. reflect-pad the 480000-sample waveform by `n_fft/2 = 200` on both
//!    sides (torch.stft center=True semantics) + periodic Hann window
//!    (n=400, hop=160) -> 3001 frames, last dropped (native launch),
//! 2. R2C DFT to 201 bins via two F32 GEMMs against constant cos/sin
//!    projection matrices (validated against torch.stft; no FFT operator
//!    needed),
//! 3. power = re^2 + im^2 (native launch),
//! 4. mel filterbank `[201, 128]` @ power (F32 GEMM, Slaney filters from
//!    the converted checkpoint constants),
//! 5. clamp 1e-10 -> log10 -> floor(global_max - 8) -> (x+4)/4 -> F16
//!    (native launch), producing `[3000, 128]`, reshaped `[1, 3000, 128]`
//!    channel-last for the encoder conv stem.
//!
//! Everything runs in F32 through the log-mel transform: F16 GEMM inputs
//! fail the mel tolerance near the log10 of small spectra (validated; max
//! error 0.044 vs tolerance 0.02). The F16 cast happens at the very end,
//! matching the reference (`input_features` is F32 numpy; the model casts
//! `.to(dtype)`).

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::ops::GemmArgs;
use apxinf_cuda_new::{
    to_device_f32, transfers, whisper_frames, whisper_log_mel, whisper_power,
    CudaContext as Context,
};

use super::weights::Weights;

pub use super::shape::{FRAMES, HOP, MELS, N_FFT, SAMPLES};

pub const PAD: usize = 200;
pub const BINS: usize = 201;

/// Device-resident frontend constants, uploaded once at load.
pub struct Frontend {
    /// Periodic Hann window, `[400]` F32.
    hann: Tensor,
    /// Cos projection matrix `[400, 201]` F32 (GEMM b operand).
    cos_mat: Tensor,
    /// Sin projection matrix `[400, 201]` F32.
    sin_mat: Tensor,
    /// Mel filterbank `[201, 128]` F32 (b operand: frames @ filt -> [3000, 128]).
    mel_filter: Tensor,
    /// F32 scratch for the log-mel global-max reduction (blocks + 1 floats).
    max_scratch: Tensor,
}

impl Frontend {
    /// Build constants on host and upload. The mel filterbank comes from
    /// the converted checkpoint (`mel_filter`, F32); Hann/DFT matrices are
    /// derived constants.
    pub fn load(weights: &mut Weights, ctx: &Context) -> Result<Self> {
        let mel_filter_host = weights.host_clone("mel_filter")?;
        if mel_filter_host.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "mel_filter must be F32, got {:?}",
                mel_filter_host.dtype()
            )));
        }
        if mel_filter_host.shape().dims() != [BINS, MELS] {
            return Err(Error::Other(format!(
                "mel_filter has shape {:?}, expected [{BINS}, {MELS}]",
                mel_filter_host.shape().dims()
            )));
        }
        // Stream-ordered upload: every frontend kernel runs on the context stream.
        let mel_filter = transfers::to_cuda_on(ctx, &mel_filter_host)?;

        // Periodic Hann: hann[n] = sin^2(pi * n / N), n in [0, N).
        let hann: Vec<f32> = (0..N_FFT)
            .map(|n| {
                (std::f32::consts::PI * (n as f32) / N_FFT as f32)
                    .sin()
                    .powi(2)
            })
            .collect();
        let hann = to_device_f32(ctx, &[N_FFT], &hann)?;

        // DFT projection: X[k] = sum_j x[j] * e^{-2 pi i k j / N};
        // re[k] uses cos, im[k] uses -sin (the sign vanishes in power).
        // Stored [N, BINS] as the GEMM b operand.
        let mut cos_rows = Vec::with_capacity(N_FFT * BINS);
        let mut sin_rows = Vec::with_capacity(N_FFT * BINS);
        for j in 0..N_FFT {
            for k in 0..BINS {
                let angle = 2.0 * std::f32::consts::PI * (k as f32) * (j as f32) / N_FFT as f32;
                cos_rows.push(angle.cos());
                sin_rows.push(angle.sin());
            }
        }
        let cos_mat = to_device_f32(ctx, &[N_FFT, BINS], &cos_rows)?;
        let sin_mat = to_device_f32(ctx, &[N_FFT, BINS], &sin_rows)?;

        let blocks = ((FRAMES * MELS + 255) / 256).min(4096).max(1);
        let max_scratch = to_device_f32(ctx, &[blocks + 1], &vec![0.0; blocks + 1])?;

        Ok(Self {
            hann,
            cos_mat,
            sin_mat,
            mel_filter,
            max_scratch,
        })
    }

    /// Run the full frontend on a device-resident F32 waveform
    /// (`[480000]`, zero-padded by the caller) and return the `[1, 3000,
    /// 128]` F16 mel spectrogram for the encoder.
    pub fn run(&self, ctx: &Context, waveform: &Tensor) -> Result<Tensor> {
        let mut mel_f16 =
            ctx.allocate_output(apxinf_core::Shape::new(vec![FRAMES, MELS]), DType::F16)?;
        self.run_into(ctx, waveform, &mut mel_f16)
    }

    /// [`Self::run`] into a caller-owned `[3000, 128]` F16 buffer (a
    /// persistent session buffer whose address must stay fixed), returning the
    /// `[1, 3000, 128]` view of it.
    pub fn run_into(
        &self,
        ctx: &Context,
        waveform: &Tensor,
        mel_f16: &mut Tensor,
    ) -> Result<Tensor> {
        if waveform.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "whisper frontend expects an F32 waveform, got {:?}",
                waveform.dtype()
            )));
        }
        if waveform.shape().numel() != SAMPLES {
            return Err(Error::Other(format!(
                "whisper frontend expects {SAMPLES} samples, got {}",
                waveform.shape().numel()
            )));
        }
        if waveform.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(
                "whisper frontend waveform is off-device".into(),
            ));
        }
        if mel_f16.dtype() != DType::F16
            || mel_f16.device() != Device::Cuda(ctx.device_id())
            || mel_f16.shape().dims() != [FRAMES, MELS]
        {
            return Err(Error::Other(format!(
                "whisper frontend output must be [{FRAMES}, {MELS}] F16 on the context device, got {:?} {:?}",
                mel_f16.shape().dims(),
                mel_f16.dtype()
            )));
        }

        // 1. Reflect-pad + Hann-windowed frames: [3000, 400] F32
        //    (3001 stft frames, last dropped by the frames count).
        let mut frames =
            ctx.allocate_output(apxinf_core::Shape::new(vec![FRAMES, N_FFT]), DType::F32)?;
        whisper_frames(ctx, waveform, &self.hann, &mut frames, N_FFT, HOP, PAD)?;

        // 2. DFT projections: [3000, 201] each, F32 GEMM.
        let re = self.gemm_f32(ctx, &frames, &self.cos_mat)?;
        let im = self.gemm_f32(ctx, &frames, &self.sin_mat)?;

        // 3. Power: [3000, 201].
        let mut power =
            ctx.allocate_output(apxinf_core::Shape::new(vec![FRAMES, BINS]), DType::F32)?;
        whisper_power(ctx, &re, &im, &mut power)?;

        // 4. Mel filterbank: [3000, 201] @ [201, 128] -> [3000, 128].
        let mel_spec = self.gemm_f32(ctx, &power, &self.mel_filter)?;

        // 5. Log-mel transform + F16 cast: [3000, 128].
        whisper_log_mel(ctx, &mel_spec, mel_f16, &self.max_scratch)?;

        // 6. Channel-last for the conv stem: [1, 3000, 128].
        mel_f16.reshape(apxinf_core::Shape::new(vec![1, FRAMES, MELS]))
    }

    fn gemm_f32(&self, ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let a_dims = a.shape().dims();
        let b_dims = b.shape().dims();
        if a_dims.len() != 2 || b_dims.len() != 2 || a_dims[1] != b_dims[0] {
            return Err(Error::Other(format!(
                "whisper frontend gemm shape mismatch: a={a_dims:?} b={b_dims:?}"
            )));
        }
        let expected_device = Device::Cuda(ctx.device_id());
        if a.device() != expected_device
            || b.device() != expected_device
            || a.dtype() != DType::F32
            || b.dtype() != DType::F32
        {
            return Err(Error::Other(format!(
                "whisper frontend gemm expects F32 operands on device {}, got {:?} {:?} / {:?} {:?}",
                ctx.device_id(),
                a.dtype(),
                a.device(),
                b.dtype(),
                b.device()
            )));
        }
        let mut out = ctx.allocate_output(
            apxinf_core::Shape::new(vec![a_dims[0], b_dims[1]]),
            DType::F32,
        )?;
        apxinf_cuda_new::ops::gemm(ctx, GemmArgs::new(a, b, &mut out))?;
        Ok(out)
    }

    /// [`Self::run_into`] over a caller-owned workspace whose stage buffers
    /// stay at fixed addresses across transcriptions.
    pub fn run_into_ws(
        &self,
        ctx: &Context,
        waveform: &Tensor,
        mel_f16: &mut Tensor,
        space: &mut FrontendSpace,
    ) -> Result<Tensor> {
        if waveform.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "whisper frontend expects an F32 waveform, got {:?}",
                waveform.dtype()
            )));
        }
        if waveform.shape().numel() != SAMPLES {
            return Err(Error::Other(format!(
                "whisper frontend expects {SAMPLES} samples, got {}",
                waveform.shape().numel()
            )));
        }
        if waveform.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(
                "whisper frontend waveform is off-device".into(),
            ));
        }
        if mel_f16.dtype() != DType::F16
            || mel_f16.device() != Device::Cuda(ctx.device_id())
            || mel_f16.shape().dims() != [FRAMES, MELS]
        {
            return Err(Error::Other(format!(
                "whisper frontend output must be [{FRAMES}, {MELS}] F16 on the context device, got {:?} {:?}",
                mel_f16.shape().dims(),
                mel_f16.dtype()
            )));
        }

        whisper_frames(
            ctx,
            waveform,
            &self.hann,
            &mut space.frames,
            N_FFT,
            HOP,
            PAD,
        )?;
        gemm_f32_into(ctx, &space.frames, &self.cos_mat, &mut space.re)?;
        gemm_f32_into(ctx, &space.frames, &self.sin_mat, &mut space.im)?;
        whisper_power(ctx, &space.re, &space.im, &mut space.power)?;
        gemm_f32_into(ctx, &space.power, &self.mel_filter, &mut space.spec)?;
        whisper_log_mel(ctx, &space.spec, mel_f16, &self.max_scratch)?;
        mel_f16.reshape(apxinf_core::Shape::new(vec![1, FRAMES, MELS]))
    }
}

/// Fixed-address frontend stage buffers, allocated once per model load.
pub struct FrontendSpace {
    /// `[FRAMES, N_FFT]` F32 reflect-padded, Hann-windowed frames.
    pub frames: Tensor,
    /// `[FRAMES, BINS]` F32 DFT real part.
    pub re: Tensor,
    /// `[FRAMES, BINS]` F32 DFT imaginary part.
    pub im: Tensor,
    /// `[FRAMES, BINS]` F32 power spectrum.
    pub power: Tensor,
    /// `[FRAMES, MELS]` F32 mel spectrogram before the log-mel transform.
    pub spec: Tensor,
}

impl FrontendSpace {
    pub fn new(ctx: &Context) -> Result<Self> {
        let f32_alloc = |dims: &[usize], label: &str| -> Result<Tensor> {
            ctx.allocate_output(apxinf_core::Shape::new(dims.to_vec()), DType::F32)
                .map_err(|e| Error::Other(format!("whisper frontend space {label}: {e}")))
        };
        Ok(Self {
            frames: f32_alloc(&[FRAMES, N_FFT], "frames")?,
            re: f32_alloc(&[FRAMES, BINS], "re")?,
            im: f32_alloc(&[FRAMES, BINS], "im")?,
            power: f32_alloc(&[FRAMES, BINS], "power")?,
            spec: f32_alloc(&[FRAMES, MELS], "spec")?,
        })
    }
}

fn gemm_f32_into(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    if a_dims.len() != 2 || b_dims.len() != 2 || a_dims[1] != b_dims[0] {
        return Err(Error::Other(format!(
            "whisper frontend gemm shape mismatch: a={a_dims:?} b={b_dims:?}"
        )));
    }
    let expected = [a_dims[0], b_dims[1]];
    let out_dims = out.shape().dims().to_vec();
    let expected_device = Device::Cuda(ctx.device_id());
    if out_dims != expected
        || out.dtype() != DType::F32
        || out.device() != expected_device
        || a.device() != expected_device
        || b.device() != expected_device
        || a.dtype() != DType::F32
        || b.dtype() != DType::F32
    {
        return Err(Error::Other(format!(
            "whisper frontend gemm output/operand mismatch: out {:?} {:?} expected F32 {expected:?} on device {}, operands {:?}/{:?}",
            out_dims,
            out.dtype(),
            ctx.device_id(),
            a.device(),
            b.device()
        )));
    }
    apxinf_cuda_new::ops::gemm(ctx, GemmArgs::new(a, b, out))
        .map_err(|e| Error::Other(format!("whisper frontend gemm: {e}")))
}
