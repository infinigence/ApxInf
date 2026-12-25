use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::whisper_frontend::{frames, log_clamp, magnitude, to_device};
use apxinf_cuda_new::{CudaContext, ops};

const N_FFT: usize = 1024;
pub(super) const HOP: usize = 256;
const PAD: usize = (N_FFT - HOP) / 2;
const BINS: usize = N_FFT / 2 + 1;
const MELS: usize = 128;
const SAMPLE_RATE: f64 = 24_000.0;

/// Reference ECAPA frontend: periodic Hann, magnitude STFT, Slaney mel, ln.
pub struct SpeakerFrontend {
    hann: Tensor,
    cos: Tensor,
    sin: Tensor,
    mel: Tensor,
}

impl SpeakerFrontend {
    pub fn load(ctx: &CudaContext) -> Result<Self> {
        let hann: Vec<f32> = (0..N_FFT)
            .map(|i| {
                (std::f64::consts::PI * i as f64 / N_FFT as f64)
                    .sin()
                    .powi(2) as f32
            })
            .collect();
        let mut cos = Vec::with_capacity(N_FFT * BINS);
        let mut sin = Vec::with_capacity(N_FFT * BINS);
        for i in 0..N_FFT {
            for k in 0..BINS {
                let (s, c) = (std::f64::consts::TAU * (i * k) as f64 / N_FFT as f64).sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }
        Ok(Self {
            hann: to_device(ctx, &[N_FFT], &hann)?,
            cos: to_device(ctx, &[N_FFT, BINS], &cos)?,
            sin: to_device(ctx, &[N_FFT, BINS], &sin)?,
            mel: to_device(ctx, &[BINS, MELS], &mel_filter())?,
        })
    }

    /// Accept a 24 kHz mono F32 waveform already on the context stream.
    pub fn run(&self, ctx: &CudaContext, waveform: &Tensor) -> Result<Tensor> {
        let &[samples] = waveform.shape().dims() else {
            return Err(Error::Other("speaker waveform must be a vector".into()));
        };
        if samples <= PAD
            || waveform.dtype() != DType::F32
            || waveform.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other("invalid Qwen3-TTS speaker waveform".into()));
        }
        let rows = samples / HOP;
        let allocate = |cols, dtype| ctx.allocate_output(Shape::new(vec![rows, cols]), dtype);
        let mut windowed = allocate(N_FFT, DType::F32)?;
        frames(ctx, waveform, &self.hann, &mut windowed, N_FFT, HOP, PAD)?;
        let mut re = allocate(BINS, DType::F32)?;
        let mut im = allocate(BINS, DType::F32)?;
        ops::gemm(ctx, ops::GemmArgs::new(&windowed, &self.cos, &mut re))?;
        ops::gemm(ctx, ops::GemmArgs::new(&windowed, &self.sin, &mut im))?;
        let mut spectrum = allocate(BINS, DType::F32)?;
        magnitude(ctx, &re, &im, &mut spectrum)?;
        let mut mel = allocate(MELS, DType::F32)?;
        ops::gemm(ctx, ops::GemmArgs::new(&spectrum, &self.mel, &mut mel))?;
        let mut log_mel = allocate(MELS, DType::F32)?;
        log_clamp(ctx, &mel, &mut log_mel, 1e-5)?;
        let output = allocate(MELS, DType::BF16)?;
        ops::quantization::cast(ctx, &log_mel, &output)?;
        Ok(output)
    }
}

fn mel_filter() -> Vec<f32> {
    let log_step = 6.4_f64.ln() / 27.0;
    let max_mel = 15.0 + (SAMPLE_RATE / 2_000.0).ln() / log_step;
    let knots: Vec<f64> = (0..MELS + 2)
        .map(|i| {
            let m = max_mel * i as f64 / (MELS + 1) as f64;
            if m < 15.0 {
                m * (200.0 / 3.0)
            } else {
                1000.0 * (log_step * (m - 15.0)).exp()
            }
        })
        .collect();
    let mut matrix = Vec::with_capacity(BINS * MELS);
    for k in 0..BINS {
        let hz = k as f64 * SAMPLE_RATE / N_FFT as f64;
        for knot in knots.windows(3) {
            let rise = (hz - knot[0]) / (knot[1] - knot[0]);
            let fall = (knot[2] - hz) / (knot[2] - knot[1]);
            matrix.push((rise.min(fall).max(0.0) * (2.0 / (knot[2] - knot[0]))) as f32);
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_cuda_new::transfers;
    use std::path::Path;

    #[test]
    #[ignore = "requires CUDA and an official speaker mel fixture"]
    fn speaker_mel_matches_official() -> Result<()> {
        let path = std::env::var("APXINF_QWEN3TTS_SPEAKER_MEL_FIXTURE")
            .map_err(|e| Error::Other(e.to_string()))?;
        let (fixture, _) = apxinf_loader::safetensors::load_native_path(Path::new(&path))
            .map_err(|e| Error::Other(format!("load speaker fixture: {e}")))?;
        let waveform = fixture.get("waveform").expect("fixture waveform");
        let expected = fixture.get("mel").expect("fixture mel");
        let ctx = CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?;
        let frontend = SpeakerFrontend::load(&ctx)?;
        assert!(frontend.run(&ctx, waveform).is_err());
        let waveform = transfers::to_cuda_on(&ctx, waveform)?;
        let actual = frontend.run(&ctx, &waveform)?;
        assert_eq!(actual.shape(), expected.shape());
        ctx.synchronize().map_err(Error::Cuda)?;
        let actual = transfers::to_cpu(&actual)?;
        let mut max_error = 0.0f32;
        let mut squared_error = 0.0f64;
        let values = actual.as_bf16()?;
        for (&actual, &expected) in values.iter().zip(expected.as_bf16()?) {
            let error = (actual.to_f32() - expected.to_f32()).abs();
            assert!(error.is_finite());
            max_error = max_error.max(error);
            squared_error += f64::from(error).powi(2);
        }
        let rmse = (squared_error / values.len() as f64).sqrt();
        assert!(
            max_error <= 0.125 && rmse <= 0.01,
            "max={max_error}, rmse={rmse}"
        );
        Ok(())
    }
}
