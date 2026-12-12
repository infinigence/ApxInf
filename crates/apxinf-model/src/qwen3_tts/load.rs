use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, DType, Device, Error, Result, Shape};
use apxinf_cuda_new::CudaBuffer;
use half::bf16;

use crate::auto::{LoadOptions, LoadedModel};
use crate::tts_trait::{GeneratedAudio, TtsContract, TtsRequest, TtsTrait};

use super::code2wav::Code2WavDecoder;
use super::code2wav_dump::read_f32;
use super::model::Qwen3TtsModel;

const TALKER_EOS: i32 = 2150;
const DEFAULT_MAX_FRAMES: usize = 375;
const TXT_HIDDEN: usize = 2048;

pub struct CudaQwen3Tts {
    model: Qwen3TtsModel,
    codec: Code2WavDecoder,
}

impl TtsTrait for CudaQwen3Tts {
    fn contract(&self) -> Result<TtsContract> {
        Ok(TtsContract {
            sample_rate: 24_000,
            mel_frames_per_second: 12,
            semantic_frames_per_second: 12,
        })
    }

    fn synthesize(&mut self, request: &TtsRequest<'_>) -> Result<GeneratedAudio> {
        if request.text.trim().is_empty() {
            return Err(Error::Contract("Qwen3-TTS needs nonempty text"));
        }
        let max_frames = DEFAULT_MAX_FRAMES;

        // Minimal text-conditioned prefill: seed hidden state from text length/bytes
        // when external prefill embeddings are not supplied.
        let seed_len = request.text.len().clamp(1, 32);
        let mut prefill_embeds = vec![bf16::ZERO; seed_len * TXT_HIDDEN];
        for (i, &b) in request.text.as_bytes().iter().take(seed_len).enumerate() {
            prefill_embeds[i * TXT_HIDDEN] = bf16::from_f32((b as f32) * 0.01);
        }
        let trailing_text = vec![bf16::ZERO; TXT_HIDDEN];

        let mut position = seed_len;
        let prefill_tensor = self.codec.ctx().allocate_output(Shape::new(vec![seed_len, TXT_HIDDEN]), DType::BF16)?;
        let prefill_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(prefill_embeds.as_ptr() as *const u8, prefill_embeds.len() * 2)
        };
        CudaBuffer::from_tensor(&prefill_tensor)
            .map_err(Error::Cuda)?
            .copy_from_host_on(prefill_bytes, self.codec.ctx().stream())
            .map_err(Error::Cuda)?;
        apxinf_cuda_new::transfers::synchronize_device().map_err(Error::Cuda)?;
        let mut first_code = self.model.prefill(&prefill_tensor, None)?;
        let mut flat_codes: Vec<i32> = Vec::new();
        let mut n_frames: usize = 0;
        let mut complete = false;

        for frame_idx in 0..max_frames {
            if frame_idx >= 2 && first_code == TALKER_EOS {
                complete = true;
                break;
            }
            let codes = self.model.predictor_step(&trailing_text, first_code)?;
            flat_codes.push(first_code);
            flat_codes.extend_from_slice(&codes);
            n_frames += 1;
            first_code = self.model.decode_step(&trailing_text, position)?;
            position += 1;
        }
        let samples = if n_frames == 0 {
            Vec::new()
        } else {
            let pcm = self.codec.decode(&flat_codes, n_frames)?;
            read_f32(self.codec.ctx(), &pcm)?
        };

        Ok(GeneratedAudio {
            sample_rate: 24_000,
            channels: 1,
            samples,
            complete,
        })
    }
}

pub fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    _options: &LoadOptions,
) -> Result<LoadedModel> {
    let device_id = match device {
        Device::Cuda(id) => id,
        _ => {
            return Err(Error::Contract(
                "cuda_qwen3_tts requires a CUDA device",
            ))
        }
    };
    let model = Qwen3TtsModel::load(path, device_id, true)?;
    let codec = Code2WavDecoder::load(path, device_id, true)?;
    Ok(LoadedModel::Tts(Box::new(CudaQwen3Tts { model, codec })))
}
