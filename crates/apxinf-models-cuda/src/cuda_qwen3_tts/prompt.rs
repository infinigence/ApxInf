use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{CudaContext, ops, transfers};
use apxinf_tokenizer::Tokenizer;
use serde::Deserialize;

use super::config::{CODEC_VOCAB, FRAME_CODES, KV_CAPACITY, TEXT_VOCAB, TXT_HIDDEN};
use super::decoder::view_rows;
use super::model::Qwen3TtsModel;

#[derive(Deserialize)]
struct Config {
    tts_model_type: String,
    tts_bos_token_id: i32,
    tts_eos_token_id: i32,
    tts_pad_token_id: i32,
    talker_config: CodecConfig,
}

#[derive(Deserialize)]
struct CodecConfig {
    codec_bos_id: i32,
    codec_eos_token_id: usize,
    codec_pad_id: i32,
    codec_think_id: i32,
    codec_nothink_id: i32,
    codec_think_bos_id: i32,
    codec_think_eos_id: i32,
    codec_language_id: HashMap<String, i32>,
}

/// Component for the Base checkpoint's non-streaming in-context prompt.
/// Speaker and code inputs are internal CUDA encoder outputs, not TTS request fields.
pub struct BasePromptBuilder {
    config: Config,
    tokenizer: Tokenizer,
}

pub struct BasePrompt {
    pub prefill: Tensor,
    pub trailing_text: Tensor,
}

fn invalid(message: &str) -> Error {
    Error::Other(format!("invalid Qwen3-TTS Base prompt: {message}"))
}

pub(super) struct PromptTokens {
    text: Tensor,
    codec: Tensor,
}

pub(super) struct PromptInputs {
    text: Tensor,
    codec: Tensor,
}

impl PromptTokens {
    pub(super) fn token_counts(&self) -> (usize, usize) {
        (self.text.shape().numel(), self.codec.shape().numel())
    }

    pub(super) fn prefill_rows(&self, reference_frames: usize) -> Result<usize> {
        prefill_rows(self.token_counts(), reference_frames)
    }

    pub(super) fn upload(&self, ctx: &CudaContext) -> Result<PromptInputs> {
        let inputs = PromptInputs {
            text: ctx.allocate_output(self.text.shape().clone(), DType::I32)?,
            codec: ctx.allocate_output(self.codec.shape().clone(), DType::I32)?,
        };
        inputs.publish(ctx, self)?;
        Ok(inputs)
    }
}

impl PromptInputs {
    pub(super) fn token_counts(&self) -> (usize, usize) {
        (self.text.shape().numel(), self.codec.shape().numel())
    }

    pub(super) fn prefill_rows(&self, reference_frames: usize) -> Result<usize> {
        prefill_rows(self.token_counts(), reference_frames)
    }

    pub(super) fn publish(&self, ctx: &CudaContext, tokens: &PromptTokens) -> Result<()> {
        if self.text.shape() != tokens.text.shape() || self.codec.shape() != tokens.codec.shape() {
            return Err(invalid(
                "token counts do not match the prompt input buffers",
            ));
        }
        transfers::copy_cpu_to_cuda_on(ctx, &tokens.text, &self.text)?;
        transfers::copy_cpu_to_cuda_on(ctx, &tokens.codec, &self.codec)
    }
}

fn prefill_rows((text, codec): (usize, usize), reference_frames: usize) -> Result<usize> {
    let total = text + codec - 1 + reference_frames;
    if total >= KV_CAPACITY {
        return Err(invalid("prompt must leave space in the KV cache"));
    }
    Ok(total)
}

impl BasePromptBuilder {
    pub fn load(directory: &Path) -> Result<Self> {
        let raw = std::fs::read(directory.join("config.json"))
            .map_err(|e| Error::Other(format!("read Qwen3-TTS config: {e}")))?;
        let config: Config = serde_json::from_slice(&raw)
            .map_err(|e| Error::Other(format!("parse Qwen3-TTS config: {e}")))?;
        let codec = &config.talker_config;
        if config.tts_model_type != "base"
            || !(super::config::PRED_VOCAB..CODEC_VOCAB).contains(&codec.codec_eos_token_id)
            || [
                config.tts_bos_token_id,
                config.tts_eos_token_id,
                config.tts_pad_token_id,
            ]
            .iter()
            .any(|&id| !(0..TEXT_VOCAB as i32).contains(&id))
            || [
                codec.codec_bos_id,
                codec.codec_pad_id,
                codec.codec_think_id,
                codec.codec_nothink_id,
                codec.codec_think_bos_id,
                codec.codec_think_eos_id,
            ]
            .iter()
            .chain(codec.codec_language_id.values())
            .any(|&id| !(0..CODEC_VOCAB as i32).contains(&id))
        {
            return Err(invalid("checkpoint type or special token domain"));
        }
        Ok(Self {
            config,
            tokenizer: Tokenizer::from_qwen2_vocab(directory)?,
        })
    }

    pub(super) fn codec_eos(&self) -> usize {
        self.config.talker_config.codec_eos_token_id
    }

    pub fn build(
        &self,
        model: &Qwen3TtsModel,
        text: &str,
        reference_text: &str,
        language: &str,
        speaker: &Tensor,
        reference_codes: &Tensor,
    ) -> Result<BasePrompt> {
        let tokens = self.tokenize(text, reference_text, language)?;
        let inputs = tokens.upload(model.prompt_context())?;
        self.build_device(model, &inputs, speaker, reference_codes)
    }

    pub(super) fn tokenize(
        &self,
        text: &str,
        reference_text: &str,
        language: &str,
    ) -> Result<PromptTokens> {
        let TextIds { role, content } = self.text_ids(text, reference_text)?;
        let cfg = &self.config;
        let codec = &cfg.talker_config;
        let lang = language.to_ascii_lowercase();
        let tags = if lang == "auto" {
            vec![
                codec.codec_nothink_id,
                codec.codec_think_bos_id,
                codec.codec_think_eos_id,
            ]
        } else {
            let id = *codec
                .codec_language_id
                .get(&lang)
                .ok_or_else(|| invalid("unsupported language"))?;
            vec![
                codec.codec_think_id,
                codec.codec_think_bos_id,
                id,
                codec.codec_think_eos_id,
            ]
        };
        let mut text_ids = role.to_vec();
        text_ids.extend([cfg.tts_pad_token_id, cfg.tts_bos_token_id]);
        text_ids.extend(content);
        text_ids.push(cfg.tts_eos_token_id);
        let mut tag_ids = tags;
        tag_ids.extend([codec.codec_pad_id, codec.codec_bos_id]);
        Ok(PromptTokens {
            text: Tensor::from_i32(vec![text_ids.len()], &text_ids)?,
            codec: Tensor::from_i32(vec![tag_ids.len()], &tag_ids)?,
        })
    }

    pub(super) fn build_device(
        &self,
        model: &Qwen3TtsModel,
        inputs: &PromptInputs,
        speaker: &Tensor,
        reference_codes: &Tensor,
    ) -> Result<BasePrompt> {
        let ctx = model.prompt_context();
        let device = Device::Cuda(ctx.device_id());
        let &[frames, groups] = reference_codes.shape().dims() else {
            return Err(invalid("reference codes must have shape [frames, groups]"));
        };
        if frames == 0
            || frames >= KV_CAPACITY
            || groups != FRAME_CODES
            || reference_codes.dtype() != DType::I32
            || reference_codes.device() != device
            || speaker.shape().dims() != [1, TXT_HIDDEN]
            || speaker.dtype() != DType::BF16
            || speaker.device() != device
        {
            return Err(invalid("reference encoder output shape, dtype or device"));
        }
        let text_rows = inputs.text.shape().numel() - 5;
        let tag_rows = inputs.codec.shape().numel() - 2;
        let total = inputs.prefill_rows(frames)?;
        let projected = model.project_text_ids(&inputs.text)?;
        let pad = view_rows(&projected, 3, 1, TXT_HIDDEN)?;
        let bos = view_rows(&projected, 4, 1, TXT_HIDDEN)?;
        let codec_rows = model.embed_codec_ids(&inputs.codec)?;
        let prefill = ctx.allocate_output(Shape::new(vec![total, TXT_HIDDEN]), DType::BF16)?;
        let mut offset = 0;
        let mut append = |input: &Tensor, add: Option<&Tensor>| -> Result<()> {
            let rows = input.shape().dims()[0];
            let dst = view_rows(&prefill, offset, rows, TXT_HIDDEN)?;
            offset += rows;
            match add {
                Some(bias) => ops::elementwise_add(ctx, input, bias, &dst),
                None => transfers::copy_cuda_to_cuda(ctx, input, &dst),
            }
        };
        append(&view_rows(&projected, 0, 3, TXT_HIDDEN)?, None)?;
        for i in 0..tag_rows {
            append(&view_rows(&codec_rows, i, 1, TXT_HIDDEN)?, Some(&pad))?;
        }
        append(speaker, Some(&pad))?;
        let codec_pad = view_rows(&codec_rows, tag_rows, 1, TXT_HIDDEN)?;
        append(&codec_pad, Some(&bos))?;
        for i in 0..text_rows {
            append(
                &view_rows(&projected, 5 + i, 1, TXT_HIDDEN)?,
                Some(&codec_pad),
            )?;
        }
        append(
            &view_rows(&codec_rows, tag_rows + 1, 1, TXT_HIDDEN)?,
            Some(&pad),
        )?;
        let codes = reference_codes.reshape(Shape::new(vec![frames * groups]))?;
        for i in 0..frames {
            let frame = super::code_predictor::view_i32(&codes, i * groups, groups)?;
            append(&model.frame_feedback_device(&frame, &pad)?, None)?;
        }
        debug_assert_eq!(offset, total);
        Ok(BasePrompt {
            prefill,
            trailing_text: pad,
        })
    }

    fn text_ids(&self, text: &str, reference_text: &str) -> Result<TextIds> {
        if text.trim().is_empty() || reference_text.trim().is_empty() {
            return Err(invalid("text and reference text must be nonempty"));
        }
        let role = self.tokenizer.encode("<|im_start|>assistant\n")?;
        let end = self.tokenizer.encode("<|im_end|>\n")?;
        if role.len() != 3 || end.len() != 2 {
            return Err(invalid("unexpected chat control token layout"));
        }
        let input = self.tokenizer.encode(&format!(
            "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ))?;
        let reference = self.tokenizer.encode(&format!(
            "<|im_start|>assistant\n{reference_text}<|im_end|>\n"
        ))?;
        let requested = input
            .strip_prefix(role.as_slice())
            .and_then(|ids| ids.strip_suffix([end.as_slice(), role.as_slice()].concat().as_slice()))
            .ok_or_else(|| invalid("unexpected synthesis text token layout"))?;
        let reference = reference
            .strip_prefix(role.as_slice())
            .and_then(|ids| ids.strip_suffix(end.as_slice()))
            .ok_or_else(|| invalid("unexpected reference text token layout"))?;
        if requested.is_empty()
            || reference.is_empty()
            || requested.len() + reference.len() >= KV_CAPACITY
            || role
                .iter()
                .chain(reference)
                .chain(requested)
                .any(|&id| id >= TEXT_VOCAB as u32)
        {
            return Err(invalid("text token count or domain"));
        }
        Ok(TextIds {
            role: [role[0] as i32, role[1] as i32, role[2] as i32],
            content: reference
                .iter()
                .chain(requested)
                .map(|&id| id as i32)
                .collect(),
        })
    }
}

struct TextIds {
    role: [i32; 3],
    content: Vec<i32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA and an official non-streaming ICL prompt fixture"]
    fn base_prompt_matches_official() -> Result<()> {
        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (fixture, metadata) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("load prompt fixture: {e}")))?;
        let text = &metadata["text"];
        let transcript = &metadata["reference_text"];
        let language = &metadata["language"];
        let checkpoint = Path::new(&checkpoint);
        let model = Qwen3TtsModel::load(checkpoint, 0, false)?;
        let builder = BasePromptBuilder::load(checkpoint)?;
        let ctx = model.prompt_context();
        let speaker = transfers::to_cuda_on(ctx, &fixture["speaker"])?;
        let codes = transfers::to_cuda_on(ctx, &fixture["reference_codes"])?;
        assert!(
            builder
                .build(&model, "", transcript.trim(), "chinese", &speaker, &codes)
                .is_err()
        );
        let prompt = builder.build(&model, text, transcript, language, &speaker, &codes)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        check_bf16("prefill", &prompt.prefill, &fixture["prefill"])?;
        check_bf16(
            "trailing_text",
            &prompt.trailing_text,
            &fixture["trailing_text"],
        )
    }

    #[test]
    #[ignore = "requires CUDA and an official voice-clone fixture"]
    fn speaker_embedding_matches_official() -> Result<()> {
        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture_path = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (fixture, _) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture_path))
            .map_err(|e| Error::Other(format!("load speaker fixture: {e}")))?;
        let (model, encoder) = Qwen3TtsModel::load_with_speaker(Path::new(&checkpoint), 0, false)?;
        let ctx = model.prompt_context();
        let waveform = transfers::to_cuda_on(ctx, &fixture["waveform"])?;
        let actual = encoder.encode(ctx, &waveform)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let expected = &fixture["speaker"];
        assert_eq!(actual.shape(), expected.shape());
        let actual = transfers::to_cpu(&actual)?;
        let mut dot = 0.0;
        let mut actual_norm = 0.0;
        let mut expected_norm = 0.0;
        for (&a, &b) in actual.as_bf16()?.iter().zip(expected.as_bf16()?) {
            let (a, b) = (f64::from(a.to_f32()), f64::from(b.to_f32()));
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite speaker embedding"
            );
            dot += a * b;
            actual_norm += a * a;
            expected_norm += b * b;
        }
        assert!(
            actual_norm > 0.0 && expected_norm > 0.0,
            "zero speaker embedding"
        );
        let cosine = dot / (actual_norm * expected_norm).sqrt();
        assert!(cosine >= 0.99, "speaker embedding cosine={cosine}");
        println!("[speaker-reference] cosine={cosine:.8}");
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and an official voice-clone fixture"]
    fn mimi_reference_codes_diagnostics() -> Result<()> {
        use super::super::code2wav::Code2WavDecoder;

        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture_path = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (fixture, _) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture_path))
            .map_err(|e| Error::Other(format!("load Mimi fixture: {e}")))?;
        let ctx =
            std::sync::Arc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
        let (_, encoder) = Code2WavDecoder::load_with_encoder(Path::new(&checkpoint), ctx.clone())?;
        let waveform = transfers::to_cuda_on(&ctx, &fixture["waveform"])?;
        let actual = encoder.encode(&ctx, &waveform)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let expected = &fixture["reference_codes"];
        assert_eq!(actual.shape(), expected.shape());
        let actual = transfers::to_cpu(&actual)?;
        let actual = actual.as_i32()?;
        let expected = expected.as_i32()?;
        let first = actual.iter().zip(expected).position(|(a, b)| a != b);
        let mismatches = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
        let total = actual.len();
        eprintln!("[mimi-reference] mismatches={mismatches} total={total} first={first:?}");
        for codes in [actual, expected] {
            assert!(
                codes.iter().all(|&code| (0..2048).contains(&code)),
                "invalid Mimi code"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, a real Base checkpoint and a voice-clone fixture"]
    fn reference_graph_replays_waveform_and_tokens() -> Result<()> {
        use super::super::{
            code2wav::Code2WavDecoder, mimi::MimiGeometry, speaker::SpeakerGeometry,
        };
        use apxinf_cuda_new::{ExecutionSession, PreparedPhase};

        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture_path = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (fixture, metadata) =
            apxinf_loader::safetensors::load_native_path(Path::new(&fixture_path))
                .map_err(|e| Error::Other(format!("load Base reference fixture: {e}")))?;
        let checkpoint = Path::new(&checkpoint);
        let (model, speaker) = Qwen3TtsModel::load_with_speaker(checkpoint, 0, false)?;
        let (_codec, encoder) =
            Code2WavDecoder::load_with_encoder(checkpoint, model.shared_context())?;
        let builder = BasePromptBuilder::load(checkpoint)?;
        let ctx = model.prompt_context();
        let original = &fixture["waveform"];
        let samples = original.as_f32()?.len();
        let silence = Tensor::from_f32(vec![samples], &vec![0.0; samples])?;
        let waveform = transfers::to_cuda_on(ctx, original)?;
        let speaker_geometry = SpeakerGeometry::new(ctx, samples)?;
        let mimi_geometry = MimiGeometry::new(ctx, samples)?;
        let tokens_a = builder.tokenize("A", &metadata["reference_text"], &metadata["language"])?;
        let tokens_b = builder.tokenize("B", &metadata["reference_text"], &metadata["language"])?;
        let inputs = tokens_a.upload(ctx)?;
        let phase_body = || -> Result<(Tensor, Tensor)> {
            let speaker = speaker
                .encode_with_geometry(ctx, &waveform, &speaker_geometry)
                .map_err(|e| Error::Other(format!("reference graph speaker: {e}")))?;
            let codes = encoder
                .encode_with_geometry(ctx, &waveform, &mimi_geometry)
                .map_err(|e| Error::Other(format!("reference graph Mimi: {e}")))?;
            let prompt = builder
                .build_device(&model, &inputs, &speaker, &codes)
                .map_err(|e| Error::Other(format!("reference graph prompt: {e}")))?;
            Ok((prompt.prefill, codes))
        };
        let session = ExecutionSession::with_capacity_pinning_prepared_buffers(
            512 * 1024 * 1024,
            ctx.device_id(),
        )?;
        let mut captured = None;
        let phase = PreparedPhase::prepare_and_capture(ctx, session, || {
            captured = Some(phase_body()?);
            Ok(())
        })?;
        assert!(phase.node_count()? > 0);
        let (prefill, codes) =
            captured.ok_or_else(|| invalid("reference graph outputs missing"))?;
        let read = |prefill: &Tensor, codes: &Tensor| -> Result<(Vec<u16>, Vec<i32>)> {
            ctx.synchronize().map_err(Error::Cuda)?;
            let prefill = transfers::to_cpu(prefill)?;
            let codes = transfers::to_cpu(codes)?;
            Ok((
                prefill.as_bf16()?.iter().map(|v| v.to_bits()).collect(),
                codes.as_i32()?.to_vec(),
            ))
        };
        let run = |samples: &Tensor, tokens: &PromptTokens| {
            transfers::copy_cpu_to_cuda_on(ctx, samples, &waveform)?;
            inputs.publish(ctx, tokens)?;
            phase.replay()?;
            read(&prefill, &codes)
        };
        let expected = encoder.encode(ctx, &waveform)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let expected = transfers::to_cpu(&expected)?;
        let first = run(original, &tokens_a)?;
        assert_eq!(first.1, expected.as_i32()?, "captured vs eager Mimi codes");
        let text_only = run(original, &tokens_b)?;
        assert_ne!(first.0, text_only.0);
        assert_eq!(first.1, text_only.1);
        let audio_only = run(&silence, &tokens_a)?;
        assert_ne!(first.0, audio_only.0);
        assert_ne!(first.1, audio_only.1);
        assert_eq!(first, run(original, &tokens_a)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, a real Base checkpoint and a voice-clone fixture"]
    fn base_auto_model_replays_real_inputs_without_request_leakage() -> Result<()> {
        use apxinf_model_api::{
            AutoModel, LoadOptions, LoadedModel, Qwen3TtsBaseInputs, TtsExtension, TtsRequest,
            TtsSampling,
        };

        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture_path = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (fixture, metadata) =
            apxinf_loader::safetensors::load_native_path(Path::new(&fixture_path))
                .map_err(|e| Error::Other(format!("load Base voice-clone fixture: {e}")))?;
        let mut model =
            AutoModel::load_model(Device::Cuda(0), &checkpoint, &LoadOptions::default())?;
        assert!(matches!(&model, LoadedModel::Tts(_)));
        assert_eq!(model.tts_mut()?.contract()?.sample_rate, 24_000);
        assert!(model.synthesize(&TtsRequest::default()).is_err());
        let request = TtsRequest {
            text: &metadata["text"],
            sampling: TtsSampling {
                top_k: Some(1),
                max_seconds: Some(0.25),
                language: Some(&metadata["language"]),
                ..TtsSampling::default()
            },
            extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                reference_text: &metadata["reference_text"],
                reference_audio_24k: fixture["waveform"].as_f32()?,
            }),
            ..TtsRequest::default()
        };
        let first = model.synthesize(&request)?;
        let workspace_bytes = env("APXINF_QWEN3TTS_GRAPH_WORKSPACE_BYTES")?
            .parse::<usize>()
            .map_err(|e| Error::Other(format!("invalid graph workspace size: {e}")))?;
        let plan = model
            .tts_mut()?
            .prepare_request(&request, workspace_bytes)?;
        assert_eq!(plan.spec().max_codec_frames, 3);
        assert_eq!(plan.run(&request)?, first);
        assert_eq!((first.sample_rate, first.channels), (24_000, 1));
        assert_eq!(
            first.samples.len(),
            (if first.complete { 2 } else { 3 }) * 1920
        );
        assert!(
            first
                .samples
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 1.0)
        );
        let other_text = format!("{}。再读一遍。", request.text);
        let other = model.synthesize(&TtsRequest {
            text: &other_text,
            ..request
        })?;
        assert_ne!(
            first.samples, other.samples,
            "target text should affect audio"
        );
        assert!(
            plan.run(&TtsRequest {
                text: &other_text,
                ..request
            })
            .is_err()
        );
        let TtsExtension::Qwen3TtsBase(inputs) = request.extension else {
            unreachable!("fixture request has Base conditioning");
        };
        let silence = vec![0.0; inputs.reference_audio_24k.len()];
        let changed = TtsRequest {
            extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                reference_audio_24k: &silence,
                ..inputs
            }),
            ..request
        };
        let changed_audio = plan.run(&changed)?;
        assert_ne!(first.samples, changed_audio.samples);
        assert_eq!(changed_audio, model.synthesize(&changed)?);
        assert_eq!(first, model.synthesize(&request)?);
        drop(model);
        assert_eq!(first, plan.run(&request)?);
        Ok(())
    }

    fn check_bf16(key: &str, actual: &Tensor, expected: &Tensor) -> Result<()> {
        assert_eq!(actual.shape(), expected.shape(), "{key}");
        let actual = transfers::to_cpu(actual)?;
        let mut signal = 0.0f64;
        let mut noise = 0.0f64;
        for (&a, &b) in actual.as_bf16()?.iter().zip(expected.as_bf16()?) {
            let a = f64::from(a.to_f32());
            let b = f64::from(b.to_f32());
            assert!(a.is_finite() && b.is_finite(), "{key}");
            signal += b * b;
            noise += (a - b).powi(2);
        }
        assert!(
            signal > 0.0 && noise <= 1e-4 * signal,
            "{key}: signal={signal}, noise={noise}"
        );
        Ok(())
    }
}
