use std::cell::RefCell;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{CudaBuffer, CudaContext, ExecutionSession, ops::sampling, transfers};

use super::code_predictor::view_i32;
use super::code2wav::Code2WavDecoder;
#[cfg(test)]
use super::code2wav::DecodeIndices;
use super::code2wav_config::{CHUNK_SIZE, LEFT_CONTEXT};
use super::code2wav_dump::read_f32;
use super::config::{FRAME_CODES, KV_CAPACITY, PRED_VOCAB};
use super::mimi::{MimiEncoder, MimiGeometry};
use super::model::{FixedTalker, Qwen3TtsModel};
use super::prompt::{BasePrompt, BasePromptBuilder, PromptInputs};
use super::speaker::{SpeakerEncoder, SpeakerGeometry};
use apxinf_model_api::tts_trait::{GeneratedAudio, TtsRequestSpec};

pub(super) const SAMPLE_RATE: u32 = 24_000;

pub(super) struct BaseModel {
    talker: Qwen3TtsModel,
    speaker: SpeakerEncoder,
    encoder: MimiEncoder,
    codec: Code2WavDecoder,
    prompt: BasePromptBuilder,
}

#[derive(Clone, Copy)]
pub(super) struct BaseRequest<'a> {
    pub text: &'a str,
    pub reference_text: &'a str,
    pub reference_audio: &'a [f32],
    pub language: &'a str,
    pub frame_budget: usize,
    pub repetition_penalty: f32,
}

impl BaseModel {
    #[cfg(test)]
    pub(super) fn load(directory: &Path, device_id: usize, autotune: bool) -> Result<Self> {
        Self::load_with_recipe_options(directory, device_id, autotune, None)
    }

    pub(super) fn load_with_recipe_options(
        directory: &Path,
        device_id: usize,
        autotune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        let prompt = BasePromptBuilder::load(directory)?;
        let (talker, speaker) = Qwen3TtsModel::load_with_speaker_and_recipe_options(
            directory,
            device_id,
            autotune,
            recipe_cache_dir,
        )?;
        let (codec, encoder) =
            Code2WavDecoder::load_with_encoder(directory, talker.shared_context())?;
        Ok(Self {
            talker,
            speaker,
            encoder,
            codec,
            prompt,
        })
    }

    #[cfg(test)]
    pub(super) fn prompt_context(&self) -> &CudaContext {
        self.talker.prompt_context()
    }

    fn validate(request: &BaseRequest<'_>) -> Result<()> {
        let samples = request.reference_audio;
        if samples.len() < 1280
            || samples.len().div_ceil(1920) >= KV_CAPACITY
            || !samples
                .iter()
                .all(|sample| sample.is_finite() && sample.abs() <= 1.0)
            || request.frame_budget == 0
            || request.frame_budget > KV_CAPACITY
            || !request.repetition_penalty.is_finite()
            || request.repetition_penalty <= 0.0
        {
            return Err(Error::Other(
                "invalid Qwen3-TTS Base waveform or generation profile".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn generate(&self, request: BaseRequest<'_>) -> Result<GeneratedAudio> {
        self.generate_inner(request).map(|(audio, _)| audio)
    }

    #[cfg(test)]
    pub(super) fn generate_with_steps(
        &self,
        request: BaseRequest<'_>,
    ) -> Result<(GeneratedAudio, usize)> {
        self.generate_inner(request)
    }

    fn generate_inner(&self, request: BaseRequest<'_>) -> Result<(GeneratedAudio, usize)> {
        Self::validate(&request)?;
        let samples = request.reference_audio;
        let words = self
            .prompt
            .tokenize(request.text, request.reference_text, request.language)?;
        let budget = request.frame_budget;
        validate_generation_capacity(words.prefill_rows(samples.len().div_ceil(1920))?, budget)?;
        let ctx = self.talker.prompt_context();
        let shape = Shape::new(vec![samples.len()]);
        let waveform = ctx.allocate_output(shape.clone(), DType::F32)?;
        transfers::copy_cpu_to_cuda_on(ctx, &Tensor::from_f32(shape, samples)?, &waveform)?;
        let speaker = self.speaker.encode(ctx, &waveform)?;
        let reference = self.encoder.encode(ctx, &waveform)?;
        let inputs = words.upload(ctx)?;
        let prompt = self
            .prompt
            .build_device(&self.talker, &inputs, &speaker, &reference)?;
        let reference_frames = reference.shape().dims()[0];
        let buffers = GenerationBuffers::new(ctx, reference_frames, budget)?;
        let executed_steps =
            self.generate_codes(&reference, &prompt, &buffers, request.repetition_penalty)?;
        let audio = self.finish(&buffers, |chunk| self.codec.decode_device_codes(chunk))?;
        Ok((audio, executed_steps))
    }

    pub(super) fn capture_generation(
        &self,
        request: &BaseRequest<'_>,
        workspace_bytes: usize,
    ) -> Result<PreparedGeneration> {
        Self::validate(request)?;
        let samples = request.reference_audio;
        let ctx = self.talker.prompt_context();
        let words = self
            .prompt
            .tokenize(request.text, request.reference_text, request.language)?;
        let reference_frames = samples.len().div_ceil(1920);
        let rows = words.prefill_rows(reference_frames)?;
        let budget = request.frame_budget;
        validate_generation_capacity(rows, budget)?;
        let inputs = words.upload(ctx)?;
        let mut talker = FixedTalker::new(ctx, rows, budget)?;
        let waveform =
            transfers::to_cuda_on(ctx, &Tensor::from_f32(vec![samples.len()], samples)?)?;
        let speaker_geometry = SpeakerGeometry::new(ctx, samples.len())?;
        let mimi_geometry = MimiGeometry::new(ctx, samples.len())?;
        let buffers = GenerationBuffers::new(ctx, reference_frames, budget)?;
        let session = ExecutionSession::with_capacity_pinning_prepared_buffers(
            workspace_bytes,
            ctx.device_id(),
        )?;
        let build_prompt = || {
            let speaker = self
                .speaker
                .encode_with_geometry(ctx, &waveform, &speaker_geometry)
                .map_err(|e| Error::Other(format!("fixed speaker encoder: {e}")))?;
            let reference = self
                .encoder
                .encode_with_geometry(ctx, &waveform, &mimi_geometry)
                .map_err(|e| Error::Other(format!("fixed Mimi encoder: {e}")))?;
            let prompt = self
                .prompt
                .build_device(&self.talker, &inputs, &speaker, &reference)
                .map_err(|e| Error::Other(format!("fixed Talker prompt: {e}")))?;
            Ok::<_, Error>((reference, prompt))
        };
        let decode = talker.bind_device_position()?;
        let capture_talker = RefCell::new(&mut talker);
        let predicate = ctx.allocate_output(vec![1].into(), DType::I32)?;
        let trailing =
            ctx.allocate_output(vec![1, super::config::TXT_HIDDEN].into(), DType::BF16)?;
        let generated = view_i32(
            &buffers.codes,
            reference_frames * FRAME_CODES,
            budget * FRAME_CODES,
        )?
        .reshape(vec![budget, FRAME_CODES])?;
        let publish = |talker: &mut FixedTalker, hidden: &Tensor, logits: &Tensor| {
            sampling::greedy_audio(
                ctx,
                sampling::GreedyAudioArgs {
                    logits,
                    seen: &buffers.seen,
                    state: &buffers.state,
                    token: &buffers.token,
                    eos: self.prompt.codec_eos(),
                    min_frames_for_eos: 2,
                    repetition_penalty: request.repetition_penalty,
                },
            )?;
            let frame = talker.predict(&self.talker, hidden, &buffers.token)?;
            sampling::publish_audio_frame(
                ctx,
                &frame,
                &buffers.state,
                &generated,
                &decode,
                &predicate,
                rows,
            )
        };
        let prefix = || {
            let (reference, prompt) = build_prompt()?;
            self.reset_generation(&reference, &buffers)?;
            transfers::copy_cuda_to_cuda(ctx, &prompt.trailing_text, &trailing)?;
            let mut talker = capture_talker.borrow_mut();
            let (hidden, logits) = talker.prefill(&self.talker, &prompt.prefill)?;
            publish(&mut talker, &hidden, &logits)
        };
        let body = || {
            if budget == 1 {
                return Ok(());
            }
            let mut talker = capture_talker.borrow_mut();
            let input = self
                .talker
                .frame_feedback_device(&talker.last_frame(), &trailing)?;
            let (hidden, logits) = talker.decode_device_position(&self.talker, &input, rows)?;
            publish(&mut talker, &hidden, &logits)
        };
        let body_session = ExecutionSession::with_capacity_pinning_prepared_buffers(
            workspace_bytes,
            ctx.device_id(),
        )?;
        session.prepare(prefix)?;
        body_session.prepare(body)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let graph = apxinf_cuda_new::capture_while(
            ctx,
            &predicate,
            || session.run(prefix),
            || body_session.run(body),
        )?;
        let (text_tokens, conditioning_tokens) = inputs.token_counts();
        Ok(PreparedGeneration {
            spec: TtsRequestSpec {
                text_tokens,
                conditioning_tokens,
                reference_audio_samples: samples.len(),
                max_codec_frames: budget,
                repetition_penalty_bits: request.repetition_penalty.to_bits(),
            },
            graph,
            waveform,
            inputs,
            buffers,
            _talker: talker,
            _speaker_geometry: speaker_geometry,
            _mimi_geometry: mimi_geometry,
        })
    }

    fn reset_generation(&self, reference: &Tensor, buffers: &GenerationBuffers) -> Result<()> {
        let ctx = self.talker.prompt_context();
        let elements = buffers.reference_frames * FRAME_CODES;
        transfers::copy_cuda_to_cuda(
            ctx,
            &reference.reshape(vec![elements])?,
            &view_i32(&buffers.codes, 0, elements)?,
        )?;
        for tensor in [&buffers.seen, &buffers.state] {
            CudaBuffer::from_tensor(tensor)
                .map_err(Error::Cuda)?
                .zero_async(ctx.stream())
                .map_err(Error::Cuda)?;
        }
        Ok(())
    }

    fn generate_codes(
        &self,
        reference: &Tensor,
        prompt: &BasePrompt,
        buffers: &GenerationBuffers,
        repetition_penalty: f32,
    ) -> Result<usize> {
        let ctx = self.talker.prompt_context();
        let prefill_rows = prompt.prefill.shape().dims()[0];
        let GenerationBuffers {
            codes,
            state,
            seen,
            token,
            budget,
            reference_frames,
        } = buffers;
        self.reset_generation(reference, buffers)?;
        let (mut hidden, mut logits) = self.talker.prefill_logits(&prompt.prefill)?;
        let mut executed_steps = 0usize;
        for step in 0..*budget {
            sampling::greedy_audio(
                ctx,
                sampling::GreedyAudioArgs {
                    logits: &logits,
                    seen,
                    state,
                    token,
                    eos: self.prompt.codec_eos(),
                    min_frames_for_eos: 2,
                    repetition_penalty,
                },
            )?;
            if read_step_stopped(ctx, state)? {
                break;
            }
            executed_steps += 1;
            let frame = self.talker.predictor_step_device(&hidden, token)?;
            transfers::copy_cuda_to_cuda(
                ctx,
                &frame,
                &view_i32(codes, (reference_frames + step) * FRAME_CODES, FRAME_CODES)?,
            )?;
            if step + 1 < *budget {
                let input = self
                    .talker
                    .frame_feedback_device(&frame, &prompt.trailing_text)?;
                (hidden, logits) = self.talker.decode_logits(&input, prefill_rows + step)?;
            }
        }
        Ok(executed_steps)
    }

    fn finish(
        &self,
        buffers: &GenerationBuffers,
        mut decode: impl FnMut(&Tensor) -> Result<Tensor>,
    ) -> Result<GeneratedAudio> {
        let ctx = self.talker.prompt_context();
        let GenerationBuffers {
            codes,
            state,
            budget,
            reference_frames,
            ..
        } = buffers;
        let (budget, reference_frames) = (*budget, *reference_frames);
        let (valid, complete) = read_generation_status(ctx, state, budget)?;
        // Only length and stop status cross to host here. The codec sees the
        // exact sequence length, so padding cannot change the final chunk's
        // dispatch or waveform. Reference and generated codes stay on device.
        let mut pcm = Vec::with_capacity(self.codec.samples(valid));
        for chunk in codec_chunks(reference_frames, valid) {
            let indices = view_i32(codes, chunk.begin * FRAME_CODES, chunk.frames * FRAME_CODES)?
                .reshape(Shape::new(vec![chunk.frames, FRAME_CODES]))?;
            let waveform = decode(&indices)?;
            let skip = self.codec.samples(chunk.skip);
            let keep = self.codec.samples(chunk.frames - chunk.skip);
            let bytes = DType::BF16.size_in_bytes();
            let output = CudaBuffer::from_tensor(&waveform)
                .map_err(Error::Cuda)?
                .view(skip * bytes, keep * bytes)
                .map_err(Error::Cuda)?
                .as_tensor(Shape::new(vec![keep]), DType::BF16)
                .map_err(Error::Cuda)?;
            pcm.extend(read_f32(ctx, &output)?);
        }
        if pcm.len() != self.codec.samples(valid) {
            return Err(Error::Other("unexpected Qwen3-TTS PCM length".into()));
        }
        finish_pcm(pcm, complete)
    }
}

fn read_generation_metadata(ctx: &CudaContext, state: &Tensor) -> Result<[i32; 2]> {
    if state.dtype() != DType::I32 || state.shape().dims() != [2] {
        return Err(Error::Other("invalid Qwen3-TTS output metadata".into()));
    }
    let mut bytes = [0u8; 8];
    CudaBuffer::from_tensor(state)
        .map_err(Error::Cuda)?
        .copy_to_host_on(&mut bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    let frames = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let stop = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    Ok([frames, stop])
}

fn read_step_stopped(ctx: &CudaContext, state: &Tensor) -> Result<bool> {
    let [_, stop] = read_generation_metadata(ctx, state)?;
    Ok(stop != 0)
}

fn read_generation_status(
    ctx: &CudaContext,
    state: &Tensor,
    budget: usize,
) -> Result<(usize, bool)> {
    let [frames, stop] = read_generation_metadata(ctx, state)?;
    let frames = usize::try_from(frames).unwrap_or(0);
    match stop {
        0 if frames == budget => Ok((frames, false)),
        1 if (2..budget).contains(&frames) => Ok((frames, true)),
        _ => Err(Error::Other(
            "Qwen3-TTS did not produce valid audio logits".into(),
        )),
    }
}

fn finish_pcm(pcm: Vec<f32>, complete: bool) -> Result<GeneratedAudio> {
    if !pcm.iter().all(|sample| sample.is_finite()) {
        return Err(Error::Other("Qwen3-TTS produced non-finite PCM".into()));
    }
    Ok(GeneratedAudio {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: pcm,
        complete,
    })
}

#[derive(Debug, PartialEq, Eq)]
struct CodecChunk {
    begin: usize,
    frames: usize,
    skip: usize,
}

fn codec_chunks(reference: usize, valid: usize) -> impl Iterator<Item = CodecChunk> {
    let end = reference + valid;
    let first = reference / CHUNK_SIZE * CHUNK_SIZE;
    (first..end)
        .step_by(CHUNK_SIZE)
        .filter(move |&start| start.max(reference) < end)
        .map(move |start| {
            let begin = start.saturating_sub(LEFT_CONTEXT);
            CodecChunk {
                begin,
                frames: (start + CHUNK_SIZE).min(end) - begin,
                skip: start.max(reference) - begin,
            }
        })
}

fn validate_generation_capacity(prefill_rows: usize, budget: usize) -> Result<()> {
    if prefill_rows == 0
        || prefill_rows >= KV_CAPACITY
        || budget == 0
        || budget - 1 > KV_CAPACITY - prefill_rows
    {
        return Err(Error::Other(
            "Qwen3-TTS Base prompt and requested duration exceed the KV cache profile".into(),
        ));
    }
    Ok(())
}

struct GenerationBuffers {
    codes: Tensor,
    seen: Tensor,
    state: Tensor,
    token: Tensor,
    reference_frames: usize,
    budget: usize,
}

impl GenerationBuffers {
    fn new(ctx: &CudaContext, reference_frames: usize, budget: usize) -> Result<Self> {
        let alloc = |elements, dtype| ctx.allocate_output(Shape::new(vec![elements]), dtype);
        Ok(Self {
            codes: alloc((reference_frames + budget) * FRAME_CODES, DType::I32)?,
            seen: alloc(PRED_VOCAB, DType::I8)?,
            state: alloc(2, DType::I32)?,
            token: alloc(1, DType::I32)?,
            reference_frames,
            budget,
        })
    }
}

#[cfg(test)]
struct CodecPlan {
    phase: apxinf_cuda_new::PreparedPhase,
    indices: DecodeIndices,
    waveform: Tensor,
    frames: usize,
}

#[cfg(test)]
impl CodecPlan {
    fn capture(codec: &Code2WavDecoder, codes: &Tensor, workspace_bytes: usize) -> Result<Self> {
        let ctx = codec.ctx();
        let frames = codes.shape().dims()[0];
        let indices = DecodeIndices::allocate_chunk(ctx, frames)?;
        indices.copy_frame_major(ctx, codes)?;
        let session = ExecutionSession::with_capacity_pinning_prepared_buffers(
            workspace_bytes,
            ctx.device_id(),
        )?;
        let mut waveform = None;
        let workspace = session.clone();
        let phase = apxinf_cuda_new::PreparedPhase::prepare_and_capture(ctx, session, || {
            waveform = Some(codec.decode_indices(&indices, frames).map_err(|e| {
                Error::Other(format!(
                    "fixed Qwen3-TTS codec ({frames} frames, workspace high-water {}/{} bytes): {e}",
                    workspace.used(),
                    workspace.capacity(),
                ))
            })?);
            Ok(())
        })
        .map_err(|e| Error::Other(format!("prepare fixed Qwen3-TTS codec ({frames} frames): {e}")))?;
        if std::env::var_os("APXINF_QWEN3TTS_WORKSPACE_SUMMARY").is_some() {
            eprintln!(
                "[qwen3-tts] codec frames={frames} workspace_used={} capacity={}",
                phase.workspace_used(),
                phase.workspace_capacity(),
            );
        }
        let waveform = waveform.ok_or_else(|| Error::Other("missing codec graph output".into()))?;
        Ok(Self {
            phase,
            indices,
            waveform,
            frames,
        })
    }

    fn replay(&self, ctx: &CudaContext, codes: &Tensor) -> Result<Tensor> {
        self.indices.copy_frame_major(ctx, codes)?;
        self.phase.replay()?;
        Ok(self.waveform.clone())
    }
}

/// Retained under tests to verify conditional CUDA Graph codec switches; the public
/// `PreparedGeneration` path runs exact-length `code2wav` chunks eagerly after the
/// captured Talker/predictor loop to bound preparation time and workspace memory.
#[cfg(test)]
struct CodecSwitchPlan {
    graph: apxinf_cuda_new::CapturedGraph,
    output: Tensor,
    _switches: Vec<(i32, Vec<CodecSwitchChunk>)>,
}

#[cfg(test)]
struct CodecSwitchChunk {
    codes: Tensor,
    indices: DecodeIndices,
    geometry: CodecChunk,
    destination: Tensor,
}

#[cfg(test)]
impl CodecSwitchPlan {
    fn capture(
        codec: &Code2WavDecoder,
        buffers: &GenerationBuffers,
        workspace_bytes: usize,
        generate: impl FnOnce() -> Result<()>,
        repeat: Option<(&Tensor, impl FnOnce() -> Result<()>)>,
    ) -> Result<Self> {
        let ctx = codec.ctx();
        let selector = view_i32(&buffers.state, 0, 1)?;
        let output =
            ctx.allocate_output(vec![codec.samples(buffers.budget), 1].into(), DType::BF16)?;
        let first = buffers.budget.min(2);
        let view = super::decoder::view_rows;
        let mut groups = std::collections::BTreeMap::new();
        for valid in first..=buffers.budget {
            for geometry in codec_chunks(buffers.reference_frames, valid) {
                let (_, chunks): &mut (i32, Vec<CodecSwitchChunk>) = groups
                    .entry(geometry.begin)
                    .or_insert_with(|| (valid as i32, Vec::new()));
                if chunks
                    .last()
                    .is_some_and(|chunk| chunk.geometry == geometry)
                {
                    continue;
                }
                let codes = view_i32(
                    &buffers.codes,
                    geometry.begin * FRAME_CODES,
                    geometry.frames * FRAME_CODES,
                )?
                .reshape(vec![geometry.frames, FRAME_CODES])?;
                let indices = DecodeIndices::allocate_chunk(ctx, geometry.frames)?;
                let destination = view(
                    &output,
                    codec.samples(geometry.begin + geometry.skip - buffers.reference_frames),
                    codec.samples(geometry.frames - geometry.skip),
                    1,
                )?;
                chunks.push(CodecSwitchChunk {
                    codes,
                    indices,
                    geometry,
                    destination,
                });
            }
        }
        let switches: Vec<_> = groups.into_values().collect();
        let mut traversals: Vec<_> = switches
            .iter()
            .map(|(first, chunks)| {
                let branches = chunks
                    .iter()
                    .map(|chunk| {
                        move || {
                            let CodecChunk { frames, skip, .. } = chunk.geometry;
                            chunk.indices.copy_frame_major(ctx, &chunk.codes)?;
                            let wav = codec.decode_indices(&chunk.indices, frames)?;
                            let pcm =
                                view(&wav, codec.samples(skip), codec.samples(frames - skip), 1)?;
                            transfers::copy_cuda_to_cuda(ctx, &pcm, &chunk.destination)
                        }
                    })
                    .collect();
                (*first, branches)
            })
            .collect();
        let graph = match repeat {
            Some((predicate, body)) => apxinf_cuda_new::capture_while_with_clamped_switches(
                ctx,
                predicate,
                generate,
                body,
                &selector,
                &mut traversals,
                workspace_bytes,
            ),
            None => apxinf_cuda_new::capture_clamped_switches_with_workspace(
                ctx,
                &selector,
                generate,
                &mut traversals,
                workspace_bytes,
            ),
        }?;
        drop(traversals);
        Ok(Self {
            graph,
            output,
            _switches: switches,
        })
    }

    fn replay(
        &self,
        codec: &Code2WavDecoder,
        buffers: &GenerationBuffers,
    ) -> Result<GeneratedAudio> {
        let ctx = codec.ctx();
        self.graph.replay()?;
        let (frames, complete) = read_generation_status(ctx, &buffers.state, buffers.budget)?;
        let output = super::decoder::view_rows(&self.output, 0, codec.samples(frames), 1)?;
        finish_pcm(read_f32(ctx, &output)?, complete)
    }
}

pub(super) struct PreparedGeneration {
    pub(super) spec: TtsRequestSpec,
    graph: apxinf_cuda_new::CapturedGraph,
    waveform: Tensor,
    inputs: PromptInputs,
    buffers: GenerationBuffers,
    _talker: FixedTalker,
    _speaker_geometry: SpeakerGeometry,
    _mimi_geometry: MimiGeometry,
}

impl PreparedGeneration {
    pub(super) fn run(
        &self,
        model: &BaseModel,
        request: BaseRequest<'_>,
    ) -> Result<GeneratedAudio> {
        BaseModel::validate(&request)?;
        let ctx = model.talker.prompt_context();
        if self.waveform.shape().dims() != [request.reference_audio.len()]
            || self.buffers.budget != request.frame_budget
            || self.spec.repetition_penalty_bits != request.repetition_penalty.to_bits()
        {
            return Err(Error::Other(
                "request does not match fixed generation profile".into(),
            ));
        }
        let words =
            model
                .prompt
                .tokenize(request.text, request.reference_text, request.language)?;
        self.inputs.publish(ctx, &words)?;
        let waveform = Tensor::from_f32(self.waveform.shape().clone(), request.reference_audio)?;
        transfers::copy_cpu_to_cuda_on(ctx, &waveform, &self.waveform)?;
        self.graph.replay()?;
        model.finish(&self.buffers, |chunk| model.codec.decode_device_codes(chunk))
    }

    #[cfg(test)]
    pub(super) fn graph_node_count(&self) -> Result<usize> {
        self.graph.node_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_capacity_includes_the_prefill_prediction() {
        assert!(validate_generation_capacity(KV_CAPACITY - 1, 2).is_ok());
        assert!(validate_generation_capacity(KV_CAPACITY - 1, 3).is_err());
        assert!(validate_generation_capacity(KV_CAPACITY, 1).is_err());
        assert!(validate_generation_capacity(1, 0).is_err());
    }

    #[test]
    fn codec_chunks_cover_only_generated_frames() {
        for reference in [0, 1, 67, 274, 275, 298, 299, 300, 301, 599, 600, 601] {
            for valid in 0..=650 {
                let actual: Vec<_> = codec_chunks(reference, valid)
                    .flat_map(|chunk| {
                        assert!(chunk.frames <= CHUNK_SIZE + LEFT_CONTEXT);
                        assert!(chunk.skip < chunk.frames);
                        assert!(chunk.begin == 0 || (chunk.begin + LEFT_CONTEXT) % CHUNK_SIZE == 0);
                        chunk.begin + chunk.skip..chunk.begin + chunk.frames
                    })
                    .collect();
                assert!(actual.into_iter().eq(reference..reference + valid));
            }
        }
        assert_eq!(
            codec_chunks(299, 302).collect::<Vec<_>>(),
            [
                CodecChunk {
                    begin: 0,
                    frames: 300,
                    skip: 299
                },
                CodecChunk {
                    begin: 275,
                    frames: 325,
                    skip: 25
                },
                CodecChunk {
                    begin: 575,
                    frames: 26,
                    skip: 25
                },
            ]
        );
    }

    #[test]
    #[ignore = "requires CUDA 13, a Base checkpoint and a real voice-clone fixture"]
    fn base_single_graph_replays_real_inputs() -> Result<()> {
        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (data, metadata) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("load Base fixture: {e}")))?;
        let audio = data["waveform"].as_f32()?;
        let inverted: Vec<_> = audio.iter().map(|&sample| -sample).collect();
        let model = BaseModel::load(Path::new(&checkpoint), 0, false)?;
        let budget = match std::env::var("APXINF_QWEN3TTS_SINGLE_GRAPH_TEST_BUDGET") {
            Ok(value) => value
                .parse::<usize>()
                .map_err(|e| Error::Other(e.to_string()))?,
            Err(_) => 3,
        };
        let request = |reference_audio| BaseRequest {
            text: &metadata["text"],
            reference_text: &metadata["reference_text"],
            reference_audio,
            language: &metadata["language"],
            frame_budget: budget,
            repetition_penalty: 1.05,
        };
        let original = request(audio);
        let tokens = |text: &str, reference_text: &str| {
            model.prompt.tokenize(text, reference_text, original.language)
        };
        let ctx = model.talker.prompt_context();
        let original_counts = tokens(original.text, original.reference_text)?.token_counts();
        let mut alternate = None;
        for (offset, chr) in original.text.char_indices() {
            if !chr.is_alphanumeric() {
                continue;
            }
            for replacement in ['风', '山', '海', 'a', 'b', 'c'] {
                if replacement == chr {
                    continue;
                }
                let mut text = original.text.to_owned();
                text.replace_range(offset..offset + chr.len_utf8(), &replacement.to_string());
                if tokens(&text, original.reference_text)?.token_counts() != original_counts {
                    continue;
                }
                alternate = Some(text);
                break;
            }
            if alternate.is_some() {
                break;
            }
        }
        let alternate =
            alternate.ok_or_else(|| Error::Other("no same-shape alternate fixture text".into()))?;
        let mut alternate_ref = None;
        for (offset, chr) in original.reference_text.char_indices() {
            if !chr.is_alphanumeric() {
                continue;
            }
            for replacement in ['风', '山', '海', '云', '水', '人', 'a', 'b', 'c'] {
                if replacement == chr {
                    continue;
                }
                let mut ref_text = original.reference_text.to_owned();
                ref_text.replace_range(offset..offset + chr.len_utf8(), &replacement.to_string());
                if tokens(original.text, &ref_text)?.token_counts() != original_counts {
                    continue;
                }
                alternate_ref = Some(ref_text);
                break;
            }
            if alternate_ref.is_some() {
                break;
            }
        }
        let alternate_ref = alternate_ref
            .ok_or_else(|| Error::Other("no same-shape alternate reference_text".into()))?;
        let shorter = &audio[..audio.len() - 1];
        let eager_a = model.generate(request(audio))?;
        let eager_b = model.generate(request(&inverted))?;
        let eager_c = model.generate(BaseRequest {
            text: &alternate,
            ..request(audio)
        })?;
        let eager_d = model.generate(BaseRequest {
            reference_text: &alternate_ref,
            ..request(audio)
        })?;
        if budget > 1 {
            assert!(
                eager_a.samples.len() != eager_b.samples.len()
                    || first_difference(&eager_a.samples, &eager_b.samples).is_some()
            );
            assert!(
                eager_a.samples.len() != eager_c.samples.len()
                    || first_difference(&eager_a.samples, &eager_c.samples).is_some(),
                "alternate text fixture must change the eager PCM"
            );
            assert!(
                eager_a.samples.len() != eager_d.samples.len()
                    || first_difference(&eager_a.samples, &eager_d.samples).is_some(),
                "alternate reference_text fixture must change the eager PCM"
            );
        }
        let mut longer = original.text.to_owned();
        for _ in 0..32 {
            if tokens(&longer, original.reference_text)?.token_counts() != original_counts {
                break;
            }
            longer.push_str(" 123 test");
        }
        assert_ne!(
            tokens(&longer, original.reference_text)?.token_counts(),
            original_counts
        );
        let mut longer_ref = original.reference_text.to_owned();
        for _ in 0..32 {
            if tokens(original.text, &longer_ref)?.token_counts() != original_counts {
                break;
            }
            longer_ref.push_str(" 123 test");
        }
        assert_ne!(
            tokens(original.text, &longer_ref)?.token_counts(),
            original_counts
        );
        let (free_before, total) = ctx.memory_info().map_err(Error::Cuda)?;
        let before = std::time::Instant::now();
        let prepared = model.capture_generation(&request(audio), 1 << 30)?;
        let prepare_ms = before.elapsed().as_secs_f64() * 1000.0;
        let graph_nodes = prepared.graph_node_count()?;
        assert!(graph_nodes > 0, "expected captured outer CUDA graph to contain nodes");
        let (free_after, _) = ctx.memory_info().map_err(Error::Cuda)?;
        println!(
            "base_single_graph_prepare_ms={prepare_ms:.3} budget={budget} graph_nodes={graph_nodes} free_before={free_before} free_after={free_after} total={total}"
        );
        match prepared.run(&model, request(shorter)) {
            Err(error) => assert!(error.to_string().contains("fixed generation profile")),
            Ok(_) => panic!("shorter reference wave matched the fixed profile"),
        }
        match prepared.run(
            &model,
            BaseRequest {
                text: &longer,
                ..request(audio)
            },
        ) {
            Err(error) => assert!(error.to_string().contains("token counts")),
            Ok(_) => panic!("unequal token counts matched the fixed profile"),
        }
        match prepared.run(
            &model,
            BaseRequest {
                reference_text: &longer_ref,
                ..request(audio)
            },
        ) {
            Err(error) => assert!(error.to_string().contains("token counts")),
            Ok(_) => panic!("unequal reference_text token counts matched the fixed profile"),
        }
        for (label, input, expected) in [
            ("A", request(audio), &eager_a),
            ("B", request(&inverted), &eager_b),
            (
                "C",
                BaseRequest {
                    text: &alternate,
                    ..request(audio)
                },
                &eager_c,
            ),
            (
                "D",
                BaseRequest {
                    reference_text: &alternate_ref,
                    ..request(audio)
                },
                &eager_d,
            ),
            ("A2", request(audio), &eager_a),
        ] {
            println!(
                "base_single_graph replay={label} expected_samples={} expected_complete={}",
                expected.samples.len(),
                expected.complete
            );
            let actual = prepared
                .run(&model, input)
                .map_err(|e| Error::Other(format!("single graph replay {label}: {e}")))?;
            assert_eq!(actual.sample_rate, SAMPLE_RATE);
            assert_eq!(actual.channels, 1);
            assert_eq!(actual.complete, expected.complete);
            assert_eq!(actual.samples.len(), expected.samples.len());
            assert_eq!(first_difference(&expected.samples, &actual.samples), None);
            println!(
                "base_single_graph samples={} complete={}",
                actual.samples.len(),
                actual.complete
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 13 and a Qwen3-TTS codec checkpoint"]
    fn codec_switch_crops_reference_and_crosses_chunk_boundary() -> Result<()> {
        let checkpoint = std::env::var("APXINF_QWEN3TTS_CHECKPOINT")
            .map_err(|e| Error::Other(format!("APXINF_QWEN3TTS_CHECKPOINT: {e}")))?;
        let ctx =
            std::sync::Arc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
        let (codec, _) = Code2WavDecoder::load_with_encoder(Path::new(&checkpoint), ctx.clone())?;
        let budget = 4;
        let reference = CHUNK_SIZE - 2;
        let buffers = GenerationBuffers::new(&ctx, reference, budget)?;
        let tokens: Vec<_> = (0..(reference + budget) * FRAME_CODES)
            .map(|i| ((i * 137 + i / FRAME_CODES * 31 + 907) % PRED_VOCAB) as i32)
            .collect();
        let tokens = Tensor::from_i32(vec![tokens.len()], &tokens)?;
        transfers::copy_cpu_to_cuda_on(&ctx, &tokens, &buffers.codes)?;
        let state_input = ctx.allocate_output(vec![2].into(), DType::I32)?;
        let publish = |valid, stop| {
            transfers::copy_cpu_to_cuda_on(
                &ctx,
                &Tensor::from_i32(vec![2], &[valid, stop])?,
                &state_input,
            )
        };
        publish(2, 1)?;
        let plan = CodecSwitchPlan::capture(
            &codec,
            &buffers,
            1 << 30,
            || transfers::copy_cuda_to_cuda(&ctx, &state_input, &buffers.state),
            None::<(&Tensor, fn() -> Result<()>)>,
        )?;
        let eager = |valid| -> Result<Vec<f32>> {
            let mut pcm = Vec::new();
            for chunk in codec_chunks(reference, valid) {
                let codes = view_i32(
                    &buffers.codes,
                    chunk.begin * FRAME_CODES,
                    chunk.frames * FRAME_CODES,
                )?
                .reshape(vec![chunk.frames, FRAME_CODES])?;
                let out = read_f32(&ctx, &codec.decode_device_codes(&codes)?)?;
                pcm.extend_from_slice(&out[codec.samples(chunk.skip)..]);
            }
            Ok(pcm)
        };
        let expected = [eager(2)?, eager(3)?, eager(4)?];
        for (valid, stop) in [(2, 1), (3, 1), (4, 0), (2, 2), (2, 1)] {
            publish(valid, stop)?;
            let result = plan.replay(&codec, &buffers);
            if stop == 2 {
                let error = result.err().expect("invalid logits must not publish PCM");
                assert!(
                    error
                        .to_string()
                        .contains("did not produce valid audio logits")
                );
            } else {
                let pcm = result?;
                assert_eq!(pcm.complete, stop == 1);
                assert_eq!(pcm.samples.len(), codec.samples(valid as usize));
                assert_eq!(
                    first_difference(&expected[valid as usize - 2], &pcm.samples),
                    None
                );
            }
        }
        Ok(())
    }

    fn first_difference(exact: &[f32], padded: &[f32]) -> Option<usize> {
        assert!(padded.len() >= exact.len());
        exact
            .iter()
            .zip(padded)
            .position(|(a, b)| !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits())
    }

    #[test]
    #[ignore = "requires CUDA and a Qwen3-TTS codec checkpoint"]
    fn codec_exact_shape_replays_new_codes_with_bounded_workspace() -> Result<()> {
        let checkpoint = std::env::var("APXINF_QWEN3TTS_CHECKPOINT")
            .map_err(|e| Error::Other(format!("APXINF_QWEN3TTS_CHECKPOINT: {e}")))?;
        let ctx =
            std::sync::Arc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
        let (codec, _) = Code2WavDecoder::load_with_encoder(Path::new(&checkpoint), ctx.clone())?;
        for frames in [2, 3, 26, 65, CHUNK_SIZE + LEFT_CONTEXT] {
            let codes = |seed| -> Vec<i32> {
                (0..frames * FRAME_CODES)
                    .map(|i| ((i * 137 + i / FRAME_CODES * 31 + seed) % PRED_VOCAB) as i32)
                    .collect()
            };
            let (a, b) = (codes(907), codes(43));
            let upload = |tokens: &[i32]| {
                transfers::to_cuda_on(&ctx, &Tensor::from_i32(vec![frames, FRAME_CODES], tokens)?)
            };
            let a_device = upload(&a)?;
            let b_device = upload(&b)?;
            let a_wav = read_f32(&ctx, &codec.decode_device_codes(&a_device)?)?;
            let b_wav = read_f32(&ctx, &codec.decode_device_codes(&b_device)?)?;
            assert_eq!(a_wav.len(), codec.samples(frames));
            assert_eq!(b_wav.len(), codec.samples(frames));
            assert!(first_difference(&a_wav, &b_wav).is_some());
            let plan = CodecPlan::capture(&codec, &a_device, 1 << 30)?;
            assert!(plan.phase.workspace_used() <= plan.phase.workspace_capacity());
            for (indices, expected) in [
                (&a_device, &a_wav),
                (&b_device, &b_wav),
                (&a_device, &a_wav),
            ] {
                let actual = read_f32(&ctx, &plan.replay(&ctx, indices)?)?;
                assert_eq!(actual.len(), expected.len());
                assert_eq!(first_difference(expected, &actual), None, "frames={frames}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 13 and a Qwen3-TTS codec checkpoint"]
    fn codec_switch_graph_selects_exact_length_without_host_handoff() -> Result<()> {
        check_codec_switch(false)
    }

    #[test]
    #[ignore = "requires CUDA 13 and a Qwen3-TTS codec checkpoint"]
    fn codec_switch_graph_reuses_one_arena() -> Result<()> {
        check_codec_switch(true)
    }

    fn check_codec_switch(shared_workspace: bool) -> Result<()> {
        let checkpoint = std::env::var("APXINF_QWEN3TTS_CHECKPOINT")
            .map_err(|e| Error::Other(format!("APXINF_QWEN3TTS_CHECKPOINT: {e}")))?;
        let ctx =
            std::sync::Arc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
        let (codec, _) = Code2WavDecoder::load_with_encoder(Path::new(&checkpoint), ctx.clone())?;
        let tokens: Vec<i32> = (0..3 * FRAME_CODES)
            .map(|i| ((i * 137 + i / FRAME_CODES * 31 + 907) % PRED_VOCAB) as i32)
            .collect();
        let codes = transfers::to_cuda_on(&ctx, &Tensor::from_i32(vec![tokens.len()], &tokens)?)?;
        let selector = ctx.allocate_output(vec![1].into(), DType::I32)?;
        let selection_input = ctx.allocate_output(vec![1].into(), DType::I32)?;
        let output = ctx.allocate_output(vec![codec.samples(3), 1].into(), DType::BF16)?;
        let output_buffer = CudaBuffer::from_tensor(&output).map_err(Error::Cuda)?;
        let prepare = |frames| -> Result<_> {
            let slice =
                view_i32(&codes, 0, frames * FRAME_CODES)?.reshape(vec![frames, FRAME_CODES])?;
            let indices = DecodeIndices::allocate_chunk(&ctx, frames)?;
            let destination =
                super::super::decoder::view_rows(&output, 0, codec.samples(frames), 1)?;
            let eager = read_f32(&ctx, &codec.decode_device_codes(&slice)?)?;
            Ok((frames, slice, indices, destination, eager))
        };
        let branches = [prepare(2)?, prepare(3)?];
        let traverse = |(frames, slice, indices, destination, _): &(_, _, DecodeIndices, _, _)| {
            indices.copy_frame_major(&ctx, slice)?;
            let pcm = codec.decode_indices(indices, *frames)?;
            transfers::copy_cuda_to_cuda(&ctx, &pcm, destination)
        };
        let prefix = || {
            output_buffer
                .zero_async(ctx.stream())
                .map_err(Error::Cuda)?;
            transfers::copy_cuda_to_cuda(&ctx, &selection_input, &selector)
        };
        let graph = if shared_workspace {
            let mut capture = branches.each_ref().map(|branch| move || traverse(branch));
            apxinf_cuda_new::capture_switch_with_workspace(
                &ctx,
                &selector,
                2,
                prefix,
                &mut capture,
                9 << 20,
            )?
        } else {
            let session = || {
                ExecutionSession::with_capacity_pinning_prepared_buffers(128 << 20, ctx.device_id())
            };
            let sessions = [session()?, session()?];
            for (session, branch) in sessions.iter().zip(&branches) {
                session.prepare(|| traverse(branch))?;
                ctx.synchronize().map_err(Error::Cuda)?;
            }
            let mut capture = [(&sessions[0], &branches[0]), (&sessions[1], &branches[1])]
                .map(|(session, branch)| move || session.run(|| traverse(branch)));
            apxinf_cuda_new::capture_switch(&ctx, &selector, 2, prefix, &mut capture)?
        };
        for frames in [2_i32, 3, 4, 2] {
            transfers::copy_cpu_to_cuda_on(
                &ctx,
                &Tensor::from_i32(vec![1], &[frames])?,
                &selection_input,
            )?;
            graph.replay()?;
            let actual = read_f32(&ctx, &output)?;
            let expected = if frames == 4 {
                &[][..]
            } else {
                &branches[(frames - 2) as usize].4
            };
            assert_eq!(first_difference(expected, &actual), None, "frames={frames}");
            assert!(
                actual[expected.len()..]
                    .iter()
                    .all(|&sample| sample.to_bits() == 0)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and a Qwen3-TTS codec checkpoint"]
    fn codec_fixed_shape_prefix_matches_exact_eos() -> Result<()> {
        let checkpoint = std::env::var("APXINF_QWEN3TTS_CHECKPOINT")
            .map_err(|e| Error::Other(format!("APXINF_QWEN3TTS_CHECKPOINT: {e}")))?;
        let ctx =
            std::sync::Arc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
        let (codec, _) = Code2WavDecoder::load_with_encoder(Path::new(&checkpoint), ctx.clone())?;
        let mut failed_prefixes = Vec::new();
        for (short, full) in [
            (2, 3),
            (25, 26),
            (63, 65),
            (299, 300),
            (26, 325),
            (324, 325),
        ] {
            let mut tokens = vec![0; full * FRAME_CODES];
            for (i, token) in tokens.iter_mut().enumerate() {
                *token = ((i * 137 + i / FRAME_CODES * 31 + 907) % PRED_VOCAB) as i32;
            }
            let exact = codec.decode(&tokens[..short * FRAME_CODES], short)?;
            let exact = read_f32(&ctx, &exact)?;
            assert_eq!(exact.len(), codec.samples(short));
            let repeated = read_f32(&ctx, &codec.decode(&tokens[..short * FRAME_CODES], short)?)?;
            assert_eq!(
                first_difference(&exact, &repeated),
                None,
                "exact decode is not repeatable at {short} frames"
            );
            let mut first_mismatches = [None; 2];
            for (index, zero_tail) in [false, true].into_iter().enumerate() {
                if zero_tail {
                    tokens[short * FRAME_CODES..].fill(0);
                }
                let padded = read_f32(&ctx, &codec.decode(&tokens, full)?)?;
                assert_eq!(padded.len(), codec.samples(full));
                first_mismatches[index] = first_difference(&exact, &padded);
                if let Some(offset) = first_mismatches[index] {
                    eprintln!(
                        "short={short} budget={full} zero_tail={zero_tail} sample={offset} exact={} padded={}",
                        exact[offset], padded[offset]
                    );
                    if let Some(path) = std::env::var_os("APXINF_QWEN3TTS_CODEC_PREFIX_TAPS") {
                        let directory = std::path::PathBuf::from(path)
                            .join(format!("{short}-{full}-zero-{zero_tail}"));
                        let mut short_tap =
                            super::super::code2wav_dump::Tap::new(&directory.join("exact"), None)?;
                        let mut full_tap =
                            super::super::code2wav_dump::Tap::new(&directory.join("padded"), None)?;
                        codec.decode_tapped(
                            &tokens[..short * FRAME_CODES],
                            short,
                            Some(&mut short_tap),
                        )?;
                        codec.decode_tapped(&tokens, full, Some(&mut full_tap))?;
                    }
                }
            }
            if first_mismatches != [None; 2] {
                failed_prefixes.push((short, full, first_mismatches));
            }
        }
        assert!(
            failed_prefixes.is_empty(),
            "codec prefix mismatches (short, budget, nonzero/zero tail): {failed_prefixes:?}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 13, a Base checkpoint and a real voice-clone fixture"]
    fn base_eager_stops_promptly_after_eos_and_matches_prepared() -> Result<()> {
        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (data, metadata) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("load Base fixture: {e}")))?;
        let audio = data["waveform"].as_f32()?;
        let model = BaseModel::load(Path::new(&checkpoint), 0, false)?;
        let budget = 375usize;
        let long_request = BaseRequest {
            text: &metadata["text"],
            reference_text: &metadata["reference_text"],
            reference_audio: audio,
            language: &metadata["language"],
            frame_budget: budget,
            repetition_penalty: 1.05,
        };
        let (eager_long, executed_steps) = model.generate_with_steps(long_request)?;
        assert!(
            eager_long.complete,
            "expected fixture prompt to reach EOS within {budget} frames"
        );
        let valid_frames = eager_long.samples.len() / model.codec.samples(1);
        assert_eq!(eager_long.samples.len(), model.codec.samples(valid_frames));
        assert!(
            valid_frames < 100 && valid_frames * 3 < budget,
            "expected early EOS well below budget {budget}, got {valid_frames}"
        );
        assert_eq!(
            executed_steps, valid_frames,
            "eager loop executed {executed_steps} steps for {valid_frames} valid frames (budget {budget})"
        );
        let tight = model.generate(BaseRequest {
            frame_budget: valid_frames + 2,
            ..long_request
        })?;
        assert!(tight.complete);
        assert_eq!(tight.samples.len(), eager_long.samples.len());
        assert_eq!(first_difference(&tight.samples, &eager_long.samples), None);
        let workspace_bytes = env("APXINF_QWEN3TTS_GRAPH_WORKSPACE_BYTES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(1 << 30);
        let prepared = model.capture_generation(&long_request, workspace_bytes)?;
        let replayed = prepared.run(&model, long_request)?;
        assert_eq!(replayed.complete, eager_long.complete);
        assert_eq!(replayed.samples.len(), eager_long.samples.len());
        assert_eq!(first_difference(&eager_long.samples, &replayed.samples), None);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, a real Base checkpoint and a voice-clone fixture"]
    fn base_auto_model_honors_explicit_tuning_path() -> Result<()> {
        use apxinf_model_api::{
            AutoModel, LoadOptions, Qwen3TtsBaseInputs, TtsExtension, TtsRequest, TtsSampling,
        };

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn count_files(dir: &Path) -> Result<usize> {
            let mut count = 0usize;
            for entry in std::fs::read_dir(dir)
                .map_err(|e| Error::Other(format!("read {}: {e}", dir.display())))?
            {
                let path = entry
                    .map_err(|e| Error::Other(format!("read dir entry: {e}")))?
                    .path();
                if path.is_dir() {
                    count += count_files(&path)?;
                } else if path.is_file() {
                    count += 1;
                }
            }
            Ok(count)
        }

        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let (data, metadata) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("load Base fixture: {e}")))?;
        let waveform = data["waveform"].as_f32()?;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!(
            "apxinf-qwen3-tts-tuning-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&temp_dir)
            .map_err(|e| Error::Other(format!("create temp tuning dir: {e}")))?;
        let _guard = TempDirGuard(temp_dir.clone());
        let expected_cache = temp_dir.to_string_lossy().into_owned();

        let direct = BaseModel::load_with_recipe_options(
            Path::new(&checkpoint),
            0,
            false,
            Some(expected_cache.clone()),
        )?;
        assert_eq!(direct.prompt_context().default_cache_dir(), expected_cache);
        drop(direct);

        let request = TtsRequest {
            text: &metadata["text"],
            sampling: TtsSampling {
                top_k: Some(1),
                max_seconds: Some(0.08),
                language: Some(&metadata["language"]),
                ..TtsSampling::default()
            },
            extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                reference_text: &metadata["reference_text"],
                reference_audio_24k: waveform,
            }),
            ..TtsRequest::default()
        };

        assert_eq!(count_files(&temp_dir)?, 0);
        let mut tuned_model = AutoModel::load_model(
            apxinf_core::Device::Cuda(0),
            &checkpoint,
            &LoadOptions {
                autotune: true,
                tuning_path: Some(temp_dir.clone()),
                ..LoadOptions::default()
            },
        )?;
        let first = tuned_model.synthesize(&request)?;
        assert_eq!(first.samples.len(), 1920);
        assert!(!first.complete);
        let written_recipes = count_files(&temp_dir)?;
        assert!(
            written_recipes > 0,
            "expected explicit tuning_path {} to receive tuned recipes",
            temp_dir.display()
        );
        drop(tuned_model);

        let mut cached_model = AutoModel::load_model(
            apxinf_core::Device::Cuda(0),
            &checkpoint,
            &LoadOptions {
                autotune: false,
                tuning_path: Some(temp_dir),
                ..LoadOptions::default()
            },
        )?;
        let second = cached_model.synthesize(&request)?;
        assert_eq!(first, second);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, a real Base checkpoint and a voice-clone fixture"]
    fn base_fault_injection_preserves_model_and_prepared_state() -> Result<()> {
        use apxinf_model_api::{
            AutoModel, LoadOptions, Qwen3TtsBaseInputs, TtsExtension, TtsRequest, TtsSampling,
        };

        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture = env("APXINF_QWEN3TTS_BASE_PROMPT_FIXTURE")?;
        let workspace_bytes = env("APXINF_QWEN3TTS_GRAPH_WORKSPACE_BYTES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(1 << 30);
        let (data, metadata) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("load Base fixture: {e}")))?;
        let waveform = data["waveform"].as_f32()?;

        // Missing checkpoint path must fail cleanly before/without breaking valid loading.
        assert!(
            AutoModel::load_model(
                apxinf_core::Device::Cuda(0),
                Path::new("/nonexistent/apxinf-qwen3-tts-missing-checkpoint"),
                &LoadOptions::default(),
            )
            .is_err()
        );

        let mut model = AutoModel::load_model(
            apxinf_core::Device::Cuda(0),
            &checkpoint,
            &LoadOptions::default(),
        )?;
        let request = TtsRequest {
            text: &metadata["text"],
            sampling: TtsSampling {
                top_k: Some(1),
                max_seconds: Some(0.24),
                language: Some(&metadata["language"]),
                ..TtsSampling::default()
            },
            extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                reference_text: &metadata["reference_text"],
                reference_audio_24k: waveform,
            }),
            ..TtsRequest::default()
        };
        let baseline = model.synthesize(&request)?;

        // Undersized graph workspace during prepare_request must error cleanly and leave model intact.
        assert!(model.tts_mut()?.prepare_request(&request, 1024).is_err());
        assert_eq!(model.synthesize(&request)?, baseline);

        // Eager fault injections: invalid sampling, text, language, and audio inputs.
        let mut nan_wave = waveform.to_vec();
        nan_wave[0] = f32::NAN;
        let mut clipped_wave = waveform.to_vec();
        clipped_wave[0] = 1.25;
        let eager_faults = [
            TtsRequest {
                sampling: TtsSampling {
                    top_k: Some(2),
                    ..request.sampling
                },
                ..request
            },
            TtsRequest {
                sampling: TtsSampling {
                    max_seconds: Some(0.079),
                    ..request.sampling
                },
                ..request
            },
            TtsRequest {
                text: "   ",
                ..request
            },
            TtsRequest {
                extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                    reference_text: "  ",
                    reference_audio_24k: waveform,
                }),
                ..request
            },
            TtsRequest {
                sampling: TtsSampling {
                    language: Some("klingon"),
                    ..request.sampling
                },
                ..request
            },
            TtsRequest {
                extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                    reference_text: &metadata["reference_text"],
                    reference_audio_24k: &nan_wave,
                }),
                ..request
            },
            TtsRequest {
                extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                    reference_text: &metadata["reference_text"],
                    reference_audio_24k: &clipped_wave,
                }),
                ..request
            },
            TtsRequest {
                extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                    reference_text: &metadata["reference_text"],
                    reference_audio_24k: &waveform[..1279],
                }),
                ..request
            },
        ];
        for fault in &eager_faults {
            assert!(model.synthesize(fault).is_err());
        }
        assert_eq!(model.synthesize(&request)?, baseline);

        // Varying only reference_text with different length works eagerly and does not pollute later requests.
        let longer_ref = format!("{}。再重复一遍参考词。", metadata["reference_text"]);
        let varied_ref = model.synthesize(&TtsRequest {
            extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                reference_text: &longer_ref,
                reference_audio_24k: waveform,
            }),
            ..request
        })?;
        assert_ne!(varied_ref.samples, baseline.samples);
        assert_eq!(model.synthesize(&request)?, baseline);

        // Prepare valid CUDA Graph plan and inject profile/token/parameter faults into plan.run().
        let plan = model.tts_mut()?.prepare_request(&request, workspace_bytes)?;
        assert_eq!(plan.run(&request)?, baseline);
        let longer_text = format!("{}。再读一遍。", request.text);
        let plan_faults = [
            TtsRequest {
                extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                    reference_text: &metadata["reference_text"],
                    reference_audio_24k: &waveform[..waveform.len() - 1],
                }),
                ..request
            },
            TtsRequest {
                sampling: TtsSampling {
                    max_seconds: Some(0.16),
                    ..request.sampling
                },
                ..request
            },
            TtsRequest {
                sampling: TtsSampling {
                    repetition_penalty: Some(1.15),
                    ..request.sampling
                },
                ..request
            },
            TtsRequest {
                text: &longer_text,
                ..request
            },
            TtsRequest {
                extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                    reference_text: &longer_ref,
                    reference_audio_24k: waveform,
                }),
                ..request
            },
        ];
        for fault in &plan_faults {
            assert!(plan.run(fault).is_err());
        }
        assert_eq!(plan.run(&request)?, baseline);
        assert_eq!(model.synthesize(&request)?, baseline);
        println!("base_fault_injection_recovery=ok baseline_samples={}", baseline.samples.len());
        Ok(())
    }
}
