//! Whisper model runtime: waveform -> mel -> encoder -> decoder -> token ids.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::pipeline_stats;
use apxinf_cuda_new::ExecutionSession;

use super::config::WhisperConfig;
use super::decoder::{Decoder, DecoderLayerCache, DecoderSpace};
use super::encoder::{self, Encoder, EncoderSpace};
use super::frontend::{self, Frontend, FrontendSpace};
use super::generation;
use super::ops;
use super::weights::Weights;
use crate::asr_trait::{AsrContract, AsrRequest, AsrTrait};
use apxinf_cuda_new::CudaContext as Context;

pub struct WhisperModel {
    ctx: Arc<Context>,
    config: WhisperConfig,
    frontend: Frontend,
    /// Lazy-upload weight store: uploads are mutating, `AsrTrait::transcribe`
    /// takes `&self` (same interior-mutability shape as the GPT-SoVITS model).
    weights: RefCell<Weights>,
    /// Relaxed execution session spanning one whole transcription, so the
    /// prepared native resources of repeated operators are reused.
    /// `APXINF_WHISPER_SESSION=0` restores the session-less path unchanged.
    /// Declared before `scratch` on purpose: fields drop in declaration
    /// order, and the session's cache is keyed on buffer addresses, so the
    /// session must be torn down while the scratch buffers are still alive.
    session: Option<ExecutionSession>,
    /// Captured decode step, built lazily on the first graph-mode
    /// transcription. Declared before `scratch` so it drops first: the
    /// capture addresses the scratch buffers directly.
    graph: RefCell<Option<super::decode_graph::DecodeGraph>>,
    /// Persistent top-level buffers, present only when the session is on.
    scratch: RefCell<Option<Scratch>>,
}

impl WhisperModel {
    pub fn load(
        directory: &Path,
        device_id: usize,
        autotune: bool,
        recipe_dir: Option<String>,
    ) -> Result<Self> {
        let config = WhisperConfig::from_dir(directory)?;
        let ctx = Context::new_with_recipe_options(device_id, autotune, recipe_dir)
            .map_err(Error::Cuda)?;
        let mut weights = Weights::load(directory)?;
        let frontend = Frontend::load(&mut weights, &ctx)?;
        eprintln!(
            "[apxinf-whisper-fuse] bln={} cq={} sa={} da={}",
            if ops::fuse_decoder_ln() {
                "fused"
            } else {
                "split"
            },
            if ops::fuse_cq_scale() {
                "premul"
            } else {
                "launch"
            },
            if ops::fuse_split_append() {
                "merged"
            } else {
                "split"
            },
            if ops::decode_attn() { "splitkv" } else { "fa2" },
        );
        let session = match std::env::var("APXINF_WHISPER_SESSION") {
            Ok(value) if value == "0" => None,
            _ => Some(ExecutionSession::dynamic(device_id)?),
        };
        let scratch = session
            .as_ref()
            .map(|_| Scratch::new(&ctx, &config))
            .transpose()?;
        Ok(Self {
            ctx: Arc::new(ctx),
            config,
            frontend,
            weights: RefCell::new(weights),
            session,
            graph: RefCell::new(None),
            scratch: RefCell::new(scratch),
        })
    }

    /// One canonical 30 s window through the frontend, encoder and decoder.
    /// `scratch` supplies the session's persistent buffers; `None` allocates
    /// every buffer per call, exactly as the session-less path does.
    fn transcribe_window(
        &self,
        request: &AsrRequest<'_>,
        samples: usize,
        mut scratch: Option<&mut Scratch>,
    ) -> Result<crate::asr_trait::AsrTranscription> {
        // Canonical window: zero-pad the waveform to n_samples on the host,
        // upload once, and keep every later stage on-device.
        let mut wave = vec![0.0f32; samples];
        let n = request.waveform.len().min(samples);
        wave[..n].copy_from_slice(&request.waveform[..n]);
        let host = Tensor::from_f32(vec![samples], &wave)?;
        let wave_dev = match scratch.as_deref_mut() {
            Some(scratch) => {
                ops::upload_into(&self.ctx, &host, &scratch.wave_dev)?;
                scratch.wave_dev.clone()
            }
            None => apxinf_cuda_new::transfers::to_cuda(&host, self.ctx.device_id())?,
        };
        if wave_dev.device() != Device::Cuda(self.ctx.device_id()) {
            return Err(Error::Other("whisper waveform upload failed".into()));
        }
        let mel = match scratch.as_deref_mut() {
            Some(scratch) => match scratch.frontend_space.as_mut() {
                Some(space) => {
                    self.frontend
                        .run_into_ws(&self.ctx, &wave_dev, &mut scratch.mel, space)?
                }
                None => self
                    .frontend
                    .run_into(&self.ctx, &wave_dev, &mut scratch.mel)?,
            },
            None => self.frontend.run(&self.ctx, &wave_dev)?,
        };

        // Encoder + decoder over the lazily-uploaded weight store.
        let mut weights = self.weights.borrow_mut();
        let encoder = Encoder::new(self.config.encoder_layers);
        let memory = match scratch.as_deref_mut() {
            Some(scratch) => match scratch.encoder_space.as_mut() {
                Some(space) => encoder.run_into_ws(
                    &self.ctx,
                    &mut weights,
                    &mel,
                    space,
                    &mut scratch.memory,
                )?,
                None => encoder.run_into(&self.ctx, &mut weights, &mel, &mut scratch.memory)?,
            },
            None => encoder.run(&self.ctx, &mut weights, &mel)?,
        };
        let decoder = Decoder::new(self.config.decoder_layers);
        let mut owned_caches: Vec<DecoderLayerCache>;
        let (caches, generation_scratch, decoder_space) = match scratch.as_deref_mut() {
            Some(scratch) => {
                let Scratch {
                    caches,
                    generation,
                    decoder_space,
                    ..
                } = scratch;
                (caches, Some(generation), decoder_space.as_mut())
            }
            None => {
                owned_caches = decoder.alloc_caches(&self.ctx)?;
                (&mut owned_caches, None, None)
            }
        };
        if decoder_space.is_some() {
            decoder.bind_encoder_into(&self.ctx, &mut weights, caches.as_mut_slice(), &memory)?;
        } else {
            decoder.bind_encoder(&self.ctx, &mut weights, caches.as_mut_slice(), &memory)?;
        }

        let prompt: Vec<i32> = request
            .prompt_token_ids
            .iter()
            .map(|id| *id as i32)
            .collect();
        let max_total = prompt.len() + request.max_new_tokens;
        let (generated, stopped_reason) = generation::greedy_from_prompt(
            &self.ctx,
            &mut weights,
            &decoder,
            caches.as_mut_slice(),
            &prompt,
            max_total,
            generation_scratch,
            decoder_space,
        )?;
        drop(weights);

        let token_ids: Vec<u32> = generated.iter().map(|id| *id as u32).collect();
        let valid_tokens = token_ids.len();
        Ok(crate::asr_trait::AsrTranscription {
            token_ids,
            stopped_reason,
            valid_tokens,
        })
    }

    /// Graph path, stage half: frontend, encoder, cross-attention bind,
    /// forced-prefix warm-up and the first prediction, all inside the
    /// relaxed session. The capture itself happens outside this session.
    fn transcribe_graph_prelude(
        &self,
        request: &AsrRequest<'_>,
        samples: usize,
        scratch: &mut Scratch,
    ) -> Result<super::decode_graph::GraphStart> {
        let mut wave = vec![0.0f32; samples];
        let n = request.waveform.len().min(samples);
        wave[..n].copy_from_slice(&request.waveform[..n]);
        let host = Tensor::from_f32(vec![samples], &wave)?;
        ops::upload_into(&self.ctx, &host, &scratch.wave_dev)?;
        let wave_dev = scratch.wave_dev.clone();
        if wave_dev.device() != Device::Cuda(self.ctx.device_id()) {
            return Err(Error::Other("whisper waveform upload failed".into()));
        }
        let mut weights = self.weights.borrow_mut();
        let mel = match scratch.frontend_space.as_mut() {
            Some(space) => {
                self.frontend
                    .run_into_ws(&self.ctx, &wave_dev, &mut scratch.mel, space)?
            }
            None => self
                .frontend
                .run_into(&self.ctx, &wave_dev, &mut scratch.mel)?,
        };
        let encoder = Encoder::new(self.config.encoder_layers);
        let memory = match scratch.encoder_space.as_mut() {
            Some(space) => {
                encoder.run_into_ws(&self.ctx, &mut weights, &mel, space, &mut scratch.memory)?
            }
            None => encoder.run_into(&self.ctx, &mut weights, &mel, &mut scratch.memory)?,
        };
        let decoder = Decoder::new(self.config.decoder_layers);
        let Scratch {
            caches,
            generation,
            decoder_space,
            ..
        } = scratch;
        let space = decoder_space
            .as_mut()
            .ok_or_else(|| Error::Other("whisper decoder space is missing".into()))?;
        decoder.bind_encoder_into(&self.ctx, &mut weights, caches.as_mut_slice(), &memory)?;
        let prompt: Vec<i32> = request
            .prompt_token_ids
            .iter()
            .map(|id| *id as i32)
            .collect();
        let max_total = prompt.len() + request.max_new_tokens;
        super::decode_graph::prelude(
            &self.ctx,
            &mut weights,
            &decoder,
            caches.as_mut_slice(),
            &prompt,
            max_total,
            generation,
            space,
        )
    }

    /// Graph path, decode half: capture the step once (per model) and replay
    /// it for every generated token, outside the relaxed session.
    fn transcribe_graph_decode(
        &self,
        start: super::decode_graph::GraphStart,
        scratch: &mut Scratch,
    ) -> Result<crate::asr_trait::AsrTranscription> {
        let decoder = Decoder::new(self.config.decoder_layers);
        let mut weights = self.weights.borrow_mut();
        let Scratch {
            caches,
            generation,
            decoder_space,
            ..
        } = scratch;
        let space = decoder_space
            .as_mut()
            .ok_or_else(|| Error::Other("whisper decoder space is missing".into()))?;
        let (generated, stopped_reason) = {
            let mut graph = self.graph.borrow_mut();
            super::decode_graph::decode(
                &self.ctx,
                &mut weights,
                &decoder,
                caches.as_mut_slice(),
                start,
                generation,
                space,
                &mut graph,
            )?
        };
        let token_ids: Vec<u32> = generated.iter().map(|id| *id as u32).collect();
        let valid_tokens = token_ids.len();
        Ok(crate::asr_trait::AsrTranscription {
            token_ids,
            stopped_reason,
            valid_tokens,
        })
    }
}

/// Device buffers whose addresses stay fixed across transcriptions, so the
/// relaxed session's operator cache keys recur (the pool otherwise rotates
/// them between calls). Built once, only when the session is enabled.
struct Scratch {
    /// `[SAMPLES]` F32 zero-padded waveform (frontend input).
    wave_dev: Tensor,
    /// `[FRAMES, MELS]` F16 log-mel, fed to the encoder as `[1, FRAMES, MELS]`.
    mel: Tensor,
    /// `[1, ENC_FRAMES, 1280]` F16 encoder memory (cross-attention source).
    memory: Tensor,
    /// Self/cross-attention K/V caches, one set per decoder layer.
    caches: Vec<DecoderLayerCache>,
    /// Decode-step id / logits / suppressed-logits / argmax / bias buffers.
    generation: generation::GenerationScratch,
    /// Fixed per-stage workspaces; present unless `APXINF_WHISPER_WS=0`
    /// (which restores the A1′ behaviour on the same binary).
    frontend_space: Option<FrontendSpace>,
    encoder_space: Option<EncoderSpace>,
    decoder_space: Option<DecoderSpace>,
}

/// `APXINF_WHISPER_WS=0` restores the A1′ behaviour (session buffers only).
fn workspace_enabled() -> bool {
    !matches!(std::env::var("APXINF_WHISPER_WS"), Ok(value) if value == "0")
}

/// `APXINF_WHISPER_GRAPH=0` runs the eager decode loop; the graph needs the
/// fixed `DecoderSpace`, so `APXINF_WHISPER_WS=0` implies it off.
fn graph_enabled() -> bool {
    workspace_enabled()
        && !matches!(
            std::env::var("APXINF_WHISPER_GRAPH"),
            Ok(value) if value == "0"
        )
}

impl Scratch {
    fn new(ctx: &Context, config: &WhisperConfig) -> Result<Self> {
        let wave_dev = ctx
            .allocate_output(Shape::new(vec![frontend::SAMPLES]), DType::F32)
            .map_err(|e| Error::Other(format!("whisper scratch waveform: {e}")))?;
        let mel = ctx
            .allocate_output(
                Shape::new(vec![frontend::FRAMES, frontend::MELS]),
                DType::F16,
            )
            .map_err(|e| Error::Other(format!("whisper scratch mel: {e}")))?;
        let memory = ctx
            .allocate_output(
                Shape::new(vec![1, encoder::ENC_FRAMES, encoder::EMBED]),
                DType::F16,
            )
            .map_err(|e| Error::Other(format!("whisper scratch memory: {e}")))?;
        let caches = Decoder::new(config.decoder_layers).alloc_caches(ctx)?;
        let generation = generation::GenerationScratch::new(ctx)?;
        let (frontend_space, encoder_space, decoder_space) = if workspace_enabled() {
            (
                Some(FrontendSpace::new(ctx)?),
                Some(EncoderSpace::new(ctx)?),
                Some(DecoderSpace::new(ctx)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            wave_dev,
            mel,
            memory,
            caches,
            generation,
            frontend_space,
            encoder_space,
            decoder_space,
        })
    }
}

/// `APXINF_WHISPER_SESSION_STATS=1` prints the operator-cache counters of
/// every transcription.
fn stats_enabled() -> bool {
    matches!(
        std::env::var("APXINF_WHISPER_SESSION_STATS"),
        Ok(value) if value == "1"
    )
}

fn report_stats() {
    let (hit, miss, evicted) = pipeline_stats::take_gemm();
    eprintln!("[apxinf-whisper-session] op=gemm hit={hit} miss={miss} evicted={evicted}");
    let (hit, miss, evicted) = pipeline_stats::take_attention();
    eprintln!("[apxinf-whisper-session] op=attn hit={hit} miss={miss} evicted={evicted}");
}

impl AsrTrait for WhisperModel {
    fn contract(&self) -> AsrContract {
        AsrContract {
            sample_rate: self.config.sampling_rate,
            num_mel_bins: self.config.num_mel_bins,
            max_audio_samples: self.config.n_samples,
            max_decoder_positions: self.config.max_target_positions,
            multilingual: true,
            // The checkpoint's map keys carry the special-token wrapper
            // (<|zh|>); the contract advertises bare codes ("zh") because that
            // is what `transcribe` takes as `language`.
            languages: self
                .config
                .lang_to_id
                .keys()
                .map(|key| {
                    key.trim_start_matches("<|")
                        .trim_end_matches("|>")
                        .to_string()
                })
                .collect(),
        }
    }

    fn transcribe(&self, request: &AsrRequest<'_>) -> Result<crate::asr_trait::AsrTranscription> {
        let contract = self.contract();
        if request.waveform.len() > contract.max_audio_samples {
            return Err(Error::Other(format!(
                "waveform has {} samples; the whisper family accepts at most {} (30 s at 16 kHz)",
                request.waveform.len(),
                contract.max_audio_samples
            )));
        }
        if !request.prompt_token_ids.is_empty() {
            return Err(Error::Other(
                "whisper builds its decoder prefix internally; pass an empty prompt_token_ids"
                    .into(),
            ));
        }
        let language = request.language.ok_or_else(|| {
            Error::Other(
                "language auto-detection is not supported; pass an explicit language".into(),
            )
        })?;
        let lang_id = *self
            .config
            .lang_to_id
            .get(&format!("<|{language}|>"))
            .ok_or_else(|| Error::Other(format!("unknown whisper language {language}")))?;
        let task = request.task.unwrap_or("transcribe");
        let task_id = *self.config.task_to_id.get(task).ok_or_else(|| {
            Error::Other(format!(
                "unknown whisper task {task}; expected transcribe or translate"
            ))
        })?;
        // The decoder prefix is a pure function of the language and task, so the
        // family builds it here instead of asking the caller to splice ids:
        // <|startoftranscript|><|lang|><|task|><|notimestamps|>.
        let prefix: Vec<u32> = vec![
            self.config.decoder_start_token_id,
            lang_id,
            task_id,
            self.config.no_timestamps_token_id,
        ];
        let room = contract.max_decoder_positions.saturating_sub(prefix.len());
        let max_new_tokens = request.max_new_tokens.min(room);
        if max_new_tokens == 0 {
            return Err(Error::Other(
                "whisper max_new_tokens leaves no room in the decoder window".into(),
            ));
        }
        let local = AsrRequest {
            waveform: request.waveform,
            language: request.language,
            task: request.task,
            prompt_token_ids: &prefix,
            max_new_tokens,
        };

        let samples = contract.max_audio_samples;
        let result = match self.session.as_ref() {
            Some(session) if graph_enabled() => {
                let mut scratch = self.scratch.borrow_mut();
                let scratch = scratch
                    .as_mut()
                    .ok_or_else(|| Error::Other("whisper session scratch is missing".into()))?;
                let start =
                    session.run(|| self.transcribe_graph_prelude(&local, samples, scratch))?;
                self.transcribe_graph_decode(start, scratch)
            }
            Some(session) => {
                let mut scratch = self.scratch.borrow_mut();
                let scratch = scratch
                    .as_mut()
                    .ok_or_else(|| Error::Other("whisper session scratch is missing".into()))?;
                session.run(|| self.transcribe_window(&local, samples, Some(scratch)))
            }
            None => self.transcribe_window(&local, samples, None),
        };
        if stats_enabled() {
            report_stats();
        }
        result
    }
}
