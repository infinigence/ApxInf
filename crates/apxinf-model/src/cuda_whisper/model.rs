//! Whisper model runtime: waveform -> mel -> encoder -> decoder -> token ids.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::pipeline_stats;
use apxinf_cuda_new::{CudaBuffer, ExecutionSession, HostMappedBuffer, PreparedPhase};

use super::config::WhisperConfig;
use super::decoder::{Decoder, DecoderLayerCache, DecoderSpace};
use super::encoder::{self, Encoder, EncoderSpace};
use super::frontend::{self, Frontend, FrontendSpace};
use super::generation;
use super::ops;
use super::shape;
use super::weights::Weights;
use crate::asr_trait::{
    AsrContract, AsrRequest, AsrSpec, AsrTrait, AsrTranscription, PreparedAsr,
};
use apxinf_cuda_new::CudaContext as Context;

pub struct WhisperModel {
    config: WhisperConfig,
    /// Environment switch snapshotted at load; changing it afterwards cannot
    /// change a loaded model's execution path.
    graph_enabled: bool,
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
    /// Frontend constants and lazy-upload weight store. Declared after the
    /// session/graph/scratch fields so captured graphs and prepared session
    /// state drop while their referenced device buffers are still alive.
    /// `weights` is shared through an `Rc` so prepared plans keep referenced
    /// weights alive.
    frontend: Rc<Frontend>,
    weights: Rc<RefCell<Weights>>,
    /// Declared last so CUDA destroys graphs, sessions and buffers while the
    /// context owning their stream and device resources is still alive.
    ctx: Arc<Context>,
}

impl WhisperModel {
    pub fn load(
        directory: &Path,
        device_id: usize,
        autotune: bool,
        recipe_dir: Option<String>,
    ) -> Result<Self> {
        let config = WhisperConfig::from_dir(directory)?;
        shape::verify()?;
        let ctx = Context::new_with_recipe_options(device_id, autotune, recipe_dir)
            .map_err(Error::Cuda)?;
        let mut weights = Weights::load(directory)?;
        let frontend = Rc::new(Frontend::load(&mut weights, &ctx)?);
        if stats_enabled() {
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
        }
        let session_enabled = !matches!(
            std::env::var("APXINF_WHISPER_SESSION"),
            Ok(value) if value == "0"
        );
        let workspace_enabled = env_workspace_enabled();
        let graph_enabled = workspace_enabled
            && !matches!(
                std::env::var("APXINF_WHISPER_GRAPH"),
                Ok(value) if value == "0"
            );
        let session = if session_enabled {
            Some(ExecutionSession::dynamic(device_id)?)
        } else {
            None
        };
        let scratch = session
            .as_ref()
            .map(|_| Scratch::new(&ctx, &config, workspace_enabled))
            .transpose()?;
        Ok(Self {
            config,
            graph_enabled,
            session,
            graph: RefCell::new(None),
            scratch: RefCell::new(scratch),
            frontend,
            weights: Rc::new(RefCell::new(weights)),
            ctx: Arc::new(ctx),
        })
    }

    /// One canonical 30 s window through the frontend, encoder and decoder.
    /// `scratch` supplies the session's persistent buffers; `None` allocates
    /// every buffer per call, exactly as the session-less path does.
    fn transcribe_window(
        &self,
        request: &AsrRequest<'_>,
        samples: usize,
        masks: &generation::Masks,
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
            // Stream-ordered, like the session path above: the frontend runs on
            // the context's non-blocking stream (#219 P1).
            None => apxinf_cuda_new::transfers::to_cuda_on(&self.ctx, &host)?,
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
        let max_total = prompt
            .len()
            .checked_add(request.max_new_tokens)
            .ok_or_else(|| {
                Error::Other("whisper max_new_tokens overflows the decoder position count".into())
            })?;
        let (generated, stopped_reason) = generation::greedy_from_prompt(
            &self.ctx,
            &mut weights,
            &decoder,
            caches.as_mut_slice(),
            &prompt,
            max_total,
            masks,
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
        let max_total = prompt
            .len()
            .checked_add(request.max_new_tokens)
            .ok_or_else(|| {
                Error::Other("whisper max_new_tokens overflows the decoder position count".into())
            })?;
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

    /// Prepare a fixed-profile plan: capture frontend + encoder +
    /// cross-attention bind as one stage graph and capture the decode graph
    /// once. Each replay uploads the waveform, replays the stage, runs the
    /// language/task prelude eagerly (for the host-visible first token) and
    /// replays the captured decode graph.
    pub(crate) fn prepare_internal(&self, spec: &AsrSpec) -> Result<Box<dyn PreparedAsr>> {
        validate_prepared_spec(spec)?;
        let prefix_len = generation::prefix().len();

        let ctx = &self.ctx;
        let wave_dev = ctx
            .allocate_output(Shape::new(vec![frontend::SAMPLES]), DType::F32)
            .map_err(|e| Error::Other(format!("whisper prepared waveform: {e}")))?;
        apxinf_cuda_new::ops::fill_zero(ctx, &wave_dev)
            .map_err(|e| Error::Other(format!("whisper prepared waveform zero: {e}")))?;
        let mut mel = ctx
            .allocate_output(
                Shape::new(vec![frontend::FRAMES, frontend::MELS]),
                DType::F16,
            )
            .map_err(|e| Error::Other(format!("whisper prepared mel: {e}")))?;
        let mut memory = ctx
            .allocate_output(
                Shape::new(vec![1, encoder::ENC_FRAMES, encoder::EMBED]),
                DType::F16,
            )
            .map_err(|e| Error::Other(format!("whisper prepared memory: {e}")))?;
        let mut frontend_space = FrontendSpace::new(ctx)?;
        let mut encoder_space = EncoderSpace::new(ctx)?;
        let mut decoder_space = DecoderSpace::new(ctx)?;
        let decoder = Decoder::new(self.config.decoder_layers);
        let mut caches = decoder.alloc_caches(ctx)?;
        let mut gen_scratch = generation::GenerationScratch::new(
            ctx,
            &generation::Masks::from_config(&self.config),
        )?;

        let frontend_rc = Rc::clone(&self.frontend);
        let weights_rc = Rc::clone(&self.weights);
        let encoder = Encoder::new(self.config.encoder_layers);
        let stage_phase = {
            let session = ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
            PreparedPhase::prepare_and_capture(ctx, session, || {
                let mel_view =
                    frontend_rc.run_into_ws(ctx, &wave_dev, &mut mel, &mut frontend_space)?;
                let mut weights_guard = weights_rc.borrow_mut();
                let memory_view = encoder.run_into_ws(
                    ctx,
                    &mut weights_guard,
                    &mel_view,
                    &mut encoder_space,
                    &mut memory,
                )?;
                decoder.bind_encoder_into(ctx, &mut weights_guard, &mut caches, &memory_view)
            })?
        };
        let decode_graph = {
            let mut weights_guard = weights_rc.borrow_mut();
            super::decode_graph::capture_for_plan(
                ctx,
                &mut weights_guard,
                &decoder,
                &mut caches,
                &mut gen_scratch,
                &mut decoder_space,
                prefix_len,
            )?
        };
        // The per-request language/task prelude runs eagerly outside the
        // captured stage graph, so it needs its own relaxed session. Replay
        // the stage graph once and warm the prelude during prepare so the
        // first `run` does not prepare native executions.
        let prelude_session = ExecutionSession::dynamic(ctx.device_id())?;
        stage_phase.replay()?;
        {
            let mut weights_guard = weights_rc.borrow_mut();
            let prompt = generation::prefix();
            let requested_total = prompt.len() + 1;
            prelude_session.run(|| {
                let _ = super::decode_graph::prelude(
                    ctx,
                    &mut weights_guard,
                    &decoder,
                    &mut caches,
                    &prompt,
                    requested_total,
                    &mut gen_scratch,
                    &mut decoder_space,
                )?;
                Ok(())
            })?;
        }

        Ok(Box::new(WhisperPrepared {
            decode_graph,
            stage_phase,
            prelude_session,
            spec: *spec,
            config: self.config.clone(),
            wave_dev,
            _mel: mel,
            _memory: memory,
            _frontend_space: frontend_space,
            _encoder_space: encoder_space,
            caches: RefCell::new(caches),
            generation: RefCell::new(gen_scratch),
            decoder_space: RefCell::new(decoder_space),
            upload_staging: HostMappedBuffer::alloc(
                frontend::SAMPLES * std::mem::size_of::<f32>(),
                ctx.device_id(),
            )
            .map_err(Error::Cuda)?,
            _frontend: Rc::clone(&self.frontend),
            weights: Rc::clone(&self.weights),
            ctx: Arc::clone(&self.ctx),
        }))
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
fn env_workspace_enabled() -> bool {
    !matches!(std::env::var("APXINF_WHISPER_WS"), Ok(value) if value == "0")
}

impl Scratch {
    fn new(ctx: &Context, config: &WhisperConfig, workspace_enabled: bool) -> Result<Self> {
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
        let generation = generation::GenerationScratch::new(ctx, &generation::Masks::from_config(config))?;
        let (frontend_space, encoder_space, decoder_space) = if workspace_enabled {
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

/// Validate a direct (non-prepared) request waveform before any device work.
fn validate_waveform(waveform: &[f32], max_samples: usize) -> Result<()> {
    if waveform.is_empty() {
        return Err(Error::Other("whisper waveform must not be empty".into()));
    }
    if waveform.len() > max_samples {
        return Err(Error::Other(format!(
            "waveform has {} samples; the whisper family accepts at most {} (30 s at 16 kHz)",
            waveform.len(),
            max_samples
        )));
    }
    validate_finite_samples(waveform)
}

fn validate_finite_samples(waveform: &[f32]) -> Result<()> {
    if let Some(index) = waveform.iter().position(|sample| !sample.is_finite()) {
        return Err(Error::Other(format!(
            "whisper waveform contains a non-finite sample at index {index}"
        )));
    }
    Ok(())
}

fn whisper_prefix(config: &WhisperConfig, request: &AsrRequest<'_>) -> Result<Vec<i32>> {
    if !request.prompt_token_ids.is_empty() {
        return Err(Error::Other(
            "whisper builds its decoder prefix internally; pass an empty prompt_token_ids".into(),
        ));
    }
    let language = request.language.ok_or_else(|| {
        Error::Other("language auto-detection is not supported; pass an explicit language".into())
    })?;
    let task = request.task.unwrap_or("transcribe");
    generation::prefix_for(config, language, task)
}

impl AsrTrait for WhisperModel {
    fn contract(&self) -> AsrContract {
        let mut languages: Vec<String> = self
            .config
            .lang_to_id
            .keys()
            .map(|key| {
                key.trim_start_matches("<|")
                    .trim_end_matches("|>")
                    .to_string()
            })
            .collect();
        languages.sort_unstable();
        AsrContract {
            model_type: "whisper".to_string(),
            vocab_size: self.config.vocab_size,
            default_max_new_tokens: self.config.max_target_positions - generation::prefix().len(),
            sample_rate: self.config.sampling_rate,
            num_mel_bins: self.config.num_mel_bins,
            max_audio_samples: self.config.n_samples,
            max_decoder_positions: self.config.max_target_positions,
            multilingual: true,
            languages,
        }
    }

    fn transcribe(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription> {
        let contract = self.contract();
        validate_waveform(request.waveform, contract.max_audio_samples)?;
        if request.max_new_tokens == 0 {
            return Err(Error::Other(
                "whisper max_new_tokens must be at least 1".into(),
            ));
        }
        let prefix = whisper_prefix(&self.config, request)?;
        let prefix_u32: Vec<u32> = prefix.iter().map(|id| *id as u32).collect();
        // Keep the request cap unclamped: the eager loop and the graph prelude
        // clamp to the decoder position window themselves and use the
        // unclamped total to distinguish MaxTokens from PositionCap.
        let _ = prefix
            .len()
            .checked_add(request.max_new_tokens)
            .ok_or_else(|| {
                Error::Other("whisper max_new_tokens overflows the decoder position count".into())
            })?;
        let local = AsrRequest {
            waveform: request.waveform,
            language: request.language,
            task: request.task,
            prompt_token_ids: &prefix_u32,
            max_new_tokens: request.max_new_tokens,
        };

        let samples = contract.max_audio_samples;
        // The generation masks come from the checkpoint config, not from a
        // compiled-in table, so a different `suppress_tokens` list is honoured.
        let masks = generation::Masks::from_config(&self.config);
        let result = match self.session.as_ref() {
            Some(session) if self.graph_enabled => {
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
                session.run(|| self.transcribe_window(&local, samples, &masks, Some(scratch)))
            }
            None => self.transcribe_window(&local, samples, &masks, None),
        };
        if stats_enabled() {
            report_stats();
        }
        result
    }

    fn prepare(&self, spec: &AsrSpec) -> Result<Box<dyn PreparedAsr>> {
        self.prepare_internal(spec)
    }
}

/// Validate an [`AsrSpec`] against Whisper's fixed profile before allocating
/// or capturing anything.
pub(crate) fn validate_prepared_spec(spec: &AsrSpec) -> Result<()> {
    let prefix_len = generation::prefix().len();
    if spec.audio_samples == 0 {
        return Err(Error::Other(
            "whisper audio_samples must be at least 1".into(),
        ));
    }
    if spec.audio_samples > frontend::SAMPLES {
        return Err(Error::Other(format!(
            "whisper prepared audio_samples {} exceeds the {} sample canonical window \
             (30 s at 16 kHz)",
            spec.audio_samples,
            frontend::SAMPLES
        )));
    }
    if spec.prompt_tokens != prefix_len {
        return Err(Error::Other(format!(
            "whisper prepared profile expects prompt_tokens {prefix_len}, got {}",
            spec.prompt_tokens
        )));
    }
    if spec.max_new_tokens == 0 {
        return Err(Error::Other(
            "whisper max_new_tokens must be at least 1".into(),
        ));
    }
    let max_new_tokens = shape::MAX_TARGET_POSITIONS - prefix_len;
    if spec.max_new_tokens > max_new_tokens {
        return Err(Error::Other(format!(
            "whisper prepared max_new_tokens {} exceeds {max_new_tokens} \
             ({} decoder positions minus the {prefix_len}-token prefix)",
            spec.max_new_tokens,
            shape::MAX_TARGET_POSITIONS
        )));
    }
    Ok(())
}

/// Explicitly prepared fixed-profile Whisper plan (`AsrTrait::prepare`).
///
/// Captures the frontend + encoder + cross-attention bind as one stage CUDA
/// graph and captures the decode graph once; each replay uploads the waveform,
/// replays the stage graph, runs the language/task prefix warm-up and first
/// prediction eagerly (it needs a host-visible token id) inside its own relaxed
/// session, then replays the captured decode graph for the
/// remaining tokens.
pub(crate) struct WhisperPrepared {
    // Graphs first: captured nodes address the buffers and arenas below.
    decode_graph: super::decode_graph::DecodeGraph,
    stage_phase: PreparedPhase,
    prelude_session: ExecutionSession,
    spec: AsrSpec,
    config: WhisperConfig,
    wave_dev: Tensor,
    _mel: Tensor,
    _memory: Tensor,
    _frontend_space: FrontendSpace,
    _encoder_space: EncoderSpace,
    caches: RefCell<Vec<DecoderLayerCache>>,
    generation: RefCell<generation::GenerationScratch>,
    decoder_space: RefCell<DecoderSpace>,
    /// Pinned host staging for the zero-padded waveform; the tail beyond
    /// `spec.audio_samples` is initialized to zero and never overwritten.
    upload_staging: HostMappedBuffer,
    _frontend: Rc<Frontend>,
    weights: Rc<RefCell<Weights>>,
    /// Declared last: the context owns the stream and device resources used by
    /// the captured graphs and buffers above.
    ctx: Arc<Context>,
}

impl PreparedAsr for WhisperPrepared {
    fn spec(&self) -> &AsrSpec {
        &self.spec
    }

    fn run(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription> {
        if request.waveform.len() != self.spec.audio_samples {
            return Err(Error::Other(format!(
                "whisper prepared profile expects {} audio samples, got {}",
                self.spec.audio_samples,
                request.waveform.len()
            )));
        }
        validate_finite_samples(request.waveform)?;
        if request.max_new_tokens == 0 {
            return Err(Error::Other(
                "whisper max_new_tokens must be at least 1".into(),
            ));
        }
        if request.max_new_tokens > self.spec.max_new_tokens {
            return Err(Error::Other(format!(
                "whisper request max_new_tokens {} exceeds prepared {}",
                request.max_new_tokens, self.spec.max_new_tokens
            )));
        }
        let prompt = whisper_prefix(&self.config, request)?;
        let requested_total = prompt
            .len()
            .checked_add(request.max_new_tokens)
            .ok_or_else(|| {
                Error::Other("whisper max_new_tokens overflows the decoder position count".into())
            })?;

        self.upload_staging
            .write_f32s_at(0, request.waveform)
            .map_err(Error::Cuda)?;
        let wave_buffer = CudaBuffer::from_tensor(&self.wave_dev).map_err(Error::Cuda)?;
        wave_buffer
            .copy_from_host_async(
                &self.ctx,
                0,
                &self.upload_staging,
                0,
                frontend::SAMPLES * std::mem::size_of::<f32>(),
            )
            .map_err(|e| Error::Other(format!("whisper prepared waveform upload: {e}")))?;

        self.stage_phase
            .replay()
            .map_err(|e| Error::Other(format!("whisper prepared stage replay: {e}")))?;

        let mut weights = self.weights.borrow_mut();
        let mut caches = self.caches.borrow_mut();
        let mut scratch = self.generation.borrow_mut();
        let mut space = self.decoder_space.borrow_mut();
        let decoder = Decoder::new(self.config.decoder_layers);
        let mut start = None;
        self.prelude_session
            .run(|| {
                start = Some(super::decode_graph::prelude(
                    &self.ctx,
                    &mut *weights,
                    &decoder,
                    caches.as_mut_slice(),
                    &prompt,
                    requested_total,
                    &mut *scratch,
                    &mut *space,
                )?);
                Ok(())
            })
            .map_err(|e| Error::Other(format!("whisper prepared prelude: {e}")))?;
        let start = start.ok_or_else(|| {
            Error::Other("whisper prepared prelude produced no decode state".into())
        })?;
        let (generated, stopped_reason) = super::decode_graph::replay_captured(
            &self.ctx,
            start,
            &mut *scratch,
            &mut *space,
            caches.as_mut_slice(),
            &self.decode_graph,
        )
        .map_err(|e| Error::Other(format!("whisper prepared decode replay: {e}")))?;
        let token_ids: Vec<u32> = generated.iter().map(|id| *id as u32).collect();
        let valid_tokens = token_ids.len();
        Ok(AsrTranscription {
            token_ids,
            stopped_reason,
            valid_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::frontend::SAMPLES;
    use super::{validate_prepared_spec, validate_waveform};
    use crate::asr_trait::AsrSpec;

    fn spec(audio_samples: usize, prompt_tokens: usize, max_new_tokens: usize) -> AsrSpec {
        AsrSpec {
            audio_samples,
            prompt_tokens,
            max_new_tokens,
        }
    }

    #[test]
    fn prepared_spec_accepts_the_canonical_window_and_a_short_window() {
        validate_prepared_spec(&spec(SAMPLES, 4, 444)).unwrap();
        validate_prepared_spec(&spec(1, 4, 1)).unwrap();
    }

    #[test]
    fn prepared_spec_rejects_invalid_profiles() {
        for (bad, needle) in [
            (spec(0, 4, 444), "audio_samples"),
            (spec(SAMPLES + 1, 4, 444), "audio_samples"),
            (spec(SAMPLES, 3, 444), "prompt_tokens"),
            (spec(SAMPLES, 4, 0), "max_new_tokens"),
            (spec(SAMPLES, 4, 445), "max_new_tokens"),
        ] {
            let message = validate_prepared_spec(&bad).unwrap_err().to_string();
            assert!(message.contains(needle), "{message}");
        }
    }

    #[test]
    fn waveform_validation_rejects_empty_oversized_and_non_finite_samples() {
        let max = SAMPLES;
        assert!(validate_waveform(&[], max)
            .unwrap_err()
            .to_string()
            .contains("must not be empty"));
        assert!(validate_waveform(&vec![0.0; max + 1], max)
            .unwrap_err()
            .to_string()
            .contains("at most 480000"));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let message = validate_waveform(&[0.0, bad, 0.0], max)
                .unwrap_err()
                .to_string();
            assert!(
                message.contains("non-finite sample at index 1"),
                "{message}"
            );
        }
        validate_waveform(&[0.0, 1.0, -1.0], max).unwrap();
    }
}
