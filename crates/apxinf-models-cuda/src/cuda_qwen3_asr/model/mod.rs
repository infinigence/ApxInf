//! qwen3-asr model runtime: waveform -> mel -> audio tower -> Qwen3 decode,
//! the eager stage orchestration, and explicit CUDA-Graph preparation.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, CudaBuffer, CudaContext as Context, ExecutionSession, PreparedPhase};

use apxinf_model_api::asr_trait::{AsrRequest, AsrSpec, AsrStopReason, AsrTranscription, PreparedAsr};
use crate::cuda_qwen3_asr::config::*;
use crate::cuda_qwen3_asr::model_runner::decode::{DecodeGraph, DecodeState};
use crate::cuda_qwen3_asr::model_runner::validate_request;
use crate::cuda_qwen3_asr::weights::{DTYPE, Weights};

pub(super) mod decode_step;
pub(super) mod decoder;
pub(super) mod encoder;
pub(super) mod frontend;

use self::decoder::{
    ensure_prefill_workspace, id_to_host, Decoder, KvCaches, PrefillWorkspace, StepWorkspace,
};
use self::encoder::EncodeWorkspace;
use self::frontend::{ensure_workspace as ensure_frontend_workspace, Frontend, FrontendWorkspace};

/// Arena reservation for the frontend + audio tower + prefill stage.
///
/// Most stage outputs are caller-owned tensors (the frontend, encoder and
/// prefill paths write into persistent workspaces), so the arena is reserved
/// for any operator-internal scratch allocated during session preparation.
const STAGE_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

fn build_prompt(n_audio: usize, suffix: &[u32]) -> (Vec<i32>, usize) {
    let mut prompt: Vec<i32> = prompt_prefix().iter().map(|&id| id as i32).collect();
    let audio_offset = prompt.len();
    prompt.extend((0..n_audio).map(|_| AUDIO_TOKEN as i32));
    prompt.extend(suffix.iter().map(|&id| id as i32));
    (prompt, audio_offset)
}

fn finish_transcription(generated: Vec<u32>, max_new_tokens: usize) -> AsrTranscription {
    let stopped_reason = match generated.last() {
        Some(&id) if EOS_TOKENS.contains(&id) => AsrStopReason::Eos,
        _ if generated.len() >= max_new_tokens => AsrStopReason::MaxTokens,
        _ => AsrStopReason::PositionCap,
    };
    let valid_tokens = generated.len();
    AsrTranscription {
        token_ids: generated,
        stopped_reason,
        valid_tokens,
    }
}

/// Execution session for one stage shape, kept across transcriptions.
///
/// Keyed by `(padded_samples, valid_frames)`: both together determine the
/// frontend frame count, audio token count, prompt length, and encoder window
/// layout. A repeated key replays prepared executions instead of re-preparing
/// operators on every transcription. Only the single most recent profile is
/// retained: a transcription whose length maps to a different key replaces
/// (drops) the previous session's prepared executions.
struct StageSession {
    padded_samples: usize,
    valid_frames: usize,
    session: ExecutionSession,
}

pub struct Qwen3AsrModel {
    frontend: Frontend,
    /// Lazy-upload weight store shared with any prepared plan so prepared CUDA
    /// Graphs keep all referenced weights alive even if `Qwen3AsrModel` drops.
    weights: Rc<RefCell<Weights>>,
    /// Persistent `[SAMPLES]` F32 device buffer so eager transcriptions avoid
    /// per-request waveform device allocations and address churn.
    wave_dev: RefCell<Tensor>,
    /// Persistent log-mel frontend scratch, rebuilt only when `valid_frames`
    /// changes.
    frontend_ws: RefCell<Option<FrontendWorkspace>>,
    /// Persistent decode state (KV caches + fixed-address step workspace +
    /// the captured decode graph, built lazily). Owned by the model so the
    /// graph's captured addresses stay valid across transcriptions.
    decode_state: RefCell<DecodeState>,
    /// Persistent audio-tower workspace, rebuilt when the valid frame count
    /// changes (see `encoder::EncodeWorkspace`).
    encode_ws: RefCell<Option<EncodeWorkspace>>,
    /// Persistent `[FRAMES, MEL_BINS]` BF16 mel buffer, allocated once at
    /// load.
    mel: RefCell<Tensor>,
    /// Frontend + audio tower + prefill session, see [`StageSession`].
    stage: RefCell<Option<StageSession>>,
    /// Declared last so CUDA destroys graphs and buffers before the context
    /// that owns their stream and device resources.
    ctx: Arc<Context>,
}

/// Explicitly prepared fixed-shape plan (`AsrTrait::prepare`) holding a
/// captured stage CUDA Graph (frontend + audio tower + prefill) and a captured
/// decode CUDA Graph over dedicated persistent buffers.
pub(crate) struct Qwen3AsrPrepared {
    // Declare graphs first so CUDA destroys captured execs before the buffers
    // and arenas they reference are dropped.
    decode_graph: DecodeGraph,
    stage_phase: PreparedPhase,
    spec: AsrSpec,
    room: usize,
    wave_dev: Tensor,
    _mel: Tensor,
    _frontend_ws: FrontendWorkspace,
    _encode_ws: Option<EncodeWorkspace>,
    _caches: KvCaches,
    prefill_ws: PrefillWorkspace,
    decode_ws: RefCell<StepWorkspace>,
    _frontend: Frontend,
    _weights: Rc<RefCell<Weights>>,
    ctx: Arc<Context>,
}

impl Qwen3AsrModel {
    /// Load a converted checkpoint directory (single `weights.safetensors`).
    pub fn load(directory: &Path, device_id: usize, autotune: bool) -> Result<Self> {
        Self::load_with_recipe_options(directory, device_id, autotune, None)
    }

    /// Load with an explicit recipe cache directory.
    ///
    /// The context created here is the model's own, so it must carry the load
    /// options the caller resolved (online-tune permission and the recipe
    /// directory); otherwise recipes resolve against the process working
    /// directory instead of the caller's tuning directory.
    pub fn load_with_recipe_options(
        directory: &Path,
        device_id: usize,
        autotune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        let ctx = Context::new_with_recipe_options(device_id, autotune, recipe_cache_dir)
            .map_err(Error::Cuda)?;
        let mut weights = Weights::load(directory)?;
        let frontend = Frontend::load(&mut weights, &ctx)?;
        let wave_dev = RefCell::new(ctx.allocate_output(Shape::new(vec![SAMPLES]), DType::F32)?);
        let decode_state = RefCell::new(DecodeState::alloc(&ctx)?);
        let mel = RefCell::new(ctx.allocate_output(
            Shape::new(vec![FRAMES, MEL_BINS]),
            DTYPE,
        )?);
        Ok(Self {
            frontend,
            weights: Rc::new(RefCell::new(weights)),
            wave_dev,
            frontend_ws: RefCell::new(None),
            decode_state,
            encode_ws: RefCell::new(None),
            mel,
            stage: RefCell::new(None),
            ctx: Arc::new(ctx),
        })
    }

    /// Capture a fixed-shape CUDA-Graph execution plan for `spec`.
    pub(crate) fn prepare_internal(&self, spec: &AsrSpec) -> Result<Box<dyn PreparedAsr>> {
        if spec.audio_samples == 0 || spec.audio_samples > SAMPLES {
            return Err(Error::Other(format!(
                "qwen3-asr prepare audio_samples {} must be in 1..={SAMPLES}",
                spec.audio_samples
            )));
        }
        if spec.max_new_tokens == 0 {
            return Err(Error::Other(
                "qwen3-asr max_new_tokens must be at least 1".into(),
            ));
        }
        let suffix = prompt_suffix("Chinese").expect("Chinese prompt suffix exists");
        let padded = padded_samples(spec.audio_samples);
        let valid = valid_frames(spec.audio_samples);
        let n_audio = encoder::audio_token_count(valid);
        let (prompt, audio_offset) = build_prompt(n_audio, &suffix);
        let expected_prompt = prompt.len();
        if spec.prompt_tokens != expected_prompt {
            return Err(Error::Other(format!(
                "qwen3-asr prepare prompt_tokens {} does not match expected {expected_prompt} for {} audio samples",
                spec.prompt_tokens, spec.audio_samples
            )));
        }
        let room = KV_CAPACITY
            .checked_sub(expected_prompt + 1)
            .filter(|&r| r > 0)
            .ok_or_else(|| {
                Error::Other(format!(
                    "kv cache overflow: prompt {expected_prompt} rows leave no decode room in capacity {KV_CAPACITY}"
                ))
            })?;

        let wave_dev = self
            .ctx
            .allocate_output(Shape::new(vec![padded]), DType::F32)?;
        ops::fill_zero(&self.ctx, &wave_dev)
            .map_err(|e| Error::Other(format!("qwen3-asr prepare wave zero: {e}")))?;
        let mut mel = self
            .ctx
            .allocate_output(Shape::new(vec![FRAMES, MEL_BINS]), DTYPE)?;
        let mut frontend_ws = FrontendWorkspace::alloc(&self.ctx, valid)?;
        let mut encode_ws = Some(EncodeWorkspace::alloc(&self.ctx, valid, n_audio)?);
        let mut caches = KvCaches::alloc(&self.ctx)?;
        let mut prefill_ws = PrefillWorkspace::alloc(&self.ctx, expected_prompt)?;
        let mut decode_ws = StepWorkspace::alloc(&self.ctx)?;
        let decoder = Decoder::new();
        decoder.prepare_prefill_inputs(&self.ctx, &mut prefill_ws, &prompt)?;

        let session = ExecutionSession::with_capacity(STAGE_WORKSPACE_BYTES, self.ctx.device_id())?;
        let stage_phase = PreparedPhase::prepare_and_capture(&self.ctx, session, || {
            self.frontend.run_with_workspace(
                &self.ctx,
                &wave_dev,
                valid,
                &mut frontend_ws,
                &mut mel,
            )?;
            let mut weights = self.weights.borrow_mut();
            let encoded = encoder::encode(
                &self.ctx,
                &mut weights,
                &mut encode_ws,
                &mel,
                valid,
                None,
            )?;
            decoder.prefill_device(
                &self.ctx,
                &mut weights,
                &mut caches,
                &mut prefill_ws,
                &encoded.projected,
                audio_offset,
                encoded.n,
            )
        })?;
        let dummy_first_token = id_to_host(&self.ctx, &prefill_ws.index)?;
        let decode_graph = {
            let mut weights = self.weights.borrow_mut();
            DecodeGraph::capture(
                &self.ctx,
                &mut weights,
                &caches,
                &mut decode_ws,
                dummy_first_token,
                spec.prompt_tokens,
            )?
        };
        if std::env::var("APXINF_QWEN3ASR_TIMING").is_ok() {
            eprintln!(
                "[qwen3-asr] prepared stage captured: samples={} valid={valid} prompt={} workspace={}/{} bytes",
                spec.audio_samples,
                spec.prompt_tokens,
                stage_phase.workspace_used(),
                stage_phase.workspace_capacity()
            );
        }

        Ok(Box::new(Qwen3AsrPrepared {
            decode_graph,
            stage_phase,
            spec: *spec,
            room,
            wave_dev,
            _mel: mel,
            _frontend_ws: frontend_ws,
            _encode_ws: encode_ws,
            _caches: caches,
            prefill_ws,
            decode_ws: RefCell::new(decode_ws),
            _frontend: self.frontend.clone(),
            _weights: Rc::clone(&self.weights),
            ctx: Arc::clone(&self.ctx),
        }))
    }

    /// Full greedy transcription used by both `AsrTrait::transcribe` and the
    /// parity tests.
    pub(crate) fn transcribe_internal(
        &self,
        waveform: &[f32],
        language: &str,
        max_new_tokens: usize,
    ) -> Result<AsrTranscription> {
        if max_new_tokens == 0 {
            return Err(Error::Other(
                "qwen3-asr max_new_tokens must be at least 1".into(),
            ));
        }
        let suffix = prompt_suffix(language).ok_or_else(|| {
            Error::Other(format!(
                "qwen3-asr supports the languages {SUPPORTED_LANGUAGES:?}, got {language:?}"
            ))
        })?;
        let samples = waveform.len();
        if samples == 0 {
            return Err(Error::Other("qwen3-asr waveform must not be empty".into()));
        }
        if samples > SAMPLES {
            return Err(Error::Other(format!(
                "waveform has {samples} samples; qwen3-asr accepts at most {SAMPLES} (30 s at 16 kHz)"
            )));
        }

        let padded = padded_samples(samples);
        let valid = valid_frames(samples);
        // Pad non-empty short waveforms up to `padded` (`MIN_SAMPLES = 8000`
        // floor) on upload into the persistent `[SAMPLES]` device buffer.
        let wave_view = {
            let mut bytes = Vec::with_capacity(padded * 4);
            for &sample in waveform {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            bytes.resize(padded * 4, 0u8);
            let wave_dev = self.wave_dev.borrow();
            let buf = CudaBuffer::from_tensor(&wave_dev).map_err(Error::Cuda)?;
            let view = buf
                .view(0, padded * 4)
                .map_err(|e| Error::Other(format!("qwen3-asr wave view: {e}")))?;
            view.copy_from_host_on(&bytes, self.ctx.stream())
                .map_err(|e| Error::Other(format!("qwen3-asr wave upload: {e}")))?;
            view.as_tensor(Shape::new(vec![padded]), DType::F32)
                .map_err(|e| Error::Other(format!("qwen3-asr wave tensor: {e}")))?
        };
        if wave_view.device() != Device::Cuda(self.ctx.device_id()) {
            return Err(Error::Other("qwen3-asr waveform upload failed".into()));
        }

        let timing = std::env::var("APXINF_QWEN3ASR_TIMING").is_ok();
        let t0 = std::time::Instant::now();
        let graph_decode = std::env::var("APXINF_QWEN3ASR_GRAPH")
            .map(|value| value != "0")
            .unwrap_or(true);

        ensure_frontend_workspace(&self.ctx, &mut self.frontend_ws.borrow_mut(), valid)?;
        encoder::ensure_workspace(&self.ctx, &mut self.encode_ws.borrow_mut(), valid)?;
        let n_audio = encoder::audio_token_count(valid);
        let (prompt, audio_offset) = build_prompt(n_audio, &suffix);
        let prompt_len = prompt.len();
        let room = KV_CAPACITY
            .checked_sub(prompt_len + 1)
            .filter(|&r| r > 0)
            .ok_or_else(|| {
                Error::Other(format!(
                    "kv cache overflow: prompt {prompt_len} rows leave no decode room in capacity {KV_CAPACITY}"
                ))
            })?;
        let effective = max_new_tokens.min(room);
        let decoder = Decoder::new();
        {
            let mut state = self.decode_state.borrow_mut();
            ensure_prefill_workspace(&self.ctx, &mut state.prefill_ws, prompt_len)?;
            let prefill_ws = state
                .prefill_ws
                .as_mut()
                .ok_or_else(|| Error::Other("qwen3-asr prefill workspace missing".into()))?;
            decoder.prepare_prefill_inputs(&self.ctx, prefill_ws, &prompt)?;
        }

        {
            let mut slot = self.stage.borrow_mut();
            let reuse = matches!(
                slot.as_ref(),
                Some(existing) if existing.padded_samples == padded && existing.valid_frames == valid
            );
            if reuse {
                let session = slot
                    .as_ref()
                    .map(|existing| existing.session.clone())
                    .ok_or_else(|| Error::Other("qwen3-asr stage session disappeared".into()))?;
                session.run(|| self.run_stage(&wave_view, valid, audio_offset))?;
            } else {
                *slot = None;
                let session = ExecutionSession::with_capacity(
                    STAGE_WORKSPACE_BYTES,
                    self.ctx.device_id(),
                )?;
                session.prepare(|| self.run_stage(&wave_view, valid, audio_offset))?;
                *slot = Some(StageSession {
                    padded_samples: padded,
                    valid_frames: valid,
                    session,
                });
            }
        }
        let first_token = {
            let state = self.decode_state.borrow();
            let prefill_ws = state
                .prefill_ws
                .as_ref()
                .ok_or_else(|| Error::Other("qwen3-asr prefill workspace missing".into()))?;
            id_to_host(&self.ctx, &prefill_ws.index)?
        };
        let t_stage = t0.elapsed();

        let t2 = std::time::Instant::now();
        let generated = if graph_decode {
            let mut state = self.decode_state.borrow_mut();
            let mut weights = self.weights.borrow_mut();
            decoder.generate_graph(
                &self.ctx,
                &mut weights,
                &mut state,
                first_token,
                prompt_len,
                effective,
                &EOS_TOKENS,
            )?
        } else {
            let mut state = self.decode_state.borrow_mut();
            let mut weights = self.weights.borrow_mut();
            let session =
                ExecutionSession::with_capacity(STAGE_WORKSPACE_BYTES, self.ctx.device_id())?;
            session.prepare(|| {
                decoder.decode_eager(
                    &self.ctx,
                    &mut weights,
                    &mut state,
                    first_token,
                    prompt_len,
                    effective,
                    &EOS_TOKENS,
                )
            })?
        };
        if timing {
            eprintln!(
                "[qwen3-asr] samples={samples} padded={padded} valid={valid} stage={t_stage:?} decode={:?} total={:?}",
                t2.elapsed(),
                t0.elapsed()
            );
        }

        Ok(finish_transcription(generated, max_new_tokens))
    }

    /// Log-mel frontend + audio tower + prefill: device-only traversal executed
    /// inside a [`StageSession`]. Host input setup and the argmax readback run
    /// outside the session.
    fn run_stage(&self, wave_dev: &Tensor, valid: usize, audio_offset: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut mel = self.mel.borrow_mut();
        let mut frontend_ws_opt = self.frontend_ws.borrow_mut();
        let frontend_ws = frontend_ws_opt
            .as_mut()
            .ok_or_else(|| Error::Other("qwen3-asr frontend workspace missing".into()))?;
        self.frontend
            .run_with_workspace(&self.ctx, wave_dev, valid, frontend_ws, &mut mel)?;
        let t_frontend = t0.elapsed();

        let mut weights = self.weights.borrow_mut();
        let mut encode_ws = self.encode_ws.borrow_mut();
        let t1 = std::time::Instant::now();
        let encoded = encoder::encode(
            &self.ctx,
            &mut weights,
            &mut encode_ws,
            &mel,
            valid,
            None,
        )?;
        let t_encode = t1.elapsed();

        let decoder = Decoder::new();
        let mut state = self.decode_state.borrow_mut();
        let state_ref = &mut *state;
        let prefill_ws = state_ref
            .prefill_ws
            .as_mut()
            .ok_or_else(|| Error::Other("qwen3-asr prefill workspace missing".into()))?;
        decoder.prefill_device(
            &self.ctx,
            &mut weights,
            &mut state_ref.caches,
            prefill_ws,
            &encoded.projected,
            audio_offset,
            encoded.n,
        )?;
        if std::env::var("APXINF_QWEN3ASR_TIMING").is_ok() {
            eprintln!(
                "[qwen3_asr] frontend={t_frontend:?} encode={t_encode:?} stage={:?}",
                t0.elapsed()
            );
        }
        Ok(())
    }
}

impl PreparedAsr for Qwen3AsrPrepared {
    fn spec(&self) -> &AsrSpec {
        &self.spec
    }

    fn run(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription> {
        let _language = validate_request(request)?;
        if request.waveform.len() != self.spec.audio_samples {
            return Err(Error::Other(format!(
                "qwen3-asr prepared profile expects {} audio samples, got {}",
                self.spec.audio_samples,
                request.waveform.len()
            )));
        }
        if request.max_new_tokens > self.spec.max_new_tokens {
            return Err(Error::Other(format!(
                "qwen3-asr request max_new_tokens {} exceeds prepared {}",
                request.max_new_tokens, self.spec.max_new_tokens
            )));
        }

        let mut bytes = Vec::with_capacity(request.waveform.len() * 4);
        for &sample in request.waveform {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        let buf = CudaBuffer::from_tensor(&self.wave_dev).map_err(Error::Cuda)?;
        buf.copy_from_host_on(&bytes, self.ctx.stream())
            .map_err(|e| Error::Other(format!("qwen3-asr prepared wave upload: {e}")))?;

        self.stage_phase.replay()?;
        let first_token = id_to_host(&self.ctx, &self.prefill_ws.index)?;
        let effective = request.max_new_tokens.min(self.room);
        let mut decode_ws = self.decode_ws.borrow_mut();
        let generated = Decoder::new().replay_graph(
            &self.ctx,
            &self.decode_graph,
            &mut decode_ws,
            &self.prefill_ws.index,
            first_token,
            self.spec.prompt_tokens,
            effective,
            &EOS_TOKENS,
        )?;
        Ok(finish_transcription(generated, request.max_new_tokens))
    }
}

/// Languages with a hard-coded prompt suffix in v1.
pub const SUPPORTED_LANGUAGES: [&str; 1] = ["Chinese"];
