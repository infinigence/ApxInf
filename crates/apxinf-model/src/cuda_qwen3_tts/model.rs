//! Qwen3-TTS talker runtime: external-embeds prefill + one-frame-per-step
//! greedy decode.
//!
//! The component exposes device-side text projection, but its caller still
//! assembles the talker prompt and per-frame inputs. It owns the talker and
//! predictor caches and their captured graphs; waveform decoding is separate.

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use apxinf_core::storage::GpuStorageHandle;
use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};
use apxinf_cuda_new::{CudaContext as Context, ExecutionSession, ops, transfers};
use half::bf16;

use super::code_predictor::{PredictorGraph, PredictorState, predictor_body, predictor_margins};
use super::config::*;
use super::decode_graph::{AttnMode, DecodeGraph, DecodeState, step_body};
use super::decoder::{Decoder, DecoderStages, PrefillWorkspace, id_to_host};
use apxinf_cuda_new::ops::attention::KvCacheDecodeMeta;

pub(super) struct FixedTalker {
    decode: DecodeState,
    predictor: PredictorState,
}

impl FixedTalker {
    pub(super) fn new(ctx: &Context, rows: usize, budget: usize) -> Result<Self> {
        if rows == 0 || rows >= KV_CAPACITY || budget == 0 || budget > KV_CAPACITY - rows + 1 {
            return Err(Error::Other(
                "fixed generation exceeds the Talker KV capacity".into(),
            ));
        }
        let mut decode = DecodeState::alloc(ctx)?;
        decode.prefill_ws = Some(PrefillWorkspace::alloc(ctx, rows)?);
        decode.ws.decode_meta = KvCacheDecodeMeta::new_device(ctx, KV_CAPACITY)?;
        Ok(Self {
            decode,
            predictor: PredictorState::alloc(ctx)?,
        })
    }

    pub(super) fn prefill(
        &mut self,
        model: &Qwen3TtsModel,
        input: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let state = &mut self.decode;
        let ws = state
            .prefill_ws
            .as_mut()
            .ok_or_else(|| Error::Other("fixed prefill workspace missing".into()))?;
        if input.shape().dims() != [ws.tokens, TXT_HIDDEN] {
            return Err(Error::Other(
                "fixed prefill does not match the prompt shape".into(),
            ));
        }
        let (hidden, _) = Decoder::new().prefill(
            &model.ctx,
            &mut model.weights.borrow_mut(),
            &mut state.caches,
            ws,
            input,
            None,
        )?;
        Ok((hidden, ws.logits.clone()))
    }

    pub(super) fn predict(
        &mut self,
        model: &Qwen3TtsModel,
        hidden: &Tensor,
        code: &Tensor,
    ) -> Result<Tensor> {
        let state = &mut self.predictor;
        state.ws.set_frame_device(&model.ctx, hidden, code)?;
        predictor_body(
            &model.ctx,
            &mut model.weights.borrow_mut(),
            &state.caches,
            &mut state.ws,
        )?;
        Ok(state.ws.frame_codes())
    }

    pub(super) fn bind_device_position(&mut self) -> Result<KvCacheDecodeMeta> {
        let ws = &mut self.decode.ws;
        ws.positions = ws.decode_meta.device_position()?;
        Ok(ws.decode_meta.clone())
    }

    pub(super) fn last_frame(&self) -> Tensor {
        self.predictor.ws.frame_codes()
    }

    pub(super) fn decode_device_position(
        &mut self,
        model: &Qwen3TtsModel,
        input: &Tensor,
        first_position: usize,
    ) -> Result<(Tensor, Tensor)> {
        self.decode_step(model, input, first_position)
    }

    fn decode_step(
        &mut self,
        model: &Qwen3TtsModel,
        input: &Tensor,
        position: usize,
    ) -> Result<(Tensor, Tensor)> {
        let state = &mut self.decode;
        let ws = &mut state.ws;
        transfers::copy_cuda_to_cuda(&model.ctx, input, &ws.x)?;
        step_body(
            &model.ctx,
            &mut model.weights.borrow_mut(),
            &state.caches,
            ws,
            position,
            state.attn,
        )?;
        Ok((ws.final_norm.clone(), ws.logits.clone()))
    }
}
use super::weights::Weights;

pub struct Qwen3TtsModel {
    ctx: Arc<Context>,
    /// Persistent decode state (KV caches + fixed-address step workspace +
    /// persistent prefill workspace + the captured decode graph, built
    /// lazily). Owned by the model so the graph's captured addresses stay
    /// valid across runs; see `decode_graph::DecodeState`.
    decode_state: RefCell<DecodeState>,
    /// Code predictor state (5-layer 1024-width frame pass): its own 16-row
    /// KV caches, fixed-address workspace and captured frame graph, kept out
    /// of `DecodeState` so the talker decode graph stays untouched.
    predictor: RefCell<PredictorState>,
    /// These phases have different operator sequences. Keep a session for
    /// each so preparing one phase preserves the other's cached traversal.
    /// Disable both with APXINF_QWEN3TTS_SESSION=0 for A/B measurement.
    prefill_session: Option<ExecutionSession>,
    decode_session: Option<ExecutionSession>,
    /// Prefill needs a fresh traversal when the workspace's row count changes.
    prefill_prepared: Cell<Option<usize>>,
    eager_prepared: Cell<bool>,
    /// Lazy-upload weight store: uploads are mutating, the public API takes
    /// `&self` (same interior-mutability shape as the qwen3-asr model).
    weights: RefCell<Weights>,
}

/// 加载/上传统计（冒烟与汇报用）。
pub struct WeightStats {
    pub bytes: usize,
    pub tensors: usize,
    pub consumed_keys: usize,
    pub skipped: usize,
    pub uploaded: usize,
    pub upload_us: u128,
}

impl Qwen3TtsModel {
    /// Load the stock HF checkpoint directory (`model.safetensors`; the
    /// talker subset is converted at load, `speech_tokenizer/` is not read).
    pub fn load(directory: &Path, device_id: usize, autotune: bool) -> Result<Self> {
        Self::load_with_recipe_options(directory, device_id, autotune, None)
    }

    /// Load with an explicit recipe cache directory.
    pub fn load_with_recipe_options(
        directory: &Path,
        device_id: usize,
        autotune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        let ctx = Context::new_with_recipe_options(device_id, autotune, recipe_cache_dir)
            .map_err(Error::Cuda)?;
        let mut weights = Weights::load(directory)?;
        weights.register_w8(&ctx)?;
        Self::from_weights(ctx, weights)
    }

    #[cfg(test)]
    pub(super) fn load_with_speaker(
        directory: &Path,
        device_id: usize,
        autotune: bool,
    ) -> Result<(Self, super::speaker::SpeakerEncoder)> {
        Self::load_with_speaker_and_recipe_options(directory, device_id, autotune, None)
    }

    pub(super) fn load_with_speaker_and_recipe_options(
        directory: &Path,
        device_id: usize,
        autotune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<(Self, super::speaker::SpeakerEncoder)> {
        let ctx = Context::new_with_recipe_options(device_id, autotune, recipe_cache_dir)
            .map_err(Error::Cuda)?;
        let (weights, speaker) = Weights::load_with(directory, |checkpoint| {
            super::speaker::SpeakerEncoder::from_weights(&ctx, checkpoint)
        })?;
        Ok((Self::from_weights(ctx, weights)?, speaker))
    }

    fn from_weights(ctx: Context, weights: Weights) -> Result<Self> {
        let device_id = ctx.device_id();
        eprintln!(
            "[qwen3-tts] talker weights loaded: {} bytes, {} tensors (consumed {} HF keys, skipped {})",
            weights.total_bytes(),
            weights.tensor_keys(),
            weights.consumed_keys(),
            weights.skipped_keys()
        );
        let decode_state = RefCell::new(DecodeState::alloc(&ctx)?);
        let predictor = RefCell::new(PredictorState::alloc(&ctx)?);
        let (prefill_session, decode_session) = match std::env::var("APXINF_QWEN3TTS_SESSION") {
            Ok(value) if value == "0" => (None, None),
            _ => (
                Some(ExecutionSession::with_capacity(
                    128 * 1024 * 1024,
                    device_id,
                )?),
                Some(ExecutionSession::with_capacity(
                    16 * 1024 * 1024,
                    device_id,
                )?),
            ),
        };
        Ok(Self {
            ctx: Arc::new(ctx),
            weights: RefCell::new(weights),
            decode_state,
            predictor,
            prefill_session,
            decode_session,
            prefill_prepared: Cell::new(None),
            eager_prepared: Cell::new(false),
        })
    }

    pub(super) fn prompt_context(&self) -> &Context {
        &self.ctx
    }

    pub(super) fn shared_context(&self) -> Arc<Context> {
        Arc::clone(&self.ctx)
    }

    pub(super) fn embed_codec_ids(&self, ids: &Tensor) -> Result<Tensor> {
        let ctx = &self.ctx;
        let &[rows] = ids.shape().dims() else {
            return Err(Error::Other("Qwen3-TTS codec IDs must be a vector".into()));
        };
        if rows == 0 || rows >= KV_CAPACITY {
            return Err(Error::Other("invalid Qwen3-TTS codec ID count".into()));
        }
        let output = ctx.allocate_output(Shape::new(vec![rows, TXT_HIDDEN]), DType::BF16)?;
        let table = self.weights.borrow_mut().get(ctx, "codec.embed.w")?;
        ops::embedding_gather(ctx, &table, ids, &output)?;
        Ok(output)
    }

    /// Project request token IDs already uploaded as an I32 vector on this device.
    /// This component path takes IDs validated by the tokenizer, not raw text.
    pub fn project_text_ids(&self, ids: &Tensor) -> Result<Tensor> {
        let &[tokens] = ids.shape().dims() else {
            return Err(Error::Other("Qwen3-TTS text IDs must be a vector".into()));
        };
        let ctx = &self.ctx;
        if tokens == 0
            || tokens >= KV_CAPACITY
            || ids.dtype() != DType::I32
            || ids.device() != apxinf_core::Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other("invalid Qwen3-TTS text ID tensor".into()));
        }
        let alloc = || ctx.allocate_output(Shape::new(vec![tokens, TXT_HIDDEN]), DType::BF16);
        let mut weights = self.weights.borrow_mut();
        let table = weights.get(ctx, "text.embed.w")?;
        let fc1_w = weights.get(ctx, "text.projection.fc1.w")?;
        let fc1_b = weights.get(ctx, "text.projection.fc1.b")?;
        let fc2_w = weights.get(ctx, "text.projection.fc2.w")?;
        let fc2_b = weights.get(ctx, "text.projection.fc2.b")?;
        let embedding = alloc()?;
        let mut first = alloc()?;
        let activated = alloc()?;
        let mut projected = alloc()?;
        ops::embedding_gather(ctx, &table, ids, &embedding)?;
        ops::gemm_bias(
            ctx,
            ops::GemmBiasArgs {
                gemm: ops::GemmArgs::new(&embedding, &fc1_w, &mut first),
                bias: &fc1_b,
            },
        )?;
        let first_buf = apxinf_cuda_new::CudaBuffer::from_tensor(&first).map_err(Error::Cuda)?;
        let activated_buf =
            apxinf_cuda_new::CudaBuffer::from_tensor(&activated).map_err(Error::Cuda)?;
        ops::pointwise::silu_into(
            ctx,
            super::weights::DTYPE,
            &first_buf,
            &activated_buf,
            tokens * TXT_HIDDEN,
        )?;
        ops::gemm_bias(
            ctx,
            ops::GemmBiasArgs {
                gemm: ops::GemmArgs::new(&activated, &fc2_w, &mut projected),
                bias: &fc2_b,
            },
        )?;
        Ok(projected)
    }

    /// Prefill external `inputs_embeds` `[T, TXT_HIDDEN]` (BF16, on device)
    /// under the model's relaxed session. Returns the first greedily-selected
    /// codec code; the KV caches now hold rows `[0, T)`. `stages` captures
    /// per-layer hiddens for parity/debug runs.
    ///
    /// session 约束与 qwen3-asr 相同：prefill 在 relaxed session 内跑；
    /// CUDA Graph capture 不能嵌套 session，decode 首步的 capture 只能在
    /// 本函数返回之后（见 `decode_step`）。
    pub fn prefill(
        &self,
        inputs_embeds: &Tensor,
        stages: Option<&mut DecoderStages>,
    ) -> Result<i32> {
        let (_, first_code) = self.prefill_device(inputs_embeds, stages)?;
        id_to_host(&self.ctx, &first_code)
    }

    fn prefill_device(
        &self,
        inputs_embeds: &Tensor,
        stages: Option<&mut DecoderStages>,
    ) -> Result<(Tensor, Tensor)> {
        let tokens = PrefillWorkspace::input_rows(inputs_embeds)?;
        let mut state = self.decode_state.borrow_mut();
        let DecodeState {
            caches, prefill_ws, ..
        } = &mut *state;
        if prefill_ws.as_ref().is_none_or(|ws| ws.tokens != tokens) {
            *prefill_ws = Some(PrefillWorkspace::alloc(&self.ctx, tokens)?);
            self.prefill_prepared.set(None);
        }
        let ws = prefill_ws.as_mut().expect("allocated above");
        let mut weights = self.weights.borrow_mut();
        let stage =
            || Decoder::new().prefill(&self.ctx, &mut weights, caches, ws, inputs_embeds, stages);
        match &self.prefill_session {
            Some(session) => {
                if self.prefill_prepared.get() == Some(tokens) {
                    session.run(stage)
                } else {
                    let result = session.prepare(stage);
                    if result.is_ok() {
                        self.prefill_prepared.set(Some(tokens));
                    }
                    result
                }
            }
            None => stage(),
        }
    }

    pub(super) fn prefill_logits(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let (hidden, _) = self.prefill_device(input, None)?;
        let state = self.decode_state.borrow();
        let ws = state
            .prefill_ws
            .as_ref()
            .ok_or_else(|| Error::Other("prefill workspace missing".into()))?;
        Ok((hidden, ws.logits.clone()))
    }

    pub(super) fn decode_logits(&self, input: &Tensor, pos: usize) -> Result<(Tensor, Tensor)> {
        let (hidden, _) = self.decode_step_device(input, pos)?;
        Ok((hidden, self.decode_state.borrow().ws.logits.clone()))
    }

    /// One greedy decode step: publish the step input `x_host`
    /// (`[TXT_HIDDEN]` BF16, the frame's embedding sum) into the
    /// fixed-address `ws.x` buffer, run the talker step (writing cache row
    /// `position`), return the codec code. This is the per-frame loop entry
    /// for P1-a; from P1-b on the embedding-assembly kernel will write
    /// `ws.x` on the device instead of this host copy.
    ///
    /// Graph path (default; APXINF_QWEN3TTS_GRAPH=0 falls back to eager):
    /// runs outside the model's session — capture installs its own session
    /// and nested sessions are rejected. The first call captures; the
    /// prepare traversal has already executed that step for real, so the
    /// argmax is read straight out of `ws.index` (no replay). Later calls
    /// replay the captured graph.
    pub fn decode_step(&self, x_host: &[bf16], position: usize) -> Result<i32> {
        if x_host.len() != TXT_HIDDEN {
            return Err(Error::Other(format!(
                "step input len {}, expected {TXT_HIDDEN}",
                x_host.len()
            )));
        }
        if position >= KV_CAPACITY {
            return Err(Error::Other(format!(
                "decode position {position} exceeds KV capacity {KV_CAPACITY}"
            )));
        }
        if std::env::var("APXINF_QWEN3TTS_GRAPH").as_deref() == Ok("0") {
            return self.decode_step_eager(x_host, position);
        }
        let mut state = self.decode_state.borrow_mut();
        let mut weights = self.weights.borrow_mut();
        let DecodeState {
            caches,
            ws,
            graph,
            attn,
            ..
        } = &mut *state;
        ws.set_x(&self.ctx, x_host)?;
        if let Some(captured) = graph {
            return captured.step(&self.ctx, ws, position);
        }
        // Capture's preparation runs this step and reads only resident weights.
        weights.ensure_fully_uploaded()?;
        let captured = DecodeGraph::capture(&self.ctx, &mut weights, caches, ws, position, *attn)?;
        *graph = Some(captured);
        super::decoder::codec_argmax_from_logits(&self.ctx, &ws.logits, true)
    }

    fn decode_step_eager(&self, x_host: &[bf16], position: usize) -> Result<i32> {
        let mut state = self.decode_state.borrow_mut();
        let mut weights = self.weights.borrow_mut();
        let DecodeState {
            caches, ws, attn, ..
        } = &mut *state;
        ws.set_x(&self.ctx, x_host)?;
        ws.set_position(&self.ctx, position)?;
        ws.decode_meta
            .update(position + 1, position)
            .map_err(|e| Error::Other(format!("decode meta update: {e}")))?;
        let mut step = || {
            step_body(&self.ctx, &mut weights, caches, ws, position, *attn)?;
            super::decoder::codec_argmax_from_logits(&self.ctx, &ws.logits, true)
        };
        match &self.decode_session {
            Some(session) if self.eager_prepared.get() => session.run(step),
            Some(session) => {
                let result = session.prepare(step);
                if result.is_ok() {
                    self.eager_prepared.set(true);
                }
                result
            }
            None => step(),
        }
    }

    /// Run a captured talker step on device. Returned views share the decode
    /// workspace and are overwritten by the next step.
    pub fn decode_step_device(&self, input: &Tensor, position: usize) -> Result<(Tensor, Tensor)> {
        if position >= KV_CAPACITY {
            return Err(Error::Other(
                "Qwen3-TTS decode position exceeds KV capacity".into(),
            ));
        }
        let mut state = self.decode_state.borrow_mut();
        let DecodeState {
            caches,
            ws,
            graph,
            attn,
            ..
        } = &mut *state;
        transfers::copy_cuda_to_cuda(&self.ctx, input, &ws.x)?;
        if let Some(captured) = graph {
            captured.replay_at(&self.ctx, ws, position)?;
        } else {
            let mut weights = self.weights.borrow_mut();
            weights.ensure_fully_uploaded()?;
            let captured =
                DecodeGraph::capture(&self.ctx, &mut weights, caches, ws, position, *attn)?;
            *graph = Some(captured);
        }
        Ok((ws.final_norm.clone(), ws.index.clone()))
    }

    /// One code-predictor frame: the 15 predicted codes (columns 1..15) from
    /// the previous frame's talker normed hidden (`[TXT_HIDDEN]`, host) and
    /// this frame's talker code. The first call uploads the 84 code-predictor
    /// weights and captures the frame graph; its prepare traversal runs this
    /// frame for real, so that pass's codes are read back and must equal the
    /// codes of a replay of the captured graph, which is what this call
    /// returns. A difference is an error: capture must not change the
    /// arithmetic. Later calls replay. Do not call inside the model's relaxed
    /// session: capture installs its own.
    pub fn predictor_step(&self, last_hidden: &[bf16], first_code: i32) -> Result<Vec<i32>> {
        let mut state = self.predictor.borrow_mut();
        let mut weights = self.weights.borrow_mut();
        let PredictorState { caches, ws, graph } = &mut *state;
        ws.set_frame(&self.ctx, last_hidden, first_code)?;
        if graph.is_none() {
            self.ctx.synchronize().map_err(Error::Cuda)?;
            weights.ensure_predictor_uploaded(&self.ctx)?;
            let captured = PredictorGraph::capture(&self.ctx, &mut *weights, caches, ws)?;
            let prepare = ws.codes_host()?;
            captured.replay()?;
            self.ctx.synchronize().map_err(Error::Cuda)?;
            let codes = ws.codes_host()?;
            eprintln!("[qwen3-tts] predictor first frame: prepare {prepare:?} replay {codes:?}");
            *graph = Some(captured);
            if prepare != codes {
                return Err(Error::Other(format!(
                    "predictor first frame: prepare and replay differ, prepare {prepare:?} replay {codes:?}"
                )));
            }
            return Ok(codes);
        }
        if let Some(captured) = graph.as_ref() {
            captured.replay()?;
        }
        ws.codes_host()
    }

    /// Run the greedy predictor entirely on this model's stream.
    /// The returned 16-code device view is overwritten by the next frame.
    /// The caller must mask EOS and other non-audio codes before invoking it.
    pub fn predictor_step_device(&self, hidden: &Tensor, first_code: &Tensor) -> Result<Tensor> {
        let mut state = self.predictor.borrow_mut();
        let PredictorState { caches, ws, graph } = &mut *state;
        ws.set_frame_device(&self.ctx, hidden, first_code)?;
        if let Some(captured) = graph {
            captured.replay()?;
        } else {
            let mut weights = self.weights.borrow_mut();
            weights.ensure_predictor_uploaded(&self.ctx)?;
            let captured = PredictorGraph::capture(&self.ctx, &mut weights, caches, ws)?;
            captured.replay()?;
            *graph = Some(captured);
        }
        Ok(ws.frame_codes())
    }

    /// Sum all codebook embeddings for one audio frame, then add the
    /// corresponding projected text row. The sum rounds to BF16 only once.
    pub fn frame_feedback_device(&self, codes: &Tensor, text_row: &Tensor) -> Result<Tensor> {
        let ctx = &self.ctx;
        let device = apxinf_core::Device::Cuda(ctx.device_id());
        if codes.shape().dims() != [FRAME_CODES]
            || codes.dtype() != DType::I32
            || codes.device() != device
            || text_row.shape().dims() != [1, TXT_HIDDEN]
            || text_row.dtype() != DType::BF16
            || text_row.device() != device
        {
            return Err(Error::Other(
                "invalid Qwen3-TTS frame feedback inputs".into(),
            ));
        }
        let alloc = |dtype| ctx.allocate_output(Shape::new(vec![1, TXT_HIDDEN]), dtype);
        let row = alloc(DType::BF16)?;
        let cast = alloc(DType::F32)?;
        let sum = [alloc(DType::F32)?, alloc(DType::F32)?];
        let codec_row = alloc(DType::BF16)?;
        let output = alloc(DType::BF16)?;
        let mut weights = self.weights.borrow_mut();
        for codebook in 0..FRAME_CODES {
            let key = if codebook == 0 {
                "codec.embed.w".to_owned()
            } else {
                format!("predictor.embed.{}.w", codebook - 1)
            };
            let ids = super::code_predictor::view_i32(codes, codebook, 1)?;
            let table = weights.get(ctx, &key)?;
            ops::embedding_gather(ctx, &table, &ids, &row)?;
            if codebook == 0 {
                ops::quantization::cast(ctx, &row, &sum[0])?;
            } else {
                ops::quantization::cast(ctx, &row, &cast)?;
                ops::elementwise_add(ctx, &sum[(codebook - 1) % 2], &cast, &sum[codebook % 2])?;
            }
        }
        ops::quantization::cast(ctx, &sum[(FRAME_CODES - 1) % 2], &codec_row)?;
        ops::elementwise_add(ctx, &codec_row, text_row, &output)?;
        Ok(output)
    }

    /// Debug: one code-predictor frame with per-step logits margins against
    /// `reference` (15 codes). Same arithmetic as `predictor_step`, run
    /// eagerly with one synchronize per step. Per step tuple: `(device code,
    /// top1 index, top1 value, top2 value, reference value, device value,
    /// tie count)`.
    pub fn predictor_step_margins(
        &self,
        last_hidden: &[bf16],
        first_code: i32,
        reference: &[i32],
    ) -> Result<Vec<(i32, i32, f32, f32, f32, f32, usize)>> {
        let mut state = self.predictor.borrow_mut();
        let mut weights = self.weights.borrow_mut();
        let PredictorState { caches, ws, .. } = &mut *state;
        ws.set_frame(&self.ctx, last_hidden, first_code)?;
        weights.ensure_predictor_uploaded(&self.ctx)?;
        predictor_margins(&self.ctx, &mut *weights, caches, ws, reference)
    }

    /// Profiling: one code-predictor frame run eagerly with a synchronize
    /// after the 2-row prefix and after each of the 14 single-row steps.
    /// Returns the 15 codes plus the 15 segment times (ms), in prediction
    /// order.
    pub fn predictor_profile(
        &self,
        last_hidden: &[bf16],
        first_code: i32,
    ) -> Result<(Vec<i32>, Vec<f64>)> {
        let mut state = self.predictor.borrow_mut();
        let mut weights = self.weights.borrow_mut();
        let PredictorState { caches, ws, .. } = &mut *state;
        ws.set_frame(&self.ctx, last_hidden, first_code)?;
        weights.ensure_predictor_uploaded(&self.ctx)?;
        let segments =
            super::code_predictor::predictor_body_timed(&self.ctx, &mut *weights, caches, ws)?;
        let codes = ws.codes_host()?;
        Ok((codes, segments))
    }

    /// Switch the decode attention implementation. The captured graph is
    /// dropped so the next step re-captures with the new path; `"naive"` and
    /// `"fa2"` are the accepted values.
    pub fn set_attn_mode(&self, mode: &str) -> Result<()> {
        let mode = match mode {
            "naive" => AttnMode::Naive,
            "fa2" => AttnMode::Fa2,
            other => return Err(Error::Other(format!("unknown attention mode {other}"))),
        };
        if mode == AttnMode::Fa2 && !apxinf_cuda_new::FA2_DECODE {
            return Err(Error::Other("FA2 decode is not compiled in".into()));
        }
        let mut state = self.decode_state.borrow_mut();
        if state.attn != mode {
            state.attn = mode;
            state.graph = None;
        }
        Ok(())
    }

    /// 对账用：decode 一步并带回 final_norm 行与 codec-head logits（host
    /// BF16）。复用 decode_step 全部路径（图/eager），两者都是 replay 后
    /// 固定地址缓冲区的一次 D2H 拷贝。
    pub fn decode_step_probe(
        &self,
        x_host: &[bf16],
        position: usize,
    ) -> Result<(i32, Vec<bf16>, Vec<bf16>)> {
        let code = self.decode_step(x_host, position)?;
        let state = self.decode_state.borrow();
        let hidden = transfers::to_cpu(&state.ws.final_norm)
            .map_err(|e| Error::Other(format!("hidden to_cpu: {e}")))?;
        let logits = transfers::to_cpu(&state.ws.logits)
            .map_err(|e| Error::Other(format!("logits to_cpu: {e}")))?;
        Ok((code, hidden.as_bf16()?.to_vec(), logits.as_bf16()?.to_vec()))
    }

    /// 对账用：decode 一步并带回 codec-head logits（host `[CODEC_VOCAB]`
    /// BF16）。复用 decode_step 全部路径（图/eager），logits 是 replay 后
    /// 固定地址 `ws.logits` 的一次 D2H 拷贝。
    pub fn decode_step_with_logits(
        &self,
        x_host: &[bf16],
        position: usize,
    ) -> Result<(i32, Vec<bf16>)> {
        let code = self.decode_step(x_host, position)?;
        let state = self.decode_state.borrow();
        let logits = transfers::to_cpu(&state.ws.logits)
            .map_err(|e| Error::Other(format!("logits to_cpu: {e}")))?;
        Ok((code, logits.as_bf16()?.to_vec()))
    }

    /// 加载/上传统计（冒烟与汇报用）。
    pub fn weight_stats(&self) -> WeightStats {
        let weights = self.weights.borrow();
        WeightStats {
            bytes: weights.total_bytes(),
            tensors: weights.tensor_keys(),
            consumed_keys: weights.consumed_keys(),
            skipped: weights.skipped_keys(),
            uploaded: weights.uploaded_count(),
            upload_us: weights.upload_elapsed().as_micros(),
        }
    }

    /// DRAM 预热计划：decode 每帧真正读的全部 talker 权重 + codec head。
    ///
    /// 打包 qkv 开关只在加载期定一次，这里按 `qkv.w` 是否存在选同一条读路径，
    /// 保证读的字节与 decode 每帧的权重量一致（≈2.83 GB/pass）。
    pub fn dram_warm_all(&self) -> Result<DramWarm> {
        self.dram_warm(&self.dram_warm_keys()?)
    }

    /// 心跳计划：单个 `mlp.down.w`（≈25 MiB），供句间空转时的小访存探针用。
    pub fn dram_warm_beat(&self) -> Result<DramWarm> {
        self.dram_warm(&["text.layers.0.mlp.down.w".to_owned()])
    }

    /// 把全部权重显式传完：预热窗内不许出现 H2D。计时路径的两臂都在
    /// `prefill_warmup` 之后无条件调一次，免得只在扫描臂里多传一次。
    pub fn ensure_fully_uploaded(&self) -> Result<()> {
        self.weights.borrow_mut().ensure_fully_uploaded()
    }

    /// 字节预算的预热计划：按 `dram_warm_all` 的权重顺序取整张，凑够 `bytes`
    /// 为止；最后一张按前缀视图截断，不多读一个字节（keepalive 心跳用它把
    /// 每跳流量卡在 1–8 MiB 量级，整张 o.w 是 8.39 MiB、down.w 是 25 MiB）。
    pub fn dram_warm_budget(&self, bytes: usize) -> Result<DramWarm> {
        if bytes == 0 {
            return Err(Error::Other("dram warm budget must be positive".into()));
        }
        let keys = self.dram_warm_keys()?;
        let mut left = bytes;
        let mut total = 0usize;
        let mut plan: Vec<Tensor> = Vec::new();
        for tensor in self.warm_tensors(&keys)? {
            if left == 0 {
                break;
            }
            let available = tensor.size_in_bytes();
            total += available;
            if available <= left {
                left -= available;
                plan.push(tensor);
            } else {
                plan.push(prefix_view(&tensor, left)?);
                left = 0;
            }
        }
        if left > 0 {
            return Err(Error::Other(format!(
                "dram warm budget {bytes} exceeds the {total} bytes of warm weights"
            )));
        }
        self.from_warm_plan(plan)
    }

    fn dram_warm_keys(&self) -> Result<Vec<String>> {
        // 只查 host/device 表：预热窗内不允许出现 H2D，这个探测不能触发懒上传。
        let packed_qkv = self.weights.borrow().has("text.layers.0.self_attn.qkv.w");
        let mut keys: Vec<String> = Vec::with_capacity(TXT_LAYERS * 4 + 1);
        for layer in 0..TXT_LAYERS {
            let prefix = format!("text.layers.{layer}");
            if packed_qkv {
                keys.push(format!("{prefix}.self_attn.qkv.w"));
            } else {
                for name in ["q", "k", "v"] {
                    keys.push(format!("{prefix}.self_attn.{name}.w"));
                }
            }
            for suffix in ["self_attn.o.w", "mlp.gate_up.w", "mlp.down.w"] {
                keys.push(format!("{prefix}.{suffix}"));
            }
        }
        keys.push("codec.head.w".to_owned());
        Ok(keys)
    }

    fn warm_tensors(&self, keys: &[String]) -> Result<Vec<Tensor>> {
        let mut weights = self.weights.borrow_mut();
        let mut plan: Vec<Tensor> = Vec::with_capacity(keys.len());
        for key in keys {
            plan.push(weights.get(&self.ctx, key)?);
        }
        Ok(plan)
    }

    fn dram_warm(&self, keys: &[String]) -> Result<DramWarm> {
        self.from_warm_plan(self.warm_tensors(keys)?)
    }

    fn from_warm_plan(&self, plan: Vec<Tensor>) -> Result<DramWarm> {
        let mut scratch: Vec<(Vec<usize>, Tensor)> = Vec::new();
        let mut bytes_per_pass = 0u64;
        for tensor in &plan {
            let dims = tensor.shape().dims().to_vec();
            bytes_per_pass += tensor.size_in_bytes() as u64;
            if scratch.iter().any(|(known, _)| *known == dims) {
                continue;
            }
            let zeros = Tensor::zeros(Shape::new(dims.clone()), DType::BF16);
            let device = transfers::to_cuda(&zeros, self.ctx.device_id())?;
            scratch.push((dims, device));
        }
        Ok(DramWarm {
            ctx: Arc::clone(&self.ctx),
            plan,
            scratch,
            bytes_per_pass,
        })
    }
}

/// 只读的 DRAM 访存计划：`pass()` 把计划里的权重各整块读一次，
/// 逐元素累加进同形状 scratch。不写模型任何状态（不碰 KV / position /
/// codes），因此可以在计时窗外反复跑而不影响后续数值。
pub struct DramWarm {
    ctx: Arc<Context>,
    plan: Vec<Tensor>,
    scratch: Vec<(Vec<usize>, Tensor)>,
    bytes_per_pass: u64,
}

impl DramWarm {
    pub fn tensors(&self) -> usize {
        self.plan.len()
    }

    pub fn bytes_per_pass(&self) -> u64 {
        self.bytes_per_pass
    }

    /// 跑一遍并同步，返回本遍读到的权重字节数。
    pub fn pass(&self) -> Result<u64> {
        let mut bytes = 0u64;
        for tensor in &self.plan {
            let dims = tensor.shape().dims();
            let accumulator = self
                .scratch
                .iter()
                .find(|(known, _)| known.as_slice() == dims)
                .map(|(_, device)| device)
                .ok_or_else(|| Error::Other("dram warm scratch missing".into()))?;
            ops::add_into(&self.ctx, tensor, accumulator)?;
            bytes += tensor.size_in_bytes() as u64;
        }
        self.ctx
            .synchronize()
            .map_err(|error| Error::Other(format!("dram warm sync: {error}")))?;
        Ok(bytes)
    }

    /// 至少跑满 `target_ms` 的连续访存（含首遍），返回统计。
    pub fn run_for(&self, target_ms: f64) -> Result<WarmStats> {
        let start = Instant::now();
        let mut passes = 0usize;
        let mut bytes = 0u64;
        loop {
            bytes += self.pass()?;
            passes += 1;
            if start.elapsed().as_secs_f64() * 1e3 >= target_ms {
                break;
            }
        }
        Ok(WarmStats {
            tensors: self.plan.len(),
            bytes_per_pass: self.bytes_per_pass,
            passes,
            bytes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
}

/// `DramWarm::run_for` 的结果（只统计窗外预热，不进 decode 计时）。
pub struct WarmStats {
    pub tensors: usize,
    pub bytes_per_pass: u64,
    pub passes: usize,
    pub bytes: u64,
    pub elapsed_ms: f64,
}

/// 把一张 CUDA 张量截成前 `bytes` 字节的一维视图（BF16）。
///
/// 只用于只读访存计划：视图与原张量共享同一段显存，owner 沿用原句柄的
/// `Arc`，所以原分配在视图存活期间不会被释放；`bytes` 取 16 的倍数，
/// 因为 pointwise 的 ABI 契约按 16B 判对齐，且视图从原基址开始，
/// 对齐类别与原张量相同。
fn prefix_view(tensor: &Tensor, bytes: usize) -> Result<Tensor> {
    let total = tensor.size_in_bytes();
    if bytes == 0 {
        return Err(Error::Other("dram warm view: zero bytes".into()));
    }
    if bytes > total {
        return Err(Error::Other(format!(
            "dram warm view: {bytes} bytes exceed the {total} byte tensor"
        )));
    }
    if bytes == total {
        return Ok(tensor.clone());
    }
    if tensor.dtype() != DType::BF16 {
        return Err(Error::Other("dram warm view: only BF16 tensors".into()));
    }
    if bytes % 16 != 0 {
        return Err(Error::Other(format!(
            "dram warm view: {bytes} bytes not 16-byte aligned"
        )));
    }
    let Storage::Gpu { device, handle } = tensor.storage() else {
        return Err(Error::Other("dram warm view: tensor is not on CUDA".into()));
    };
    let device = *device;
    // SAFETY: 视图起点是原句柄的基址，长度只到 `bytes`（≤ 原 len）；
    // owner 原样克隆，原分配活到最后一个句柄释放，与视图同寿命。
    let view =
        unsafe { GpuStorageHandle::from_raw_parts(handle.ptr(), bytes, handle.owner().cloned()) };
    Ok(Tensor::from_raw_parts(
        Shape::new(vec![bytes / 2]),
        DType::BF16,
        device,
        Storage::Gpu {
            device,
            handle: view,
        },
    ))
}

/// 首帧预捕获的一次性代价拆账，`prewarm_first_frame` 的返回值。
///
/// 每项都是该阶段的墙钟毫秒；`total_ms` 是整条链的墙钟，**不等于**四项之和
/// （末层 norm 取回、频率读取等零头不在任何一项里）。
pub struct FirstFramePrewarm {
    pub prefill_ms: f64,
    pub prepare_ms: f64,
    pub talker_capture_ms: f64,
    pub predictor_capture_ms: f64,
    pub total_ms: f64,
    /// prefill 吐出的首帧 codec code，预测器拿它当这一帧的条件。
    pub prefill_code: i32,
    /// 同一次预捕获里 `decode_step` 的返回值；`[warm] first_frame first_code=`
    /// 打的是这个数（与 `prefill_code` 不是同一个量）。
    pub decode_code: i32,
    /// decode 写入的 KV 行号，等于 prefill 的行数。
    pub position: usize,
    /// 预测器这一帧吐出的 codec code 个数。
    pub cp_codes: usize,
}

impl Qwen3TtsModel {
    /// 首帧预捕获：把每进程首帧的一次性代价（talker decode 图捕获 +
    /// 预测器图捕获）在计时请求之前兑现一次。
    ///
    /// 开关：`APXINF_TTS_WARM_FIRST_FRAME` 未设、空或 `0` 直接返回 `Ok(None)`，
    /// 不碰 GPU。只有取值为 `2` 时 example 才调用本函数（加载期调用点）；
    /// 取值为 `1` 时 example 仍走自己的 `warm_first_frame_once`，行为与改动前
    /// 一致，不经过本函数。
    ///
    /// 顺序固定：`prefill` → `ensure_fully_uploaded` → 取末层 norm 末行 →
    /// `decode_step(position = prefill 行数)` → `predictor_step`。这是实测
    /// 验证过的那条路，顺序一改就不是同一条路了。
    ///
    /// KV 残留语义：预热用 `inputs_embeds` 占掉 KV `0..T`，真实请求的 prefill
    /// 会重写 `0..T`；若真实 T 小于预热的 T，`T..prewarm_T` 的残留行不会被读
    /// （decode 只读 `< position`），不改变逐位结果。
    pub fn prewarm_first_frame(
        &self,
        inputs_embeds: &Tensor,
        first_step_input: &[bf16],
        mut stages: Option<&mut DecoderStages>,
    ) -> Result<Option<FirstFramePrewarm>> {
        if !warm_first_frame_enabled() {
            return Ok(None);
        }
        let tokens = inputs_embeds.shape().dims().first().copied().unwrap_or(0);
        if tokens == 0 {
            return Err(Error::Other("prewarm: empty inputs_embeds".into()));
        }
        let total_start = Instant::now();

        let old_ws = self.decode_state.borrow_mut().prefill_ws.take();
        eprintln!(
            "[probe] prefill_ws take at prewarm: {}",
            if old_ws.is_some() {
                "was_some"
            } else {
                "was_none"
            }
        );
        let prefill_start = Instant::now();
        let prefill_code = self.prefill(inputs_embeds, stages.as_mut().map(|held| &mut **held))?;
        let prefill_ms = elapsed_ms(prefill_start);
        drop(old_ws);

        let prepare_start = Instant::now();
        self.ensure_fully_uploaded()?;
        let prepare_ms = elapsed_ms(prepare_start);

        let final_norm = match stages.as_ref().and_then(|held| held.final_norm.as_ref()) {
            Some(tensor) => tensor,
            None => {
                return Err(Error::Other(
                    "prewarm: prefill stages missing final_norm".into(),
                ));
            }
        };
        let host_norm = transfers::to_cpu(final_norm)?;
        let norm_vals = host_norm.as_bf16()?;
        let tail = (tokens - 1) * TXT_HIDDEN;
        if norm_vals.len() < tail + TXT_HIDDEN {
            return Err(Error::Other(format!(
                "prewarm: final_norm holds {} bf16 values, need {}",
                norm_vals.len(),
                tail + TXT_HIDDEN
            )));
        }
        let last_hidden = &norm_vals[tail..tail + TXT_HIDDEN];

        let talker_start = Instant::now();
        let decode_code = self.decode_step(first_step_input, tokens)?;
        let talker_capture_ms = elapsed_ms(talker_start);

        let predictor_start = Instant::now();
        let codes = self.predictor_step(last_hidden, prefill_code)?;
        let predictor_capture_ms = elapsed_ms(predictor_start);

        Ok(Some(FirstFramePrewarm {
            prefill_ms,
            prepare_ms,
            talker_capture_ms,
            predictor_capture_ms,
            total_ms: elapsed_ms(total_start),
            prefill_code,
            decode_code,
            position: tokens,
            cp_codes: codes.len(),
        }))
    }

    /// 占位预捕获：在还没有任何请求的启动阶段，把每进程首帧的一次性代价
    /// （talker decode 图捕获 + 预测器图捕获）兑现掉。
    ///
    /// 与 [`Self::prewarm_first_frame`] 的唯一差别是输入来源——那边拿请求的
    /// `inputs_embeds`，这边自造 `[txt_rows, TXT_HIDDEN]` 全零张量，然后原样
    /// 调用它（顺序与算术一行不复制）。`stages` 自建、用完即丢：加载期还没有
    /// 请求的 stages，复用请求那份会让 `prefill_last_hidden` 被占位值污染。
    /// `prefill_ws` 不额外 take 也不清空——`prewarm_first_frame` 自己 take、
    /// 自己 drop，`=2` 就是这么发的。
    pub fn prewarm_first_frame_placeholder(
        &self,
        txt_rows: usize,
    ) -> Result<Option<FirstFramePrewarm>> {
        let mut stages = DecoderStages::new();
        let zeros = Tensor::zeros(vec![txt_rows, TXT_HIDDEN], DType::BF16);
        let embeds = transfers::to_cuda(&zeros, self.ctx.device_id())?;
        let step_input = vec![bf16::ZERO; TXT_HIDDEN];
        self.prewarm_first_frame(&embeds, &step_input, Some(&mut stages))
    }

    /// prefill 执行缓存当前绑定的 token 数：`Some(T)` 表示 `T` 行的 prefill
    /// 已经 prepare 过（下一次同长 prefill 只 run 不 prepare）。只读。
    pub fn prefill_prepared_tokens(&self) -> Option<usize> {
        self.prefill_prepared.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA and a real Base checkpoint"]
    fn prefill_snapshots_survive_same_and_changed_rows_with_eager_decode() -> Result<()> {
        let checkpoint =
            std::env::var("APXINF_QWEN3TTS_CHECKPOINT").map_err(|e| Error::Other(e.to_string()))?;
        let model = Qwen3TtsModel::load(Path::new(&checkpoint), 0, false)?;
        let input = |rows, offset| -> Result<Tensor> {
            let values: Vec<_> = (0..rows * TXT_HIDDEN)
                .map(|i| bf16::from_f32((((i + offset) % 19) as f32 - 9.0) / 32.0))
                .collect();
            let host = Tensor::from_bf16(vec![rows, TXT_HIDDEN], &values)?;
            transfers::to_cuda_on(&model.ctx, &host)
        };
        let snapshots = |stages: &DecoderStages| -> Result<Vec<Vec<u16>>> {
            stages
                .layers
                .iter()
                .chain(stages.final_norm.iter())
                .chain(stages.logits.iter())
                .map(|tensor| {
                    let cpu = transfers::to_cpu(tensor)?;
                    Ok(cpu.as_bf16()?.iter().map(|value| value.to_bits()).collect())
                })
                .collect()
        };

        let same_rows = 4;
        let changed_rows = 7;
        let step_input = vec![bf16::from_f32(0.125); TXT_HIDDEN];
        let mut first = DecoderStages::new();
        model.prefill(&input(same_rows, 0)?, Some(&mut first))?;
        assert_eq!(model.prefill_prepared_tokens(), Some(same_rows));
        let first_bits = snapshots(&first)?;
        assert_eq!(first_bits.len(), TXT_LAYERS + 2);
        model.decode_step_eager(&step_input, same_rows)?;
        assert!(model.eager_prepared.get());

        let mut second = DecoderStages::new();
        model.prefill(&input(same_rows, 3)?, Some(&mut second))?;
        assert_eq!(model.prefill_prepared_tokens(), Some(same_rows));
        assert_ne!(snapshots(&second)?, first_bits);
        assert_eq!(snapshots(&first)?, first_bits);

        model.prefill(&input(changed_rows, 5)?, None)?;
        assert_eq!(model.prefill_prepared_tokens(), Some(changed_rows));
        model.decode_step_eager(&step_input, changed_rows)?;
        model.prefill(&input(same_rows, 8)?, None)?;
        assert_eq!(model.prefill_prepared_tokens(), Some(same_rows));
        assert_eq!(snapshots(&first)?, first_bits);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and an official text projection fixture"]
    fn qwen3_tts_text_projection_matches_official() -> Result<()> {
        let fixture = std::env::var("APXINF_QWEN3TTS_PROJECTION_FIXTURE")
            .map_err(|e| Error::Other(e.to_string()))?;
        let checkpoint =
            std::env::var("APXINF_QWEN3TTS_CHECKPOINT").map_err(|e| Error::Other(e.to_string()))?;
        let (expected, _) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("load projection fixture: {e}")))?;
        let ids = expected.get("ids").expect("fixture ids");
        let reference = expected.get("projected").expect("fixture projection");
        let model = Qwen3TtsModel::load(Path::new(&checkpoint), 0, false)?;
        assert!(
            model.project_text_ids(ids).is_err(),
            "CPU IDs were accepted"
        );
        let ids = transfers::to_cuda_on(&model.ctx, ids)?;
        let out = model.project_text_ids(&ids)?;
        assert_eq!(out.shape(), reference.shape());
        model.ctx.synchronize().map_err(Error::Cuda)?;
        let out = transfers::to_cpu(&out)?;
        let mut signal = 0.0f64;
        let mut noise = 0.0f64;
        for (&native, &official) in out.as_bf16()?.iter().zip(reference.as_bf16()?) {
            let a = f64::from(native.to_f32());
            let b = f64::from(official.to_f32());
            assert!(a.is_finite() && b.is_finite());
            signal += b * b;
            let delta = a - b;
            noise += delta * delta;
        }
        assert!(
            signal > 0.0 && noise <= signal * 1e-4,
            "signal={signal}, noise={noise}"
        );
        Ok(())
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn warm_first_frame_enabled() -> bool {
    match std::env::var("APXINF_TTS_WARM_FIRST_FRAME") {
        Ok(value) => {
            let value = value.trim().to_ascii_lowercase();
            !matches!(value.as_str(), "" | "0" | "false" | "off" | "no")
        }
        Err(_) => false,
    }
}
