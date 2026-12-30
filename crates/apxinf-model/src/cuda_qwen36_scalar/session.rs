//! Single-sequence scalar execution. A failed device step invalidates the
//! active sequence. A fresh prefill resets all recurrent and attention state.
use super::architecture::MixerKind;
use super::decoder::{
    DecoderOutput, DecoderPhase, DecoderScratch, FullAttentionBackend, HiddenSelection,
    LogitsSelection, PrefillExecution, Qwen35DecodePhase, Qwen35Decoder,
};
use super::device_weights::{DeviceMixerWeights, Qwen35DeviceWeights};
use super::forward::GdnState;
use apxinf_core::{Error, Result};
use apxinf_cuda_new::CudaContext;

pub struct Qwen35Session<B: FullAttentionBackend> {
    prefill_execution: Option<PrefillExecution>,
    committed_decode_phases: Option<Vec<Qwen35DecodePhase>>,
    decode_spans_ready: bool,
    decode_scratch: DecoderScratch,
    attention: B,
    committed_gdn: Vec<GdnState>,
    committed_attention: Vec<B::Cache>,
    capacity: usize,
    // Only Some(0) certifies a completed reset. A failed device step leaves
    // None until the next reset has cleared both KV and recurrent state.
    position: Option<usize>,
    #[cfg(test)]
    pub(super) reset_count: usize,
}

impl<B: FullAttentionBackend> Qwen35Session<B> {
    pub fn new(
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        mut attention: B,
        capacity: usize,
    ) -> Result<Self> {
        decoder.validate_weights(weights)?;
        let architecture = decoder.architecture();
        if capacity == 0 || capacity > architecture.max_position_embeddings {
            return Err(invalid(format!(
                "Qwen3.5 session capacity must be in 1..={}, got {capacity}",
                architecture.max_position_embeddings
            )));
        }
        let mut committed_gdn = Vec::with_capacity(architecture.gdn_layers().count());
        let mut committed_attention =
            Vec::with_capacity(architecture.full_attention_layers().count());
        for (layer, resident) in architecture.layers.iter().zip(&weights.layers) {
            match (&layer.mixer, &resident.mixer) {
                (MixerKind::Gdn(_), DeviceMixerWeights::Gdn(_)) => {
                    committed_gdn.push(GdnState::with_storage(ctx, weights.embedding.dtype())?);
                }
                (
                    MixerKind::FullAttention(geometry),
                    DeviceMixerWeights::FullAttention(full_attention),
                ) => {
                    let scales = full_attention.kv_cache_scales;
                    let committed =
                        attention.allocate_cache(ctx, layer.index, *geometry, capacity, scales)?;
                    committed_attention.push(committed);
                }
                _ => {
                    return Err(invalid(format!(
                        "Qwen3.5 layer {} mixer changed after validation",
                        layer.index
                    )));
                }
            }
        }

        let mut session = Self {
            attention,
            committed_gdn,
            committed_attention,
            decode_scratch: decoder.allocate_decode_scratch(ctx)?,
            committed_decode_phases: None,
            decode_spans_ready: false,
            prefill_execution: None,
            capacity,
            position: None,
            #[cfg(test)]
            reset_count: 0,
        };
        let cuda_graphs = decoder.thor_dynamic_fp8_decode()
            || decoder.thor_bf16_decode_graphs()
            || std::env::var("APXINF_QWEN35_CUDA_GRAPHS").as_deref() == Ok("1");
        if cuda_graphs {
            session.committed_decode_phases = Some(decoder.capture_decode_phases(
                ctx,
                weights,
                &session.committed_gdn,
                &mut session.decode_scratch,
            )?);
        }
        session.reset(ctx)?;
        Ok(session)
    }

    pub fn position(&self) -> usize {
        self.position.unwrap_or(0)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn reset(&mut self, ctx: &CudaContext) -> Result<()> {
        if self.position == Some(0) {
            return Ok(());
        }
        self.position = None;
        for state in &self.committed_gdn {
            state.reset(ctx)?;
        }
        for cache in &mut self.committed_attention {
            self.attention.reset_cache(ctx, cache)?;
        }
        ctx.synchronize().map_err(Error::Cuda)?;
        self.position = Some(0);
        #[cfg(test)]
        {
            self.reset_count += 1;
        }
        Ok(())
    }

    fn begin_prefill(&mut self, ctx: &CudaContext, rows: usize, append: bool) -> Result<usize> {
        let start = if append { self.position() } else { 0 };
        self.validate_capacity(start, rows)?;
        if start == 0 {
            self.reset(ctx)?;
        }
        self.position = None;
        Ok(start)
    }

    pub fn prefill(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        tokens: &[u32],
        append: bool,
        all: bool,
    ) -> Result<DecoderOutput> {
        let start = self.begin_prefill(ctx, tokens.len(), append)?;
        let output = if all {
            self.prefill_execution = None;
            decoder.run(
                ctx,
                weights,
                &mut self.attention,
                &mut self.committed_attention,
                &self.committed_gdn,
                tokens,
                start,
                DecoderPhase::Prefill,
                LogitsSelection::All,
                HiddenSelection::All,
                None,
            )?
        } else {
            decoder.run_prefill_reusing(
                ctx,
                weights,
                &mut self.attention,
                &mut self.committed_attention,
                &self.committed_gdn,
                tokens,
                start,
                None,
                &mut self.prefill_execution,
            )?
        };
        ctx.synchronize().map_err(Error::Cuda)?;
        self.position = Some(output.end_position);
        Ok(output)
    }

    pub fn decode(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token: u32,
    ) -> Result<DecoderOutput> {
        let start = self.position();
        if start == 0 {
            return Err(invalid("decode requires a committed prompt"));
        }
        self.validate_capacity(start, 1)?;
        self.position = None;
        if !self.decode_spans_ready {
            if let Some(phases) = self.committed_decode_phases.as_deref_mut() {
                decoder.capture_decode_spans(
                    ctx,
                    weights,
                    &self.committed_gdn,
                    &mut self.decode_scratch,
                    &mut self.attention,
                    self.capacity,
                    phases,
                )?;
            }
            self.decode_spans_ready = true;
        }
        let output = decoder.run_decode_reusing(
            ctx,
            weights,
            &mut self.attention,
            &mut self.committed_attention,
            &self.committed_gdn,
            &[token],
            start,
            &mut self.decode_scratch,
            self.committed_decode_phases.as_deref(),
        )?;
        ctx.synchronize().map_err(Error::Cuda)?;
        self.position = Some(output.end_position);
        Ok(output)
    }

    fn validate_capacity(&self, start: usize, rows: usize) -> Result<()> {
        let end = start
            .checked_add(rows)
            .ok_or_else(|| invalid("Qwen3.5 session position overflow"))?;
        if rows == 0 || end > self.capacity {
            return Err(invalid(format!(
                "Qwen3.5 session range [{start}, {end}) exceeds capacity {}",
                self.capacity
            )));
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

impl Qwen35Session<super::attention_backend::Qwen35Fp8AttentionBackend> {
    pub(super) fn clear_image_positions(&mut self) {
        self.attention.set_image_positions(None);
    }
    pub(super) fn prefill_image(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        tokens: &[u32],
        embeddings: &apxinf_core::Tensor,
        positions: super::vision_input::ImagePositions,
    ) -> Result<DecoderOutput> {
        self.begin_prefill(ctx, tokens.len(), false)?;
        self.attention
            .set_image_positions(Some(std::rc::Rc::new(positions)));
        let result = decoder.run_prefill_reusing(
            ctx, weights, &mut self.attention, &mut self.committed_attention,
            &self.committed_gdn, tokens, 0, Some(embeddings),
            &mut self.prefill_execution,
        );
        let sync = ctx.synchronize().map_err(Error::Cuda);
        if result.is_err() || sync.is_err() {
            self.clear_image_positions();
        }
        let output = result?;
        sync?;
        self.position = Some(output.end_position);
        Ok(output)
    }
}
