//! Construction and typed dispatch of loaded PI0.5 computation (Ascend, BF16 residuals and selective INT8).
use super::blocks::{Bf16Blocks, Blocks, L3Policies};
use super::Bf16Model;
use super::Pi05Model;
use crate::ascend_pi05::backend::{self, Context, DeviceBuffer};
use crate::ascend_pi05::weights::Bf16Weights;
use crate::ascend_pi05::{ModelVariantChoice, Pi05Config};
use apxinf_core::{DType, Error, Result, Tensor};
use std::sync::Arc;

pub fn build_bf16_model(
    backend: Arc<Context>,
    config: Arc<Pi05Config>,
    weights: Arc<Bf16Weights>,
) -> Result<Arc<Pi05Model<Bf16Blocks>>> {
    Ok(Arc::new(Pi05Model::from_blocks(Bf16Blocks::new(
        backend, config, weights, L3Policies::default(),
    )?)))
}


type Modulation = Vec<<Bf16Blocks as Blocks>::StepModulation>;

#[derive(Clone)]
pub(in crate::ascend_pi05) struct ModelVariant {
    model: Bf16Model,
    time_embeddings: Arc<Vec<Tensor>>,
    load_modulation: Option<Arc<Modulation>>,
    variant: ModelVariantChoice,
}

impl ModelVariant {
    pub(in crate::ascend_pi05) fn new(
        model: Bf16Model,
        time_embeddings: Arc<Vec<Tensor>>,
        variant: ModelVariantChoice,
    ) -> Result<Self> {
        let load_modulation = model.blocks.load_modulation(&time_embeddings)?;
        if load_modulation.is_some() {
            backend::synchronize(model.backend())?;
        }
        Ok(Self {
            model,
            time_embeddings,
            load_modulation: load_modulation.map(Arc::new),
            variant,
        })
    }

    pub(in crate::ascend_pi05) fn overlap_cuts(&self, count: usize) -> Option<&'static [usize]> {
        let config = self.model.config();
        let cuts: &[usize] = if config.language.depth == 18 { &[8, 12, 14, 16] } else { &[9] };
        let tokens = if config.libero_fixed_prefix { 951 } else { config.num_views * config.patches_per_view() + count };
        (self.variant == ModelVariantChoice::Int8Dynamic && cuts[cuts.len() - 1] < config.language.depth
            && self.model.blocks.supports_overlap(tokens)).then_some(cuts)
    }

    pub(in crate::ascend_pi05) fn infer_overlapped<'a>(
        &self, patches: &Tensor, ids: &DeviceBuffer, count: usize, noise: &Tensor, cuts: &[usize],
        regions: &mut backend::CaptureRegions<'a>, secondary: &backend::CaptureStream,
        session: &'a backend::ExecutionSession,
    ) -> Result<Tensor> {
        let vision = self.model.encode_vision(patches)?;
        let embedded = self.model.embed_prefix(&vision, ids, count)?;
        let valid = self.model.config().libero_fixed_prefix.then_some(512 + count);
        self.model.blocks.infer_overlapped(&embedded, valid, noise, cuts, regions, secondary, session)
    }

    pub(in crate::ascend_pi05) fn update_libero_bucket(&self, text_tokens: usize) -> Result<()> {
        self.model.blocks.update_libero_bucket(text_tokens)
    }

    pub(in crate::ascend_pi05) fn name(&self) -> &'static str {
        self.variant.as_str()
    }

    pub(in crate::ascend_pi05) fn input_dtype(&self) -> DType {
        DType::BF16
    }

    pub(in crate::ascend_pi05) fn workspace_requirements(
        &self,
        token_count: usize,
    ) -> Result<super::WorkspaceRequirements> {
        self.model.workspace_requirements(if self.model.config().libero_fixed_prefix { 183 } else { token_count })
    }

    pub(in crate::ascend_pi05) fn infer(
        &self,
        patches: &Tensor,
        token_ids: &DeviceBuffer,
        token_count: usize,
        noise: &Tensor,
    ) -> Result<Tensor> {
        if let Some(modulation) = &self.load_modulation {
            return self.model.infer_with_modulation(
                patches, token_ids, token_count, noise, modulation, None,
            );
        }
        self.model.infer(
            patches, token_ids, token_count, noise, &self.time_embeddings, None,
        )
    }

    /// Prepare outside the capture/session so graph-referenced buffers have stable addresses.
    pub(in crate::ascend_pi05) fn prepare_forward(&self) -> Result<PreparedForward> {
        let modulation = self.model.blocks.capture_modulation(&self.time_embeddings)?;
        if modulation.is_some() {
            backend::synchronize(self.model.backend())?;
        }
        Ok(PreparedForward { model: self.clone(), modulation })
    }

    pub(in crate::ascend_pi05) fn infer_with_dump(
        &self,
        patches: &Tensor,
        token_ids: &DeviceBuffer,
        token_count: usize,
        noise: &Tensor,
        position_offset: Option<usize>,
    ) -> Result<super::DumpOutput> {
        self.model.infer_with_dump(
            patches, token_ids, token_count, noise, &self.time_embeddings, position_offset,
        )
    }

    pub(in crate::ascend_pi05) fn preprocess_rgb(
        &self,
        images: &DeviceBuffer,
        patches: &Tensor,
        layout: crate::ascend_pi05::AscendPi05ImageLayout,
    ) -> Result<()> {
        self.model.preprocess(images, patches, layout)
    }

    pub(in crate::ascend_pi05) fn calibrate(
        &self,
        patches: &Tensor,
        tokens: &DeviceBuffer,
        count: usize,
        noise: &Tensor,
    ) -> Result<std::collections::BTreeMap<String, f32>> {
        if self.variant != ModelVariantChoice::Bf16 {
            return Err(Error::Other(
                "PI0.5 calibration requires model_variant=bf16".into(),
            ));
        }
        self.model.calibrate(patches, tokens, count, noise, &self.time_embeddings)
    }
}

/// Owns the model state used by the captured forward. Keep it alive until the graph is destroyed.
pub(in crate::ascend_pi05) struct PreparedForward {
    model: ModelVariant,
    modulation: Option<Modulation>,
}

impl PreparedForward {
    pub(in crate::ascend_pi05) fn infer(
        &self,
        patches: &Tensor,
        token_ids: &DeviceBuffer,
        token_count: usize,
        noise: &Tensor,
    ) -> Result<Tensor> {
        if let Some(modulation) = &self.modulation {
            return self.model.model.infer_with_modulation(
                patches, token_ids, token_count, noise, modulation, None,
            );
        }
        self.model.infer(patches, token_ids, token_count, noise)
    }
}
