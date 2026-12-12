//! MolmoAct2 on HIP as a [`VlaRuntime`].
//!
//! The runner owns the implicit plan cache and the portable trait surface;
//! building a plan — its arena, schedule, warmup and graph capture — lives in
//! [`super::prepare`].
//!
//! The request seam is the prompt itself. A caller supplies the token ids the
//! reference processor produced, image markers included; the runner derives
//! everything else from them:
//!
//! * the rows that carry pooled image features are the `<|image_patch|>`
//!   positions, in prompt order;
//! * the query-type attention mask marks every row inside an
//!   `<|image_start|> … <|image_end|>` span, delimiters included, because the
//!   reference's `token_type_ids` does.
//!
//! Deriving them here rather than asking the caller for them keeps the
//! preprocessor's contract in one place: it emits the prompt, and the runtime
//! reads it the way the checkpoint was trained to.

use std::cell::RefCell;
use std::rc::Rc;

use apxinf_core::{Error, Result};

use super::super::config::Config;
use super::super::model::HipMolmoAct2Model;
use super::prepare::HipMolmoAct2Prepared;
use crate::vla::{
    Action, ExecutionPolicy, InferenceSpec, PreparationStatus, PreparedInference, VlaContract,
    VlaRequest, VlaRuntime,
};

pub struct HipMolmoAct2Runner {
    model: Rc<HipMolmoAct2Model>,
    /// The implicit plan `infer` keeps for the most recent shape. An arena is
    /// large, so a replacement is built only after the old one is gone.
    prepared: RefCell<Option<(InferenceSpec, Rc<HipMolmoAct2Prepared>)>>,
}

impl HipMolmoAct2Runner {
    pub fn new(model: Rc<HipMolmoAct2Model>) -> Self {
        Self {
            model,
            prepared: RefCell::new(None),
        }
    }

    pub fn model(&self) -> &Rc<HipMolmoAct2Model> {
        &self.model
    }

    fn config(&self) -> &Config {
        self.model.config()
    }

    /// The concrete plan, for callers that want more than
    /// [`PreparedInference`] exposes (graph node counts, for measurement).
    pub fn prepare_plan(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<HipMolmoAct2Prepared> {
        HipMolmoAct2Prepared::new(Rc::clone(&self.model), *spec, policy)
    }

    fn plan_for(&self, spec: &InferenceSpec) -> Result<Rc<HipMolmoAct2Prepared>> {
        if let Some((cached, prepared)) = self.prepared.borrow().as_ref() {
            if cached == spec {
                return Ok(Rc::clone(prepared));
            }
        }
        // Drop the old plan before building the new one: both arenas are large
        // and the device is shared with them.
        self.clear_prepared()?;
        let prepared = Rc::new(self.prepare_plan(spec, ExecutionPolicy::PreferGraph)?);
        *self.prepared.borrow_mut() = Some((*spec, Rc::clone(&prepared)));
        Ok(prepared)
    }
}

impl VlaRuntime for HipMolmoAct2Runner {
    fn model_variant(&self) -> Option<&'static str> {
        Some("bf16")
    }

    fn contract(&self) -> VlaContract {
        let c = self.config();
        VlaContract {
            action_shape: [c.action_horizon, c.action_dim],
            patch_shape: [c.total_patches(), c.vit.patch_width()],
            max_token_len: c.text.vocab_size,
            num_views: c.num_views,
            image_size: c.image_size,
            patch_size: c.vit.patch_size,
            // Patches only: the reference's resize/crop pipeline is the
            // frontend's, and `HipMolmoAct2Prepared::new` rejects a plan with
            // an image layout. Declaring the capability would let capability-
            // negotiating callers choose a path that then cannot prepare.
            accepts_rgb_u8: false,
        }
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        request.observation.validate()?;
        let spec = request.observation.inference_spec();
        let prepared = self.plan_for(&spec)?;
        prepared.run(request)
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(self.prepare_plan(spec, policy)?))
    }

    fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        sample.observation.validate()?;
        self.prepare_with_policy(&sample.observation.inference_spec(), policy)
    }

    fn execution_mode(&self) -> &'static str {
        match self.prepared.borrow().as_ref() {
            Some((_, plan)) => match plan.status() {
                PreparationStatus::Ready { mode, .. } => match mode {
                    crate::vla::ExecutionMode::Graph => "graph",
                    crate::vla::ExecutionMode::Eager => "eager",
                },
                _ => "unprepared",
            },
            None => "unprepared",
        }
    }

    fn clear_prepared(&self) -> Result<()> {
        // Queued work may still read the arena; let it finish first.
        self.model.context().synchronize()?;
        drop(self.prepared.borrow_mut().take());
        Ok(())
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let action = self.infer(request)?;
        self.model
            .context()
            .to_cpu(action.tensor())?
            .to_f32_vec()
    }
}

/// Rows of `token_ids` that hold a pooled image feature, and the bitmap the
/// query-type mask reads, both in prompt order.
///
/// A prompt that names the wrong number of patch markers is rejected here
/// rather than silently scrambling the image/text alignment — the failure mode
/// the reference implementation's plan-cache note warns about.
pub fn image_spans(
    config: &Config,
    token_ids: &[u32],
) -> Result<(Vec<usize>, Vec<u8>)> {
    let mut rows = Vec::new();
    let mut bitmap = vec![0u8; token_ids.len()];
    let mut inside = false;
    let mut spans = 0usize;
    for (index, &id) in token_ids.iter().enumerate() {
        if id == config.image_start_token_id {
            if inside {
                return Err(Error::Other(
                    "molmoact2 prompt nests an <|image_start|> inside an image span".into(),
                ));
            }
            inside = true;
            spans += 1;
            bitmap[index] = 1;
        } else if id == config.image_end_token_id {
            if !inside {
                return Err(Error::Other(
                    "molmoact2 prompt closes an <|image_end|> outside an image span".into(),
                ));
            }
            inside = false;
            bitmap[index] = 1;
        } else if inside {
            bitmap[index] = 1;
            if id == config.image_patch_token_id {
                rows.push(index);
            }
        }
    }
    if inside {
        return Err(Error::Other(
            "molmoact2 prompt leaves an image span unclosed".into(),
        ));
    }
    if spans != config.num_views {
        return Err(Error::Other(format!(
            "molmoact2 prompt carries {spans} image spans for {} views",
            config.num_views
        )));
    }
    if rows.len() != config.image_tokens() {
        return Err(Error::Other(format!(
            "molmoact2 prompt carries {} <|image_patch|> rows, expected {} ({} per view)",
            rows.len(),
            config.image_tokens(),
            config.tokens_per_view()
        )));
    }
    Ok((rows, bitmap))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        let mut c = Config::MOLMOACT2_LIBERO;
        c.num_views = 2;
        c.vit.patches_per_side = 3;
        c.adapter.pool_side = 2;
        c
    }

    /// Two spans of `1 + tokens_per_view` rows, the shape the processor emits.
    fn prompt(c: &Config, patch_rows: usize) -> Vec<u32> {
        let mut ids = vec![7u32];
        for _ in 0..c.num_views {
            ids.push(c.image_start_token_id);
            for _ in 0..patch_rows {
                ids.push(c.image_patch_token_id);
            }
            ids.push(c.image_end_token_id);
        }
        ids.push(9);
        ids
    }

    #[test]
    fn finds_every_patch_row_and_marks_the_whole_span() {
        let c = config();
        let ids = prompt(&c, c.tokens_per_view());
        let (rows, bitmap) = image_spans(&c, &ids).unwrap();
        assert_eq!(rows.len(), c.image_tokens());
        // The delimiters are marked for attention even though they carry no
        // pooled feature.
        assert_eq!(bitmap[0], 0);
        assert_eq!(bitmap[1], 1, "image_start");
        assert_eq!(bitmap[1 + 1 + c.tokens_per_view()], 1, "image_end");
        assert_eq!(bitmap[ids.len() - 1], 0);
        assert_eq!(bitmap.iter().filter(|&&b| b == 1).count(), 2 * (c.tokens_per_view() + 2));
    }

    #[test]
    fn rejects_a_prompt_with_the_wrong_number_of_patch_rows() {
        let c = config();
        let ids = prompt(&c, c.tokens_per_view() - 1);
        let err = image_spans(&c, &ids).unwrap_err().to_string();
        assert!(err.contains("expected"), "unexpected message: {err}");
    }

    #[test]
    fn rejects_an_unclosed_span() {
        let c = config();
        let mut ids = prompt(&c, c.tokens_per_view());
        // The prompt is `[text][span][span][text]`, so the last span's
        // `<|image_end|>` sits immediately before the trailing text token.
        let last_end = ids.len() - 2;
        assert_eq!(ids[last_end], c.image_end_token_id);
        ids.remove(last_end);
        let err = image_spans(&c, &ids).unwrap_err().to_string();
        assert!(err.contains("unclosed") || err.contains("spans"), "got: {err}");
    }
}
