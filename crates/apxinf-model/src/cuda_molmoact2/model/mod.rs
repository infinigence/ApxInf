//! Sub-network connection and flow schedule of the MolmoAct2 BF16 family.
//!
//! ```text
//! uint8 RGB + token ids
//!   -> vision / pooling / connector / VLM prefill        (Bf16Blocks::encode, 36 layers of K/V)
//!   -> context adapter (visible rows, shared K/V projections)   -> one (K, V) per expert block
//!   -> action expert x `flow_steps` forward Euler steps  (MolmoAct2Model::flow)
//!   -> normalized padded actions, BF16 [horizon, max_action_dim]
//! ```
//! The VLM context and the adapter output belong to one observation: [`MolmoAct2Model::encode`] runs
//! them once and the flow reuses the result for every step; a new observation always re-encodes.
mod blocks;
pub(super) use blocks::{ExpertContext, HostPlan};
use blocks::{Bf16Blocks, ContextRows, ExpertCache, LayerKv, Prepared};

use crate::cuda_molmoact2::backend::ops::{AttentionNumerics, GemmPolicy};
use crate::cuda_molmoact2::backend::{AttentionPolicy, CudaBuffer, CudaContext};
use crate::cuda_molmoact2::config::{MolmoAct2Config, LIBERO_ACTION_DIM};
use crate::cuda_molmoact2::weights::Bf16Weights;
use apxinf_core::{Error, Result, Tensor};
use std::ops::Range;
use std::rc::Rc;

pub(in crate::cuda_molmoact2) const GRAPH_GROUP_LAYERS: usize = 3;
pub(in crate::cuda_molmoact2) const GRAPH_GROUPS: usize = 12;

#[derive(Clone)]
pub(in crate::cuda_molmoact2) struct VlmState {
    residual: Tensor,
    normalized: Option<Tensor>,
}

impl VlmState {
    pub fn from_residual(residual: Tensor) -> Self {
        Self { residual, normalized: None }
    }
}

pub(in crate::cuda_molmoact2) struct VlmGroup {
    pub state: VlmState,
    kv: Vec<LayerKv>,
}

pub(in crate::cuda_molmoact2) struct ExpertStep {
    trajectory: Tensor,
    hidden: Tensor,
    modulation: Option<Tensor>,
}

/// Token-derived inputs of one request: prefill geometry plus the context rows the expert may see.
pub(in crate::cuda_molmoact2) struct RequestPlan {
    prepared: Prepared,
    rows: ContextRows,
}

#[cfg(test)]
impl RequestPlan {
    pub fn vlm_ffn_selection(&self) -> (usize, usize) {
        self.prepared.vlm_ffn_selection()
    }
}

pub(in crate::cuda_molmoact2) struct MolmoAct2Model {
    blocks: Bf16Blocks,
    cache: ExpertCache,
    cfg: MolmoAct2Config,
}

impl MolmoAct2Model {
    pub fn new(
        ctx: Rc<CudaContext>,
        weights: Rc<Bf16Weights>,
        cfg: MolmoAct2Config,
        gemm: GemmPolicy,
        attention: AttentionPolicy,
    ) -> Result<Self> {
        let blocks = Bf16Blocks::new(ctx, weights, cfg.clone(), gemm, attention, AttentionNumerics::Flexible)?;
        let ex = &cfg.expert;
        let cache = blocks.expert_cache(ex.flow_steps, ex.max_action_horizon, LIBERO_ACTION_DIM)?;
        Ok(Self { blocks, cache, cfg })
    }

    pub fn config(&self) -> &MolmoAct2Config {
        &self.cfg
    }

    /// Geometry and visible context rows from the prompt token ids. The prompt of this profile has no
    /// padding, so every position is valid.
    pub fn plan(&self, token_ids: &[u32]) -> Result<RequestPlan> {
        self.plan_from(&self.analyze(token_ids)?)
    }

    /// Host-only analysis of the prompt tokens (structure and token-dependent contents).
    pub fn analyze(&self, token_ids: &[u32]) -> Result<HostPlan> {
        self.blocks.analyze(token_ids, &vec![true; token_ids.len()])
    }

    /// Device tables of an analysed request.
    pub fn plan_from(&self, host: &HostPlan) -> Result<RequestPlan> {
        Ok(RequestPlan { prepared: self.blocks.prepare_host(host)?, rows: self.blocks.context_rows_host(host)? })
    }

    pub fn report_vlm_ffn(&self, plan: &RequestPlan) {
        self.blocks.report_vlm_ffn(&plan.prepared);
    }

    /// Rewrite a prepared plan's token-dependent contents in place; errors when the structure differs.
    pub fn update_plan(&self, plan: &RequestPlan, host: &HostPlan) -> Result<()> {
        self.blocks.update_inputs(&plan.prepared, &plan.rows, host)
    }

    /// The whole observation-to-action computation, in the one order eager execution and graph capture
    /// share: vision -> connector -> VLM prefill -> context adapter -> every flow step -> publish the
    /// normalized padded actions as F32 into `out`. Nothing here synchronizes or reads back.
    pub fn forward(&self, rgb: &CudaBuffer, plan: &RequestPlan, noise_bf16: &Tensor, out: &mut Tensor) -> Result<()> {
        let context = self.encode(rgb, plan)?;
        let trajectory = self.flow(noise_bf16, &context)?;
        self.publish(&trajectory, out)
    }

    pub fn supports_segmented_graph(&self, plan: &RequestPlan) -> bool {
        self.cfg.text.layers == GRAPH_GROUPS * GRAPH_GROUP_LAYERS
            && self.cfg.expert.layers == GRAPH_GROUPS * GRAPH_GROUP_LAYERS
            && self.cfg.expert.flow_steps == 10
            && plan.prepared.supports_segmented_graph()
    }

    pub fn embed_observation(&self, rgb: &CudaBuffer, plan: &RequestPlan) -> Result<Tensor> {
        self.blocks.encode_prefix(rgb, &plan.prepared)
    }

    pub fn prefill_group(&self, input: &VlmState, plan: &RequestPlan, layers: Range<usize>) -> Result<VlmGroup> {
        let (state, kv) = self.blocks.prefill_range(input.clone(), &plan.prepared, layers)?;
        Ok(VlmGroup { state, kv })
    }

    pub fn expert_step_group(
        &self, plan: &RequestPlan, source: &VlmGroup, first: usize,
        previous: Option<&ExpertStep>, noise: &Tensor,
    ) -> Result<(ExpertStep, ExpertContext)> {
        let context = self.blocks.expert_context_range(&source.kv, &plan.rows)?;
        let (trajectory, hidden, modulation) = match previous {
            Some(previous) => (previous.trajectory.clone(), previous.hidden.clone(), previous.modulation.clone()),
            None => {
                let trajectory = self.blocks.expert_initial_trajectory(noise, &self.cache)?;
                let hidden = self.blocks.expert_embed(&trajectory)?;
                (trajectory, hidden, None)
            }
        };
        let (hidden, modulation) = self.blocks.expert_velocity_range(hidden, modulation, first, 0, &self.cache, &context)?;
        Ok((ExpertStep { trajectory, hidden, modulation }, context))
    }

    pub fn finish_flow(&self, terminal: &ExpertStep, context: &ExpertContext, out: &Tensor) -> Result<()> {
        let velocity = self.blocks.expert_finish_velocity(&terminal.hidden, terminal.modulation.clone(), 0, &self.cache)?;
        let trajectory = self.blocks.expert_euler_update(&terminal.trajectory, &velocity, &self.cache, self.euler_step_size())?;
        let trajectory = self.flow_from(trajectory, 1, context)?;
        self.publish(&trajectory, &mut out.clone())
    }

    /// The observation's context: VLM prefill then the expert's context adapter.
    pub fn encode(&self, rgb: &CudaBuffer, plan: &RequestPlan) -> Result<ExpertContext> {
        let kv = self.blocks.encode(rgb, &plan.prepared)?;
        self.blocks.expert_context(&kv, &plan.rows)
    }

    /// Initial noise `[horizon, max_action_dim]` as F32 -> BF16 (the trajectory dtype of the official run).
    pub fn noise_to_bf16(&self, noise: &Tensor) -> Result<Tensor> {
        self.blocks.cast_f32_to_bf16(noise)
    }

    /// Fixed forward Euler schedule over the already encoded context. Modulation row `step`
    /// corresponds to `t_i = i / steps` in the cache built for this schedule.
    pub fn flow(&self, noise_bf16: &Tensor, context: &ExpertContext) -> Result<Tensor> {
        if context.layers.len() != self.cfg.expert.layers {
            return Err(Error::Other("MolmoAct2 flow: context does not have one entry per expert block".into()));
        }
        let trajectory = self.blocks.expert_initial_trajectory(noise_bf16, &self.cache)?;
        self.flow_from(trajectory, 0, context)
    }

    fn euler_step_size(&self) -> f32 {
        (1.0f64 / self.cfg.expert.flow_steps as f64) as f32
    }

    /// Continue at the same modulation index in both the full and segmented traversals.
    fn flow_from(&self, mut trajectory: Tensor, first_step: usize, context: &ExpertContext) -> Result<Tensor> {
        let dt = self.euler_step_size();
        for step in first_step..self.cfg.expert.flow_steps {
            // Keep the unmasked velocity live through the update, as in the draft.
            trajectory = self.blocks.expert_euler_update(
                &trajectory,
                &self.blocks.expert_step_velocity(&trajectory, step, &self.cache, context)?,
                &self.cache,
                dt,
            )?;
        }
        Ok(trajectory)
    }

    /// Normalized padded actions as F32 into `out` (`[horizon, max_action_dim]`).
    pub fn publish(&self, trajectory: &Tensor, out: &mut Tensor) -> Result<()> {
        self.blocks.cast_bf16_to_f32(trajectory, out)
    }
}
