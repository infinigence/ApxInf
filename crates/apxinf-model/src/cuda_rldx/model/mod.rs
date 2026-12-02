pub(super) mod blocks;

use std::{collections::HashMap, sync::Arc};

use apxinf_core::{Result, Tensor};
use apxinf_cuda_new::CudaContext;

use super::weights::host::HostWeights;
use blocks::bf16::{ActionProfile, Bf16Blocks, TextProfile, VisionProfile};

pub(crate) struct RldxModel {
    pub context: Arc<CudaContext>,
    pub host: HostWeights,
    weights: HashMap<String, Tensor>,
    vision: VisionProfile,
    action: ActionProfile,
    gemm_policy: apxinf_cuda_new::ops::GemmPolicy,
}

impl RldxModel {
    pub fn new(
        context: Arc<CudaContext>,
        host: HostWeights,
        weights: HashMap<String, Tensor>,
        gemm_policy: apxinf_cuda_new::ops::GemmPolicy,
    ) -> Result<Self> {
        let vision = VisionProfile::new(
            &context,
            &host.tensors["backbone.qwen_model.model.visual.pos_embed.weight"],
        )?;
        let action = ActionProfile::new(&context)?;
        Ok(Self {
            context,
            host,
            weights,
            vision,
            action,
            gemm_policy,
        })
    }

    pub fn forward(
        &self,
        text: &TextProfile,
        patches: &Tensor,
        state: &Tensor,
        noise: &Tensor,
    ) -> Result<Tensor> {
        let blocks = Bf16Blocks {
            context: &self.context,
            weights: &self.weights,
            gemm_policy: &self.gemm_policy,
        };
        let (images, deepstack) = self.vision.forward(&blocks, patches)?;
        let cognition = text.forward(&blocks, &images, &deepstack)?;
        self.action.forward(&blocks, &cognition, state, noise)
    }
}
