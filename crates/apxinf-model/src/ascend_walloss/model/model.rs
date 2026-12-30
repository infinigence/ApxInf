use apxinf_core::{Result, Tensor};

use super::{blocks::PreparedBlocks, Inputs};
use crate::ascend_walloss::{backend::Context, weights::DeviceWeights, CheckpointGeometry};

pub(in crate::ascend_walloss) struct NanoModel {
    geometry: CheckpointGeometry,
    weights: DeviceWeights,
}

impl NanoModel {
    pub fn new(geometry: CheckpointGeometry, weights: DeviceWeights) -> Self {
        Self { geometry, weights }
    }

    pub fn geometry(&self) -> &CheckpointGeometry {
        &self.geometry
    }

    pub fn prepare<'a>(&'a self, ctx: &'a Context, inputs: Inputs) -> Result<PreparedForward<'a>> {
        let blocks = PreparedBlocks::prepare(ctx, &self.weights, &self.geometry, &inputs)?;
        Ok(PreparedForward { blocks, inputs })
    }
}

pub(in crate::ascend_walloss) struct PreparedForward<'a> {
    blocks: PreparedBlocks<'a>,
    pub inputs: Inputs,
}

impl PreparedForward<'_> {
    pub fn enqueue(&mut self) -> Result<Tensor> {
        self.blocks.forward(&self.inputs)
    }

    /// Whether the next forward uses the 384-row prefill path.
    pub fn prefill_short(&self) -> bool {
        self.blocks.prefill_short(&self.inputs)
    }

    /// Whether the next forward uses the cached-prefix 320-row suffix path.
    pub fn suffix_ready(&self) -> bool {
        self.blocks.suffix_ready(&self.inputs)
    }

    /// Seed the fixed 64-token prefix cache from the current request inputs.
    pub fn seed_prefix(&mut self) -> Result<()> {
        self.blocks.seed_prefix(&self.inputs)
    }
}
