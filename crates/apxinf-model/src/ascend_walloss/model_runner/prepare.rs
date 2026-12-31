use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};

use super::super::{
    backend::{transfers::copy_cpu_to_npu, Context},
    model::PatchEmbedding,
    CheckpointWeights,
};

/// Fixed-address plan used to validate the first vision projection.
pub struct VisionPatchProjection<'ctx> {
    ctx: &'ctx Context,
    embedding: PatchEmbedding,
    input: Tensor,
    output: Tensor,
}

impl<'ctx> VisionPatchProjection<'ctx> {
    pub fn prepare(
        ctx: &'ctx Context,
        checkpoint: &CheckpointWeights,
        patch_rows: usize,
    ) -> Result<Self> {
        if patch_rows == 0 {
            return Err(Error::Contract("Nano patch row count must be positive"));
        }
        let embedding = PatchEmbedding::load(ctx, checkpoint)?;
        let [features, width] = embedding.widths();
        let allocate = |width| {
            patch_rows
                .checked_mul(width)
                .and_then(|size| size.checked_mul(DType::BF16.size_in_bytes()))
                .ok_or(Error::Contract("Nano patch projection allocation overflow"))?;
            ctx.allocate_output(Shape::from((patch_rows, width)), DType::BF16)
        };
        Ok(Self {
            ctx,
            input: allocate(features)?,
            output: allocate(width)?,
            embedding,
        })
    }

    /// Update the input between synchronized runs, outside capture.
    pub fn update(&mut self, patches: &Tensor) -> Result<()> {
        if patches.device() != Device::Cpu
            || patches.dtype() != DType::BF16
            || patches.shape() != self.input.shape()
        {
            return Err(Error::Contract("invalid Nano canonical patch rows"));
        }
        self.ctx.ensure_context();
        copy_cpu_to_npu(patches, &self.input)
    }

    /// Keep this plan and its execution session alive through replay.
    pub fn enqueue(&mut self) -> Result<()> {
        self.embedding
            .enqueue(self.ctx, &self.input, &mut self.output)
    }

    /// The next submission can overwrite this buffer.
    pub fn output(&self) -> &Tensor {
        &self.output
    }
}
