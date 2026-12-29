use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

pub struct OrderedProjection(MetalKernel);

impl OrderedProjection {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_ordered_projection",
            &["values", "weights", "bias"],
            &["projected"],
            include_str!("../native/ordered_projection.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array, weights: &Array, bias: &Array) -> Result<Array> {
        let [rows, width] = *values.shape() else {
            return Err(Error::Contract("ordered projection input must be a matrix"));
        };
        let [outputs, columns] = *weights.shape() else {
            return Err(Error::Contract(
                "ordered projection weights must be a matrix",
            ));
        };
        if [rows, width, outputs].contains(&0)
            || width != columns
            || width % 16 != 0
            || !matches!(values.dtype(), MlxDType::F32 | MlxDType::BF16)
            || weights.dtype() != values.dtype()
            || bias.dtype() != values.dtype()
            || bias.shape() != [outputs]
            || rows > i32::MAX as usize / outputs
            || values.numel() > i32::MAX as usize
            || weights.numel() > i32::MAX as usize
        {
            return Err(Error::Contract(
                "invalid ordered projection shape or precision",
            ));
        }
        let result = unsafe {
            self.0.call(
                &[values.clone(), weights.clone(), bias.clone()],
                &[(&[rows, outputs], MlxDType::BF16)],
                [outputs.next_multiple_of(16), rows.next_multiple_of(16), 1],
                [16, 16, 1],
                &[
                    ("ROWS", TemplateArg::Int(rows as i32)),
                    ("COLUMNS", TemplateArg::Int(outputs as i32)),
                    ("WIDTH", TemplateArg::Int(width as i32)),
                ],
            )?
        };
        result
            .into_iter()
            .next()
            .ok_or(Error::Contract("missing projection output"))
    }
}

pub struct ModulatedRms {
    normalize: MetalKernel,
    gate: MetalKernel,
}

impl ModulatedRms {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            normalize: MetalKernel::new(
                stream,
                "apxinf_modulated_rms",
                &["source", "gain", "parameters", "indices"],
                &["output"],
                include_str!("../native/modulated_rms.metal"),
                "",
            )?,
            gate: MetalKernel::new(
                stream,
                "apxinf_gated_add",
                &["source", "branch", "parameters", "indices"],
                &["output"],
                include_str!("../native/gated_add.metal"),
                "",
            )?,
        })
    }

    pub fn normalize(
        &self,
        source: &Array,
        gain: &Array,
        parameters: &Array,
        indices: &Array,
        slot: usize,
    ) -> Result<Array> {
        self.apply(source, gain, parameters, indices, slot, true)
    }

    pub fn gate(
        &self,
        source: &Array,
        branch: &Array,
        parameters: &Array,
        indices: &Array,
        slot: usize,
    ) -> Result<Array> {
        self.apply(source, branch, parameters, indices, slot, false)
    }

    fn apply(
        &self,
        source: &Array,
        operand: &Array,
        parameters: &Array,
        indices: &Array,
        slot: usize,
        normalize: bool,
    ) -> Result<Array> {
        let [rows, width] = *source.shape() else {
            return Err(Error::Contract("expected residual matrix"));
        };
        let [entries, slots, channels] = *parameters.shape() else {
            return Err(Error::Contract("expected rank-three modulation table"));
        };
        let valid_operand = if normalize {
            operand.shape() == [width]
        } else {
            operand.shape() == source.shape()
        };
        if !valid_operand
            || [rows, width, entries, slots].contains(&0)
            || channels != width
            || slot >= slots
            || (normalize && slot + 1 >= slots)
            || [source, operand, parameters]
                .iter()
                .any(|array| array.dtype() != MlxDType::BF16 || array.numel() > i32::MAX as usize)
            || indices.shape() != [rows]
            || indices.dtype() != MlxDType::I32
            || rows > i32::MAX as usize / 256
        {
            return Err(Error::Contract("invalid BF16 modulation operands"));
        }
        let (kernel, threads) = if normalize {
            (&self.normalize, rows * 256)
        } else {
            (&self.gate, rows * width)
        };
        let result = unsafe {
            kernel.call(
                &[
                    source.clone(),
                    operand.clone(),
                    parameters.clone(),
                    indices.clone(),
                ],
                &[(source.shape(), MlxDType::BF16)],
                [threads, 1, 1],
                [256, 1, 1],
                &[
                    ("WIDTH", TemplateArg::Int(width as i32)),
                    ("ENTRIES", TemplateArg::Int(entries as i32)),
                    ("SLOTS", TemplateArg::Int(slots as i32)),
                    ("SLOT", TemplateArg::Int(slot as i32)),
                ],
            )?
        };
        result
            .into_iter()
            .next()
            .ok_or(Error::Contract("missing modulation output"))
    }
}
