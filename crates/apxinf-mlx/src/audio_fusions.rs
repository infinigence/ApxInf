use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

fn run(
    kernel: &MetalKernel,
    inputs: &[Array],
    grid: usize,
    templates: &[(&str, TemplateArg)],
) -> Result<Array> {
    if inputs.iter().any(|array| {
        array.dtype() != MlxDType::F32 || array.numel() == 0 || array.numel() > i32::MAX as usize
    }) {
        return Err(Error::Contract(
            "expected dense nonempty F32 operands with i32 indexing",
        ));
    }
    let output = unsafe {
        kernel.call(
            inputs,
            &[(inputs[0].shape(), MlxDType::F32)],
            [grid, 1, 1],
            [256, 1, 1],
            templates,
        )?
    };
    output
        .into_iter()
        .next()
        .ok_or(Error::Contract("missing F32 kernel output"))
}

pub struct WeightNorm(MetalKernel);

impl WeightNorm {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_weight_norm_f32",
            &["vectors", "magnitude"],
            &["weights"],
            include_str!("../native/weight_norm.metal"),
            "",
        )?))
    }

    pub fn call(&self, vectors: &Array, magnitude: &Array) -> Result<Array> {
        let Some(&rows) = vectors.shape().first() else {
            return Err(Error::Contract("missing weight axes"));
        };
        if rows == 0 || magnitude.numel() != rows {
            return Err(Error::Contract(
                "weight norm needs one magnitude per outer row",
            ));
        }
        run(
            &self.0,
            &[vectors.clone(), magnitude.clone()],
            rows,
            &[("INNER", TemplateArg::Int((vectors.numel() / rows) as i32))],
        )
    }
}

pub struct ChannelAffine(MetalKernel);

impl ChannelAffine {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_channel_affine_f32",
            &["values", "scale", "offset"],
            &["result"],
            include_str!("../native/channel_affine.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array, scale: &Array, offset: &Array) -> Result<Array> {
        let Some(&channels) = values.shape().last() else {
            return Err(Error::Contract("missing channel dimension"));
        };
        if scale.shape() != [channels] || offset.shape() != [channels] {
            return Err(Error::Contract("channel affine vector length mismatch"));
        }
        run(
            &self.0,
            &[values.clone(), scale.clone(), offset.clone()],
            values.numel(),
            &[("CHANNELS", TemplateArg::Int(channels as i32))],
        )
    }
}

pub struct AliasFreeSnake(MetalKernel);

impl AliasFreeSnake {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_alias_free_snake_f32",
            &[
                "values",
                "alpha_log",
                "beta_log",
                "up_filter",
                "down_filter",
            ],
            &["result"],
            include_str!("../native/alias_free_snake.metal"),
            "",
        )?))
    }

    pub fn call(
        &self,
        values: &Array,
        alpha: &Array,
        beta: &Array,
        up: &Array,
        down: &Array,
    ) -> Result<Array> {
        let [_, length, channels] = *values.shape() else {
            return Err(Error::Contract("SnakeBeta expects [batch,length,channels]"));
        };
        if length > (i32::MAX as usize - 16) / 2
            || alpha.shape() != [channels]
            || beta.shape() != [channels]
            || up.numel() != 12
            || down.numel() != 12
        {
            return Err(Error::Contract(
                "invalid SnakeBeta channels, length or filter extent",
            ));
        }
        run(
            &self.0,
            &[
                values.clone(),
                alpha.clone(),
                beta.clone(),
                up.clone(),
                down.clone(),
            ],
            values.numel(),
            &[
                ("LENGTH", TemplateArg::Int(length as i32)),
                ("CHANNELS", TemplateArg::Int(channels as i32)),
            ],
        )
    }
}
