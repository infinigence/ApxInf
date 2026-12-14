use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

fn matrix(array: &Array) -> Result<(usize, usize)> {
    let [rows, width] = *array.shape() else {
        return Err(Error::Contract("expected F32 matrix"));
    };
    if rows == 0
        || width == 0
        || array.numel() > i32::MAX as usize
        || array.dtype() != MlxDType::F32
    {
        return Err(Error::Contract("invalid F32 matrix geometry or dtype"));
    }
    Ok((rows, width))
}

fn dispatch(
    kernel: &MetalKernel,
    inputs: &[Array],
    shape: &[usize],
    grid: usize,
    params: &[(&str, TemplateArg)],
) -> Result<Array> {
    let values = unsafe {
        kernel.call(
            inputs,
            &[(shape, MlxDType::F32)],
            [grid, 1, 1],
            [256, 1, 1],
            params,
        )?
    };
    values
        .into_iter()
        .next()
        .ok_or(Error::Contract("missing F32 output"))
}

pub struct SerialLinearF32(MetalKernel);

pub struct ChannelResidual(MetalKernel);

impl ChannelResidual {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_channel_residual_f32",
            &["residual", "branch", "scale"],
            &["combined"],
            include_str!("../native/channel_residual.metal"),
            "",
        )?))
    }

    pub fn call(&self, residual: &Array, branch: &Array, scale: &Array) -> Result<Array> {
        let (_, width) = matrix(residual)?;
        if branch.shape() != residual.shape()
            || branch.dtype() != MlxDType::F32
            || scale.shape() != [width]
            || scale.dtype() != MlxDType::F32
        {
            return Err(Error::Contract("invalid channel residual operands"));
        }
        dispatch(
            &self.0,
            &[residual.clone(), branch.clone(), scale.clone()],
            residual.shape(),
            residual.numel(),
            &[("WIDTH", TemplateArg::Int(width as i32))],
        )
    }
}

impl SerialLinearF32 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_serial_f32_linear",
            &["values", "weights", "bias"],
            &["projected"],
            include_str!("../native/serial_linear_f32.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array, weights: &Array, bias: &Array) -> Result<Array> {
        let (rows, width) = matrix(values)?;
        let (outputs, columns) = matrix(weights)?;
        if columns != width
            || bias.shape() != [outputs]
            || bias.dtype() != MlxDType::F32
            || rows > i32::MAX as usize / outputs
        {
            return Err(Error::Contract("invalid F32 projection operands"));
        }
        dispatch(
            &self.0,
            &[values.clone(), weights.clone(), bias.clone()],
            &[rows, outputs],
            rows * outputs,
            &[
                ("WIDTH", TemplateArg::Int(width as i32)),
                ("OUTPUTS", TemplateArg::Int(outputs as i32)),
            ],
        )
    }
}

pub struct OrderedNormF32(MetalKernel);

impl OrderedNormF32 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_ordered_norm_f32",
            &["values", "gain", "bias"],
            &["normalized"],
            include_str!("../native/ordered_norm_f32.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array, gain: &Array, bias: Option<&Array>) -> Result<Array> {
        let (rows, width) = matrix(values)?;
        let offset = bias.unwrap_or(gain);
        if rows > i32::MAX as usize / 256
            || [gain, offset]
                .iter()
                .any(|item| item.shape() != [width] || item.dtype() != MlxDType::F32)
        {
            return Err(Error::Contract("invalid F32 normalization vectors"));
        }
        dispatch(
            &self.0,
            &[values.clone(), gain.clone(), offset.clone()],
            values.shape(),
            rows * 256,
            &[
                ("WIDTH", TemplateArg::Int(width as i32)),
                ("CENTER", TemplateArg::Bool(bias.is_some())),
            ],
        )
    }
}

pub struct SwiGluF32(MetalKernel);

impl SwiGluF32 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_swiglu_f32",
            &["pair"],
            &["activated"],
            include_str!("../native/swiglu_f32.metal"),
            "",
        )?))
    }

    pub fn call(&self, pair: &Array) -> Result<Array> {
        let (rows, width) = matrix(pair)?;
        if width % 2 != 0 {
            return Err(Error::Contract("SwiGLU requires paired channels"));
        }
        dispatch(
            &self.0,
            std::slice::from_ref(pair),
            &[rows, width / 2],
            rows * (width / 2),
            &[("WIDTH", TemplateArg::Int((width / 2) as i32))],
        )
    }
}

pub struct GroupedRotaryF32(MetalKernel);

impl GroupedRotaryF32 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_normalized_rotary_f32",
            &["qkv", "cosines", "sines"],
            &["query", "key", "value"],
            include_str!("../native/grouped_rotary_f32.metal"),
            "",
        )?))
    }

    pub fn call(
        &self,
        qkv: &Array,
        heads: usize,
        cosines: &Array,
        sines: &Array,
    ) -> Result<[Array; 3]> {
        let (rows, channels) = matrix(qkv)?;
        let (length, span) = matrix(cosines)?;
        if heads == 0
            || heads > channels / 3
            || channels % (heads * 3) != 0
            || length != rows
            || sines.shape() != cosines.shape()
            || sines.dtype() != MlxDType::F32
            || span > channels / (heads * 3) / 2
        {
            return Err(Error::Contract("invalid grouped FP32 rotary operands"));
        }
        let width = channels / (3 * heads);
        let shape = [rows, heads, width];
        let outputs = unsafe {
            self.0.call(
                &[qkv.clone(), cosines.clone(), sines.clone()],
                &[(shape.as_slice(), MlxDType::F32); 3],
                [rows * heads, 1, 1],
                [128, 1, 1],
                &[
                    ("WIDTH", TemplateArg::Int(width as i32)),
                    ("HEADS", TemplateArg::Int(heads as i32)),
                    ("SPAN", TemplateArg::Int(span as i32)),
                ],
            )?
        };
        outputs
            .try_into()
            .map_err(|_| Error::Contract("missing normalized QKV outputs"))
    }
}

pub struct PackedUnorm8(MetalKernel);

impl PackedUnorm8 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_pack_unorm8",
            &["values"],
            &["words"],
            include_str!("../native/pack_unorm8.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array) -> Result<Array> {
        let count = values.numel();
        if values.dtype() != MlxDType::F32
            || count == 0
            || count % 4 != 0
            || count > i32::MAX as usize
        {
            return Err(Error::Contract(
                "expected a nonempty multiple of four F32 values for UNORM8 packing",
            ));
        }
        let outputs = unsafe {
            self.0.call(
                std::slice::from_ref(values),
                &[(&[count / 4], MlxDType::U32)],
                [count / 4, 1, 1],
                [256, 1, 1],
                &[],
            )?
        };
        outputs
            .into_iter()
            .next()
            .ok_or(Error::Contract("missing packed bytes"))
    }
}
