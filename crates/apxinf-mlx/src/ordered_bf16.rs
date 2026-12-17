use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

fn matrix(array: &Array) -> Result<(usize, usize)> {
    let [rows, width] = *array.shape() else {
        return Err(Error::Contract("expected BF16 matrix"));
    };
    if array.dtype() != MlxDType::BF16
        || rows == 0
        || width == 0
        || array.numel() > i32::MAX as usize
    {
        return Err(Error::Contract(
            "expected nonempty BF16 matrix with i32 indexing",
        ));
    }
    Ok((rows, width))
}

fn launch(
    kernel: &MetalKernel,
    inputs: &[Array],
    grid: [usize; 3],
    lanes: usize,
    constants: &[(&str, TemplateArg)],
) -> Result<Array> {
    let outputs = unsafe {
        kernel.call(
            inputs,
            &[(inputs[0].shape(), MlxDType::BF16)],
            grid,
            [lanes, 1, 1],
            constants,
        )?
    };
    outputs
        .into_iter()
        .next()
        .ok_or(Error::Contract("missing BF16 kernel result"))
}

pub struct OrderedRmsNorm(MetalKernel);

pub struct OrderedLayerNorm(MetalKernel);

impl OrderedLayerNorm {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_ordered_layer_norm_bf16",
            &["values", "gain", "bias"],
            &["normalized"],
            include_str!("../native/ordered_layer_norm.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array, gain: &Array, bias: &Array) -> Result<Array> {
        let (rows, width) = matrix(values)?;
        if rows > i32::MAX as usize / 256
            || [gain, bias]
                .iter()
                .any(|operand| operand.dtype() != MlxDType::BF16 || operand.shape() != [width])
        {
            return Err(Error::Contract(
                "invalid BF16 affine normalization operands",
            ));
        }
        launch(
            &self.0,
            &[values.clone(), gain.clone(), bias.clone()],
            [rows * 256, 1, 1],
            256,
            &[("WIDTH", TemplateArg::Int(width as i32))],
        )
    }
}

pub struct Bf16Gelu(MetalKernel);

impl Bf16Gelu {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_bf16_bounded_gelu",
            &["values"],
            &["activated"],
            include_str!("../native/bounded_gelu.metal"),
            "",
        )?))
    }

    pub fn call(&self, values: &Array, tanh: bool) -> Result<Array> {
        matrix(values)?;
        launch(
            &self.0,
            std::slice::from_ref(values),
            [values.numel(), 1, 1],
            256,
            &[("USE_TANH", TemplateArg::Bool(tanh))],
        )
    }
}

pub struct SplitQkvRope(MetalKernel);

impl SplitQkvRope {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_split_qkv_rope_bf16",
            &["qkv", "cosine", "sine"],
            &["query", "key", "value"],
            include_str!("../native/split_qkv_rope.metal"),
            "",
        )?))
    }

    pub fn call(
        &self,
        qkv: &Array,
        cosine: &Array,
        sine: &Array,
        heads: usize,
    ) -> Result<[Array; 3]> {
        let (rows, width) = matrix(qkv)?;
        if heads == 0 || heads > width / 6 || width % (6 * heads) != 0 {
            return Err(Error::Contract(
                "QKV must have three projections with even head dimensions",
            ));
        }
        let dimension = width / (3 * heads);
        if [cosine, sine]
            .iter()
            .any(|table| table.shape() != [rows, dimension / 2] || table.dtype() != MlxDType::BF16)
        {
            return Err(Error::Contract("invalid BF16 rotary tables"));
        }
        let shape = [rows, heads, dimension];
        let result = unsafe {
            self.0.call(
                &[qkv.clone(), cosine.clone(), sine.clone()],
                &[(shape.as_slice(), MlxDType::BF16); 3],
                [rows * heads * dimension, 1, 1],
                [256, 1, 1],
                &[
                    ("WIDTH", TemplateArg::Int((width / 3) as i32)),
                    ("DIM", TemplateArg::Int(dimension as i32)),
                ],
            )?
        };
        result
            .try_into()
            .map_err(|_| Error::Contract("missing QKV outputs"))
    }
}

impl OrderedRmsNorm {
    pub fn new(stream: &Stream) -> Result<Self> {
        Self::with_epsilon(stream, 1e-6)
    }

    pub fn with_epsilon(stream: &Stream, epsilon: f32) -> Result<Self> {
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(Error::Contract("invalid ordered RMSNorm epsilon"));
        }
        let code = include_str!("../native/ordered_rms.metal")
            .replace("EPSILON", &format!("{epsilon:e}f"));
        Ok(Self(MetalKernel::new(
            stream,
            &format!("apxinf_bf16_ordered_rms_{}", epsilon.to_bits()),
            &["values", "gain"],
            &["normalized"],
            &code,
            "",
        )?))
    }

    pub fn call(&self, values: &Array, gain: &Array) -> Result<Array> {
        let (rows, width) = matrix(values)?;
        if gain.dtype() != MlxDType::BF16
            || gain.shape() != [width]
            || rows > i32::MAX as usize / 256
        {
            return Err(Error::Contract("invalid ordered RMSNorm gain or grid"));
        }
        launch(
            &self.0,
            &[values.clone(), gain.clone()],
            [rows * 256, 1, 1],
            256,
            &[("WIDTH", TemplateArg::Int(width as i32))],
        )
    }
}

pub struct SplitHeadNormRope(MetalKernel);

pub struct GroupedHeadNorm(MetalKernel);

impl GroupedHeadNorm {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_bf16_grouped_head_norm",
            &["qkv", "query_gain", "key_gain", "cosine", "sine"],
            &["query", "key", "value"],
            include_str!("../native/grouped_head_norm.metal"),
            "",
        )?))
    }

    pub fn call(
        &self,
        qkv: &Array,
        query_gain: &Array,
        key_gain: &Array,
        rotary: Option<&[Array; 2]>,
    ) -> Result<[Array; 3]> {
        let (rows, width) = matrix(qkv)?;
        if width % (3 * 128) != 0
            || [query_gain, key_gain]
                .iter()
                .any(|gain| gain.shape() != [128] || gain.dtype() != MlxDType::BF16)
        {
            return Err(Error::Contract("invalid grouped QKV or gain dimensions"));
        }
        let heads = width / (3 * 128);
        let (cosine, sine, span) = match rotary {
            Some([cosine, sine]) => {
                let [length, span] = *cosine.shape() else {
                    return Err(Error::Contract("rotary table must be a matrix"));
                };
                if length != rows
                    || span == 0
                    || span > 64
                    || cosine.shape() != sine.shape()
                    || cosine.dtype() != MlxDType::BF16
                    || sine.dtype() != MlxDType::BF16
                {
                    return Err(Error::Contract("incompatible grouped QKV rotary tables"));
                }
                (cosine, sine, span)
            }
            None => (query_gain, key_gain, 0),
        };
        let shape = [rows, heads, 128];
        let results = unsafe {
            self.0.call(
                &[
                    qkv.clone(),
                    query_gain.clone(),
                    key_gain.clone(),
                    cosine.clone(),
                    sine.clone(),
                ],
                &[(shape.as_slice(), MlxDType::BF16); 3],
                [heads * 32, rows, 1],
                [32, 1, 1],
                &[
                    ("HEADS", TemplateArg::Int(heads as i32)),
                    ("SPAN", TemplateArg::Int(span as i32)),
                ],
            )?
        };
        results
            .try_into()
            .map_err(|_| Error::Contract("missing grouped QKV outputs"))
    }
}

impl SplitHeadNormRope {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_split_head_norm_rope",
            &["values", "gain", "cosines", "sines"],
            &["rotated"],
            include_str!("../native/split_head_norm_rope.metal"),
            "",
        )?))
    }

    pub fn call(
        &self,
        values: &Array,
        gain: &Array,
        cosines: &Array,
        sines: &Array,
    ) -> Result<Array> {
        let (rows, width) = matrix(values)?;
        if width % 128 != 0
            || gain.dtype() != MlxDType::BF16
            || gain.shape() != [128]
            || [cosines, sines]
                .iter()
                .any(|array| array.dtype() != MlxDType::F32 || array.shape() != [rows, 64])
        {
            return Err(Error::Contract(
                "invalid split-head normalization or rotary table",
            ));
        }
        let heads = width / 128;
        launch(
            &self.0,
            &[values.clone(), gain.clone(), cosines.clone(), sines.clone()],
            [rows * heads, 1, 1],
            128,
            &[("HEADS", TemplateArg::Int(heads as i32))],
        )
    }
}

pub struct CausalGqa(MetalKernel);

impl CausalGqa {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self(MetalKernel::new(
            stream,
            "apxinf_bf16_ordered_causal_gqa",
            &["queries", "keys", "values"],
            &["context"],
            include_str!("../native/ordered_causal_gqa.metal"),
            "",
        )?))
    }

    pub fn call(&self, queries: &Array, keys: &Array, values: &Array) -> Result<Array> {
        let (tokens, query_width) = matrix(queries)?;
        let (rows, key_width) = matrix(keys)?;
        if tokens != rows
            || tokens > 4096
            || query_width % key_width != 0
            || key_width % 128 != 0
            || values.shape() != keys.shape()
            || values.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract("invalid causal grouped attention inputs"));
        }
        let heads = query_width / 128;
        launch(
            &self.0,
            &[queries.clone(), keys.clone(), values.clone()],
            [tokens * 128, heads, 1],
            128,
            &[
                ("TOKENS", TemplateArg::Int(tokens as i32)),
                ("HEADS", TemplateArg::Int(heads as i32)),
                ("KV_HEADS", TemplateArg::Int((key_width / 128) as i32)),
            ],
        )
    }
}
