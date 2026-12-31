use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::ascend_walloss::{
    backend::{ops, Context, GemmArgs},
    weights::DeviceWeights,
};
use ops::{
    attention::{self, AttentionArgs, AttentionVisibility},
    gather,
    norm::{self, LayerNormArgs, RmsNormArgs},
    pointwise::arithmetic::{binary, unary, Binary, Unary},
    shape_ops,
};

pub(super) struct Math<'a> {
    pub ctx: &'a Context,
    pub weights: &'a DeviceWeights,
    pub rotary_swap_indices: Option<Tensor>,
    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub int8_scratch: Option<Tensor>,
}

impl Math<'_> {
    pub fn output(&self, dims: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
        self.ctx.allocate_output(dims.into(), dtype)
    }

    pub fn unary(&self, op: Unary, x: &Tensor) -> Result<Tensor> {
        let mut out = self.output(x.shape().clone(), x.dtype())?;
        unary(self.ctx, op, x, &mut out)?;
        Ok(out)
    }

    pub fn binary(&self, op: Binary, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let mut out = self.output(a.shape().clone(), a.dtype())?;
        binary(self.ctx, op, a, b, &mut out)?;
        Ok(out)
    }

    pub fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(Binary::Add, a, b)
    }

    pub fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(Binary::Multiply, a, b)
    }

    pub fn sigmoid_mul(&self, input: &Tensor, gate: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "ascend-910b-bf16-native")]
        if let Some(output) = ops::pointwise::try_sigmoid_mul_bf16(self.ctx, input, gate)? {
            return Ok(output);
        }
        self.mul(input, &self.unary(Unary::Sigmoid, gate)?)
    }

    pub fn sub(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(Binary::Subtract, a, b)
    }

    pub fn cast(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        if x.dtype() == dtype {
            return Ok(x.clone());
        }
        let mut out = self.output(x.shape().clone(), dtype)?;
        shape_ops::cast(self.ctx, x, dtype, &mut out)?;
        Ok(out)
    }

    pub fn slice(&self, x: &Tensor, axis: usize, start: usize, count: usize) -> Result<Tensor> {
        let mut shape = x.shape().dims().to_vec();
        let width = shape
            .get_mut(axis)
            .ok_or(Error::Contract("invalid Nano slice axis"))?;
        if start == 0 && count == *width {
            return Ok(x.clone());
        }
        *width = count;
        let mut out = self.output(shape, x.dtype())?;
        shape_ops::slice(self.ctx, x, axis, start, &mut out)?;
        Ok(out)
    }

    /// Read-only row operand for consumers that accept an aligned device view.
    pub fn row_view_or_slice(&self, x: &Tensor, start: usize, count: usize) -> Result<Tensor> {
        match shape_ops::try_row_view(self.ctx, x, start, count)? {
            Some(view) => Ok(view),
            None => self.slice(x, 0, start, count),
        }
    }

    pub fn split_last<const N: usize>(
        &self,
        x: &Tensor,
        widths: [usize; N],
    ) -> Result<[Tensor; N]> {
        let mut shape = x.shape().dims().to_vec();
        let (&width, leading) = shape
            .split_last()
            .ok_or(Error::Contract("Nano split needs a last axis"))?;
        let rows = leading.iter().product::<usize>();
        let matrix = x.reshape((rows, width))?;
        let mut parts = widths
            .iter()
            .map(|&cols| self.output((rows, cols), x.dtype()))
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = parts.iter_mut().collect::<Vec<_>>();
        shape_ops::split_columns(self.ctx, &matrix, &mut outputs)?;
        let last = shape.len() - 1;
        for (part, cols) in parts.iter_mut().zip(widths) {
            shape[last] = cols;
            *part = part.reshape(shape.clone())?;
        }
        parts
            .try_into()
            .map_err(|_| Error::Contract("invalid Nano split output count"))
    }

    pub fn cat(&self, xs: &[&Tensor], axis: usize) -> Result<Tensor> {
        let first = xs
            .first()
            .ok_or(Error::Contract("missing Nano concatenate operands"))?;
        if xs.len() == 1 {
            return Ok((*first).clone());
        }
        let mut shape = first.shape().dims().to_vec();
        let length = shape
            .get_mut(axis)
            .ok_or(Error::Contract("invalid Nano concatenate axis"))?;
        *length = xs.iter().map(|x| x.shape().dims()[axis]).sum();
        let mut out = self.output(shape, first.dtype())?;
        shape_ops::cat(self.ctx, xs, axis as i64, &mut out)?;
        Ok(out)
    }

    pub fn matmul(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let &[rows, cols] = x.shape().dims() else {
            return Err(Error::Contract("Nano matmul input must be a matrix"));
        };
        let &[inner, width] = weight.shape().dims() else {
            return Err(Error::Contract("Nano matmul weight must be a matrix"));
        };
        if cols != inner || x.dtype() != weight.dtype() {
            return Err(Error::Contract("incompatible Nano matmul bindings"));
        }
        let mut out = self.output((rows, width), x.dtype())?;
        ops::gemm::gemm(self.ctx, GemmArgs::new(x, weight, &mut out))?;
        Ok(out)
    }

    pub fn linear(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let weight_name = format!("{name}.weight");
        if let Some(weight) = self.weights.nz_weight(&weight_name) {
            let x = self.cast(x, DType::BF16)?;
            let cols = weight.logical_shape().dims()[1];
            let mut out = self.output((x.shape().dims()[0], cols), DType::BF16)?;
            ops::gemm::gemm_weight_nz(self.ctx, &x, weight, &mut out)?;
            return Ok(out);
        }
        let weight = self.weights.get(&weight_name)?;
        let dtype = weight.dtype();
        #[cfg(feature = "ascend-910b-bf16-int8")]
        if dtype == DType::I8 {
            let (codes, row_scales) = self.quantize_input(x)?;
            return self.linear_w8a8(name, &codes, &row_scales);
        }
        let x = self.cast(x, dtype)?;
        if let Some(bias) = self.weights.optional(&format!("{name}.bias")) {
            if dtype == DType::BF16 {
                let mut out =
                    self.output((x.shape().dims()[0], weight.shape().dims()[1]), dtype)?;
                ops::gemm::gemm_bias_before_rounding(
                    self.ctx,
                    ops::gemm::GemmBiasArgs {
                        gemm: GemmArgs::new(&x, weight, &mut out),
                        bias,
                    },
                )?;
                return Ok(out);
            }
            return self.add(&self.matmul(&x, weight)?, bias);
        }
        self.matmul(&x, weight)
    }

    pub fn rms(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let xf = self.cast(x, DType::F32)?;
        let w = self.cast(weight, DType::F32)?;
        let mut out = self.output(x.shape().clone(), DType::F32)?;
        norm::rms_norm(self.ctx, RmsNormArgs::new(&xf, &w, &mut out, eps))?;
        Ok(out)
    }

    pub fn add_layer_norm(
        &self,
        residual: &Tensor,
        update: &Tensor,
        name: &str,
    ) -> Result<(Tensor, Tensor)> {
        let weight = self.weights.get(&format!("{name}.weight"))?;
        let bias = self.weights.get(&format!("{name}.bias"))?;
        const EPS: f32 = 1e-6;
        #[cfg(feature = "ascend-910b-bf16-native")]
        if let Some(outputs) =
            norm::try_add_layer_norm_bf16(self.ctx, residual, update, weight, bias, EPS)?
        {
            return Ok(outputs);
        }

        let hidden = self.add(residual, update)?;
        let mut normalized = self.output(hidden.shape().clone(), DType::BF16)?;
        norm::layer_norm(
            self.ctx,
            LayerNormArgs::new(&hidden, weight, bias, &mut normalized, EPS),
        )?;
        Ok((hidden, normalized))
    }

    pub fn rotate(&self, x: &Tensor, cos: &Tensor, signed_sin: &Tensor) -> Result<Tensor> {
        let width = cos.shape().dims()[2];
        let dim = x.shape().dims()[2];
        let (part, tail) = if width == dim {
            (x.clone(), None)
        } else {
            let [part, tail] = self.split_last(x, [width, dim - width])?;
            (part, Some(tail))
        };
        let (part, multiply) = if part.dtype() == DType::BF16
            && cos.dtype() == DType::F32
            && signed_sin.dtype() == DType::F32
        {
            // Keep the half-swap in BF16. Mul widens both activation
            // operands independently and still writes two FP32 products.
            (part, Binary::MultiplyPromoteBf16)
        } else {
            (self.cast(&part, DType::F32)?, Binary::Multiply)
        };
        let swapped = self.swap_rotary_halves(&part, width / 2)?;
        let mut cosine_term = self.output(part.shape().clone(), DType::F32)?;
        let mut sine_term = self.output(part.shape().clone(), DType::F32)?;
        binary(self.ctx, multiply, &part, cos, &mut cosine_term)?;
        binary(self.ctx, multiply, &swapped, signed_sin, &mut sine_term)?;
        let result = self.add(&cosine_term, &sine_term)?;
        let result = self.cast(&result, x.dtype())?;
        match tail {
            Some(tail) => self.cat(&[&result, &tail], 2),
            None => Ok(result),
        }
    }

    fn swap_rotary_halves(&self, part: &Tensor, half_width: usize) -> Result<Tensor> {
        // Treat each half of a head as one embedding row. The index prefix
        // exchanges the adjacent rows for each head without moving heads.
        let rows = part.numel() / half_width;
        if let Some(indices) = self
            .rotary_swap_indices
            .as_ref()
            .filter(|x| rows <= x.numel())
        {
            if let Some(ids) = shape_ops::try_row_view(self.ctx, indices, 0, rows)? {
                let halves = part.reshape((rows, half_width))?;
                let mut swapped = self.output((rows, half_width), part.dtype())?;
                gather::lookup(self.ctx, &halves, &ids.reshape(vec![rows])?, &mut swapped)?;
                return swapped.reshape(part.shape().clone());
            }
        }
        let [first, second] = self.split_last(part, [half_width; 2])?;
        self.cat(&[&second, &first], 2)
    }

    pub fn rotate_qk(
        &self,
        qk: &Tensor,
        q_heads: usize,
        k_heads: usize,
        cos: &Tensor,
        signed_sin: &Tensor,
        key_output: Option<Tensor>,
    ) -> Result<[Tensor; 2]> {
        // Pack heads within each token so Q and K share its rotary tables.
        let rows = qk.shape().dims()[0];
        let depth = qk.shape().dims()[2];
        let rotated = self
            .rotate(qk, cos, signed_sin)?
            .reshape((rows, (q_heads + k_heads) * depth))?;
        let [q, k] = if let Some(mut key) = key_output {
            let mut query = self.output((rows, q_heads * depth), rotated.dtype())?;
            shape_ops::split_columns(self.ctx, &rotated, &mut [&mut query, &mut key])?;
            [query, key]
        } else {
            self.split_last(&rotated, [q_heads * depth, k_heads * depth])?
        };
        Ok([
            q.reshape((rows, q_heads, depth))?,
            k.reshape((rows, k_heads, depth))?,
        ])
    }

    pub fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionVisibility,
    ) -> Result<Tensor> {
        self.attention_with_packed(q, k, v, mask, None, None)
    }

    #[cfg(feature = "ascend-910b-bf16-native")]
    pub fn attention_packed(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionVisibility,
        packed_k: Option<&Tensor>,
        packed_v: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.attention_with_packed(q, k, v, mask, packed_k, packed_v)
    }

    fn attention_with_packed(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionVisibility,
        packed_k: Option<&Tensor>,
        packed_v: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dims = q.shape().dims();
        let [queries, heads, depth]: [usize; 3] = dims
            .try_into()
            .map_err(|_| Error::Contract("Nano attention query must be TND"))?;
        let keys = k.shape().dims()[0];
        let groups = k.shape().dims()[1];
        let q = q.reshape((1, queries, heads, depth))?;
        let k = k.reshape((1, keys, groups, depth))?;
        let v = v.reshape((1, keys, groups, depth))?;
        let mut out = self.output(q.shape().clone(), DType::BF16)?;
        #[cfg(feature = "ascend-910b-bf16-native")]
        attention::masked_attention_packed(
            self.ctx,
            AttentionArgs::new(&q, &k, &v, &mut out),
            mask,
            packed_k,
            packed_v,
        )?;
        #[cfg(not(feature = "ascend-910b-bf16-native"))]
        {
            let _ = (packed_k, packed_v);
            attention::masked_attention(self.ctx, AttentionArgs::new(&q, &k, &v, &mut out), mask)?;
        }
        out.reshape((queries, heads * depth))
    }

    /// Dynamic per-token symmetric quantization to I8 codes and F32 scales.
    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub fn quantize_input(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let x = self.cast(x, DType::BF16)?;
        let rows = x.shape().dims()[0];
        let mut codes = self.output(x.shape().clone(), DType::I8)?;
        let mut row_scales = self.output(Shape::new(vec![rows]), DType::F32)?;
        if ops::gemm::dynamic_quantize_bf16(self.ctx, &x, &mut codes, &mut row_scales)? {
            return Ok((codes, row_scales));
        }
        ops::gemm::dynamic_quantize(self.ctx, &x, &mut codes, &mut row_scales)?;
        Ok((codes, row_scales))
    }

    /// W8A8 projection of already-quantized activation codes and scales into
    /// `out`. Uses the native 384-row kernels when available and the aclnn NZ
    /// path otherwise.
    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub fn w8a8_gemm_into(
        &self,
        codes: &Tensor,
        row_scales: &Tensor,
        weight: &Tensor,
        channel_scales: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        if weight.dtype() != DType::I8 {
            return Err(Error::Contract("W8A8 linear requires quantized weights"));
        }
        let (_, n) = crate::ascend_walloss::weights::weight_dims(weight)
            .ok_or(Error::Contract("invalid Nano INT8 weight shape"))?;
        let rows = codes.shape().dims()[0];
        if out.shape().dims() != [rows, n] {
            return Err(Error::Contract("Nano W8A8 output shape mismatch"));
        }
        if let Some(scratch) = &self.int8_scratch {
            let projected = match rows {
                384 => ops::gemm::w8a8_projection_384(
                    self.ctx,
                    codes,
                    row_scales,
                    weight,
                    channel_scales,
                    scratch,
                    out,
                )?,
                320 => ops::gemm::w8a8_projection_320(
                    self.ctx,
                    codes,
                    row_scales,
                    weight,
                    channel_scales,
                    scratch,
                    out,
                )?,
                _ => false,
            };
            if projected {
                return Ok(());
            }
        }
        if weight.shape().dims().len() == 4 {
            ops::gemm::gemm_w8a8_nz(self.ctx, codes, weight, row_scales, channel_scales, out)
        } else {
            let mut gemm = GemmArgs::new(codes, weight, out);
            gemm.quantization = ops::gemm::GemmQuantization::W8A8 {
                row_scales,
                channel_scales,
            };
            ops::gemm::gemm(self.ctx, gemm)
        }
    }

    /// Project from pre-quantized activations when the weight is INT8,
    /// otherwise from the BF16 input tensor.
    pub fn linear_with_quant(
        &self,
        name: &str,
        quantized: Option<&(Tensor, Tensor)>,
        x: Option<&Tensor>,
    ) -> Result<Tensor> {
        #[cfg(feature = "ascend-910b-bf16-int8")]
        if let (Some((codes, scales)), Some(weight)) =
            (quantized, self.weights.optional(&format!("{name}.weight")))
        {
            if weight.dtype() == DType::I8 {
                return self.linear_w8a8(name, codes, scales);
            }
        }
        let _ = quantized;
        let x = x.ok_or(Error::Contract("missing Nano BF16 projection input"))?;
        self.linear(x, name)
    }

    /// W8A8 projection of already-quantized activation codes and scales.
    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub fn linear_w8a8(&self, name: &str, codes: &Tensor, row_scales: &Tensor) -> Result<Tensor> {
        let weight = self.weights.get(&format!("{name}.weight"))?;
        if weight.dtype() != DType::I8 {
            return Err(Error::Contract("W8A8 linear requires quantized weights"));
        }
        let (_, n) = crate::ascend_walloss::weights::weight_dims(weight)
            .ok_or(Error::Contract("invalid Nano INT8 weight shape"))?;
        let rows = codes.shape().dims()[0];
        let channel_scales = self.weights.get(&format!("{name}.weight_scale"))?;
        let mut out = self.output((rows, n), DType::BF16)?;
        self.w8a8_gemm_into(codes, row_scales, weight, channel_scales, &mut out)?;
        Ok(out)
    }

    /// Whether the native 384-row INT8 MLP path will accept this layer so the
    /// caller can skip materializing the BF16 normalized input.
    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub fn int8_mlp_ready(&self, prefix: &str, inner: usize, width: usize) -> bool {
        let gate_up_name = format!("{prefix}.gate_up_proj");
        let down_name = format!("{prefix}.down_proj");
        let (Some(gate_up), Some(down)) = (
            self.weights.optional(&format!("{gate_up_name}.weight")),
            self.weights.optional(&format!("{down_name}.weight")),
        ) else {
            return false;
        };
        if inner != 2048
            || width != 6144
            || gate_up.dtype() != DType::I8
            || down.dtype() != DType::I8
            || gate_up.shape().dims() != [384, 128, 16, 32]
            || down.shape().dims() != [64, 384, 16, 32]
            || self.int8_scratch.is_none()
        {
            return false;
        }
        self.weights
            .optional(&format!("{gate_up_name}.weight_scale"))
            .is_some_and(|s| s.dtype() == DType::F32 && s.shape().dims() == [2 * width])
            && self
                .weights
                .optional(&format!("{down_name}.weight_scale"))
                .is_some_and(|s| s.dtype() == DType::F32 && s.shape().dims() == [inner])
    }

    #[cfg(feature = "ascend-910b-bf16-int8")]
    fn try_int8_mlp(
        &self,
        x: Option<&Tensor>,
        prefix: &str,
        width: usize,
        quantized: Option<&(Tensor, Tensor)>,
    ) -> Result<Option<Tensor>> {
        let gate_up_name = format!("{prefix}.gate_up_proj");
        let down_name = format!("{prefix}.down_proj");
        let (Some(gate_up), Some(down)) = (
            self.weights.optional(&format!("{gate_up_name}.weight")),
            self.weights.optional(&format!("{down_name}.weight")),
        ) else {
            return Ok(None);
        };
        let rows = match (quantized, x) {
            (Some((codes, _)), _) => {
                let dims = codes.shape().dims();
                if dims.len() != 2 {
                    return Ok(None);
                }
                dims[0]
            }
            (None, Some(x)) => {
                let dims = x.shape().dims();
                if dims.len() != 2 {
                    return Ok(None);
                }
                dims[0]
            }
            (None, None) => return Ok(None),
        };
        let (Some((gk, gn)), Some((dk, dn))) = (
            crate::ascend_walloss::weights::weight_dims(gate_up),
            crate::ascend_walloss::weights::weight_dims(down),
        ) else {
            return Ok(None);
        };
        let inner = gk;
        if gate_up.dtype() != DType::I8
            || down.dtype() != DType::I8
            || gn != 2 * width
            || dk != width
            || dn != inner
            || rows == 0
            || (rows * width) % 2048 != 0
        {
            return Ok(None);
        }
        if let Some(x) = x {
            if x.shape().dims() != [rows, inner] {
                return Ok(None);
            }
        }
        let quantize = || -> Result<(Tensor, Tensor)> {
            match quantized {
                Some((codes, scales)) => Ok((codes.clone(), scales.clone())),
                None => {
                    self.quantize_input(x.ok_or(Error::Contract("missing Nano INT8 MLP input"))?)
                }
            }
        };
        if matches!(rows, 320 | 384) && inner == 2048 && width == 6144 {
            if let (Some(scratch), Some(gate_scales), Some(down_scales)) = (
                &self.int8_scratch,
                self.weights
                    .optional(&format!("{gate_up_name}.weight_scale")),
                self.weights.optional(&format!("{down_name}.weight_scale")),
            ) {
                let (codes, row_scales) = quantize()?;
                let mut product = self.output((rows, width), DType::BF16)?;
                let gate_up_ok = if rows == 320 {
                    ops::gemm::gate_up_swiglu_320(
                        self.ctx,
                        &codes,
                        &row_scales,
                        gate_up,
                        gate_scales,
                        scratch,
                        &mut product,
                    )?
                } else {
                    ops::gemm::gate_up_swiglu_384(
                        self.ctx,
                        &codes,
                        &row_scales,
                        gate_up,
                        gate_scales,
                        scratch,
                        &mut product,
                    )?
                };
                if gate_up_ok {
                    let (codes, row_scales) = self.quantize_input(&product)?;
                    let mut out = self.output((rows, inner), DType::BF16)?;
                    let down_ok = if rows == 320 {
                        ops::gemm::w8a8_projection_320(
                            self.ctx,
                            &codes,
                            &row_scales,
                            down,
                            down_scales,
                            scratch,
                            &mut out,
                        )?
                    } else {
                        ops::gemm::w8a8_projection_384(
                            self.ctx,
                            &codes,
                            &row_scales,
                            down,
                            down_scales,
                            scratch,
                            &mut out,
                        )?
                    };
                    if down_ok {
                        return Ok(Some(out));
                    }
                }
            }
        }
        let (codes, row_scales) = quantize()?;
        let projected = self.linear_w8a8(&gate_up_name, &codes, &row_scales)?;
        let [gate, up] = self.split_last(&projected, [width; 2])?;
        let mut product = self.output((rows, width), DType::BF16)?;
        ops::pointwise::swiglu_bf16(self.ctx, &gate, &up, &mut product)?;
        let (codes, row_scales) = self.quantize_input(&product)?;
        self.linear_w8a8(&down_name, &codes, &row_scales).map(Some)
    }

    pub fn mlp(&self, x: &Tensor, prefix: &str, width: usize) -> Result<Tensor> {
        self.mlp_with_quant(Some(x), prefix, width, None)
    }

    /// INT8 MLP that accepts the pre-quantized activation produced by a fused
    /// residual/normalization/quantization launch.
    pub fn mlp_with_quant(
        &self,
        x: Option<&Tensor>,
        prefix: &str,
        width: usize,
        quantized: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        #[cfg(feature = "ascend-910b-bf16-int8")]
        if let Some(output) = self.try_int8_mlp(x, prefix, width, quantized)? {
            return Ok(output);
        }
        let _ = quantized;
        let x = x.ok_or(Error::Contract("missing normalized Nano MLP input"))?;
        let [gate, up] = self.mlp_gate_up(x, &format!("{prefix}.gate_up_proj"), width)?;
        let gate = self.unary(Unary::Silu, &gate)?;
        self.linear(&self.mul(&gate, &up)?, &format!("{prefix}.down_proj"))
    }

    fn mlp_gate_up(&self, x: &Tensor, name: &str, width: usize) -> Result<[Tensor; 2]> {
        let weight = self
            .weights
            .nz_weight(&format!("{name}.weight"))
            .filter(|weight| weight.logical_shape().dims()[1] == 2 * width);
        if let Some(weight) = weight {
            if let Some(output) = ops::gemm::try_gemm_two_column_groups_nz(self.ctx, x, weight)? {
                let rows = x.shape().dims()[0];
                return Ok([
                    self.row_view_or_slice(&output, 0, rows)?,
                    self.row_view_or_slice(&output, rows, rows)?,
                ]);
            }
        }
        self.split_last(&self.linear(x, name)?, [width; 2])
    }
}
