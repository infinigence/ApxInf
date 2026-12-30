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

    pub fn mlp(&self, x: &Tensor, prefix: &str, width: usize) -> Result<Tensor> {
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
