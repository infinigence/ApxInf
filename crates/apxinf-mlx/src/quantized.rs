//! Affine-quantized decode copy of a projection in checkpoint layout.
use crate::{Array, MlxDType};
use apxinf_core::{Error, Result};

const GROUP: i32 = 64;

#[derive(Clone)]
pub struct Quantized {
    packed: Array,
    scales: Array,
    biases: Array,
    bits: i32,
    input: usize,
}

impl Quantized {
    /// Project a batch of vectors with an out-of-core weight matrix.
    ///
    /// The callback supplies consecutive output rows in checkpoint order.
    /// Each block must have the input dtype and stream. This eager operation
    /// finishes each projection before requesting the next block. Only the
    /// projected outputs accumulate. The row limit does not bound the MLX
    /// allocator cache, callback storage or the final concatenation.
    pub fn project_rows(
        x: &Array,
        output_rows: usize,
        block_rows: usize,
        bits: i32,
        mut load: impl FnMut(std::ops::Range<usize>) -> Result<Array>,
    ) -> Result<Array> {
        let [batch, width] = *x.shape() else {
            return Err(Error::Contract("row projection requires [batch, input]"));
        };
        if batch == 0
            || width == 0
            || width % GROUP as usize != 0
            || output_rows == 0
            || output_rows > i32::MAX as usize
            || block_rows == 0
            || !matches!(bits, 4 | 8)
            || !matches!(x.dtype(), MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
        {
            return Err(Error::Contract(
                "invalid row projection dimensions, dtype or bit width",
            ));
        }
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < output_rows {
            let end = start.saturating_add(block_rows).min(output_rows);
            let weight = load(start..end)?;
            if weight.shape() != [end - start, width]
                || weight.dtype() != x.dtype()
                || !x.stream().same(weight.stream())
            {
                return Err(Error::Contract(
                    "row projection weight shape, dtype or stream mismatch",
                ));
            }
            let y = Self::new(&weight, bits)?.project(x)?;
            y.eval()?;
            if start == 0 && end == output_rows {
                return Ok(y);
            }
            outputs.push(y);
            start = end;
        }
        let result = Array::concat(&outputs.iter().collect::<Vec<_>>(), 1)?;
        result.eval()?;
        Ok(result)
    }

    /// Build a lazy copy. Callers can evaluate multiple copies together via `arrays`.
    pub fn new(hf_weight: &Array, bits: i32) -> Result<Self> {
        let [out, input] = *hf_weight.shape() else {
            return Err(Error::Contract("decode weight must have shape [out, in]"));
        };
        if out == 0 || input == 0 || input % GROUP as usize != 0 {
            return Err(Error::Contract(
                "decode weight must be nonempty with input width divisible by 64",
            ));
        }
        let [packed, scales, biases] = hf_weight.quantize(GROUP, bits)?;
        Ok(Self {
            packed,
            scales,
            biases,
            bits,
            input,
        })
    }

    /// Project the last dimension using the transposed packed weight.
    pub fn project(&self, x: &Array) -> Result<Array> {
        if x.shape().last() != Some(&self.input) {
            return Err(Error::Contract("quantized projection input width mismatch"));
        }
        x.quantized_matmul(
            &self.packed,
            &self.scales,
            &self.biases,
            true,
            GROUP,
            self.bits,
        )
    }

    pub fn bits(&self) -> i32 {
        self.bits
    }

    pub fn arrays(&self) -> [Array; 3] {
        [
            self.packed.clone(),
            self.scales.clone(),
            self.biases.clone(),
        ]
    }
}
