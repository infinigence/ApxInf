//! Affine-quantized decode copy of a projection in checkpoint layout.
use crate::Array;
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
