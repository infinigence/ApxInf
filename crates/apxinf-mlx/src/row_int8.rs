use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

pub struct PackedInt8Rows {
    words: Array,
    scales: Array,
}

impl PackedInt8Rows {
    pub fn from_arrays(words: &Array, scales: &Array) -> Result<Self> {
        let [rows, width] = *words.shape() else {
            return Err(Error::Contract("signed packed weights must be a matrix"));
        };
        if rows == 0
            || width == 0
            || words.dtype() != MlxDType::U32
            || scales.shape() != [rows]
            || scales.dtype() != MlxDType::F32
            || words.numel() > i32::MAX as usize / 4
        {
            return Err(Error::Contract(
                "incompatible signed weight storage and row scales",
            ));
        }
        Ok(Self {
            words: words.clone(),
            scales: scales.clone(),
        })
    }

    pub fn words(&self) -> &Array {
        &self.words
    }

    pub fn scales(&self) -> &Array {
        &self.scales
    }
}

pub struct RowInt8 {
    pack: MetalKernel,
    multiply: MetalKernel,
}

impl RowInt8 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            pack: MetalKernel::new(
                stream,
                "apxinf_pack_signed_rows",
                &["values"],
                &["words", "scales"],
                include_str!("../native/pack_signed_rows.metal"),
                "",
            )?,
            multiply: MetalKernel::new(
                stream,
                "apxinf_signed_rows_nt",
                &["lhs", "rhs", "lhs_scale", "rhs_scale"],
                &["product"],
                include_str!("../native/signed_rows_nt.metal"),
                include_str!("../native/metal_tensor_mpp.h"),
            )?,
        })
    }

    pub fn pack(&self, values: &Array) -> Result<PackedInt8Rows> {
        let [rows, columns] = *values.shape() else {
            return Err(Error::Contract("row quantization expects a matrix"));
        };
        if values.dtype() != MlxDType::BF16
            || columns == 0
            || columns % 4 != 0
            || rows == 0
            || values.numel() > i32::MAX as usize
            || rows > i32::MAX as usize / 256
        {
            return Err(Error::Contract(
                "expected nonempty BF16 rows with width divisible by four and i32 indexing",
            ));
        }
        let outputs = unsafe {
            self.pack.call(
                &[values.contiguous()?],
                &[
                    (&[rows, columns / 4], MlxDType::U32),
                    (&[rows], MlxDType::F32),
                ],
                [256 * rows, 1, 1],
                [256, 1, 1],
                &[("WIDTH", TemplateArg::Int((columns / 4) as i32))],
            )?
        };
        let [words, scales] = outputs
            .try_into()
            .map_err(|_| Error::Contract("row quantizer output count"))?;
        Ok(PackedInt8Rows { words, scales })
    }

    pub fn matmul_nt(&self, input: &PackedInt8Rows, weight: &PackedInt8Rows) -> Result<Array> {
        self.project(input, weight, 1, MlxDType::BF16)
    }

    pub fn linear(
        &self,
        values: &Array,
        weight: &PackedInt8Rows,
        group: usize,
        dtype: MlxDType,
    ) -> Result<Array> {
        let [rows, width] = *values.shape() else {
            return Err(Error::Contract("signed linear input must be a matrix"));
        };
        if rows == 0
            || width == 0
            || group == 0
            || group % 128 != 0
            || width % group != 0
            || width != weight.words.shape()[1] * 4
            || !matches!(dtype, MlxDType::BF16 | MlxDType::F32)
            || rows > i32::MAX as usize / width
            || width > i32::MAX as usize / 128
        {
            return Err(Error::Contract(
                "invalid signed linear geometry or output type",
            ));
        }
        let padded = rows.next_multiple_of(128);
        if padded > i32::MAX as usize / width {
            return Err(Error::Contract(
                "signed linear padding exceeds i32 indexing",
            ));
        }
        let groups = width / group;
        let input = if rows == padded {
            values.clone()
        } else {
            values.pad(&[0, 0], &[padded - rows, 0])?
        };
        let packed = self.pack(&input.reshape(&[padded * groups, group])?)?;
        let matrix = PackedInt8Rows {
            words: packed.words.reshape(&[padded, width / 4])?,
            scales: packed.scales,
        };
        let result = self.project(&matrix, weight, groups, dtype)?;
        if rows == padded {
            Ok(result)
        } else {
            result.slice_axis(0, 0, rows)
        }
    }

    fn project(
        &self,
        input: &PackedInt8Rows,
        weight: &PackedInt8Rows,
        groups: usize,
        dtype: MlxDType,
    ) -> Result<Array> {
        let rows = input.words.shape()[0];
        let outputs = weight.words.shape()[0];
        let width = input.words.shape()[1] * 4;
        if weight.words.shape()[1] != width / 4
            || [rows, outputs, width].iter().any(|size| size % 128 != 0)
            || width > i32::MAX as usize / (128 * 128)
            || rows > i32::MAX as usize / outputs
        {
            return Err(Error::Contract(
                "signed NT GEMM requires matching 128-aligned dimensions and i32 sums and indices",
            ));
        }
        if input
            .words
            .stream()
            .metal_caps()
            .map(|caps| caps.architecture.as_str())
            != Some("applegpu_g17d")
        {
            return Err(Error::Contract("signed NT GEMM requires applegpu_g17d"));
        }
        let result = unsafe {
            self.multiply.call(
                &[
                    input.words.clone(),
                    weight.words.clone(),
                    input.scales.clone(),
                    weight.scales.clone(),
                ],
                &[(&[rows, outputs], dtype)],
                [256 * (outputs / 128), rows / 128, 1],
                [256, 1, 1],
                &[
                    ("ROWS", TemplateArg::Int(rows as i32)),
                    ("OUTPUTS", TemplateArg::Int(outputs as i32)),
                    ("WIDTH", TemplateArg::Int(width as i32)),
                    ("GROUPS", TemplateArg::Int(groups as i32)),
                    ("OutputType", TemplateArg::DType(dtype)),
                ],
            )?
        };
        result
            .into_iter()
            .next()
            .ok_or(Error::Contract("missing signed NT GEMM output"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_rows_round_and_replay() -> Result<()> {
        let stream = Stream::metal(0)?;
        let quantizer = RowInt8::new(&stream)?;
        let data = Array::from_f32(&stream, &[2, 4], &[-127., -2.5, 1.5, 127., 0., 0., 0., 0.])?;
        assert!(quantizer.pack(&data).is_err());
        let packed = quantizer.pack(&data.cast(MlxDType::BF16)?)?;
        assert_eq!(packed.words().to_bytes()?, [129, 254, 2, 127, 0, 0, 0, 0]);
        assert_eq!(packed.scales().to_f32_vec()?, [1., 1. / 127.]);
        assert!(quantizer.matmul_nt(&packed, &packed).is_err());
        assert!(quantizer
            .pack(&Array::zeros(&stream, &[1, 3], MlxDType::BF16)?)
            .is_err());
        if stream.metal_caps().unwrap().architecture != "applegpu_g17d" {
            return Ok(());
        }
        let matrix = |offset: usize| {
            let flat: Vec<_> = (0..128 * 128)
                .map(|index| {
                    if index % 128 == 0 {
                        127.
                    } else {
                        ((index + offset) % 255) as f32 - 127.
                    }
                })
                .collect();
            Array::from_f32(&stream, &[128, 128], &flat)?.cast(MlxDType::BF16)
        };
        let weight = matrix(11)?;
        let packed_weight = quantizer.pack(&weight)?;
        for offset in [0, 19] {
            let input = matrix(offset)?;
            let projection = quantizer.matmul_nt(&quantizer.pack(&input)?, &packed_weight)?;
            let expected = input
                .cast(MlxDType::F32)?
                .matmul(&weight.transpose(&[1, 0])?.cast(MlxDType::F32)?)?
                .cast(MlxDType::BF16)?;
            assert_eq!(projection.to_bytes()?, expected.to_bytes()?);
        }
        Ok(())
    }
}
