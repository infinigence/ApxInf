//! Device weight representations and the checkpoint-to-device mapping of the INT8 ConvRot H3 DiT, shared by both
//! families. Each family's `weights/bf16.rs` keeps its own `DitWeights` tree (the final layers differ) and builds it
//! with this `Reader`. No activation computation lives here.
use super::host::Checkpoint;
use crate::cuda_minimax_h3_shared::backend::ops::RepackedWeight;
use crate::cuda_minimax_h3_shared::backend::{CudaBuffer, CudaContext};
use crate::cuda_minimax_h3_shared::geometry::*;
use apxinf_core::{DType, Error, Result, Shape, Tensor};

/// One W8A8 linear: INT8 weight (logical `[K, N]`, physical layout owned by `layout`) and
/// one FP32 scale per output channel. ConvRot is already folded into the weight bytes.
pub(crate) struct Int8Linear {
    pub weight: Tensor,
    pub layout: RepackedWeight,
    pub channel_scales: Tensor,
    pub k: usize,
    pub n: usize,
}

/// A BF16 or FP32 dense linear whose weight is stored `[in, out]` after load.
pub(crate) struct DenseLinear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

/// The checkpoint's fused `qkv_proj` (`chunk(3)` rows: Q, K, V) is loaded as three linears so every projection
/// output is a contiguous `[tokens, heads, head_dim]` tensor for the Q/K norm+RoPE and attention kernels.
pub(crate) struct Attention {
    pub q: Int8Linear,
    pub k: Int8Linear,
    pub v: Int8Linear,
    pub out: Int8Linear,
    /// Per-head RMSNorm weights, BF16 `[128]`, after the RoPE channel permutation.
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

/// SwiGLU feed-forward. The Comfy file stores `fc1` as `[gate; up]` (first half gate),
/// loaded as two linears so each projection is one GEMM and `silu_mul` takes the halves as separate tensors.
pub(crate) struct Mlp {
    pub gate: Int8Linear,
    pub up: Int8Linear,
    pub fc2: Int8Linear,
}

/// BF16 token-refiner block: dense (not INT8) linears, no modulation, no rotary embedding.
pub(crate) struct RefinerBlock {
    pub norm1: Tensor,
    pub norm2: Tensor,
    pub q: DenseLinear,
    pub k: DenseLinear,
    pub v: DenseLinear,
    pub out: DenseLinear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    /// `fc1` rows `[gate; up]`, as in the DiT blocks.
    pub gate: DenseLinear,
    pub up: DenseLinear,
    pub fc2: DenseLinear,
}

/// One output head kept on the host, FP32. The step's AdaLN scale and shift are folded into it when the step tables are built,
/// so the device never holds an unmodulated head.
pub(crate) struct HostHead {
    /// Row-major `[out, HIDDEN]`.
    pub weight: Vec<f32>,
    /// `[out]`.
    pub bias: Vec<f32>,
}

pub(crate) fn upload(tensor: &Tensor, device: usize) -> Result<Tensor> {
    let bytes = tensor
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("MiniMax-H3 upload requires host weights".into()))?;
    upload_bytes(bytes, tensor.shape().clone(), tensor.dtype(), device)
}

pub(crate) fn upload_bytes(
    bytes: &[u8],
    shape: Shape,
    dtype: DType,
    device: usize,
) -> Result<Tensor> {
    let buffer = CudaBuffer::alloc(bytes.len(), device).map_err(Error::Cuda)?;
    buffer.copy_from_host(bytes).map_err(Error::Cuda)?;
    buffer.as_tensor(shape, dtype).map_err(Error::Cuda)
}

pub(crate) fn f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(crate) fn f16_vec(bytes: &[u8]) -> Vec<half::f16> {
    bytes
        .chunks_exact(2)
        .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub(crate) fn bf16_vec(bytes: &[u8]) -> Vec<half::bf16> {
    bytes
        .chunks_exact(2)
        .map(|c| half::bf16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Transpose a row-major `[rows, cols]` array of `T` into `[cols, rows]`.
pub(crate) fn transpose<T: Copy + Default>(source: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut out = vec![T::default(); source.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = source[r * cols + c];
        }
    }
    out
}

/// One AdaLN curve block exactly as the file stores it: F16 `[rows, ADALN_RANK]` weights and the bias bytes in the
/// package's own dtype (F16 in the video-and-audio release, BF16 in the image one). The family converts the bias with
/// its own dtype when it builds its `AdalnCurve`.
pub(crate) struct AdalnCurveSource {
    pub weight: Vec<half::f16>,
    pub bias: Vec<u8>,
}

/// Reads one tensor at a time out of an open checkpoint and uploads it as device weights.
pub(crate) struct Reader<'a> {
    pub file: Checkpoint,
    pub ctx: &'a CudaContext,
}

impl<'a> Reader<'a> {
    pub(crate) fn device(&self) -> usize {
        self.ctx.device_id()
    }

    pub(crate) fn vector_bf16(&mut self, name: &str, len: usize) -> Result<Tensor> {
        let bytes = self.file.read(name, Some(DType::BF16), &[len])?;
        upload_bytes(&bytes, Shape::new(vec![len]), DType::BF16, self.device())
    }

    /// `[out, in]` BF16 -> device `[in, out]`.
    pub(crate) fn dense_bf16(
        &mut self,
        prefix: &str,
        out: usize,
        inp: usize,
        bias: bool,
    ) -> Result<DenseLinear> {
        let raw = self
            .file
            .read(&format!("{prefix}.weight"), Some(DType::BF16), &[out, inp])?;
        let packed = transpose(&bf16_vec(&raw), out, inp);
        let weight = upload(&Tensor::from_bf16(vec![inp, out], &packed)?, self.device())?;
        let bias = if bias {
            Some(self.vector_bf16(&format!("{prefix}.bias"), out)?)
        } else {
            None
        };
        Ok(DenseLinear { weight, bias })
    }

    /// `[parts * out, in]` BF16 without bias -> `parts` device linears `[in, out]`, one per consecutive row block.
    pub(crate) fn dense_bf16_parts(
        &mut self,
        prefix: &str,
        parts: usize,
        out: usize,
        inp: usize,
    ) -> Result<Vec<DenseLinear>> {
        let raw = self.file.read(
            &format!("{prefix}.weight"),
            Some(DType::BF16),
            &[parts * out, inp],
        )?;
        let all = bf16_vec(&raw);
        drop(raw);
        (0..parts)
            .map(|part| {
                let packed = transpose(&all[part * out * inp..(part + 1) * out * inp], out, inp);
                let weight = upload(&Tensor::from_bf16(vec![inp, out], &packed)?, self.device())?;
                Ok(DenseLinear { weight, bias: None })
            })
            .collect()
    }

    /// `[out, in]` FP32 -> device `[in, out]` FP32 plus FP32 bias.
    pub(crate) fn dense_f32(
        &mut self,
        prefix: &str,
        out: usize,
        inp: usize,
    ) -> Result<DenseLinear> {
        let raw = self
            .file
            .read(&format!("{prefix}.weight"), Some(DType::F32), &[out, inp])?;
        let packed = transpose(&f32_vec(&raw), out, inp);
        let weight = upload(&Tensor::from_f32(vec![inp, out], &packed)?, self.device())?;
        let braw = self
            .file
            .read(&format!("{prefix}.bias"), Some(DType::F32), &[out])?;
        let bias = upload(
            &Tensor::from_f32(vec![out], &f32_vec(&braw))?,
            self.device(),
        )?;
        Ok(DenseLinear {
            weight,
            bias: Some(bias),
        })
    }

    /// Read and validate one ConvRot INT8 linear: weight bytes `[n, k]` and FP32 scales `[n]`.
    fn read_int8(&mut self, prefix: &str, n: usize, k: usize) -> Result<(Vec<u8>, Vec<f32>)> {
        let meta = self.file.read_u8(&format!("{prefix}.comfy_quant"))?;
        check_convrot_meta(prefix, &meta)?;
        let weight = self
            .file
            .read(&format!("{prefix}.weight"), Some(DType::I8), &[n, k])?;
        let scales =
            self.file
                .read(&format!("{prefix}.weight_scale"), Some(DType::F32), &[n, 1])?;
        Ok((weight, f32_vec(&scales)))
    }

    fn upload_int8(&self, weight: &[u8], scales: &[f32], n: usize, k: usize) -> Result<Int8Linear> {
        upload_int8(self.ctx, weight, scales, n, k)
    }

    /// W8A8 linear with no row reordering.
    pub(crate) fn int8(&mut self, prefix: &str, n: usize, k: usize) -> Result<Int8Linear> {
        let (weight, scales) = self.read_int8(prefix, n, k)?;
        self.upload_int8(&weight, &scales, n, k)
    }

    /// A `[parts * rows, k]` projection stored as stacked row blocks, returned as `parts` linears. `permuted[i]`
    /// reorders block `i`'s output channels inside every `HEAD_DIM` group (partial-RoPE channel permutation).
    pub(crate) fn int8_parts(
        &mut self,
        prefix: &str,
        rows: usize,
        k: usize,
        permuted: &[bool],
    ) -> Result<Vec<Int8Linear>> {
        let (weight, scales) = self.read_int8(prefix, permuted.len() * rows, k)?;
        let permutation = rope_permutation();
        permuted
            .iter()
            .enumerate()
            .map(|(part, &permute)| {
                let w = &weight[part * rows * k..(part + 1) * rows * k];
                let sc = &scales[part * rows..(part + 1) * rows];
                if !permute {
                    return self.upload_int8(w, sc, rows, k);
                }
                if rows % HEAD_DIM != 0 {
                    return Err(Error::Other(format!(
                        "{prefix}: {rows} rows are not whole heads"
                    )));
                }
                let mut pw = vec![0u8; w.len()];
                let mut ps = vec![0f32; rows];
                for head in (0..rows).step_by(HEAD_DIM) {
                    for (c, &original) in permutation.iter().enumerate() {
                        let (dst, src) = (head + c, head + original);
                        pw[dst * k..(dst + 1) * k].copy_from_slice(&w[src * k..(src + 1) * k]);
                        ps[dst] = sc[src];
                    }
                }
                self.upload_int8(&pw, &ps, rows, k)
            })
            .collect()
    }

    /// One BF16 norm vector `[HEAD_DIM]` with its channels reordered by `permutation` before upload.
    pub(crate) fn permuted_norm(
        &mut self,
        name: &str,
        permutation: &[usize; HEAD_DIM],
    ) -> Result<Tensor> {
        let raw = self.file.read(name, Some(DType::BF16), &[HEAD_DIM])?;
        let source = bf16_vec(&raw);
        let permuted: Vec<half::bf16> = permutation.iter().map(|&c| source[c]).collect();
        upload(
            &Tensor::from_bf16(vec![HEAD_DIM], &permuted)?,
            self.device(),
        )
    }

    /// One AdaLN curve block: F16 weights and the bias bytes in the package's dtype (see [`AdalnCurveSource`]).
    pub(crate) fn adaln(&mut self, prefix: &str, rows: usize) -> Result<AdalnCurveSource> {
        let w = self.file.read(
            &format!("{prefix}.linear.weight"),
            Some(DType::F16),
            &[rows, ADALN_RANK],
        )?;
        let b = self
            .file
            .read(&format!("{prefix}.linear.bias"), Some(DType::F16), &[rows])?;
        Ok(AdalnCurveSource {
            weight: f16_vec(&w),
            bias: b,
        })
    }
}

/// Accept only the quantization recipe this family implements: INT8, tensor-wise scale per output channel, ConvRot 256.
pub(crate) fn check_convrot_meta(prefix: &str, meta: &[u8]) -> Result<()> {
    let text = std::str::from_utf8(meta)
        .map_err(|_| Error::Other(format!("{prefix}.comfy_quant is not UTF-8")))?;
    let parsed: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| Error::Other(format!("{prefix}.comfy_quant: {e}")))?;
    if parsed["format"] != "int8_tensorwise"
        || parsed["convrot"] != true
        || parsed["convrot_groupsize"] != CONVROT_GROUP
    {
        return Err(Error::Other(format!(
            "{prefix}: only int8 ConvRot with group size {CONVROT_GROUP} is supported, got {text}"
        )));
    }
    Ok(())
}

/// Upload one `[n, k]` INT8 weight (already ConvRot-rotated, output-major) with its per-channel FP32 scales.
pub(crate) fn upload_int8(
    ctx: &CudaContext,
    weight: &[u8],
    scales: &[f32],
    n: usize,
    k: usize,
) -> Result<Int8Linear> {
    let (tensor, layout) = RepackedWeight::upload_row_channel_output_major(ctx, weight, n, k)?;
    let channel_scales = upload(&Tensor::from_f32(vec![n], scales)?, ctx.device_id())?;
    Ok(Int8Linear {
        weight: tensor,
        layout,
        channel_scales,
        k,
        n,
    })
}

/// Channel permutation `P` of one head so that the half-split rotation of the model becomes the
/// half-split rotation over all 128 channels that `rms_norm_apply_precomputed` implements.
/// `P[i] = i` and `P[i + 64] = i + 48` for `i < 48`; `P[48 + j] = 96 + j` and `P[48 + j + 64] = 112 + j`
/// for `j < 16` (`rope_permutation_is_a_bijection_that_keeps_the_pass_through_tail` checks this layout; the DiT parity test
/// against the ComfyUI trace checks the rotation it produces).
/// The permuted channel `c` holds the original channel `P[c]`.
pub(crate) fn rope_permutation() -> [usize; HEAD_DIM] {
    let mut p = [0usize; HEAD_DIM];
    for i in 0..48 {
        p[i] = i;
        p[i + 64] = i + 48;
    }
    for j in 0..16 {
        p[48 + j] = 96 + j;
        p[48 + j + 64] = 112 + j;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_permutation_is_a_bijection_that_keeps_the_pass_through_tail() {
        let p = rope_permutation();
        let mut seen = [false; HEAD_DIM];
        for &c in &p {
            assert!(!seen[c], "channel {c} used twice");
            seen[c] = true;
        }
        assert!(seen.iter().all(|s| *s));
        // pair partners of the model (i, i + 48) sit half a head apart after permutation
        for i in 0..48 {
            assert_eq!(p[i + 64], p[i] + 48);
        }
        // pass-through channels 96..128 pair with themselves under identity coefficients
        for j in 0..16 {
            assert_eq!(p[48 + j], 96 + j);
            assert_eq!(p[48 + j + 64], 112 + j);
        }
    }

    #[test]
    fn transpose_roundtrip() {
        let m: Vec<u32> = (0..12).collect();
        let t = transpose(&m, 3, 4);
        assert_eq!(t[0..3], [0, 4, 8]);
        assert_eq!(transpose(&t, 4, 3), m);
    }
}
