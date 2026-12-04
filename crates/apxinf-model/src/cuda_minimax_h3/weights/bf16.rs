//! Device weights of the INT8 ConvRot H3 (video and audio) DiT: this family's weight tree and its two output heads.
//! The checkpoint reader, the shared weight representations and the ConvRot helpers come from
//! `cuda_minimax_h3_shared::weights`, because the image family loads the same file format.
//! No activation computation lives here.
use crate::cuda_minimax_h3::backend::CudaContext;
use crate::cuda_minimax_h3::config::*;
use crate::cuda_minimax_h3_shared::weights::{
    f16_vec, f32_vec, host::Checkpoint, rope_permutation, Attention, DenseLinear, HostHead, Mlp,
    Reader, RefinerBlock,
};
use apxinf_core::{DType, Result, Tensor};
use std::path::Path;

/// AdaLN curve projection of one block: F16 weight `[96768, 8]` and F16 bias.
/// Evaluated once per request step, never per forward (see `model` for the table build).
pub(in crate::cuda_minimax_h3) struct AdalnCurve {
    /// Row-major `[expand * modalities * hidden, rank]` as loaded (host copy used to build tables).
    pub weight: Vec<half::f16>,
    /// F16 in the H3 files (BF16 in the H3-Image ones); widened to FP32 when the curve is evaluated.
    pub bias: Vec<half::f16>,
}

pub(in crate::cuda_minimax_h3) struct DitBlock {
    pub norm1: Tensor,
    pub norm2: Tensor,
    pub attention: Attention,
    pub mlp: Mlp,
    pub adaln: AdalnCurve,
}

/// Final layer: modulation curve, norm, and one FP32 head per stream (video `PATCH_DIM` outputs, audio `AUDIO_CHANNELS`).
pub(in crate::cuda_minimax_h3) struct FinalLayer {
    pub norm: Tensor,
    pub adaln: AdalnCurve,
    pub video: HostHead,
    pub audio: HostHead,
}

pub(in crate::cuda_minimax_h3) struct DitWeights {
    pub patch: DenseLinear,
    /// FP32 projection of the packed audio rows, stored `[AUDIO_CHANNELS, HIDDEN]` (K by N) after the load-time transpose.
    pub audio_patch: DenseLinear,
    pub condition: DenseLinear,
    pub refiner: Vec<RefinerBlock>,
    pub refiner_final_norm: Tensor,
    pub blocks: Vec<DitBlock>,
    pub final_layer: FinalLayer,
    /// `[ADALN_GRID, ADALN_RANK]` FP32 curve table.
    pub adaln_table: Vec<f32>,
    /// Rotary inverse frequencies, FP32 `[ROPE_FREQS]` (checkpoint buffer).
    pub rope_inv_freq: Vec<f32>,
}

impl DitWeights {
    /// Open the DiT file, validate its schedule metadata, upload every tensor, and fail on any
    /// tensor the loader did not use.
    pub fn load(path: &Path, ctx: &CudaContext) -> Result<Self> {
        let file = Checkpoint::open(path)?;
        let mut r = Reader { file, ctx };

        let patch = r.dense_f32("video_patch_proj", HIDDEN, PATCH_DIM)?;
        let audio_patch = r.dense_f32("audio_patch_proj", HIDDEN, AUDIO_CHANNELS)?;
        let condition = r.dense_bf16("condition_proj", HIDDEN, TEXT_DIM, true)?;
        let mut refiner = Vec::with_capacity(REFINER_BLOCKS);
        for i in 0..REFINER_BLOCKS {
            let p = format!("token_refiner.blocks.{i}");
            let mut qkv = r
                .dense_bf16_parts(&format!("{p}.attn.qkv_proj"), 3, INNER, HIDDEN)?
                .into_iter();
            let mut fc1 = r
                .dense_bf16_parts(&format!("{p}.mlp.fc1"), 2, FFN, HIDDEN)?
                .into_iter();
            refiner.push(RefinerBlock {
                norm1: r.vector_bf16(&format!("{p}.norm1.weight"), HIDDEN)?,
                norm2: r.vector_bf16(&format!("{p}.norm2.weight"), HIDDEN)?,
                q: qkv.next().unwrap(),
                k: qkv.next().unwrap(),
                v: qkv.next().unwrap(),
                out: r.dense_bf16(&format!("{p}.attn.out_proj"), HIDDEN, INNER, false)?,
                q_norm: r.vector_bf16(&format!("{p}.attn.q_norm.weight"), HEAD_DIM)?,
                k_norm: r.vector_bf16(&format!("{p}.attn.k_norm.weight"), HEAD_DIM)?,
                gate: fc1.next().unwrap(),
                up: fc1.next().unwrap(),
                fc2: r.dense_bf16(&format!("{p}.mlp.fc2"), HIDDEN, FFN, false)?,
            });
        }
        let refiner_final_norm = r.vector_bf16("token_refiner.final_norm.weight", HIDDEN)?;

        let permutation = rope_permutation();
        let mut blocks = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            let p = format!("blocks.{i}");
            let q_norm = r.permuted_norm(&format!("{p}.attn.q_norm.weight"), &permutation)?;
            let k_norm = r.permuted_norm(&format!("{p}.attn.k_norm.weight"), &permutation)?;
            blocks.push(DitBlock {
                norm1: r.vector_bf16(&format!("{p}.norm1.weight"), HIDDEN)?,
                norm2: r.vector_bf16(&format!("{p}.norm2.weight"), HIDDEN)?,
                attention: {
                    // Q and K rows are channel-permuted for partial RoPE; V rows are left in place.
                    let mut qkv = r
                        .int8_parts(
                            &format!("{p}.attn.qkv_proj"),
                            INNER,
                            HIDDEN,
                            &[true, true, false],
                        )?
                        .into_iter();
                    Attention {
                        q: qkv.next().unwrap(),
                        k: qkv.next().unwrap(),
                        v: qkv.next().unwrap(),
                        out: r.int8(&format!("{p}.attn.out_proj"), HIDDEN, INNER)?,
                        q_norm,
                        k_norm,
                    }
                },
                mlp: {
                    let mut fc1 = r
                        .int8_parts(&format!("{p}.mlp.fc1"), FFN, HIDDEN, &[false, false])?
                        .into_iter();
                    Mlp {
                        gate: fc1.next().unwrap(),
                        up: fc1.next().unwrap(),
                        fc2: r.int8(&format!("{p}.mlp.fc2"), HIDDEN, FFN)?,
                    }
                },
                adaln: {
                    let curve = r.adaln(&format!("{p}.adaln_proj"), 6 * HIDDEN * MODALITIES)?;
                    AdalnCurve {
                        weight: curve.weight,
                        bias: f16_vec(&curve.bias),
                    }
                },
            });
        }

        let final_norm = r.vector_bf16("final_layer.norm.weight", HIDDEN)?;
        let final_adaln = {
            let curve = r.adaln("final_layer.adaln_proj", 2 * HIDDEN)?;
            AdalnCurve {
                weight: curve.weight,
                bias: f16_vec(&curve.bias),
            }
        };
        let video = r.head("final_layer.video_out", PATCH_DIM)?;
        let audio = r.head("final_layer.audio_out", AUDIO_CHANNELS)?;
        let table = r
            .file
            .read("adaln_t_table", Some(DType::F32), &[ADALN_GRID, ADALN_RANK])?;
        let inv_freq = r
            .file
            .read("rope.inv_freq", Some(DType::F32), &[ROPE_FREQS])?;
        r.file.finish()?;
        Ok(Self {
            patch,
            audio_patch,
            condition,
            refiner,
            refiner_final_norm,
            blocks,
            final_layer: FinalLayer {
                norm: final_norm,
                adaln: final_adaln,
                video,
                audio,
            },
            adaln_table: f32_vec(&table),
            rope_inv_freq: f32_vec(&inv_freq),
        })
    }
}

impl Reader<'_> {
    /// One FP32 output head `[out, HIDDEN]` with its bias.
    fn head(&mut self, prefix: &str, out: usize) -> Result<HostHead> {
        let w = f32_vec(&self.file.read(
            &format!("{prefix}.weight"),
            Some(DType::F32),
            &[out, HIDDEN],
        )?);
        let b = f32_vec(
            &self
                .file
                .read(&format!("{prefix}.bias"), Some(DType::F32), &[out])?,
        );
        Ok(HostHead { weight: w, bias: b })
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;

    /// Needs the real checkpoint and a CUDA device:
    /// `APXINF_H3_DIT=/path/minimax_h3_fl2va_pruned_int8_convrot.safetensors cargo test --release \
    ///  -p apxinf-model --features cuda --lib -- --ignored loads_the_released_int8_dit`
    #[test]
    #[ignore = "requires the Comfy-Org INT8 ConvRot DiT checkpoint and a CUDA GPU"]
    fn loads_the_released_int8_dit() {
        let path = std::env::var("APXINF_H3_DIT").expect("APXINF_H3_DIT");
        let ctx = CudaContext::new(0).unwrap();
        let started = std::time::Instant::now();
        let weights = DitWeights::load(Path::new(&path), &ctx).unwrap();
        ctx.synchronize().unwrap();
        eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());
        assert_eq!(weights.blocks.len(), BLOCKS);
        assert_eq!(weights.refiner.len(), REFINER_BLOCKS);
        assert_eq!(
            (
                weights.final_layer.video.bias.len(),
                weights.final_layer.audio.bias.len()
            ),
            (PATCH_DIM, AUDIO_CHANNELS)
        );
        assert_eq!(weights.final_layer.video.weight.len(), PATCH_DIM * HIDDEN);
        assert_eq!(
            weights.final_layer.audio.weight.len(),
            AUDIO_CHANNELS * HIDDEN
        );
        assert_eq!(
            weights.audio_patch.weight.shape().dims(),
            [AUDIO_CHANNELS, HIDDEN]
        );
        assert_eq!(weights.adaln_table.len(), ADALN_GRID * ADALN_RANK);
        assert!(weights
            .rope_inv_freq
            .iter()
            .all(|f| f.is_finite() && *f > 0.0));
        let block = &weights.blocks[0];
        for projection in [&block.attention.q, &block.attention.k, &block.attention.v] {
            assert_eq!((projection.k, projection.n), (HIDDEN, INNER));
        }
        assert_eq!((block.mlp.gate.k, block.mlp.gate.n), (HIDDEN, FFN));
        assert_eq!((block.mlp.up.k, block.mlp.up.n), (HIDDEN, FFN));
        assert_eq!((block.mlp.fc2.k, block.mlp.fc2.n), (FFN, HIDDEN));
        assert_eq!(
            block.attention.q.weight.shape().dims(),
            [HIDDEN, INNER],
            "logical [K, N]"
        );
        assert_eq!(block.attention.q.channel_scales.shape().dims(), [INNER]);
        assert_eq!(
            block.adaln.weight.len(),
            6 * HIDDEN * MODALITIES * ADALN_RANK
        );
    }
}
