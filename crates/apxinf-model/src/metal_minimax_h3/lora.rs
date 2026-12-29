//! FL2VA adapters are applied to the original rows, before BF16 rounding and DiT packing.
use super::weights::{BLOCKS, FFN, HIDDEN, INNER};
use apxinf_core::{Error, Result};
use apxinf_mlx::{load_safetensors, Array, MlxDType, Stream};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

type Tensors = HashMap<String, Array>;

// The PEFT header does not distinguish 4-step FL2V from other schedules or partitions.
// Pin the two published encodings of the same LightX2V v1.3 768p BF16 adapter.
const TURBO_SHA256: &str = "97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b";
const TURBO_COMFY_SHA256: &str = "70103fd0d80a947ed4e7fe6f88915863d54ef22c5cab03bd5d2fd649385ffe1e";
const TURBO_RANK: usize = 128;
const TURBO_ALPHA: f32 = 8.;

#[derive(Default)]
pub(super) struct Lora {
    style: HashMap<String, Update>,
    turbo: HashMap<String, TurboProjection>,
}

struct Update {
    a: Array,
    b: Array,
    scale: f32,
}

enum TurboProjection {
    Linear(Update),
    Qkv([Update; 3]),
}

impl Update {
    fn new(key: &str, a: Array, b: Array, rows: usize, cols: usize, scale: f32) -> Result<Self> {
        let rank = a.shape().first().copied().unwrap_or(0);
        if rank == 0
            || a.shape() != [rank, cols]
            || b.shape() != [rows, rank]
            || !float(&a)
            || !float(&b)
        {
            return Err(Error::Other(format!(
                "invalid LoRA pair for {key}, expected floating [rank, {cols}] and [{rows}, rank]"
            )));
        }
        if !scale.is_finite() {
            return Err(Error::Other(format!("non-finite LoRA scale for {key}")));
        }
        for factor in [&a, &b] {
            let finite = factor.isfinite()?.sum(&[0, 1], false)?.to_u32_scalar()?;
            if finite as usize != factor.numel() {
                return Err(Error::Other(format!("non-finite LoRA factor for {key}")));
            }
        }
        Ok(Self { a, b, scale })
    }

    fn delta(&self) -> Result<Array> {
        let scale = Array::scalar(self.a.stream(), self.scale, MlxDType::F32)?;
        self.b
            .cast(MlxDType::F32)?
            .matmul(&self.a.cast(MlxDType::F32)?)?
            .mul(&scale)
    }
}

fn float(x: &Array) -> bool {
    matches!(x.dtype(), MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
}

fn swap_halves(b: &Array) -> Result<Array> {
    // Diffusers SwiGLU is [value, gate]. Swap the low-rank B rows, not the full update.
    let rows = b.shape()[0];
    let value = b.slice_axis(0, 0, rows / 2)?;
    let gate = b.slice_axis(0, rows / 2, rows)?;
    Array::concat(&[&gate, &value], 0)
}

impl TurboProjection {
    fn delta(&self) -> Result<Array> {
        match self {
            Self::Linear(pair) => pair.delta(),
            Self::Qkv([q, k, v]) => {
                // Raw FL2VA checkpoint order is [head, Q/K/V, channel, input].
                let cols = q.a.shape()[1];
                let heads = q.b.shape()[0] / 128;
                let split = |p: &Update| p.delta()?.reshape(&[heads, 128, cols]);
                Array::concat(&[&split(q)?, &split(k)?, &split(v)?], 1)?
                    .reshape(&[heads * 3 * 128, cols])
            }
        }
    }
}

// ComfyUI projects [all Q, all K, all V]. Reorder the narrow factor before B @ A.
fn interleave_qkv(b: &Array) -> Result<Array> {
    let rank = b.shape()[1];
    b.reshape(&[3, INNER / 128, 128, rank])?
        .transpose(&[1, 0, 2, 3])?
        .reshape(&[3 * INNER, rank])?
        .contiguous()
}

fn fingerprint(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .map_err(|err| Error::Other(format!("{}: {err}", path.display())))?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)
        .map_err(|err| Error::Other(format!("{}: {err}", path.display())))?;
    Ok(format!("{:x}", hash.finalize()))
}

fn load_turbo(stream: &Stream, path: &Path) -> Result<HashMap<String, TurboProjection>> {
    let tensors = || load_safetensors(stream, &[path], |_| true);
    match fingerprint(path)?.as_str() {
        TURBO_SHA256 => Lora::parse_turbo(tensors()?),
        TURBO_COMFY_SHA256 => Ok(Lora::parse_fused(tensors()?, 1., QkvLayout::ComfyUi)?
            .into_iter()
            .map(|(key, pair)| (key, TurboProjection::Linear(pair)))
            .collect()),
        _ => Err(Error::Contract(
            "expected LightX2V FL2V Turbo 4-step v1.3 768p BF16 safetensors (SHA-256 mismatch)",
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QkvLayout {
    ComfyUi,
    Native,
}

impl Lora {
    /// Validate the entire new slot before changing the current configuration.
    pub(super) fn replace(
        &mut self,
        stream: &Stream,
        slot: &str,
        file: Option<(&Path, f32)>,
    ) -> Result<()> {
        match (slot, file) {
            ("lora" | "lora_native", None) => self.style.clear(),
            ("turbo_lora", None) => self.turbo.clear(),
            ("lora" | "lora_native", Some((path, strength))) => {
                if !strength.is_finite() {
                    return Err(Error::Contract("LoRA strength must be finite"));
                }
                // The fused Turbo export also fits a style adapter's tensor schema.
                if matches!(
                    fingerprint(path)?.as_str(),
                    TURBO_COMFY_SHA256 | TURBO_SHA256
                ) {
                    return Err(Error::Contract("load the 4-step adapter as turbo_lora"));
                }
                let layout = if slot == "lora" {
                    QkvLayout::ComfyUi
                } else {
                    QkvLayout::Native
                };
                self.style = Self::parse_fused(
                    load_safetensors(stream, &[path], |_| true)?,
                    strength,
                    layout,
                )?;
            }
            ("turbo_lora", Some((path, strength))) => {
                if strength != 1. {
                    return Err(Error::Contract("Turbo LoRA requires strength 1"));
                }
                self.turbo = load_turbo(stream, path)?;
            }
            _ => return Err(Error::Contract("unknown MiniMax-H3 LoRA slot")),
        }
        Ok(())
    }

    pub(super) fn is_turbo(&self) -> bool {
        !self.turbo.is_empty()
    }

    fn parse_fused(
        mut tensors: Tensors,
        strength: f32,
        layout: QkvLayout,
    ) -> Result<HashMap<String, Update>> {
        if !strength.is_finite() || tensors.is_empty() {
            return Err(Error::Contract(
                "expected a nonempty LoRA and finite strength",
            ));
        }
        let mut updates = HashMap::new();
        for (prefix, count) in [("blocks", BLOCKS), ("token_refiner.blocks", 2)] {
            for i in 0..count {
                for (proj, rows, cols) in [
                    ("attn.qkv_proj", 3 * INNER, HIDDEN),
                    ("attn.out_proj", HIDDEN, INNER),
                    ("mlp.fc1", 2 * FFN, HIDDEN),
                    ("mlp.fc2", HIDDEN, FFN),
                ] {
                    let target = format!("{prefix}.{i}.{proj}");
                    let key = format!("diffusion_model.{target}");
                    let Some(a) = tensors.remove(&format!("{key}.lora_A.weight")) else {
                        continue;
                    };
                    let b = tensors
                        .remove(&format!("{key}.lora_B.weight"))
                        .ok_or_else(|| Error::Other(format!("missing LoRA B for {key}")))?;
                    let rank = a.shape().first().copied().unwrap_or(0) as f32;
                    let alpha = match tensors.remove(&format!("{key}.alpha")) {
                        None => rank,
                        Some(x) if x.numel() == 1 && float(&x) => x.to_f32_vec()?[0],
                        Some(_) => {
                            return Err(Error::Other(format!("invalid LoRA alpha for {key}")))
                        }
                    };
                    let mut update =
                        Update::new(&key, a, b, rows, cols, strength * (alpha / rank))?;
                    if proj == "attn.qkv_proj" && layout == QkvLayout::ComfyUi {
                        update.b = interleave_qkv(&update.b)?;
                    }
                    updates.insert(format!("{target}.weight"), update);
                }
            }
        }
        reject_leftovers(tensors)?;
        Ok(updates)
    }

    fn parse_turbo(mut tensors: Tensors) -> Result<HashMap<String, TurboProjection>> {
        use TurboProjection::{Linear, Qkv};
        let mut updates = HashMap::new();
        for (source, target, count) in [
            ("transformer_blocks", "blocks", BLOCKS),
            ("token_refiner.refiner_blocks", "token_refiner.blocks", 2),
        ] {
            for i in 0..count {
                let mut pair = |proj: &str, rows, cols| -> Result<Update> {
                    let key = format!("{source}.{i}.{proj}");
                    let mut take = |side| {
                        let name = format!("{key}.lora_{side}.default.weight");
                        tensors.remove(&name).ok_or_else(|| {
                            Error::Other(format!("missing Turbo LoRA tensor {name}"))
                        })
                    };
                    let a = take('A')?;
                    let b = take('B')?;
                    if a.shape().first() != Some(&TURBO_RANK)
                        || a.dtype() != MlxDType::BF16
                        || b.dtype() != MlxDType::BF16
                    {
                        return Err(Error::Other(format!(
                            "expected rank-128 BF16 Turbo LoRA for {key}"
                        )));
                    }
                    Update::new(&key, a, b, rows, cols, TURBO_ALPHA / TURBO_RANK as f32)
                };
                let qkv = Qkv([
                    pair("attn.to_q", INNER, HIDDEN)?,
                    pair("attn.to_k", INNER, HIDDEN)?,
                    pair("attn.to_v", INNER, HIDDEN)?,
                ]);
                let mut gate_up = pair("ff.net.0.proj", 2 * FFN, HIDDEN)?;
                gate_up.b = swap_halves(&gate_up.b)?;
                for (proj, update) in [
                    ("attn.qkv_proj", qkv),
                    (
                        "attn.out_proj",
                        Linear(pair("attn.to_out.0", HIDDEN, INNER)?),
                    ),
                    ("mlp.fc1", Linear(gate_up)),
                    ("mlp.fc2", Linear(pair("ff.net.2", HIDDEN, FFN)?)),
                ] {
                    updates.insert(format!("{target}.{i}.{proj}.weight"), update);
                }
            }
        }
        reject_leftovers(tensors)?;
        Ok(updates)
    }

    pub(super) fn merge(&self, name: &str, weight: Array) -> Result<Array> {
        let turbo = self.turbo.get(name);
        let style = self.style.get(name).filter(|p| p.scale != 0.);
        if turbo.is_none() && style.is_none() {
            return Ok(weight);
        }
        let mut merged = weight.cast(MlxDType::F32)?;
        if let Some(p) = turbo {
            merged = merged.add(&p.delta()?)?;
        }
        if let Some(p) = style {
            merged = merged.add(&p.delta()?)?;
        }
        merged.cast(MlxDType::BF16)
    }
}

fn reject_leftovers(tensors: Tensors) -> Result<()> {
    if let Some(key) = tensors.keys().next() {
        return Err(Error::Other(format!(
            "unsupported or unpaired MiniMax-H3 LoRA tensor {key}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_qkv_converts_only_the_comfyui_layout() -> Result<()> {
        let stream = Stream::cpu()?;
        let key = "diffusion_model.blocks.1.attn.qkv_proj";
        let b: Vec<_> = (0..3 * INNER * 2).map(|i| i as f32).collect();
        let tensors = Tensors::from([
            (
                format!("{key}.lora_A.weight"),
                Array::zeros(&stream, &[2, HIDDEN], MlxDType::BF16)?,
            ),
            (
                format!("{key}.lora_B.weight"),
                Array::from_f32(&stream, &[3 * INNER, 2], &b)?,
            ),
        ]);
        let target = "blocks.1.attn.qkv_proj.weight";
        let native = Lora::parse_fused(tensors.clone(), 1., QkvLayout::Native)?;
        assert_eq!(native[target].b.to_f32_vec()?, b);
        let comfy = Lora::parse_fused(tensors, 1., QkvLayout::ComfyUi)?;
        let values = comfy[target].b.to_f32_vec()?;
        for (row, pair) in values.chunks_exact(2).enumerate() {
            let source = (row / 128 % 3) * INNER + (row / 384) * 128 + row % 128;
            assert_eq!(pair, &b[2 * source..2 * source + 2]);
        }
        Ok(())
    }

    #[test]
    fn style_mlp_is_already_gate_then_value() -> Result<()> {
        let stream = Stream::cpu()?;
        let mut tensors = Tensors::new();
        for (prefix, rows, cols) in [
            ("blocks.0.mlp.fc1", 2 * FFN, HIDDEN),
            ("token_refiner.blocks.1.mlp.fc2", HIDDEN, FFN),
        ] {
            let key = format!("diffusion_model.{prefix}");
            tensors.insert(
                format!("{key}.lora_A.weight"),
                Array::zeros(&stream, &[1, cols], MlxDType::F16)?,
            );
            let b: Vec<_> = (0..rows).map(|i| i as f32).collect();
            tensors.insert(
                format!("{key}.lora_B.weight"),
                Array::from_f32(&stream, &[rows, 1], &b)?,
            );
        }
        let updates = Lora::parse_fused(tensors, -0.25, QkvLayout::ComfyUi)?;
        assert_eq!(updates.len(), 2);
        let gate_up = &updates["blocks.0.mlp.fc1.weight"];
        assert_eq!(gate_up.scale, -0.25);
        assert_eq!(gate_up.b.to_f32_vec()?[0], 0.);
        Ok(())
    }

    #[test]
    fn invalid_replacement_preserves_the_old_slot() -> Result<()> {
        let stream = Stream::cpu()?;
        let mut lora = Lora::default();
        lora.style.insert(
            "a".into(),
            Update {
                a: Array::from_f32(&stream, &[1, 1], &[2.])?,
                b: Array::from_f32(&stream, &[1, 1], &[3.])?,
                scale: 1.,
            },
        );
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(lora.replace(&stream, "wrong", None).is_err());
        assert!(lora
            .replace(&stream, "turbo_lora", Some((&file, 0.5)))
            .is_err());
        assert!(lora
            .replace(&stream, "lora", Some((&file, f32::NAN)))
            .is_err());
        assert!(lora
            .replace(&stream, "lora_native", Some((&file, 1.)))
            .is_err());
        assert_eq!(lora.style["a"].delta()?.to_f32_vec()?, [6.]);
        lora.replace(&stream, "lora", None)?;
        assert!(lora.style.is_empty());
        Ok(())
    }

    #[test]
    fn maps_both_stages_and_applies_alpha_per_rank() -> Result<()> {
        let stream = Stream::cpu()?;
        let mut tensors = HashMap::new();
        for (key, rows, cols) in [
            ("blocks.49.attn.qkv_proj", 3 * INNER, HIDDEN),
            ("token_refiner.blocks.1.attn.out_proj", HIDDEN, INNER),
        ] {
            for (side, shape) in [("A", [2, cols]), ("B", [rows, 2])] {
                tensors.insert(
                    format!("diffusion_model.{key}.lora_{side}.weight"),
                    Array::zeros(&stream, &shape, MlxDType::BF16)?,
                );
            }
        }
        tensors.insert(
            "diffusion_model.blocks.49.attn.qkv_proj.alpha".into(),
            Array::scalar(&stream, 1., MlxDType::F32)?,
        );
        let updates = Lora::parse_fused(tensors, 0.5, QkvLayout::ComfyUi)?;
        assert_eq!(updates.len(), 2);
        assert_eq!(updates["blocks.49.attn.qkv_proj.weight"].scale, 0.25);
        assert_eq!(
            updates["token_refiner.blocks.1.attn.out_proj.weight"].scale,
            0.5
        );
        Ok(())
    }

    #[test]
    fn merge_is_output_major_and_does_not_accumulate() -> Result<()> {
        let stream = Stream::cpu()?;
        let mut adapter = Lora::default();
        let base = Array::from_f32(&stream, &[2, 3], &[1.; 6])?.cast(MlxDType::BF16)?;
        let update = Update {
            a: Array::from_f32(&stream, &[1, 3], &[2., 4., 6.])?,
            b: Array::from_f32(&stream, &[2, 1], &[1., -2.])?,
            scale: 0.5,
        };
        adapter.style.insert("test".into(), update);
        for _ in 0..2 {
            let result = adapter.merge("test", base.clone())?;
            assert_eq!(result.dtype(), MlxDType::BF16);
            assert_eq!(result.to_f32_vec()?, [2., 3., 4., -1., -3., -5.]);
        }
        assert_eq!(
            adapter.merge("untouched", base.clone())?.to_bytes()?,
            base.to_bytes()?
        );
        adapter.style.get_mut("test").unwrap().scale = 0.;
        assert_eq!(
            adapter.merge("test", base.clone())?.to_bytes()?,
            base.to_bytes()?
        );
        Ok(())
    }

    #[test]
    fn refuses_incomplete_malformed_or_unconsumed_tensors() -> Result<()> {
        let stream = Stream::cpu()?;
        let parse = |t, s| Lora::parse_fused(t, s, QkvLayout::ComfyUi);
        let key = "diffusion_model.blocks.0.attn.out_proj";
        let a = format!("{key}.lora_A.weight");
        let b = format!("{key}.lora_B.weight");
        let mut tensors = HashMap::new();
        assert!(parse(tensors.clone(), 1.).is_err());
        tensors.insert(
            a.clone(),
            Array::zeros(&stream, &[1, INNER], MlxDType::F32)?,
        );
        assert!(parse(tensors.clone(), 1.).is_err());
        tensors.insert(
            b.clone(),
            Array::zeros(&stream, &[HIDDEN, 2], MlxDType::F32)?,
        );
        assert!(parse(tensors.clone(), 1.).is_err());
        tensors.insert(b, Array::zeros(&stream, &[HIDDEN, 1], MlxDType::F32)?);
        assert!(parse(tensors.clone(), 1.).is_ok());
        assert!(parse(tensors.clone(), f32::INFINITY).is_err());
        let mut extra = tensors.clone();
        extra.insert("text_encoder.extra".into(), tensors[&a].clone());
        assert!(parse(extra, 1.).is_err());
        let mut invalid = tensors.clone();
        invalid.insert(
            format!("{key}.alpha"),
            Array::scalar(&stream, f32::NAN, MlxDType::F32)?,
        );
        assert!(parse(invalid, 1.).is_err());
        tensors.insert(
            a,
            Array::from_f32(&stream, &[1, INNER], &vec![f32::NAN; INNER])?,
        );
        assert!(parse(tensors, 0.).is_err());
        Ok(())
    }

    #[test]
    fn split_qkv_is_interleaved_per_head_and_swiglu_changes_order() -> Result<()> {
        let stream = Stream::cpu()?;
        let pair = |seed: f32| -> Result<Update> {
            let data: Vec<_> = (0..256).map(|r| seed + r as f32).collect();
            Ok(Update {
                a: Array::from_f32(&stream, &[1, 2], &[2., -2.])?,
                b: Array::from_f32(&stream, &[256, 1], &data)?,
                scale: 0.5,
            })
        };
        let combined = TurboProjection::Qkv([pair(0.)?, pair(300.)?, pair(600.)?]).delta()?;
        assert_eq!(combined.shape(), [768, 2]);
        let rows = combined.to_f32_vec()?;
        for head in 0..2 {
            for projection in 0..3 {
                for channel in 0..128 {
                    let i = 2 * ((3 * head + projection) * 128 + channel);
                    let x = (head * 128 + projection * 300 + channel) as f32;
                    assert_eq!(rows[i..i + 2], [x, -x]);
                }
            }
        }
        let b = Array::from_f32(&stream, &[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.])?;
        assert_eq!(
            swap_halves(&b)?.to_f32_vec()?,
            [5., 6., 7., 8., 1., 2., 3., 4.]
        );
        Ok(())
    }

    #[test]
    fn stacking_rounds_once_even_for_sub_ulp_changes() -> Result<()> {
        let stream = Stream::cpu()?;
        let pair = || -> Result<Update> {
            Ok(Update {
                a: Array::from_f32(&stream, &[1, 1], &[1.])?,
                b: Array::from_f32(&stream, &[1, 1], &[1.])?,
                scale: 3. / 1024.,
            })
        };
        let mut adapter = Lora::default();
        let base = Array::from_f32(&stream, &[1, 1], &[1.])?.cast(MlxDType::BF16)?;
        adapter
            .turbo
            .insert("both".into(), TurboProjection::Linear(pair()?));
        assert!(adapter.is_turbo());
        assert_eq!(adapter.merge("both", base.clone())?.to_f32_vec()?, [1.]);
        adapter.style.insert("both".into(), pair()?);
        assert_eq!(
            adapter.merge("both", base.clone())?.to_f32_vec()?,
            [1. + 1. / 128.]
        );
        adapter.style.get_mut("both").unwrap().scale = 0.;
        assert_eq!(adapter.merge("both", base)?.to_f32_vec()?, [1.]);
        Ok(())
    }

    #[test]
    fn turbo_requires_a_full_matching_checkpoint() -> Result<()> {
        let wrong = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(matches!(
            load_turbo(&Stream::cpu()?, &wrong),
            Err(Error::Contract(_))
        ));
        assert!(Lora::parse_turbo(Tensors::new()).is_err());
        let stream = Stream::cpu()?;
        let mut factors = Tensors::new();
        for (side, shape) in [('A', [TURBO_RANK, HIDDEN]), ('B', [INNER, TURBO_RANK])] {
            factors.insert(
                format!("transformer_blocks.0.attn.to_q.lora_{side}.default.weight"),
                Array::zeros(&stream, &shape, MlxDType::BF16)?,
            );
        }
        assert!(
            matches!(Lora::parse_turbo(factors.clone()), Err(Error::Other(e)) if e.contains("attn.to_k"))
        );
        factors.insert(
            "transformer_blocks.0.attn.to_q.lora_A.default.weight".into(),
            Array::zeros(&stream, &[32, HIDDEN], MlxDType::BF16)?,
        );
        assert!(
            matches!(Lora::parse_turbo(factors), Err(Error::Other(e)) if e.contains("rank-128"))
        );
        Ok(())
    }
}
