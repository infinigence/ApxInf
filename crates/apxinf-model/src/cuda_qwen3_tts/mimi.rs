use std::collections::HashMap;

use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::CudaContext;

use super::mimi_conv::MimiConv;
use super::mimi_quantizer::MimiQuantizer;
use super::mimi_transformer::{MimiRotaryGeometry, MimiTransformer};

pub(super) struct MimiEncoder {
    conv: MimiConv,
    transformer: MimiTransformer,
    quantizer: MimiQuantizer,
}

pub(super) struct MimiGeometry {
    rotation: MimiRotaryGeometry,
    score_addend: Tensor,
}

impl MimiGeometry {
    pub(super) fn new(ctx: &CudaContext, samples: usize) -> Result<Self> {
        let frames = samples.div_ceil(1920);
        if frames == 0 || frames >= super::config::KV_CAPACITY {
            return Err(Error::Other(
                "reference waveform is outside the Mimi profile".into(),
            ));
        }
        Ok(Self {
            rotation: MimiRotaryGeometry::new(ctx, samples.div_ceil(960))?,
            score_addend: MimiQuantizer::score_addend(ctx, frames)?,
        })
    }
}

impl MimiEncoder {
    pub(super) fn load(ctx: &CudaContext, raw: &HashMap<String, Tensor>) -> Result<Self> {
        Ok(Self {
            conv: MimiConv::load(ctx, raw)?,
            transformer: MimiTransformer::load(ctx, raw)?,
            quantizer: MimiQuantizer::load(ctx, raw)?,
        })
    }

    pub(super) fn encode(&self, ctx: &CudaContext, waveform: &Tensor) -> Result<Tensor> {
        let &[samples] = waveform.shape().dims() else {
            return Err(Error::Other("Mimi input must be a mono waveform".into()));
        };
        let geometry = MimiGeometry::new(ctx, samples)?;
        self.encode_with_geometry(ctx, waveform, &geometry)
    }

    pub(super) fn encode_with_geometry(
        &self,
        ctx: &CudaContext,
        waveform: &Tensor,
        geometry: &MimiGeometry,
    ) -> Result<Tensor> {
        let latent = self.conv.encode(ctx, waveform)?;
        let contextual = self.transformer.run(ctx, latent, &geometry.rotation)?;
        let hidden = self.conv.downsample(ctx, &contextual)?;
        if hidden.shape().dims() != [geometry.score_addend.shape().dims()[0], 512] {
            return Err(Error::Other("unexpected Mimi frame geometry".into()));
        }
        self.quantizer.encode(ctx, &hidden, &geometry.score_addend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_cuda_new::transfers;
    use std::{path::Path, sync::Arc};

    #[test]
    #[ignore = "requires CUDA and official Mimi stage tensors"]
    fn mimi_stage_diagnostics() -> Result<()> {
        let env = |key| std::env::var(key).map_err(|e| Error::Other(format!("{key}: {e}")));
        let checkpoint = env("APXINF_QWEN3TTS_CHECKPOINT")?;
        let fixture = env("APXINF_QWEN3TTS_MIMI_STAGE_FIXTURE")?;
        let (raw, _) = apxinf_loader::safetensors::load_native_path(Path::new(&fixture))
            .map_err(|e| Error::Other(format!("read Mimi stages: {e}")))?;
        let ctx = Arc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
        let (_, encoder) = super::super::code2wav::Code2WavDecoder::load_with_encoder(
            Path::new(&checkpoint),
            ctx.clone(),
        )?;
        let waveform = &raw["encoder_waveform"];
        let geometry = MimiGeometry::new(&ctx, waveform.shape().dims()[0])?;
        let samples: Vec<_> = waveform.as_bf16()?.iter().map(|x| x.to_f32()).collect();
        let waveform =
            transfers::to_cuda_on(&ctx, &Tensor::from_f32(vec![samples.len()], &samples)?)?;
        let report = |name: &str, actual: &Tensor| -> Result<()> {
            ctx.synchronize().map_err(Error::Cuda)?;
            let actual = transfers::to_cpu(actual)?;
            let key = name.split('@').next().unwrap_or(name);
            let expected = raw
                .get(key)
                .ok_or_else(|| Error::Other(format!("missing Mimi stage {key}")))?;
            assert_eq!(actual.shape(), expected.shape(), "{name}");
            let mut different = 0usize;
            let mut noise = 0.0;
            let mut signal = 0.0;
            let mut maximum = 0.0f64;
            for (&a, &b) in actual.as_bf16()?.iter().zip(expected.as_bf16()?) {
                let delta = f64::from(a.to_f32()) - f64::from(b.to_f32());
                different += usize::from(a.to_bits() != b.to_bits());
                noise += delta * delta;
                signal += f64::from(b.to_f32()).powi(2);
                maximum = maximum.max(delta.abs());
            }
            println!(
                "stage={name} different={different} noise={noise} signal={signal} max_abs={maximum}"
            );
            Ok(())
        };
        let conv = encoder.conv.encode(&ctx, &waveform)?;
        report("conv", &conv)?;
        if raw.contains_key("conv.stem.input") {
            encoder.conv.diagnose_encoder_convs(&ctx, &raw, report)?;
        }
        let official_conv = transfers::to_cuda_on(&ctx, &raw["conv"])?;
        let contextual = encoder
            .transformer
            .run(&ctx, official_conv, &geometry.rotation)?;
        report("transformer", &contextual)?;
        encoder
            .transformer
            .diagnose_layer0(&ctx, &geometry.rotation, &raw, report)?;
        let official_context = transfers::to_cuda_on(&ctx, &raw["transformer"])?;
        let hidden = encoder.conv.downsample(&ctx, &official_context)?;
        report("downsample", &hidden)?;
        let official_hidden = transfers::to_cuda_on(&ctx, &raw["downsample"])?;
        let codes = encoder
            .quantizer
            .encode(&ctx, &official_hidden, &geometry.score_addend)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let codes = transfers::to_cpu(&codes)?;
        assert_eq!(codes.shape(), raw["reference_codes"].shape());
        let actual = codes.as_i32()?;
        let expected = raw["reference_codes"].as_i32()?;
        let counts: Vec<_> = (0..16)
            .map(|g| {
                actual
                    .iter()
                    .zip(expected)
                    .skip(g)
                    .step_by(16)
                    .filter(|(a, b)| a != b)
                    .count()
            })
            .collect();
        println!("stage=quantizer mismatches_by_group={counts:?}");
        Ok(())
    }
}
