use super::anchor::AnchorEncoder;
use super::audio::AudioDecoder;
use super::denoise::JointDenoiser;
use super::language::{LanguageEncoder, VisionFeatures};
use super::lora::Lora;
use super::refiner::TokenRefiner;
use super::schedule::{DenoisingSchedule, JointLayout};
use super::video::VideoDecoder;
use super::vision::VisionEncoder;
use super::weights::DitWeights;
use crate::{
    FrameConditionedVideo, GeneratedVideo, LoadOptions, LoadedModel, ModelPrecision, VideoRequest,
    VideoRuntime,
};
use apxinf_core::{Backend, Device, Error, Result};
use apxinf_mlx::{Array, MlxBackend, Stream};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn partition(path: &Path) -> PathBuf {
    let nested = path.join("FL2VA");
    if nested.is_dir() {
        nested
    } else {
        path.to_path_buf()
    }
}

pub(crate) fn is_package(path: &Path) -> bool {
    let index = partition(path).join("model_index.json");
    let Ok(contents) = std::fs::read(index) else {
        return false;
    };
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(&contents) else {
        return false;
    };
    config["_class_name"] == "MiniMaxH3Pipeline" && config["_minimax_h3"]["partition"] == "fl2va"
}

fn style_adapter(options: &LoadOptions) -> Result<Option<(&'static str, &Path, f32)>> {
    if options
        .assets
        .keys()
        .any(|key| !matches!(key.as_str(), "lora" | "lora_native" | "turbo_lora"))
    {
        return Err(Error::Contract("unknown MiniMax-H3 Metal asset"));
    }
    let style = match (
        options.assets.get("lora"),
        options.assets.get("lora_native"),
    ) {
        (Some(_), Some(_)) => return Err(Error::Contract("select only one style LoRA layout")),
        (Some(p), None) => Some(("lora", p.as_path())),
        (None, Some(p)) => Some(("lora_native", p.as_path())),
        (None, None) => None,
    };
    let strength = match options.model_variant.as_deref() {
        None | Some("auto") => 1.,
        Some(variant) => {
            if style.is_none() {
                return Err(Error::Contract("LoRA scale requires a style LoRA asset"));
            }
            variant
                .strip_prefix("lora:")
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|s| s.is_finite())
                .ok_or(Error::Contract(
                    "expected auto or lora:<finite scale> for MiniMax-H3 Metal",
                ))?
        }
    };
    Ok(style.map(|(slot, path)| (slot, path, strength)))
}

pub(crate) fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if device != Device::Metal(0) {
        return Err(Error::UnsupportedDevice(device));
    }
    if !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) || options.text_weight_dtype.is_some()
        || options.config.is_some()
        || options.synthetic.is_some()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.autotune
        || options.uniform_fp8_scale.is_some()
    {
        return Err(Error::Contract(
            "MiniMax-H3 Metal requires the FL2VA checkpoint and default precision policy",
        ));
    }
    let style = style_adapter(options)?;
    let turbo = options.assets.get("turbo_lora").map(PathBuf::as_path);
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("MiniMax-H3 Metal requires native MLX"))?;
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    let stream = native.stream().clone();
    let caps = stream
        .metal_caps()
        .ok_or(Error::UnsupportedDevice(device))?;
    if caps.architecture != "applegpu_g17d" || caps.device_name != "Apple M5 Ultra" {
        return Err(Error::Contract(
            "MiniMax-H3 Metal currently supports Apple M5 Ultra only",
        ));
    }
    let root = partition(path);
    if !is_package(&root) {
        return Err(Error::Contract(
            "expected MiniMax-H3 FL2VA model_index.json",
        ));
    }
    for relative in [
        "video_vae/config.json",
        "video_vae/source/model.safetensors",
        "audio_vae/config.json",
        "audio_vae/model.safetensors",
    ] {
        if !root.join(relative).is_file() {
            return Err(Error::Other(format!("missing MiniMax-H3 {relative}")));
        }
    }
    let mut lora = Lora::default();
    if let Some((slot, path, strength)) = style {
        lora.replace(&stream, slot, Some((path, strength)))?;
    }
    if let Some(path) = turbo {
        lora.replace(&stream, "turbo_lora", Some((path, 1.)))?;
    }
    let language = LanguageEncoder::load(&stream, &root)?;
    let transformer = DitWeights::open(
        &stream,
        &root,
        lora,
        options.weight_layout_budget_bytes.unwrap_or(0),
    )?;
    Ok(LoadedModel::Video(Box::new(Runtime {
        root,
        stream,
        language,
        transformer,
    })))
}

struct Runtime {
    root: PathBuf,
    stream: Stream,
    language: LanguageEncoder,
    transformer: DitWeights,
}

impl Runtime {
    fn condition(
        &self,
        frames: Option<&FrameConditionedVideo<'_>>,
    ) -> Result<(Vec<Array>, Vec<VisionFeatures>)> {
        let Some(request) = frames else {
            return Ok((Vec::new(), Vec::new()));
        };
        let anchors = {
            let mut encoder = AnchorEncoder::load(&self.stream, &self.root)?;
            encoder.prepare()?;
            let anchors = encoder.encode(request)?;
            self.stream.eval(&anchors)?;
            anchors
        };
        let images = VisionEncoder::load(&self.stream, &self.root)?.encode(request)?;
        Ok((anchors, images))
    }

    fn run(
        &mut self,
        request: &VideoRequest<'_>,
        frames: Option<&FrameConditionedVideo<'_>>,
    ) -> Result<GeneratedVideo> {
        if request.prompt.is_empty() || request.prompt.contains('\0') {
            return Err(Error::Contract(
                "MiniMax-H3 requires a nonempty prompt without NUL bytes",
            ));
        }
        let count = frames.map_or(0, |input| 1 + usize::from(input.last_rgb().is_some()));
        let profile = JointLayout::new(request, 1, count)?;
        let schedule = DenoisingSchedule::new(
            request.steps,
            count != 0,
            self.transformer.lora().is_turbo(),
        )?;
        if [request.width, request.height]
            .iter()
            .any(|extent| !(256..=1920).contains(extent))
            || (profile.frames == 5 && (request.width > 256 || request.height > 256))
        {
            return Err(Error::Contract("MiniMax-H3 Metal expects 256..1920 canvas axes and a 256-square canvas for five frames"));
        }
        let latents = {
            let (anchors, images) = self.condition(frames)?;
            let features = self.language.encode(request.prompt, &images)?;
            drop(images);
            let refined = TokenRefiner::load(&self.stream, &self.root, self.transformer.lora())?
                .refine(&features.hidden)?;
            refined.eval()?;
            JointDenoiser::prepare(
                &self.stream,
                &mut self.transformer,
                request,
                &schedule,
                &refined,
                &features.tags,
                &anchors,
            )?
            .finish()?
        };
        let audio = AudioDecoder::load(&self.stream, &self.root)?
            .decode(&latents.audio)?
            .to_f32_vec()?;
        let rgb = VideoDecoder::load(&self.stream, &self.root)?.decode(&latents.video)?;
        if audio.len() != profile.audio_time * 800 * 2
            || rgb.len() != profile.frames * request.width * request.height * 3
        {
            return Err(Error::Contract("MiniMax-H3 decoder output length mismatch"));
        }
        Ok(GeneratedVideo {
            width: request.width,
            height: request.height,
            frames: profile.frames,
            frame_rate: 24,
            rgb,
            audio_sample_rate: 32000,
            audio_channels: 2,
            audio,
        })
    }
}

impl VideoRuntime for Runtime {
    fn set_lora(&mut self, slot: &str, file: Option<(&Path, f32)>) -> Result<()> {
        self.transformer.set_lora(slot, file)
    }

    fn generate(&mut self, request: &VideoRequest<'_>) -> Result<GeneratedVideo> {
        self.run(request, None)
    }
    fn generate_conditioned(
        &mut self,
        request: &FrameConditionedVideo<'_>,
    ) -> Result<GeneratedVideo> {
        self.run(request.request(), Some(request))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_requires_an_explicit_asset_and_finite_scale() {
        let mut options = LoadOptions::default();
        assert_eq!(style_adapter(&options).unwrap(), None);
        options.model_variant = Some("lora:0.5".into());
        assert!(style_adapter(&options).is_err());
        let path = Path::new("test.safetensors");
        options.assets.insert("lora".into(), path.into());
        assert_eq!(style_adapter(&options).unwrap(), Some(("lora", path, 0.5)));
        options.model_variant = None;
        assert_eq!(style_adapter(&options).unwrap(), Some(("lora", path, 1.)));
        for invalid in ["lora:NaN", "lora:inf", "lora:", "other"] {
            options.model_variant = Some(invalid.into());
            assert!(style_adapter(&options).is_err());
        }
        options.model_variant = Some("auto".into());
        options.assets.insert("turbo_lora".into(), path.into());
        assert_eq!(style_adapter(&options).unwrap(), Some(("lora", path, 1.)));
        options.assets.insert("lora_native".into(), path.into());
        assert!(style_adapter(&options).is_err());
        options.assets.remove("lora");
        assert_eq!(
            style_adapter(&options).unwrap(),
            Some(("lora_native", path, 1.))
        );
        options.assets.remove("lora_native");
        assert_eq!(style_adapter(&options).unwrap(), None);
        options.assets.insert("unknown".into(), path.into());
        assert!(style_adapter(&options).is_err());
    }
}
