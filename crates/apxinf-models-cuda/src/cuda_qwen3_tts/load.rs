use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

use super::base::{BaseModel, BaseRequest, PreparedGeneration, SAMPLE_RATE};
use super::config::KV_CAPACITY;
use apxinf_model_api::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_model_api::tts_trait::{
    GeneratedAudio, PreparedTts, TtsContract, TtsExtension, TtsRequest, TtsRequestSpec, TtsTrait,
};

struct BaseRuntime(Rc<BaseModel>);

struct BasePlan {
    generation: PreparedGeneration,
    model: Rc<BaseModel>,
}

impl PreparedTts<TtsRequestSpec> for BasePlan {
    fn spec(&self) -> &TtsRequestSpec {
        &self.generation.spec
    }

    fn run(&self, request: &TtsRequest<'_>) -> Result<GeneratedAudio> {
        self.generation.run(&self.model, base_request(request)?)
    }
}

pub(crate) fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if options.model_variant.is_some() {
        return Err(Error::Other(
            "model qwen3_tts does not yet support model_variant".into(),
        ));
    }
    options.reject_family_overrides("qwen3_tts")?;
    if !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) {
        return Err(Error::Other(
            "Qwen3-TTS Base requires auto or BF16 precision".into(),
        ));
    }
    let Device::Cuda(device_id) = device else {
        return Err(Error::UnsupportedDevice(device));
    };
    let recipe = apxinf_model_api::auto::cuda_recipe_options(options)?;
    let model = BaseModel::load_with_recipe_options(
        path,
        device_id,
        recipe.online_tune,
        recipe.cache_dir,
    )?;
    Ok(LoadedModel::Tts(Box::new(BaseRuntime(Rc::new(model)))))
}

impl TtsTrait for BaseRuntime {
    fn contract(&self) -> Result<TtsContract> {
        Ok(TtsContract {
            sample_rate: SAMPLE_RATE,
            mel_frames_per_second: 0,
            semantic_frames_per_second: 0,
        })
    }

    fn synthesize(&mut self, request: &TtsRequest<'_>) -> Result<GeneratedAudio> {
        self.0.generate(base_request(request)?)
    }

    fn prepare_request(
        &self,
        request: &TtsRequest<'_>,
        workspace_bytes: usize,
    ) -> Result<Box<dyn PreparedTts<TtsRequestSpec>>> {
        let generation = self
            .0
            .capture_generation(&base_request(request)?, workspace_bytes)?;
        Ok(Box::new(BasePlan {
            generation,
            model: Rc::clone(&self.0),
        }))
    }
}

fn base_request<'a>(request: &TtsRequest<'a>) -> Result<BaseRequest<'a>> {
    let TtsExtension::Qwen3TtsBase(inputs) = request.extension else {
        return Err(Error::Other(
            "Qwen3-TTS Base requires reference text and 24 kHz reference audio".into(),
        ));
    };
    let sampling = request.sampling;
    if sampling.voice.is_some()
        || sampling.instruction.is_some_and(|value| !value.is_empty())
        || sampling.top_k.is_some_and(|value| value != 1)
        || sampling.top_p.is_some_and(|value| value != 1.0)
        || sampling.temperature.is_some_and(|value| value != 1.0)
    {
        return Err(Error::Other(
            "Qwen3-TTS Base supports greedy sampling without voice or instruction overrides".into(),
        ));
    }
    if request.text.trim().is_empty() || inputs.reference_text.trim().is_empty() {
        return Err(Error::Other(
            "Qwen3-TTS Base requires non-empty target and reference text".into(),
        ));
    }
    let frame_budget = frame_budget_from_seconds(sampling.max_seconds.unwrap_or(30.0))?;
    Ok(BaseRequest {
        text: request.text,
        reference_text: inputs.reference_text,
        reference_audio: inputs.reference_audio_24k,
        language: sampling.language.unwrap_or("auto"),
        frame_budget,
        repetition_penalty: sampling.repetition_penalty.unwrap_or(1.05),
    })
}

fn frame_budget_from_seconds(seconds: f32) -> Result<usize> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(Error::Other(
            "Qwen3-TTS Base length limit is outside its codec frame profile".into(),
        ));
    }
    let scaled = f64::from(seconds) * 12.5;
    let ceil = scaled.ceil();
    // Exact 80 ms frame multiples (e.g. 0.08_f32, 0.16_f32, 0.24_f32, 81.92_f32) round
    // slightly below the integer boundary in binary32; restore only when `seconds` is the
    // exact binary32 representation of `ceil / 12.5`.
    let frames = if ceil.is_finite() && ((ceil / 12.5) as f32) == seconds {
        ceil
    } else {
        scaled.floor()
    };
    if !frames.is_finite() || frames < 1.0 || frames > KV_CAPACITY as f64 {
        return Err(Error::Other(
            "Qwen3-TTS Base length limit is outside its codec frame profile".into(),
        ));
    }
    Ok(frames as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_model_api::tts_trait::Qwen3TtsBaseInputs;

    #[test]
    fn base_request_defaults_to_greedy_and_rejects_non_greedy_top_k() {
        let mut request = TtsRequest {
            text: "目标文本",
            extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
                reference_text: "参考文本",
                reference_audio_24k: &[0.0; 1280],
            }),
            ..Default::default()
        };
        let default = base_request(&request).unwrap();
        assert_eq!(default.frame_budget, 375);
        assert_eq!(default.repetition_penalty, 1.05);
        request.sampling.top_k = Some(1);
        assert!(base_request(&request).is_ok());
        request.sampling.top_k = Some(2);
        assert!(base_request(&request).is_err());
    }

    #[test]
    fn frame_budget_handles_exact_frame_boundaries_without_undercounting() {
        assert_eq!(frame_budget_from_seconds(0.08).unwrap(), 1);
        assert_eq!(frame_budget_from_seconds(0.16).unwrap(), 2);
        assert_eq!(frame_budget_from_seconds(0.24).unwrap(), 3);
        assert_eq!(frame_budget_from_seconds(0.48).unwrap(), 6);
        assert_eq!(frame_budget_from_seconds(30.0).unwrap(), 375);
        assert_eq!(frame_budget_from_seconds(81.92).unwrap(), KV_CAPACITY);

        for frames in 1..=KV_CAPACITY {
            let exact = (frames as f64 / 12.5) as f32;
            assert_eq!(
                frame_budget_from_seconds(exact).unwrap(),
                frames,
                "frames={frames} exact={exact}"
            );
        }

        // Sub-boundary values stay below the next frame, including 1 ULP below.
        assert!(frame_budget_from_seconds(0.079).is_err());
        assert!(frame_budget_from_seconds(0.079_999_9).is_err());
        assert!(frame_budget_from_seconds(f32::from_bits(0.08_f32.to_bits() - 1)).is_err());
        assert_eq!(frame_budget_from_seconds(0.159).unwrap(), 1);
        assert_eq!(frame_budget_from_seconds(0.159_999_9).unwrap(), 1);
        assert_eq!(
            frame_budget_from_seconds(f32::from_bits(0.16_f32.to_bits() - 1)).unwrap(),
            1
        );
        assert_eq!(frame_budget_from_seconds(0.239).unwrap(), 2);
        assert_eq!(
            frame_budget_from_seconds(f32::from_bits(0.24_f32.to_bits() - 1)).unwrap(),
            2
        );

        // Slightly above exact boundaries preserve floor behavior.
        assert_eq!(frame_budget_from_seconds(0.0801).unwrap(), 1);
        assert_eq!(frame_budget_from_seconds(0.1601).unwrap(), 2);
        assert_eq!(frame_budget_from_seconds(0.2401).unwrap(), 3);
        assert_eq!(frame_budget_from_seconds(81.93).unwrap(), KV_CAPACITY);

        // Non-finite, non-positive, and over-capacity values are rejected.
        for invalid in [0.0, -0.08, 82.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                frame_budget_from_seconds(invalid).is_err(),
                "expected Err for max_seconds={invalid}"
            );
        }
    }
}
