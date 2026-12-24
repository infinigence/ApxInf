use std::cell::RefCell;
use std::path::PathBuf;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use apxinf_core::Device;
use apxinf_model::asr_trait::{AsrRequest, AsrSpec, AsrStopReason, PreparedAsr};
use apxinf_model::{AutoModel, LoadOptions, LoadedModel};

use crate::{parse_device, runtime_err};

/// ASR model runner (qwen3-asr, etc.). Loads via `AutoModel` and exposes
/// `transcribe(waveform, language, task, max_new_tokens)` returning generated
/// token ids plus stop metadata, plus optional fixed-profile preparation via
/// `prepare` / `clear_prepared`. There is no `prompt_token_ids` parameter:
/// families that build their prompt internally receive an empty slice.
/// Tokenizer loading and text decoding stay in the policy layer.
#[pyclass(unsendable)]
pub struct AsrRunner {
    model: LoadedModel,
    prepared: RefCell<Option<Box<dyn PreparedAsr>>>,
    device: Device,
    model_path: PathBuf,
}

#[pymethods]
impl AsrRunner {
    /// Load an ASR model checkpoint (the family's converted `-apxinf`
    /// directory).
    ///
    /// * `model_path` — checkpoint directory (config.json + safetensors).
    /// * `device` — `cuda:N` (default `cuda:0`); the native ASR family is
    ///   CUDA-only.
    /// * `autotune` — tune missing GEMM recipes from the first request.
    /// * `tuning_dir` — directory to persist tuning recipes.
    #[staticmethod]
    #[pyo3(signature = (model_path, device="cuda:0", autotune=false, tuning_dir=None))]
    fn load(
        model_path: PathBuf,
        device: &str,
        autotune: bool,
        tuning_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let device = parse_device(device)?;
        let options = LoadOptions {
            autotune,
            tuning_path: tuning_dir,
            ..LoadOptions::default()
        };
        let model = AutoModel::load_model(device, &model_path, &options).map_err(runtime_err)?;
        model.asr().map_err(|_| {
            PyValueError::new_err(format!(
                "apxinf_py.AsrRunner.load: {:?} is not an ASR model",
                model_path
            ))
        })?;
        Ok(Self {
            model,
            prepared: RefCell::new(None),
            device,
            model_path,
        })
    }

    /// Capture fixed-shape CUDA graphs for `AsrSpec(audio_samples, prompt_tokens, max_new_tokens)`.
    ///
    /// * `audio_samples` — exact waveform sample count that every `transcribe`
    ///   call must supply while this prepared plan is active.
    /// * `prompt_tokens` — exact prompt length for that audio length. For
    ///   Qwen3-ASR the prompt is built internally from the audio length, so
    ///   this must match the runtime's computed prompt length.
    /// * `max_new_tokens` — upper bound on generated tokens; generation may
    ///   stop earlier on EOS.
    ///
    /// The prepared plan replaces any previously prepared plan. A prepared
    /// `transcribe` with a different waveform length (or a `max_new_tokens`
    /// above this bound) is rejected; call `prepare` again or
    /// `clear_prepared()` to change the audio length.
    #[pyo3(signature = (audio_samples, prompt_tokens, max_new_tokens=512))]
    fn prepare(
        &self,
        audio_samples: usize,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> PyResult<()> {
        let spec = AsrSpec {
            audio_samples,
            prompt_tokens,
            max_new_tokens,
        };
        let prepared = self
            .model
            .asr()
            .map_err(runtime_err)?
            .prepare(&spec)
            .map_err(runtime_err)?;
        self.prepared.replace(Some(prepared));
        Ok(())
    }

    /// Drop any active prepared ASR plan and revert `transcribe` to the direct
    /// (non-prepared) path (variable audio lengths are again accepted, at the
    /// cost of preparing the stage session). Also used to change audio length
    /// after `prepare` without immediately preparing another plan.
    fn clear_prepared(&self) {
        self.prepared.replace(None);
    }

    #[getter]
    fn is_prepared(&self) -> bool {
        self.prepared.borrow().is_some()
    }

    /// Run one transcription request.
    ///
    /// * `waveform` — 1-D float32 numpy array, mono, already at the
    ///   contract's sample rate (16 kHz). Direct (non-prepared) calls accept
    ///   non-empty inputs up to the contract window (shorter inputs are padded;
    ///   longer or empty inputs are rejected). With an active `prepare`, the
    ///   sample count must equal the prepared `audio_samples` exactly; a
    ///   different length requires re-preparing or `clear_prepared()`.
    /// * `language` — explicit language code (e.g. `"Chinese"`); required by
    ///   families without detection.
    /// * `task` — `"transcribe"` (default).
    /// * `max_new_tokens` — upper bound on generated tokens (default 512, the
    ///   converted checkpoint's generation_config bound; clamped to the KV
    ///   decode room). Generation may stop earlier on EOS or the decoder
    ///   position limit; with an active `prepare`, values above the prepared
    ///   bound are rejected.
    ///
    /// There is no `prompt_token_ids` parameter: the binding passes an empty
    /// slice and families such as Qwen3-ASR build their prompt internally.
    ///
    /// Returns a dict with:
    /// * `token_ids` — list[int] of generated ids (prefix excluded, EOS
    ///   included when produced).
    /// * `stopped_reason` — `"eos"`, `"max_tokens"`, or `"position_cap"`.
    /// * `valid_tokens` — number of generated tokens.
    #[pyo3(signature = (waveform, language, task="transcribe", max_new_tokens=512))]
    fn transcribe(
        &self,
        py: Python<'_>,
        waveform: PyReadonlyArray1<'_, f32>,
        language: &str,
        task: &str,
        max_new_tokens: usize,
    ) -> PyResult<PyObject> {
        let wave = waveform.as_slice().map_err(|_| {
            PyValueError::new_err(
                "apxinf_py.AsrRunner.transcribe: waveform must be a 1-D float32 contiguous array",
            )
        })?;
        let request = AsrRequest {
            waveform: wave,
            language: Some(language),
            task: Some(task),
            prompt_token_ids: &[],
            max_new_tokens,
        };
        let output = if let Some(prepared) = self.prepared.borrow().as_ref() {
            prepared.run(&request)
        } else {
            let asr = self.model.asr().map_err(runtime_err)?;
            asr.transcribe(&request)
        }
        .map_err(runtime_err)?;
        let reason = match output.stopped_reason {
            AsrStopReason::Eos => "eos",
            AsrStopReason::MaxTokens => "max_tokens",
            AsrStopReason::PositionCap => "position_cap",
        };
        let result = PyDict::new_bound(py);
        result.set_item("token_ids", output.token_ids)?;
        result.set_item("stopped_reason", reason)?;
        result.set_item("valid_tokens", output.valid_tokens)?;
        Ok(result.into())
    }

    /// Sample rate the runtime's canonical waveform input uses (16 kHz).
    #[getter]
    fn sample_rate(&self) -> PyResult<u32> {
        Ok(self.model.asr().map_err(runtime_err)?.contract().sample_rate)
    }

    /// Maximum waveform samples accepted by one request (30 s window).
    #[getter]
    fn max_audio_samples(&self) -> PyResult<usize> {
        Ok(self
            .model
            .asr()
            .map_err(runtime_err)?
            .contract()
            .max_audio_samples)
    }

    /// Maximum decoder positions.
    #[getter]
    fn max_decoder_positions(&self) -> PyResult<usize> {
        Ok(self
            .model
            .asr()
            .map_err(runtime_err)?
            .contract()
            .max_decoder_positions)
    }

    /// Language codes accepted by `transcribe`.
    #[getter]
    fn languages(&self) -> PyResult<Vec<String>> {
        Ok(self.model.asr().map_err(runtime_err)?.contract().languages)
    }

    #[getter]
    fn device(&self) -> String {
        self.device.to_string()
    }

    #[getter]
    fn model_path(&self) -> String {
        self.model_path.display().to_string()
    }

    fn __repr__(&self) -> String {
        let languages = self.languages().map(|l| l.len()).unwrap_or(0);
        format!(
            "AsrRunner(device={}, languages={}, path={:?})",
            self.device(),
            languages,
            self.model_path
        )
    }
}
