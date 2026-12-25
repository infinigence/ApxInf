//! PyO3 bindings for the ApxInf VLA runtime.
//!
//! This crate is the **binding layer** of the ApxInf Python frontend. It exposes
//! bare-model inference (no processor) directly to Python, `import`-ready, and
//! removes the subprocess + stdio hop the old serving path relied on.
//!
//! The public inference tier is numpy-in / numpy-out (host):
//!
//! * **L1** [`ActionRunner::infer`] — caller supplies resized RGB `uint8` images;
//!   the selected Rust runtime converts RGB to patches.
//!
//! **L0** diagnostics (pre-computed `patches`, preprocessed grids, checkpoint-free
//! synthetic models) live on [`ActionDiagnostics`] (`_ActionDiagnostics`), and
//! offline FP8 activation probes live on [`Calibrator`] (`_Calibrator`), keeping
//! the production [`ActionRunner`] surface narrow (`load`, `contract`, `prepare`,
//! `infer`).
//!
//! Both return the **normalized-domain** action as a `float32` numpy array of
//! shape `[action_horizon, action_dim]`. Inference accepts optional exact
//! caller-provided noise. When it is omitted, a model-owned counter-based stream
//! generates the initial latent through the selected runtime. The
//! `*_seeded` variants remain available for explicitly keyed replay. No processor
//! lives here.
//!
//! PI0.5 supports CPU inference with its FP32 reference variant and optional
//! OpenBLAS GEMM. CUDA model variants require the `cuda` feature
//! and a CUDA device.
//!

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use apxinf_core::{DType, Device, RngKey, Shape, Tensor};
use apxinf_model::asr_trait::{AsrRequest, AsrSpec, AsrStopReason, PreparedAsr};
use apxinf_model::tts_trait::{
    GptSovitsInputs, PreparedTts, Qwen3TtsBaseInputs, TtsCacheConfig, TtsExtension, TtsRequest,
    TtsRequestSpec, TtsSampling, TtsSpec,
};
use apxinf_model::{
    AutoModel, DecisionInput, DecisionOutput, DecisionSchema, ExecutionPolicy, ImageLayout,
    InferenceSpec, LoadOptions, LoadedModel, ModelPrecision, Observation, Pi05Config,
    PreparedInference, SchemaDecisionAnswer, SyntheticWeights, VisionObservation, VlaContract,
    VlaMetadata, VlaRequest,
};
use apxinf_tokenizer::{SentencePieceTokenizer as NativeSentencePiece, Tokenizer as NativeHf};

/// Hugging Face `tokenizer.json` runtime backed by the Rust `tokenizers` crate.
#[pyclass(name = "HfTokenizer", unsendable)]
pub struct HfTokenizer {
    inner: NativeHf,
}

#[pymethods]
impl HfTokenizer {
    #[staticmethod]
    fn from_file(path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: NativeHf::from_file(path).map_err(runtime_err)?,
        })
    }

    fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        self.inner.encode(text).map_err(runtime_err)
    }

    #[pyo3(name = "encode_with_special_tokens", signature = (text, add_special_tokens))]
    fn encode_with_special_tokens(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> PyResult<Vec<u32>> {
        self.inner
            .encode_with_special_tokens(text, add_special_tokens)
            .map_err(runtime_err)
    }

    fn decode(&self, token_ids: Vec<u32>) -> PyResult<String> {
        self.inner.decode(&token_ids).map_err(runtime_err)
    }

    fn add_tokens(&mut self, tokens: Vec<String>) -> usize {
        self.inner.add_tokens(&tokens)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
}

/// Native SentencePiece `.model` runtime used by PI0.5 processors.
#[pyclass(name = "SentencePieceTokenizer", unsendable)]
pub struct PySentencePieceTokenizer {
    inner: NativeSentencePiece,
}

#[pymethods]
impl PySentencePieceTokenizer {
    #[staticmethod]
    fn from_file(path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: NativeSentencePiece::from_file(path).map_err(runtime_err)?,
        })
    }

    #[pyo3(signature = (text, add_bos=false))]
    fn encode(&self, text: &str, add_bos: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_bos).map_err(runtime_err)
    }
}

/// Map any Rust error into a Python `RuntimeError`.
fn runtime_err<E: std::fmt::Display>(error: E) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn parse_device(spec: &str) -> PyResult<Device> {
    let (kind, index) = match spec.split_once(':') {
        Some((kind, index)) => {
            let index = index.parse::<usize>().map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.load: invalid device index in `{spec}` (expected e.g. `cuda:0` or `metal:0`)"
                ))
            })?;
            (kind, index)
        }
        None => (spec, 0),
    };
    match kind {
        "cuda" => Ok(Device::Cuda(index)),
        "hip" => Ok(Device::Hip(index)),
        "dcu" => Ok(Device::Dcu(index)),
        "maca" => Ok(Device::Maca(index)),
        "metal" | "mlx" => Ok(Device::Metal(index)),
        "cpu" => Ok(Device::Cpu),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.load: unknown device `{other}` (expected cuda|hip|dcu|maca|metal|mlx|cpu)"
        ))),
    }
}

fn parse_precision(spec: &str) -> PyResult<ModelPrecision> {
    match spec {
        "auto" => Ok(ModelPrecision::Auto),
        "fp8" => Ok(ModelPrecision::Fp8),
        "bf16" => Ok(ModelPrecision::Bf16),
        "int8" | "w8a8" => Ok(ModelPrecision::W8A8),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.load: unknown precision `{other}` (expected auto|fp8|bf16|int8)"
        ))),
    }
}

fn parse_execution_policy(spec: &str) -> PyResult<ExecutionPolicy> {
    match spec {
        "eager" => Ok(ExecutionPolicy::Eager),
        "prefer-graph" => Ok(ExecutionPolicy::PreferGraph),
        "require-graph" => Ok(ExecutionPolicy::RequireGraph),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.load: unknown execution `{other}` (expected eager|prefer-graph|require-graph)"
        ))),
    }
}

fn parse_layout(spec: &str) -> PyResult<ImageLayout> {
    match spec {
        "nhwc" => Ok(ImageLayout::Nhwc),
        "nchw" => Ok(ImageLayout::Nchw),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.infer_rgb: layout must be nhwc|nchw, got `{other}`"
        ))),
    }
}

/// Keep legacy processor bridges' optional leading batch dimension, while
/// requiring joint latents to match the runtime's complete declared geometry.
fn supplied_latent_tensor(
    noise: PyReadonlyArrayDyn<'_, f32>,
    expected: &[usize],
    allow_legacy_batch: bool,
) -> PyResult<Tensor> {
    let shape = noise.shape();
    let legacy_batch = allow_legacy_batch
        && expected.len() == 2
        && shape.len() == 3
        && shape[0] == 1
        && &shape[1..] == expected;
    if shape != expected && !legacy_batch {
        return Err(PyValueError::new_err(format!(
            "apxinf_py.infer: noise expected shape {expected:?}, got {shape:?}"
        )));
    }
    if !noise.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "apxinf_py.infer: noise must be C-contiguous float32",
        ));
    }
    let data = noise.as_slice().map_err(|_| {
        PyValueError::new_err("apxinf_py.infer: noise must be C-contiguous float32")
    })?;
    if data.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("apxinf_py.infer: noise must be finite"));
    }
    Tensor::from_f32(Shape::new(shape.to_vec()), data).map_err(runtime_err)
}

/// Resolve the pi05 config the same way the loader does, so shape-contract
/// queries and input validation match the runtime `AutoModel` builds.
/// `LoadedModel` does not carry the config, so we read `config.json` (falling
/// back to `Pi05Config::default()` when absent), matching the runtime loader.
fn load_config(checkpoint: &Path) -> PyResult<Pi05Config> {
    let root = if checkpoint.is_dir() {
        checkpoint
    } else {
        checkpoint.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = root.join("config.json");
    if config_path.is_file() {
        Pi05Config::from_json_file(&config_path).map_err(runtime_err)
    } else {
        Ok(Pi05Config::default())
    }
}

struct ActionRunnerInner {
    model: LoadedModel,
    contract: VlaContract,
    /// `Some` for autoregressive token VLAs (π0-FAST); `None` for continuous ones.
    action_tokens: Option<[usize; 2]>,
    device: Device,
    sampling_seed: Cell<u64>,
    sampling_draw: Cell<u64>,
    prepared: RefCell<Option<Box<dyn PreparedInference>>>,
}

/// Immutable capability and geometry snapshot returned by [`ActionRunner::contract`].
#[pyclass(name = "ActionContract")]
pub struct ActionContract {
    device: String,
    model_variant: Option<String>,
    execution_mode: String,
    action_dim: usize,
    action_horizon: usize,
    initial_latent_shape: Vec<usize>,
    num_views: usize,
    image_size: usize,
    patch_size: usize,
    patches_per_view: usize,
    max_token_len: usize,
    accepts_rgb_u8: bool,
    action_token_shape: Option<Vec<usize>>,
}

#[pymethods]
impl ActionContract {
    #[getter]
    fn device(&self) -> &str {
        &self.device
    }

    #[getter]
    fn model_variant(&self) -> Option<&str> {
        self.model_variant.as_deref()
    }

    #[getter]
    fn execution_mode(&self) -> &str {
        &self.execution_mode
    }

    #[getter]
    fn action_dim(&self) -> usize {
        self.action_dim
    }

    #[getter]
    fn action_horizon(&self) -> usize {
        self.action_horizon
    }

    #[getter]
    fn initial_latent_shape(&self) -> Vec<usize> {
        self.initial_latent_shape.clone()
    }

    #[getter]
    fn num_views(&self) -> usize {
        self.num_views
    }

    #[getter]
    fn image_size(&self) -> usize {
        self.image_size
    }

    #[getter]
    fn patch_size(&self) -> usize {
        self.patch_size
    }

    #[getter]
    fn patches_per_view(&self) -> usize {
        self.patches_per_view
    }

    #[getter]
    fn max_token_len(&self) -> usize {
        self.max_token_len
    }

    #[getter]
    fn accepts_rgb_u8(&self) -> bool {
        self.accepts_rgb_u8
    }

    #[getter]
    fn action_token_shape(&self) -> Option<Vec<usize>> {
        self.action_token_shape.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ActionContract(device={}, variant={:?}, mode={}, action=[{}, {}], views={}, image={}, patch={})",
            self.device,
            self.model_variant,
            self.execution_mode,
            self.action_horizon,
            self.action_dim,
            self.num_views,
            self.image_size,
            self.patch_size,
        )
    }
}

/// Python binding for a loaded VLA/WAM action runner. Holds the runtime and its
/// contract, adapts NumPy inputs/outputs, and exposes a narrow 4-member L1
/// production surface (`load`, `contract`, `prepare`, `infer`).
///
/// The pi05 and MLX runtimes may own thread-bound `Rc`/`RefCell` resources;
/// the handle is `unsendable` and must be used from the thread that created it.
#[pyclass(name = "ActionRunner", unsendable)]
pub struct ActionRunner {
    inner: Rc<ActionRunnerInner>,
}

/// Internal offline calibration probe adapter bound to an [`ActionRunner`].
#[pyclass(name = "_Calibrator", unsendable)]
pub struct Calibrator {
    inner: Rc<ActionRunnerInner>,
}

/// Internal L0/diagnostics and synthetic-benchmark adapter bound to an [`ActionRunner`].
#[pyclass(name = "_ActionDiagnostics", unsendable)]
pub struct ActionDiagnostics {
    inner: Rc<ActionRunnerInner>,
}

/// Request-owned RGB snapshot. This object has no NumPy references and can be
/// transferred to the model observation exactly once.
#[pyclass(name = "_PackedRgbU8")]
struct PackedRgbU8 {
    bytes: Option<Vec<u8>>,
}

impl PackedRgbU8 {
    fn from_slices(parts: &[&[u8]]) -> PyResult<Self> {
        const MAX_RGB_BYTES: usize = 512 * 1024 * 1024;
        if parts.is_empty() || parts.len() > 65_535 {
            return Err(PyValueError::new_err(
                "RGB frame count must be in 1..=65535",
            ));
        }
        let mut total = 0usize;
        for part in parts {
            if part.is_empty() {
                return Err(PyValueError::new_err("RGB frames must not be empty"));
            }
            total = total
                .checked_add(part.len())
                .filter(|&n| n <= MAX_RGB_BYTES)
                .ok_or_else(|| PyValueError::new_err("RGB byte budget exceeded"))?;
        }
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(total)
            .map_err(|_| PyValueError::new_err("RGB byte buffer allocation failed"))?;
        for part in parts {
            packed.extend_from_slice(part);
        }
        Ok(Self {
            bytes: Some(packed),
        })
    }

    fn take_bytes(&mut self) -> PyResult<Vec<u8>> {
        self.bytes
            .take()
            .ok_or_else(|| PyValueError::new_err("packed RGB holder was already consumed"))
    }
}

fn decision_output_to_python<'py>(
    py: Python<'py>,
    answer: &DecisionOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let scores = PyList::empty_bound(py);
    for score in &answer.scores {
        let score_dict = PyDict::new_bound(py);
        score_dict.set_item("code", &score.code)?;
        score_dict.set_item("token_id", score.token_id)?;
        score_dict.set_item("probability", score.probability)?;
        scores.append(score_dict)?;
    }
    let result = PyDict::new_bound(py);
    result.set_item("selected_index", answer.selected_index)?;
    result.set_item("scores", scores)?;
    Ok(result)
}

fn schema_answer_to_python<'py>(
    py: Python<'py>,
    answer: &SchemaDecisionAnswer,
) -> PyResult<Bound<'py, PyDict>> {
    let scores = PyList::empty_bound(py);
    for score in &answer.scores {
        let score_dict = PyDict::new_bound(py);
        score_dict.set_item("code", &score.code)?;
        score_dict.set_item("token_id", py.None())?;
        score_dict.set_item("probability", score.probability)?;
        scores.append(score_dict)?;
    }
    let result = PyDict::new_bound(py);
    result.set_item("question_id", &answer.question_id)?;
    result.set_item("selected_index", answer.selected_index)?;
    result.set_item("scores", scores)?;
    Ok(result)
}
fn qwen3_base_request<'a>(
    text: &'a str,
    reference_text: &'a str,
    reference_audio_24k: &'a PyReadonlyArray1<'_, f32>,
    language: &'a str,
    max_seconds: f32,
    repetition_penalty: f32,
) -> PyResult<TtsRequest<'a>> {
    let reference_audio_24k = reference_audio_24k.as_slice().map_err(|_| {
        PyValueError::new_err("reference_audio_24k must be contiguous float32 [samples]")
    })?;
    Ok(TtsRequest {
        text,
        sampling: TtsSampling {
            language: Some(language),
            top_k: Some(1),
            max_seconds: Some(max_seconds),
            repetition_penalty: Some(repetition_penalty),
            ..Default::default()
        },
        extension: TtsExtension::Qwen3TtsBase(Qwen3TtsBaseInputs {
            reference_text,
            reference_audio_24k,
        }),
        ..Default::default()
    })
}

/// Python binding for a loaded GPT-SoVITS V5 tts runtime: the Python policy
/// owns the text front-end and passes phone/BERT IDs and reference features
/// through the tts contract's typed request extension.
#[pyclass(unsendable)]
pub struct SpeechRunner {
    model: LoadedModel,
    prepared: RefCell<Option<Box<dyn PreparedTts>>>,
    prepared_request: Option<Box<dyn PreparedTts<TtsRequestSpec>>>,
    device: Device,
    model_path: PathBuf,
}

#[pymethods]
impl SpeechRunner {
    /// Load a tts checkpoint through AutoModel.
    #[staticmethod]
    #[pyo3(signature = (
        model_path,
        device="cuda:0",
        precision="auto",
        model_name="gpt_sovits",
        autotune=false,
        tuning_dir=None,
    ))]
    fn from_pretrained(
        model_path: PathBuf,
        device: &str,
        precision: &str,
        model_name: &str,
        autotune: bool,
        tuning_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let device = parse_device(device)?;
        let options = LoadOptions {
            model_name: Some(model_name.to_owned()),
            precision: parse_precision(precision)?,
            autotune,
            tuning_path: tuning_dir,
            ..LoadOptions::default()
        };
        let mut model =
            AutoModel::load_model(device, &model_path, &options).map_err(runtime_err)?;
        model.tts_mut().map_err(|_| {
            PyValueError::new_err(format!(
                "apxinf_py.SpeechRunner.from_pretrained: {:?} is not a tts model",
                model_path
            ))
        })?;
        Ok(Self {
            model,
            prepared: RefCell::new(None),
            prepared_request: None,
            device,
            model_path,
        })
    }

    /// Prepare fixed-shape CFM and vocoder CUDA graphs.
    #[pyo3(signature = (
        phone_count,
        bert_token_count,
        reference_phone_count,
        reference_bert_token_count,
        reference_audio_samples,
        reference_frames,
        reference_spec_frames,
        target_frames,
        sample_steps=4,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        phone_count: usize,
        bert_token_count: usize,
        reference_phone_count: usize,
        reference_bert_token_count: usize,
        reference_audio_samples: usize,
        reference_frames: usize,
        reference_spec_frames: usize,
        target_frames: usize,
        sample_steps: usize,
    ) -> PyResult<()> {
        let spec = TtsSpec {
            phone_count,
            bert_token_count,
            reference_phone_count,
            reference_bert_token_count,
            reference_audio_samples,
            reference_frames,
            reference_spec_frames,
            target_frames,
            sample_steps,
        };
        let prepared = self
            .model
            .tts_mut()
            .map_err(runtime_err)?
            .prepare(&spec)
            .map_err(runtime_err)?;
        self.prepared.replace(Some(prepared));
        Ok(())
    }

    fn clear_prepared(&mut self) {
        self.prepared.replace(None);
        self.prepared_request = None;
    }

    /// Control conditioning reuse independently of CUDA Graph preparation.
    #[pyo3(signature = (*, prompt=true, text=true, max_text_entries=32))]
    fn configure_cache(
        &mut self,
        prompt: bool,
        text: bool,
        max_text_entries: usize,
    ) -> PyResult<()> {
        self.model
            .tts_mut()
            .map_err(runtime_err)?
            .configure_cache(TtsCacheConfig {
                prompt,
                text,
                max_text_entries,
            })
            .map_err(runtime_err)
    }

    #[pyo3(signature = (*, reset_stats=true))]
    fn clear_cache(&mut self, reset_stats: bool) -> PyResult<()> {
        self.model
            .tts_mut()
            .map_err(runtime_err)?
            .clear_cache(reset_stats)
            .map_err(runtime_err)
    }

    fn cache_info(&mut self, py: Python<'_>) -> PyResult<PyObject> {
        let info = self.model.tts_mut().map_err(runtime_err)?.cache_info();
        let result = PyDict::new_bound(py);
        result.set_item("supported", info.supported)?;
        result.set_item("prompt_enabled", info.prompt_enabled)?;
        result.set_item("text_enabled", info.text_enabled)?;
        result.set_item("prompt_entries", info.prompt_entries)?;
        result.set_item("text_entries", info.text_entries)?;
        result.set_item("max_text_entries", info.max_text_entries)?;
        result.set_item("prompt_hits", info.prompt_hits)?;
        result.set_item("prompt_misses", info.prompt_misses)?;
        result.set_item("text_hits", info.text_hits)?;
        result.set_item("text_misses", info.text_misses)?;
        result.set_item("host_bytes", info.host_bytes)?;
        result.set_item("device_bytes", info.device_bytes)?;
        result.set_item("text_device_budget_bytes", info.text_device_budget_bytes)?;
        Ok(result.into())
    }

    #[getter]
    fn is_prepared(&self) -> bool {
        self.prepared.borrow().is_some()
    }

    /// Synthesize mono PCM from canonical GPT-SoVITS inputs.
    #[pyo3(signature = (
        phone_ids,
        bert_token_ids,
        word2ph,
        reference_phone_ids,
        reference_bert_token_ids,
        reference_word2ph,
        reference_audio_16k,
        reference_mel,
        reference_spec,
        *,
        seed=0,
        top_k=5,
        top_p=1.0,
        temperature=1.0,
        repetition_penalty=1.35,
        sample_steps=4,
        cfg_rate=0.0,
        max_seconds=30.0,
        speed_factor=1.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn synthesize<'py>(
        &mut self,
        py: Python<'py>,
        phone_ids: PyReadonlyArray1<'py, u32>,
        bert_token_ids: PyReadonlyArray1<'py, u32>,
        word2ph: PyReadonlyArray1<'py, u32>,
        reference_phone_ids: PyReadonlyArray1<'py, u32>,
        reference_bert_token_ids: PyReadonlyArray1<'py, u32>,
        reference_word2ph: PyReadonlyArray1<'py, u32>,
        reference_audio_16k: PyReadonlyArray1<'py, f32>,
        reference_mel: PyReadonlyArray2<'py, f32>,
        reference_spec: PyReadonlyArray2<'py, f32>,
        seed: u64,
        top_k: usize,
        top_p: f32,
        temperature: f32,
        repetition_penalty: f32,
        sample_steps: usize,
        cfg_rate: f32,
        max_seconds: f32,
        speed_factor: f32,
    ) -> PyResult<PyObject> {
        let phone_ids = phone_ids
            .as_slice()
            .map_err(|_| PyValueError::new_err("phone_ids must be contiguous uint32 [phones]"))?;
        let bert_token_ids = bert_token_ids.as_slice().map_err(|_| {
            PyValueError::new_err("bert_token_ids must be contiguous uint32 [tokens]")
        })?;
        let word2ph = word2ph.as_slice().map_err(|_| {
            PyValueError::new_err("word2ph must be contiguous uint32 [tokens_without_specials]")
        })?;
        let reference_phone_ids = reference_phone_ids.as_slice().map_err(|_| {
            PyValueError::new_err("reference_phone_ids must be contiguous uint32 [phones]")
        })?;
        let reference_bert_token_ids = reference_bert_token_ids.as_slice().map_err(|_| {
            PyValueError::new_err("reference_bert_token_ids must be contiguous uint32 [tokens]")
        })?;
        let reference_word2ph = reference_word2ph.as_slice().map_err(|_| {
            PyValueError::new_err(
                "reference_word2ph must be contiguous uint32 [tokens_without_specials]",
            )
        })?;
        let reference_audio_16k = reference_audio_16k.as_slice().map_err(|_| {
            PyValueError::new_err("reference_audio_16k must be contiguous float32 [samples]")
        })?;
        let reference_mel_shape = reference_mel.shape();
        if reference_mel_shape.len() != 2
            || reference_mel_shape[0] == 0
            || reference_mel_shape[1] != 100
        {
            return Err(PyValueError::new_err(format!(
                "reference_mel must have shape [frames, 100], got {reference_mel_shape:?}"
            )));
        }
        let reference_spec_shape = reference_spec.shape();
        if reference_spec_shape.len() != 2
            || reference_spec_shape[0] == 0
            || reference_spec_shape[1] != 704
        {
            return Err(PyValueError::new_err(format!(
                "reference_spec must have shape [frames, 704], got {reference_spec_shape:?}"
            )));
        }
        let reference_mel = reference_mel
            .as_slice()
            .map_err(|_| PyValueError::new_err("reference_mel must be C-contiguous float32"))?;
        let reference_spec = reference_spec
            .as_slice()
            .map_err(|_| PyValueError::new_err("reference_spec must be C-contiguous float32"))?;

        if phone_ids.is_empty() || reference_phone_ids.is_empty() || reference_audio_16k.is_empty()
        {
            return Err(PyValueError::new_err(
                "phone IDs and reference_audio_16k must be non-empty",
            ));
        }
        if bert_token_ids.len() < 3 || word2ph.len() + 2 != bert_token_ids.len() {
            return Err(PyValueError::new_err(format!(
                "word2ph length {} must match BERT tokens without specials ({})",
                word2ph.len(),
                bert_token_ids.len().saturating_sub(2)
            )));
        }
        if reference_bert_token_ids.len() < 3
            || reference_word2ph.len() + 2 != reference_bert_token_ids.len()
        {
            return Err(PyValueError::new_err(format!(
                "reference_word2ph length {} must match reference BERT tokens without specials ({})",
                reference_word2ph.len(),
                reference_bert_token_ids.len().saturating_sub(2)
            )));
        }
        let phone_sum = word2ph
            .iter()
            .try_fold(0usize, |sum, &count| sum.checked_add(count as usize));
        if phone_sum != Some(phone_ids.len()) {
            return Err(PyValueError::new_err(format!(
                "word2ph sums to {:?}, expected {} phone IDs",
                phone_sum,
                phone_ids.len()
            )));
        }
        let reference_phone_sum = reference_word2ph
            .iter()
            .try_fold(0usize, |sum, &count| sum.checked_add(count as usize));
        if reference_phone_sum != Some(reference_phone_ids.len()) {
            return Err(PyValueError::new_err(format!(
                "reference_word2ph sums to {:?}, expected {} reference phone IDs",
                reference_phone_sum,
                reference_phone_ids.len()
            )));
        }
        if top_k == 0
            || sample_steps == 0
            || !top_p.is_finite()
            || !(0.0..=1.0).contains(&top_p)
            || !temperature.is_finite()
            || temperature <= 0.0
            || !repetition_penalty.is_finite()
            || repetition_penalty <= 0.0
            || !cfg_rate.is_finite()
            || cfg_rate < 0.0
            || !max_seconds.is_finite()
            || max_seconds <= 0.0
            || !speed_factor.is_finite()
            || speed_factor <= 0.0
        {
            return Err(PyValueError::new_err(
                "invalid sampling parameters for tts synthesis",
            ));
        }

        // The policy layer already turned the text into front-end IDs, so the
        // shared text field stays empty; the GptSovits extension carries it.
        let request = TtsRequest {
            text: "",
            seed,
            sampling: TtsSampling {
                top_k: Some(top_k),
                top_p: Some(top_p),
                temperature: Some(temperature),
                repetition_penalty: Some(repetition_penalty),
                max_seconds: Some(max_seconds),
                ..Default::default()
            },
            extension: TtsExtension::GptSovits(GptSovitsInputs {
                phone_ids,
                bert_token_ids,
                word2ph,
                reference_phone_ids,
                reference_bert_token_ids,
                reference_word2ph,
                reference_audio_16k,
                reference_mel,
                reference_spec,
                sample_steps,
                cfg_rate,
                speed_factor,
            }),
        };
        // Prepared graphs contain shape-specialised SoVITS/CFM captures at the
        // native rate. A speed change alters the target frame count, so those
        // requests must use the eager runtime.
        let audio = if (speed_factor - 1.0).abs() <= 1e-6 {
            if let Some(prepared) = self.prepared.borrow().as_ref() {
                prepared.run(&request)
            } else {
                self.model
                    .tts_mut()
                    .map_err(runtime_err)?
                    .synthesize(&request)
            }
        } else {
            self.model
                .tts_mut()
                .map_err(runtime_err)?
                .synthesize(&request)
        }
        .map_err(runtime_err)?;
        if audio.channels != 1 {
            return Err(PyRuntimeError::new_err(format!(
                "tts runtime returned {} channels; SpeechRunner yields mono PCM",
                audio.channels
            )));
        }

        // `valid_length` is kept for API stability; every returned sample is
        // valid, so it always equals `len(samples)`.
        let valid_length = audio.samples.len();
        let result = PyDict::new_bound(py);
        result.set_item("samples", audio.samples.into_pyarray_bound(py))?;
        result.set_item("sample_rate", audio.sample_rate)?;
        result.set_item("valid_length", valid_length)?;
        result.set_item("complete", audio.complete)?;
        Ok(result.into())
    }

    #[pyo3(signature = (text, reference_text, reference_audio_24k, *, workspace_bytes, language="auto", max_seconds=30.0, repetition_penalty=1.05))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_qwen3_base(
        &mut self,
        text: &str,
        reference_text: &str,
        reference_audio_24k: PyReadonlyArray1<'_, f32>,
        workspace_bytes: usize,
        language: &str,
        max_seconds: f32,
        repetition_penalty: f32,
    ) -> PyResult<()> {
        let request = qwen3_base_request(
            text,
            reference_text,
            &reference_audio_24k,
            language,
            max_seconds,
            repetition_penalty,
        )?;
        let plan = self
            .model
            .tts_mut()
            .map_err(runtime_err)?
            .prepare_request(&request, workspace_bytes)
            .map_err(runtime_err)?;
        self.prepared_request = Some(plan);
        Ok(())
    }

    #[pyo3(signature = (text, reference_text, reference_audio_24k, *, language="auto", max_seconds=30.0, repetition_penalty=1.05))]
    fn synthesize_qwen3_base<'py>(
        &mut self,
        py: Python<'py>,
        text: &str,
        reference_text: &str,
        reference_audio_24k: PyReadonlyArray1<'py, f32>,
        language: &str,
        max_seconds: f32,
        repetition_penalty: f32,
    ) -> PyResult<PyObject> {
        let request = qwen3_base_request(
            text,
            reference_text,
            &reference_audio_24k,
            language,
            max_seconds,
            repetition_penalty,
        )?;
        let audio = match &self.prepared_request {
            Some(plan) => plan.run(&request),
            None => self.model.synthesize(&request),
        }
        .map_err(runtime_err)?;
        let valid_length = audio.samples.len();
        let result = PyDict::new_bound(py);
        result.set_item("samples", audio.samples.into_pyarray_bound(py))?;
        result.set_item("sample_rate", audio.sample_rate)?;
        result.set_item("valid_length", valid_length)?;
        result.set_item("complete", audio.complete)?;
        Ok(result.into())
    }

    #[getter]
    fn sample_rate(&mut self) -> PyResult<u32> {
        Ok(self
            .model
            .tts_mut()
            .map_err(runtime_err)?
            .contract()
            .map_err(runtime_err)?
            .sample_rate)
    }

    #[getter]
    fn device(&self) -> String {
        self.device.to_string()
    }

    #[getter]
    fn model_path(&self) -> String {
        self.model_path.display().to_string()
    }

    fn __repr__(&mut self) -> PyResult<String> {
        let sample_rate = self
            .model
            .tts_mut()
            .map_err(runtime_err)
            .and_then(|tts| tts.contract().map_err(runtime_err))
            .map(|contract| contract.sample_rate)
            .unwrap_or(0);
        Ok(format!(
            "SpeechRunner(device={}, sample_rate={}, path={:?})",
            self.device(),
            sample_rate,
            self.model_path
        ))
    }
}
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

/// Decision model runner (d3-mini, Clef, etc.). Loads via `AutoModel` and exposes
/// encoded-prompt and schema requests through the same model handle.
#[pyclass(unsendable)]
pub struct DecisionRunner {
    model: LoadedModel,
    device: Device,
    model_path: PathBuf,
}

#[pymethods]
impl DecisionRunner {
    /// Load a decision model checkpoint.
    ///
    /// * `model_path` — checkpoint directory detected by `AutoModel`.
    /// * `device` — defaults to `cuda:0`; Clef requires `metal:N` and `mlx` support.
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
        // Verify this is actually a decision model.
        model.decision_capabilities().map_err(|_| {
            PyValueError::new_err(format!(
                "apxinf_py.DecisionRunner.load: {:?} is not a decision model",
                model_path
            ))
        })?;
        Ok(Self {
            model,
            device,
            model_path,
        })
    }

    /// Run a text decision and return scored codes.
    ///
    /// * `token_ids` — 1-D uint32 numpy array of tokenized prompt.
    /// * `candidate_count` — number of leading codes to score.
    ///
    /// Returns a dict with:
    /// * `selected_index` — index of the highest-probability code.
    /// * `scores` — list of `{"code": str, "token_id": int, "probability": float}`.
    fn decide(
        &mut self,
        token_ids: PyReadonlyArray1<'_, u32>,
        candidate_count: usize,
    ) -> PyResult<PyObject> {
        let ids = token_ids.as_slice().map_err(|_| {
            PyValueError::new_err(
                "apxinf_py.DecisionRunner.decide: token_ids must be a 1-D uint32 contiguous array",
            )
        })?;
        let output = self
            .model
            .decide(DecisionInput::text(ids, candidate_count))
            .map_err(runtime_err)?;
        Python::with_gil(|py| Ok(decision_output_to_python(py, &output)?.into()))
    }

    fn decide_schema(&mut self, request_json: &str) -> PyResult<PyObject> {
        let schema = DecisionSchema::from_json(request_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let output = self.model.decide_schema(&schema).map_err(runtime_err)?;
        Python::with_gil(|py| {
            let answers = PyList::empty_bound(py);
            for answer in &output.answers {
                answers.append(schema_answer_to_python(py, answer)?)?;
            }
            let result = PyDict::new_bound(py);
            result.set_item("answers", answers)?;
            Ok(result.into())
        })
    }

    /// Available code names in the package code table.
    #[getter]
    fn codes(&self) -> PyResult<Vec<String>> {
        self.model
            .decision_code_names()
            .map(|names| names.to_vec())
            .map_err(runtime_err)
    }

    /// Total number of codes in the package.
    #[getter]
    fn num_codes(&self) -> PyResult<usize> {
        self.model
            .decision_code_names()
            .map(|names| names.len())
            .map_err(runtime_err)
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
        let num = self
            .model
            .decision_code_names()
            .map(|names| names.len())
            .unwrap_or(0);
        format!(
            "DecisionRunner(device={}, codes={num}, path={:?})",
            self.device(),
            self.model_path
        )
    }
}

fn grid_metadata(grids: Option<&[[u32; 3]]>) -> VlaMetadata<'_> {
    VlaMetadata {
        attention_mask: None,
        image_grid_thw: grids,
        embodiment_id: None,
        planning: None,
    }
}

struct PreprocessedVlaInput {
    observation: Observation,
    latent: Tensor,
    attention_mask: Vec<u8>,
    image_grid_thw: Vec<[u32; 3]>,
    embodiment_id: Option<usize>,
}

impl ActionRunnerInner {
    fn require_rgb_contract(&self, method: &str) -> PyResult<VlaContract> {
        if !self.contract.accepts_rgb_u8 {
            Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: loaded model accepts preprocessed patches, not RGB"
            )))
        } else if self.contract.num_views == 0 || self.contract.image_size == 0 {
            Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: variable-grid RGB requires the model policy bridge"
            )))
        } else {
            Ok(self.contract)
        }
    }

    /// Shared front half of every RGB entry point. Bytes are checked against
    /// the request grids when given (one still frame per view, any patch
    /// grid), otherwise against the fixed `num_views x image_size` contract.
    fn rgb_observation(
        &self,
        method: &str,
        rgb_u8: PyReadonlyArrayDyn<'_, u8>,
        layout: &str,
        token_ids: PyReadonlyArray1<'_, u32>,
        image_grid_thw: Option<PyReadonlyArray2<'_, u32>>,
    ) -> PyResult<(Observation, Option<Vec<[u32; 3]>>)> {
        let contract = self.contract;
        if !contract.accepts_rgb_u8 {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: loaded model accepts preprocessed patches, not RGB"
            )));
        }
        let layout = parse_layout(layout)?;
        let grids = image_grid_thw
            .map(|grids| {
                let shape = grids.shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] != 3 {
                    return Err(PyValueError::new_err(format!(
                        "apxinf_py.{method}: image_grid_thw must be uint32 [views, 3], got {shape:?}"
                    )));
                }
                let values = grids.as_slice().map_err(|_| {
                    PyValueError::new_err(format!(
                        "apxinf_py.{method}: image_grid_thw must be C-contiguous uint32"
                    ))
                })?;
                Ok(values
                    .chunks_exact(3)
                    .map(|row| [row[0], row[1], row[2]])
                    .collect::<Vec<_>>())
            })
            .transpose()?;
        let expected_bytes = match &grids {
            Some(grids) => {
                let pixels_per_patch = contract.patch_size * contract.patch_size * 3;
                grids.iter().try_fold(0usize, |total, &[t, h, w]| {
                    if t != 1 {
                        return Err(PyValueError::new_err(format!(
                            "apxinf_py.{method}: RGB views are still frames; image_grid_thw t must be 1"
                        )));
                    }
                    Ok(total + h as usize * w as usize * pixels_per_patch)
                })?
            }
            None if contract.num_views == 0 || contract.image_size == 0 => {
                return Err(PyValueError::new_err(format!(
                    "apxinf_py.{method}: variable-grid RGB requires the model policy bridge"
                )));
            }
            None => contract.num_views * contract.image_size * contract.image_size * 3,
        };
        let bytes = rgb_u8
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: rgb_u8 must be C-contiguous uint8"
                ))
            })?
            .to_vec();
        if bytes.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: rgb_u8 expected {expected_bytes} bytes, got {}",
                bytes.len()
            )));
        }
        let tokens = token_ids
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: token_ids must be C-contiguous uint32"
                ))
            })?
            .to_vec();
        self.validate_tokens(&tokens)?;
        let observation = Observation {
            vision: VisionObservation::RgbU8 { bytes, layout },
            token_ids: tokens,
            state: None,
            action_mask: None,
        };
        Ok((observation, grids))
    }

    fn patch_rows(&self) -> usize {
        self.contract.patch_shape[0]
    }

    fn patch_width(&self) -> usize {
        self.contract.patch_shape[1]
    }

    fn action_shape(&self) -> [usize; 2] {
        self.contract.action_shape
    }

    fn max_token_len_value(&self) -> usize {
        self.contract.max_token_len
    }

    fn validate_tokens(&self, token_ids: &[u32]) -> PyResult<()> {
        if token_ids.is_empty() {
            return Err(PyValueError::new_err(
                "apxinf_py.infer: token_ids must be non-empty",
            ));
        }
        let max_token_len = self.max_token_len_value();
        if token_ids.len() > max_token_len {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.infer: token_ids length {} exceeds max_token_len {}",
                token_ids.len(),
                max_token_len
            )));
        }
        Ok(())
    }

    /// Validate `noise` shape and build a CPU f32 tensor. The runtime normalizes
    /// f32 CPU tensors to its input dtype, so numpy f32 is accepted directly.
    fn noise_tensor(&self, noise: PyReadonlyArrayDyn<'_, f32>) -> PyResult<Tensor> {
        self.latent_tensor(noise, false)
    }

    fn latent_tensor(
        &self,
        noise: PyReadonlyArrayDyn<'_, f32>,
        allow_legacy_batch: bool,
    ) -> PyResult<Tensor> {
        let expected = self.model.vla().map_err(runtime_err)?.initial_latent_shape();
        supplied_latent_tensor(noise, &expected, allow_legacy_batch)
    }

    fn action_mask_tensor(&self, mask: PyReadonlyArray2<'_, f32>) -> PyResult<Tensor> {
        let expected = self.action_shape();
        let shape = mask.shape();
        if shape != expected {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.infer: action_mask expected shape {:?}, got {:?}",
                expected, shape
            )));
        }
        let data = mask.as_slice().map_err(|_| {
            PyValueError::new_err("apxinf_py.infer: action_mask must be C-contiguous float32")
        })?;
        Tensor::from_f32(Shape::new(expected.to_vec()), data).map_err(runtime_err)
    }

    fn state_tensor(&self, state: PyReadonlyArray1<'_, f32>) -> PyResult<Tensor> {
        let data = state
            .as_slice()
            .map_err(|_| PyValueError::new_err("state must be C-contiguous float32"))?;
        if data.is_empty() {
            return Err(PyValueError::new_err("state must not be empty"));
        }
        Tensor::from_f32(Shape::new(vec![data.len()]), data).map_err(runtime_err)
    }

    fn action_array<'py>(
        &self,
        py: Python<'py>,
        flat: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let [horizon, dim] = self.action_shape();
        if flat.len() != horizon * dim {
            return Err(PyRuntimeError::new_err(format!(
                "apxinf_py.infer: model returned {} values, expected {} ({}x{})",
                flat.len(),
                horizon * dim,
                horizon,
                dim
            )));
        }
        if let Some(bad) = flat.iter().find(|value| !value.is_finite()) {
            return Err(PyRuntimeError::new_err(format!(
                "apxinf_py.infer: model produced non-finite action value {bad}"
            )));
        }
        let array = Array2::from_shape_vec((horizon, dim), flat).map_err(runtime_err)?;
        Ok(array.into_pyarray_bound(py))
    }

    fn next_sampling_rng(&self) -> PyResult<RngKey> {
        let draw = self.sampling_draw.get();
        let next = draw
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("implicit sampling draw counter overflow"))?;
        self.sampling_draw.set(next);
        Ok(RngKey::new(self.sampling_seed.get(), 0, draw))
    }

    #[allow(clippy::too_many_arguments)]
    fn preprocessed_vla_input<'py>(
        &self,
        method: &str,
        pixel_values: PyReadonlyArray2<'py, f32>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: Option<usize>,
        noise: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<PreprocessedVlaInput> {
        let pixels_shape = pixel_values.shape();
        if pixels_shape.len() != 2 || pixels_shape[0] == 0 || pixels_shape[1] == 0 {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: pixel_values must be a non-empty rank-2 array, got {pixels_shape:?}"
            )));
        }
        if self.contract.patch_shape[1] != 0 && pixels_shape[1] != self.contract.patch_shape[1] {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: pixel width {} does not match model width {}",
                pixels_shape[1], self.contract.patch_shape[1]
            )));
        }
        let grid_shape = image_grid_thw.shape();
        if grid_shape.len() != 2 || grid_shape[0] == 0 || grid_shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: image_grid_thw must have shape [images, 3], got {grid_shape:?}"
            )));
        }
        let tokens = token_ids
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: token_ids must be C-contiguous uint32"
                ))
            })?
            .to_vec();
        self.validate_tokens(&tokens)?;
        let mask = attention_mask
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: attention_mask must be C-contiguous uint8"
                ))
            })?
            .to_vec();
        if mask.len() != tokens.len() {
            return Err(PyValueError::new_err(format!(
                "apxinf_py.{method}: attention mask length {} does not match token length {}",
                mask.len(),
                tokens.len()
            )));
        }
        let grids = image_grid_thw
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: image_grid_thw must be C-contiguous uint32"
                ))
            })?
            .chunks_exact(3)
            .map(|row| [row[0], row[1], row[2]])
            .collect::<Vec<_>>();
        let pixels = Tensor::from_f32(
            Shape::new(pixels_shape.to_vec()),
            pixel_values.as_slice().map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: pixel_values must be C-contiguous float32"
                ))
            })?,
        )
        .map_err(runtime_err)?;
        let state = Tensor::from_f32(
            Shape::new(state.shape().to_vec()),
            state.as_slice().map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.{method}: state must be C-contiguous float32"
                ))
            })?,
        )
        .map_err(runtime_err)?;
        let latent = self.latent_tensor(noise, true)?;
        Ok(PreprocessedVlaInput {
            observation: Observation {
                vision: VisionObservation::Patches(pixels),
                token_ids: tokens,
                state: Some(state),
                action_mask: None,
            },
            latent,
            attention_mask: mask,
            image_grid_thw: grids,
            embodiment_id,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn resized_rgb_vla_input<'py>(
        &self,
        rgb: Vec<u8>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: Option<usize>,
        noise: PyReadonlyArrayDyn<'py, f32>,
        raw_expected: Option<usize>,
    ) -> PyResult<PreprocessedVlaInput> {
        if !self.contract.accepts_rgb_u8
            || self.contract.num_views != 0
            || self.contract.image_size != 0
        {
            return Err(PyValueError::new_err(
                "_infer_resized_rgb requires a variable-grid RGB model",
            ));
        }
        let grid_shape = image_grid_thw.shape();
        if grid_shape.len() != 2 || grid_shape[0] == 0 || grid_shape[1] != 3 {
            return Err(PyValueError::new_err(
                "_infer_resized_rgb: grids must be [images,3]",
            ));
        }
        let grids = image_grid_thw
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err("_infer_resized_rgb: grids must be contiguous uint32")
            })?
            .chunks_exact(3)
            .map(|g| [g[0], g[1], g[2]])
            .collect::<Vec<_>>();
        let tokens = token_ids
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err("_infer_resized_rgb: token IDs must be contiguous uint32")
            })?
            .to_vec();
        self.validate_tokens(&tokens)?;
        let mask = attention_mask
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err("_infer_resized_rgb: attention mask must be contiguous uint8")
            })?
            .to_vec();
        if mask.len() != tokens.len() {
            return Err(PyValueError::new_err(
                "_infer_resized_rgb: attention mask length mismatch",
            ));
        }
        let patch = self.contract.patch_size;
        let expected = grids
            .iter()
            .try_fold(0usize, |total, g| {
                (g[0] == 1).then_some(())?;
                total.checked_add(
                    (g[1] as usize)
                        .checked_mul(g[2] as usize)?
                        .checked_mul(patch)?
                        .checked_mul(patch)?
                        .checked_mul(3)?,
                )
            })
            .ok_or_else(|| {
                PyValueError::new_err("_infer_resized_rgb: invalid or overflowing grids")
            })?;
        let expected = raw_expected.unwrap_or(expected);
        if rgb.len() != expected {
            return Err(PyValueError::new_err(format!(
                "_infer_resized_rgb: RGB length {} does not match grids ({expected})",
                rgb.len()
            )));
        }
        let state = Tensor::from_f32(
            Shape::new(state.shape().to_vec()),
            state.as_slice().map_err(|_| {
                PyValueError::new_err("_infer_resized_rgb: state must be contiguous float32")
            })?,
        )
        .map_err(runtime_err)?;
        let latent = self.latent_tensor(noise, true)?;
        Ok(PreprocessedVlaInput {
            observation: Observation {
                vision: VisionObservation::RgbU8 {
                    bytes: rgb,
                    layout: ImageLayout::Nhwc,
                },
                token_ids: tokens,
                state: Some(state),
                action_mask: None,
            },
            latent,
            attention_mask: mask,
            image_grid_thw: grids,
            embodiment_id,
        })
    }

    // Shared by the NumPy bridge and the one-shot owned RGB bridge.
    fn infer_resized_rgb_owned<'py>(
        &self,
        py: Python<'py>,
        rgb: Vec<u8>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: Option<usize>,
        noise: PyReadonlyArrayDyn<'py, f32>,
        num_steps: Option<usize>,
        max_new_tokens: Option<usize>,
        min_new_tokens: usize,
        terminator_ids: Option<Vec<u32>>,
        closing_ids: Option<Vec<u32>>,
        raw_resize_frames: Option<PyReadonlyArray2<'py, u32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        use apxinf_model::vla::RawRgbResizeFrame;
        let raw_frames = if let Some(raw) = raw_resize_frames {
            if image_grid_thw.shape().len() != 2 || image_grid_thw.shape()[1] != 3 {
                return Err(PyValueError::new_err("grids must be [images,3]"));
            }
            if raw.shape().len() != 2
                || raw.shape()[0] == 0
                || raw.shape()[1] != 6
                || raw.shape()[0] != image_grid_thw.shape()[0]
            {
                return Err(PyValueError::new_err(
                    "raw_resize_frames must be [images,6]",
                ));
            }
            let values = raw.as_slice().map_err(|_| {
                PyValueError::new_err("raw_resize_frames must be contiguous uint32")
            })?;
            let mut frames = Vec::with_capacity(values.len() / 6);
            let grids = image_grid_thw
                .as_slice()
                .map_err(|_| PyValueError::new_err("grids must be contiguous uint32"))?;
            for (index, row) in values.chunks_exact(6).enumerate() {
                let [sw, sh, tw, th, fw, fh] = [row[0], row[1], row[2], row[3], row[4], row[5]];
                let grid = &grids[index * 3..index * 3 + 3];
                if sw == 0
                    || sh == 0
                    || tw == 0
                    || th == 0
                    || fw == 0
                    || fh == 0
                    || grid[0] != 1
                    || grid[2].checked_mul(self.contract.patch_size as u32) != Some(fw)
                    || grid[1].checked_mul(self.contract.patch_size as u32) != Some(fh)
                {
                    return Err(PyValueError::new_err(
                        "raw resize geometry and final grid disagree",
                    ));
                }
                frames.push(RawRgbResizeFrame {
                    source_width: sw,
                    source_height: sh,
                    stage_width: tw,
                    stage_height: th,
                    final_width: fw,
                    final_height: fh,
                });
            }
            Some(frames)
        } else {
            None
        };
        let raw_expected = if let Some(frames) = &raw_frames {
            Some(
                frames
                    .iter()
                    .try_fold(0usize, |total, frame| {
                        total.checked_add(
                            (frame.source_width as usize)
                                .checked_mul(frame.source_height as usize)?
                                .checked_mul(3)?,
                        )
                    })
                    .ok_or_else(|| PyValueError::new_err("raw RGB byte count overflow"))?,
            )
        } else {
            None
        };
        let input = self.resized_rgb_vla_input(
            rgb,
            image_grid_thw,
            token_ids,
            attention_mask,
            state,
            embodiment_id,
            noise,
            raw_expected,
        )?;
        use apxinf_model::vla::{PlanningOptions, ReasoningOptions};
        let reasoning = match max_new_tokens {
            Some(max_new_tokens) => Some(ReasoningOptions {
                max_new_tokens,
                min_new_tokens,
                terminator_ids: terminator_ids
                    .ok_or_else(|| PyValueError::new_err("reasoning requires terminator_ids"))?,
                closing_ids: closing_ids
                    .ok_or_else(|| PyValueError::new_err("reasoning requires closing_ids"))?,
            }),
            None => {
                if min_new_tokens != 0 || terminator_ids.is_some() || closing_ids.is_some() {
                    return Err(PyValueError::new_err(
                        "reasoning options require max_new_tokens",
                    ));
                }
                None
            }
        };
        let options = PlanningOptions {
            num_steps,
            reasoning,
            raw_rgb_resize: raw_frames,
        };
        let metadata = VlaMetadata {
            attention_mask: Some(&input.attention_mask),
            image_grid_thw: Some(&input.image_grid_thw),
            embodiment_id: input.embodiment_id,
            planning: (options.num_steps.is_some()
                || options.reasoning.is_some()
                || options.raw_rgb_resize.is_some())
            .then_some(&options),
        };
        let request =
            VlaRequest::provided_with_metadata(&input.observation, &input.latent, metadata);
        let flat = self.model.infer_host_f32(&request).map_err(runtime_err)?;
        self.action_array(py, flat)
    }

    /// Run with an exact caller-provided latent. This is the correctness and
    /// OpenPI-parity path.
    fn run_provided<'py>(
        &self,
        py: Python<'py>,
        observation: Observation,
        latent: Tensor,
        grids: Option<&[[u32; 3]]>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let request =
            VlaRequest::provided_with_metadata(&observation, &latent, grid_metadata(grids));
        let flat = self.model.infer_host_f32(&request).map_err(runtime_err)?;
        self.action_array(py, flat)
    }

    /// Run with a standard-normal latent generated by the selected runtime.
    fn run_generated<'py>(
        &self,
        py: Python<'py>,
        observation: Observation,
        rng: RngKey,
        grids: Option<&[[u32; 3]]>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let request = VlaRequest::generated_with_metadata(&observation, rng, grid_metadata(grids));
        let flat = self.model.infer_host_f32(&request).map_err(runtime_err)?;
        self.action_array(py, flat)
    }

    fn run_profiled_provided<'py>(
        &self,
        py: Python<'py>,
        observation: Observation,
        latent: Tensor,
        grids: Option<&[[u32; 3]]>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, BTreeMap<String, f64>)> {
        let request =
            VlaRequest::provided_with_metadata(&observation, &latent, grid_metadata(grids));
        let (flat, profile) = self
            .model
            .infer_host_f32_profiled(&request)
            .map_err(runtime_err)?;
        let actions = self.action_array(py, flat)?;
        Ok((actions, profile))
    }

    fn run_profiled_generated<'py>(
        &self,
        py: Python<'py>,
        observation: Observation,
        rng: RngKey,
        grids: Option<&[[u32; 3]]>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, BTreeMap<String, f64>)> {
        let request = VlaRequest::generated_with_metadata(&observation, rng, grid_metadata(grids));
        let (flat, profile) = self
            .model
            .infer_host_f32_profiled(&request)
            .map_err(runtime_err)?;
        let actions = self.action_array(py, flat)?;
        Ok((actions, profile))
    }
}

#[pymethods]
impl ActionRunner {
    /// Load a VLA/WAM checkpoint through the unified `AutoModel` frontend.
    /// `device` accepts `cuda:N`, `hip:N`, `dcu:N`, `maca:N`, `metal:N` (`mlx:N`), or `cpu`.
    #[staticmethod]
    #[pyo3(signature = (model, path, device="cuda:0", precision="auto", calibration=None, tactics=None, autotune=false, config_json=None, action_horizon=None, num_views=None, num_flow_steps=None, flow_start_time=None, sampling_seed=0, assets=None, model_variant=None, weight_layout_budget_bytes=None, execution=None))]
    #[allow(clippy::too_many_arguments)]
    fn load(
        model: &str,
        path: PathBuf,
        device: &str,
        precision: &str,
        calibration: Option<PathBuf>,
        tactics: Option<PathBuf>,
        autotune: bool,
        config_json: Option<&str>,
        action_horizon: Option<usize>,
        num_views: Option<usize>,
        num_flow_steps: Option<usize>,
        flow_start_time: Option<f32>,
        sampling_seed: u64,
        assets: Option<BTreeMap<String, PathBuf>>,
        model_variant: Option<String>,
        weight_layout_budget_bytes: Option<usize>,
        execution: Option<&str>,
    ) -> PyResult<Self> {
        let device = parse_device(device)?;
        // Only explicit PI0.5 overrides bypass AutoModel's config loading.
        let needs_pi05_config = config_json.is_some()
            || action_horizon.is_some()
            || num_views.is_some()
            || num_flow_steps.is_some()
            || flow_start_time.is_some();
        let config = if needs_pi05_config {
            let mut config = match config_json {
                Some(raw) => Pi05Config::from_json_str(raw).map_err(runtime_err)?,
                None => load_config(&path)?,
            };
            if let Some(horizon) = action_horizon {
                config.action_horizon = horizon;
            }
            if let Some(views) = num_views {
                if views == 0 || views > config.num_views {
                    return Err(PyValueError::new_err(format!(
                        "apxinf_py.load: num_views={views} must be in 1..={} (the \
                         checkpoint's view count); a checkpoint cannot serve more \
                         cameras than it was trained on",
                        config.num_views
                    )));
                }
                config.num_views = views;
            }
            if let Some(steps) = num_flow_steps {
                config.num_flow_steps = steps;
            }
            if let Some(start_time) = flow_start_time {
                config.flow_start_time = start_time;
            }
            config.validate().map_err(runtime_err)?;
            Some(config)
        } else {
            None
        };
        let options = LoadOptions {
            model_name: Some(model.to_owned()),
            precision: parse_precision(precision)?,
            model_variant,
            weight_layout_budget_bytes,
            execution_policy: execution.map(parse_execution_policy).transpose()?,
            calibration_path: calibration,
            tuning_path: tactics,
            assets: assets.unwrap_or_default(),
            autotune,
            num_views,
            config,
            ..LoadOptions::default()
        };
        let loaded = AutoModel::load_model(device, &path, &options).map_err(runtime_err)?;
        let vla = loaded.vla().map_err(runtime_err)?;
        let contract = vla.contract();
        let action_tokens = vla.action_token_shape();
        Ok(Self {
            inner: Rc::new(ActionRunnerInner {
                model: loaded,
                contract,
                action_tokens,
                device,
                sampling_seed: Cell::new(sampling_seed),
                sampling_draw: Cell::new(0),
                prepared: RefCell::new(None),
            }),
        })
    }

    /// Return an immutable capability and geometry snapshot for this loaded runtime.
    fn contract(&self) -> PyResult<ActionContract> {
        let vla = self.inner.model.vla().map_err(runtime_err)?;
        let [action_horizon, action_dim] = self.inner.action_shape();
        let num_views = self.inner.contract.num_views;
        let patches_per_view = if num_views == 0 {
            0
        } else {
            self.inner.patch_rows() / num_views
        };
        Ok(ActionContract {
            device: self.inner.device.to_string(),
            model_variant: vla.model_variant().map(str::to_owned),
            execution_mode: vla.execution_mode().to_owned(),
            action_dim,
            action_horizon,
            initial_latent_shape: vla.initial_latent_shape(),
            num_views,
            image_size: self.inner.contract.image_size,
            patch_size: self.inner.contract.patch_size,
            patches_per_view,
            max_token_len: self.inner.max_token_len_value(),
            accepts_rgb_u8: self.inner.contract.accepts_rgb_u8,
            action_token_shape: self.inner.action_tokens.map(|s| s.to_vec()),
        })
    }

    /// Prepare a fixed-shape execution plan for `(token_count, image_layout)` under `policy`.
    /// Passing `token_count=None` clears any cached/prepared plan.
    #[pyo3(signature = (token_count=None, image_layout="nhwc", policy="prefer-graph"))]
    fn prepare(
        &self,
        token_count: Option<usize>,
        image_layout: Option<&str>,
        policy: &str,
    ) -> PyResult<()> {
        let vla = self.inner.model.vla().map_err(runtime_err)?;
        match token_count {
            None => {
                self.inner.prepared.replace(None);
                vla.clear_prepared().map_err(runtime_err)
            }
            Some(token_count) => {
                let spec = InferenceSpec {
                    token_count,
                    image_layout: image_layout.map(parse_layout).transpose()?,
                };
                spec.validate().map_err(runtime_err)?;
                let policy = parse_execution_policy(policy)?;
                self.inner.prepared.replace(None);
                let prepared = vla
                    .prepare_with_policy(&spec, policy)
                    .map_err(runtime_err)?;
                self.inner.prepared.replace(Some(prepared));
                Ok(())
            }
        }
    }

    /// Unified L1 RGB inference entry point.
    ///
    /// Returns a dict:
    /// * Continuous runtimes (`return_action_tokens=False`): `{"actions": NDArray[float32]}`
    ///   (plus `"profile": dict[str, float]` when `profile=True`).
    /// * Discrete token runtimes (`return_action_tokens=True`): `{"action_tokens": NDArray[uint32]}`.
    #[pyo3(signature = (
        rgb_u8,
        layout,
        token_ids,
        *,
        noise=None,
        action_mask=None,
        state=None,
        image_grid_thw=None,
        embodiment_id=None,
        seed=None,
        sequence=0,
        draw=0,
        profile=false,
        return_action_tokens=false,
        stop_token=None,
        max_new_tokens=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn infer<'py>(
        &self,
        py: Python<'py>,
        rgb_u8: PyReadonlyArrayDyn<'py, u8>,
        layout: &str,
        token_ids: PyReadonlyArray1<'py, u32>,
        noise: Option<PyReadonlyArrayDyn<'py, f32>>,
        action_mask: Option<PyReadonlyArray2<'py, f32>>,
        state: Option<PyReadonlyArray1<'py, f32>>,
        image_grid_thw: Option<PyReadonlyArray2<'py, u32>>,
        embodiment_id: Option<usize>,
        seed: Option<u64>,
        sequence: u64,
        draw: u64,
        profile: bool,
        return_action_tokens: bool,
        stop_token: Option<u32>,
        max_new_tokens: Option<usize>,
    ) -> PyResult<PyObject> {
        if return_action_tokens {
            if profile
                || noise.is_some()
                || seed.is_some()
                || state.is_some()
                || action_mask.is_some()
                || embodiment_id.is_some()
                || image_grid_thw.is_some()
            {
                return Err(PyValueError::new_err(
                    "apxinf_py.ActionRunner.infer: return_action_tokens=True cannot be combined with noise/seed/state/action_mask/embodiment_id/image_grid_thw/profile",
                ));
            }
            let token_shape = self.inner.action_tokens.ok_or_else(|| {
                PyValueError::new_err(
                    "apxinf_py.ActionRunner.infer: loaded model does not produce discrete action tokens (it is a continuous-action runtime)",
                )
            })?;
            if let Some(limit) = max_new_tokens {
                if limit == 0 || limit > token_shape[1] {
                    return Err(PyValueError::new_err(format!(
                        "max_new_tokens must be in 1..={}, got {limit}",
                        token_shape[1]
                    )));
                }
            }
            let (observation, _) = self.inner.rgb_observation(
                "ActionRunner.infer",
                rgb_u8,
                layout,
                token_ids,
                None,
            )?;
            let unused_latent = Tensor::zeros(Shape::new(vec![1, 1]), DType::F32);
            let request = VlaRequest::provided(&observation, &unused_latent);
            let decoded = self
                .inner
                .model
                .infer_action_tokens_with_limit(&request, stop_token, max_new_tokens)
                .map_err(runtime_err)?;
            let values = decoded.to_f32_vec().map_err(runtime_err)?;
            if values.is_empty() || values.len() > token_shape[1] {
                return Err(PyRuntimeError::new_err(format!(
                    "apxinf_py.ActionRunner.infer: runtime produced {} tokens, expected 1..={}",
                    values.len(),
                    token_shape[1]
                )));
            }
            let ids = values.into_iter().map(|v| v as u32).collect::<Vec<u32>>();
            let out = PyDict::new_bound(py);
            out.set_item("action_tokens", Array1::from_vec(ids).into_pyarray_bound(py))?;
            return Ok(out.into());
        }

        if stop_token.is_some() || max_new_tokens.is_some() {
            return Err(PyValueError::new_err(
                "apxinf_py.ActionRunner.infer: stop_token/max_new_tokens require return_action_tokens=True",
            ));
        }
        if noise.is_some() && seed.is_some() {
            return Err(PyValueError::new_err(
                "apxinf_py.ActionRunner.infer: supply at most one of `noise` or `seed`",
            ));
        }

        if let Some(embodiment_id) = embodiment_id {
            if profile || action_mask.is_some() || image_grid_thw.is_some() {
                return Err(PyValueError::new_err(
                    "apxinf_py.ActionRunner.infer: embodiment_id cannot be combined with profile/action_mask/image_grid_thw",
                ));
            }
            let state_arr = state.ok_or_else(|| {
                PyValueError::new_err(
                    "apxinf_py.ActionRunner.infer: embodiment_id requires `state`",
                )
            })?;
            let contract = self.inner.require_rgb_contract("ActionRunner.infer")?;
            let layout = parse_layout(layout)?;
            let frame_bytes = contract.image_size * contract.image_size * 3;
            let bytes = rgb_u8
                .as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "apxinf_py.ActionRunner.infer: rgb_u8 must be C-contiguous uint8",
                    )
                })?
                .to_vec();
            if bytes.is_empty() || bytes.len() % frame_bytes != 0 {
                return Err(PyValueError::new_err(format!(
                    "apxinf_py.ActionRunner.infer: rgb_u8 must contain whole {}x{}x3 frames, got {} bytes",
                    contract.image_size,
                    contract.image_size,
                    bytes.len()
                )));
            }
            let views = bytes.len() / frame_bytes;
            if views > contract.num_views {
                return Err(PyValueError::new_err(format!(
                    "apxinf_py.ActionRunner.infer: got {views} camera views, model accepts at most {}",
                    contract.num_views
                )));
            }
            let tokens = token_ids
                .as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "apxinf_py.ActionRunner.infer: token_ids must be C-contiguous uint32",
                    )
                })?
                .to_vec();
            self.inner.validate_tokens(&tokens)?;
            let state_tensor = self.inner.state_tensor(state_arr)?;
            let observation = Observation {
                vision: VisionObservation::RgbU8 { bytes, layout },
                token_ids: tokens,
                state: Some(state_tensor),
                action_mask: None,
            };
            let metadata = VlaMetadata {
                embodiment_id: Some(embodiment_id),
                ..VlaMetadata::default()
            };
            let actions = match (noise, seed) {
                (Some(noise), None) => {
                    let noise_tensor = self.inner.noise_tensor(noise)?;
                    let request =
                        VlaRequest::provided_with_metadata(&observation, &noise_tensor, metadata);
                    let flat = self.inner.model.infer_host_f32(&request).map_err(runtime_err)?;
                    self.inner.action_array(py, flat)?
                }
                (None, Some(seed)) => {
                    let request = VlaRequest::generated_with_metadata(
                        &observation,
                        RngKey::new(seed, sequence, draw),
                        metadata,
                    );
                    let flat = self.inner.model.infer_host_f32(&request).map_err(runtime_err)?;
                    self.inner.action_array(py, flat)?
                }
                (None, None) => {
                    let request = VlaRequest::generated_with_metadata(
                        &observation,
                        self.inner.next_sampling_rng()?,
                        metadata,
                    );
                    let flat = self.inner.model.infer_host_f32(&request).map_err(runtime_err)?;
                    self.inner.action_array(py, flat)?
                }
                (Some(_), Some(_)) => unreachable!(),
            };
            let out = PyDict::new_bound(py);
            out.set_item("actions", actions)?;
            return Ok(out.into());
        }

        let (mut observation, grids) = self.inner.rgb_observation(
            "ActionRunner.infer",
            rgb_u8,
            layout,
            token_ids,
            image_grid_thw,
        )?;
        observation.action_mask = action_mask
            .map(|value| self.inner.action_mask_tensor(value))
            .transpose()?;
        if let Some(state) = state {
            observation.state = Some(self.inner.state_tensor(state)?);
        }

        let out = PyDict::new_bound(py);
        if profile {
            let (actions, phases) = match (noise, seed) {
                (Some(noise), None) => {
                    let noise_tensor = self.inner.noise_tensor(noise)?;
                    self.inner.run_profiled_provided(
                        py,
                        observation,
                        noise_tensor,
                        grids.as_deref(),
                    )?
                }
                (None, Some(seed)) => self.inner.run_profiled_generated(
                    py,
                    observation,
                    RngKey::new(seed, sequence, draw),
                    grids.as_deref(),
                )?,
                (None, None) => {
                    let rng = self.inner.next_sampling_rng()?;
                    self.inner
                        .run_profiled_generated(py, observation, rng, grids.as_deref())?
                }
                (Some(_), Some(_)) => unreachable!(),
            };
            out.set_item("actions", actions)?;
            out.set_item("profile", phases)?;
        } else {
            let actions = match (noise, seed) {
                (Some(noise), None) => {
                    let noise_tensor = self.inner.noise_tensor(noise)?;
                    self.inner
                        .run_provided(py, observation, noise_tensor, grids.as_deref())?
                }
                (None, Some(seed)) => self.inner.run_generated(
                    py,
                    observation,
                    RngKey::new(seed, sequence, draw),
                    grids.as_deref(),
                )?,
                (None, None) => {
                    let rng = self.inner.next_sampling_rng()?;
                    self.inner
                        .run_generated(py, observation, rng, grids.as_deref())?
                }
                (Some(_), Some(_)) => unreachable!(),
            };
            out.set_item("actions", actions)?;
        }
        Ok(out.into())
    }

    fn __repr__(&self) -> String {
        let [horizon, dim] = self.inner.action_shape();
        format!(
            "ActionRunner(device={}, action=[{}, {}], views={}, image={}, patch={})",
            self.inner.device,
            horizon,
            dim,
            self.inner.contract.num_views,
            self.inner.contract.image_size,
            self.inner.contract.patch_size,
        )
    }
}

#[pymethods]
impl Calibrator {
    #[new]
    fn new(runner: PyRef<'_, ActionRunner>) -> Self {
        Self {
            inner: Rc::clone(&runner.inner),
        }
    }

    /// Stable logical sites required by this model's static-FP8 execution plan.
    fn calibration_plan(&self) -> PyResult<Vec<String>> {
        self.inner.model.calibration_plan().map_err(runtime_err)
    }

    /// Internal native-BF16 activation probe for fixed-shape RGB models.
    #[pyo3(signature = (rgb_u8, layout, token_ids, noise))]
    fn calibrate_rgb(
        &self,
        rgb_u8: PyReadonlyArrayDyn<'_, u8>,
        layout: &str,
        token_ids: PyReadonlyArray1<'_, u32>,
        noise: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<BTreeMap<String, f32>> {
        let (observation, _) =
            self.inner
                .rgb_observation("_Calibrator.calibrate_rgb", rgb_u8, layout, token_ids, None)?;
        let noise = self.inner.noise_tensor(noise)?;
        self.inner
            .model
            .calibration_amax(&VlaRequest::provided(&observation, &noise))
            .map_err(runtime_err)
    }

    /// Internal native-BF16 activation probe for discrete action-token models (π0-FAST).
    #[pyo3(signature = (rgb_u8, layout, token_ids, stop_token=None))]
    fn calibrate_tokens_rgb(
        &self,
        rgb_u8: PyReadonlyArrayDyn<'_, u8>,
        layout: &str,
        token_ids: PyReadonlyArray1<'_, u32>,
        stop_token: Option<u32>,
    ) -> PyResult<BTreeMap<String, f32>> {
        self.inner.action_tokens.ok_or_else(|| {
            PyValueError::new_err(
                "apxinf_py._Calibrator.calibrate_tokens_rgb: loaded model does not produce \
                 discrete action tokens (it is a continuous-action runtime)",
            )
        })?;
        let (observation, _) = self.inner.rgb_observation(
            "_Calibrator.calibrate_tokens_rgb",
            rgb_u8,
            layout,
            token_ids,
            None,
        )?;
        let unused_latent = Tensor::zeros(Shape::new(vec![1, 1]), DType::F32);
        let request = VlaRequest::provided(&observation, &unused_latent);
        self.inner
            .model
            .calibration_amax_stop(&request, stop_token)
            .map_err(runtime_err)
    }

    /// Internal activation probe for processor-produced typed VLA inputs (GR00T).
    #[pyo3(signature = (
        pixel_values,
        image_grid_thw,
        token_ids,
        attention_mask,
        state,
        embodiment_id,
        noise,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calibrate_preprocessed<'py>(
        &self,
        pixel_values: PyReadonlyArray2<'py, f32>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: usize,
        noise: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<BTreeMap<String, f32>> {
        let input = self.inner.preprocessed_vla_input(
            "_Calibrator.calibrate_preprocessed",
            pixel_values,
            image_grid_thw,
            token_ids,
            attention_mask,
            state,
            Some(embodiment_id),
            noise,
        )?;
        let metadata = VlaMetadata {
            attention_mask: Some(&input.attention_mask),
            image_grid_thw: Some(&input.image_grid_thw),
            embodiment_id: input.embodiment_id,
            planning: None,
        };
        self.inner
            .model
            .calibration_amax(&VlaRequest::provided_with_metadata(
                &input.observation,
                &input.latent,
                metadata,
            ))
            .map_err(runtime_err)
    }
}

#[pymethods]
impl ActionDiagnostics {
    #[new]
    fn new(runner: PyRef<'_, ActionRunner>) -> Self {
        Self {
            inner: Rc::clone(&runner.inner),
        }
    }

    /// Build a checkpoint-free pi05 ActionRunner with deterministic random weights.
    /// `device` accepts `cuda:N`, `hip:N`, `dcu:N`, `maca:N`, `metal:N` (`mlx:N`), or `cpu`.
    #[staticmethod]
    #[pyo3(signature = (
        model,
        device="cuda:0",
        model_variant="bf16",
        num_views=2,
        image_size=224,
        action_horizon=10,
        action_dim=32,
        num_flow_steps=10,
        flow_start_time=1.0,
        max_token_len=200,
        calibration=None,
        tactics=None,
        autotune=false,
        seed=0,
        sampling_seed=0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn random(
        model: &str,
        device: &str,
        model_variant: &str,
        num_views: usize,
        image_size: usize,
        action_horizon: usize,
        action_dim: usize,
        num_flow_steps: usize,
        flow_start_time: f32,
        max_token_len: usize,
        calibration: Option<String>,
        tactics: Option<PathBuf>,
        autotune: bool,
        seed: u64,
        sampling_seed: u64,
    ) -> PyResult<ActionRunner> {
        let device = parse_device(device)?;
        let config = Pi05Config {
            num_views,
            image_size,
            action_horizon,
            action_dim,
            num_flow_steps,
            flow_start_time,
            max_token_len,
            ..Pi05Config::default()
        };
        config.validate().map_err(runtime_err)?;

        let (calibration_path, uniform_fp8_scale) = match calibration {
            Some(spec) if spec.starts_with("uniform:") => {
                let scale = spec["uniform:".len()..].parse::<f32>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "apxinf_py.random: invalid uniform FP8 scale in `{spec}`"
                    ))
                })?;
                (None, Some(scale))
            }
            Some(spec) => (Some(PathBuf::from(spec)), None),
            None => (None, None),
        };

        let options = LoadOptions {
            model_name: Some(model.to_owned()),
            model_variant: Some(model_variant.to_owned()),
            text_weight_dtype: None,
            calibration_path,
            tuning_path: tactics,
            autotune,
            config: Some(config),
            synthetic: Some(SyntheticWeights { seed }),
            uniform_fp8_scale,
            ..LoadOptions::default()
        };
        let loaded = AutoModel::load_model(device, Path::new(""), &options).map_err(runtime_err)?;
        let vla = loaded.vla().map_err(runtime_err)?;
        let contract = vla.contract();
        let action_tokens = vla.action_token_shape();
        Ok(ActionRunner {
            inner: Rc::new(ActionRunnerInner {
                model: loaded,
                contract,
                action_tokens,
                device,
                sampling_seed: Cell::new(sampling_seed),
                sampling_draw: Cell::new(0),
                prepared: RefCell::new(None),
            }),
        })
    }

    /// Snapshot contiguous uint8 frames into a one-shot owned RGB holder.
    #[staticmethod]
    fn pack_rgb_u8_frames<'py>(frames: &Bound<'py, PyList>) -> PyResult<PackedRgbU8> {
        if frames.is_empty() || frames.len() > 65_535 {
            return Err(PyValueError::new_err(
                "RGB frame count must be in 1..=65535",
            ));
        }
        let mut arrays = Vec::with_capacity(frames.len());
        for item in frames.iter() {
            let frame = item.extract::<PyReadonlyArray1<'py, u8>>().map_err(|_| {
                PyValueError::new_err("RGB frames must be one-dimensional uint8 arrays")
            })?;
            arrays.push(frame);
        }
        let mut parts = Vec::with_capacity(arrays.len());
        for frame in &arrays {
            parts.push(
                frame
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("RGB frames must be C-contiguous uint8"))?,
            );
        }
        PackedRgbU8::from_slices(&parts)
    }

    /// Reset the implicit device-side sampling stream used when `noise=None`.
    #[pyo3(signature = (seed=None))]
    fn reset_sampling(&self, seed: Option<u64>) {
        if let Some(seed) = seed {
            self.inner.sampling_seed.set(seed);
        }
        self.inner.sampling_draw.set(0);
    }

    /// L0: infer from pre-computed patches.
    #[pyo3(signature = (patches, token_ids, noise=None, action_mask=None))]
    fn infer_patches<'py>(
        &self,
        py: Python<'py>,
        patches: PyReadonlyArray2<'py, f32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        noise: Option<PyReadonlyArrayDyn<'py, f32>>,
        action_mask: Option<PyReadonlyArray2<'py, f32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let expected = [self.inner.patch_rows(), self.inner.patch_width()];
        let shape = patches.shape();
        if shape.len() != 2 || shape[0] != expected[0] || shape[1] != expected[1] {
            return Err(PyValueError::new_err(format!(
                "apxinf_py._ActionDiagnostics.infer_patches: patches expected shape [{}, {}], got {:?}",
                expected[0], expected[1], shape
            )));
        }
        let patch_data = patches.as_slice().map_err(|_| {
            PyValueError::new_err(
                "apxinf_py._ActionDiagnostics.infer_patches: patches must be C-contiguous float32",
            )
        })?;
        let tokens = token_ids
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(
                    "apxinf_py._ActionDiagnostics.infer_patches: token_ids must be C-contiguous uint32",
                )
            })?
            .to_vec();
        self.inner.validate_tokens(&tokens)?;

        let patch_tensor = Tensor::from_f32(Shape::new(vec![expected[0], expected[1]]), patch_data)
            .map_err(runtime_err)?;

        let observation = Observation {
            vision: VisionObservation::Patches(patch_tensor),
            token_ids: tokens,
            state: None,
            action_mask: action_mask
                .map(|value| self.inner.action_mask_tensor(value))
                .transpose()?,
        };
        match noise {
            Some(noise) => {
                let noise_tensor = self.inner.noise_tensor(noise)?;
                self.inner.run_provided(py, observation, noise_tensor, None)
            }
            None => self
                .inner
                .run_generated(py, observation, self.inner.next_sampling_rng()?, None),
        }
    }

    /// L0 seeded variant for runtime tests.
    #[pyo3(signature = (patches, token_ids, seed, sequence=0, draw=0))]
    fn infer_patches_seeded<'py>(
        &self,
        py: Python<'py>,
        patches: PyReadonlyArray2<'py, f32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        seed: u64,
        sequence: u64,
        draw: u64,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let expected = [self.inner.patch_rows(), self.inner.patch_width()];
        let shape = patches.shape();
        if shape.len() != 2 || shape[0] != expected[0] || shape[1] != expected[1] {
            return Err(PyValueError::new_err(format!(
                "apxinf_py._ActionDiagnostics.infer_patches_seeded: patches expected shape [{}, {}], got {:?}",
                expected[0], expected[1], shape
            )));
        }
        let patch_data = patches.as_slice().map_err(|_| {
            PyValueError::new_err(
                "apxinf_py._ActionDiagnostics.infer_patches_seeded: patches must be C-contiguous float32",
            )
        })?;
        let tokens = token_ids
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(
                    "apxinf_py._ActionDiagnostics.infer_patches_seeded: token_ids must be C-contiguous uint32",
                )
            })?
            .to_vec();
        self.inner.validate_tokens(&tokens)?;
        let patch_tensor = Tensor::from_f32(Shape::new(vec![expected[0], expected[1]]), patch_data)
            .map_err(runtime_err)?;
        let observation = Observation {
            vision: VisionObservation::Patches(patch_tensor),
            token_ids: tokens,
            state: None,
            action_mask: None,
        };
        self.inner
            .run_generated(py, observation, RngKey::new(seed, sequence, draw), None)
    }

    /// Internal model-policy bridge for processor-produced typed VLA inputs.
    #[pyo3(signature = (
        pixel_values,
        image_grid_thw,
        token_ids,
        attention_mask,
        state,
        embodiment_id,
        noise,
        *, num_steps=None, max_new_tokens=None, min_new_tokens=0,
        terminator_ids=None, closing_ids=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn infer_preprocessed<'py>(
        &self,
        py: Python<'py>,
        pixel_values: PyReadonlyArray2<'py, f32>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: Option<usize>,
        noise: PyReadonlyArrayDyn<'py, f32>,
        num_steps: Option<usize>,
        max_new_tokens: Option<usize>,
        min_new_tokens: usize,
        terminator_ids: Option<Vec<u32>>,
        closing_ids: Option<Vec<u32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let input = self.inner.preprocessed_vla_input(
            "_ActionDiagnostics.infer_preprocessed",
            pixel_values,
            image_grid_thw,
            token_ids,
            attention_mask,
            state,
            embodiment_id,
            noise,
        )?;
        use apxinf_model::vla::{PlanningOptions, ReasoningOptions};
        let reasoning = match max_new_tokens {
            Some(max_new_tokens) => Some(ReasoningOptions {
                max_new_tokens,
                min_new_tokens,
                terminator_ids: terminator_ids
                    .ok_or_else(|| PyValueError::new_err("reasoning requires terminator_ids"))?,
                closing_ids: closing_ids
                    .ok_or_else(|| PyValueError::new_err("reasoning requires closing_ids"))?,
            }),
            None => {
                if min_new_tokens != 0 || terminator_ids.is_some() || closing_ids.is_some() {
                    return Err(PyValueError::new_err(
                        "reasoning options require max_new_tokens",
                    ));
                }
                None
            }
        };
        let options = PlanningOptions {
            num_steps,
            reasoning,
            raw_rgb_resize: None,
        };
        let metadata = VlaMetadata {
            attention_mask: Some(&input.attention_mask),
            image_grid_thw: Some(&input.image_grid_thw),
            embodiment_id: input.embodiment_id,
            planning: (options.num_steps.is_some() || options.reasoning.is_some())
                .then_some(&options),
        };
        let request =
            VlaRequest::provided_with_metadata(&input.observation, &input.latent, metadata);
        let flat = self.inner.model.infer_host_f32(&request).map_err(runtime_err)?;
        self.inner.action_array(py, flat)
    }

    /// Internal variable-grid NHWC RGB bridge.
    #[pyo3(signature = (
        rgb_u8, image_grid_thw, token_ids, attention_mask, state,
        embodiment_id, noise, *, num_steps=None, max_new_tokens=None,
        min_new_tokens=0, terminator_ids=None, closing_ids=None,
        raw_resize_frames=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn infer_resized_rgb<'py>(
        &self,
        py: Python<'py>,
        rgb_u8: PyReadonlyArray1<'py, u8>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: Option<usize>,
        noise: PyReadonlyArrayDyn<'py, f32>,
        num_steps: Option<usize>,
        max_new_tokens: Option<usize>,
        min_new_tokens: usize,
        terminator_ids: Option<Vec<u32>>,
        closing_ids: Option<Vec<u32>>,
        raw_resize_frames: Option<PyReadonlyArray2<'py, u32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let rgb = rgb_u8
            .as_slice()
            .map_err(|_| {
                PyValueError::new_err(
                    "_ActionDiagnostics.infer_resized_rgb: RGB must be contiguous uint8",
                )
            })?
            .to_vec();
        self.inner.infer_resized_rgb_owned(
            py,
            rgb,
            image_grid_thw,
            token_ids,
            attention_mask,
            state,
            embodiment_id,
            noise,
            num_steps,
            max_new_tokens,
            min_new_tokens,
            terminator_ids,
            closing_ids,
            raw_resize_frames,
        )
    }

    /// Internal variable-grid NHWC RGB bridge consuming a one-shot `_PackedRgbU8` holder.
    #[pyo3(signature = (
        packed, image_grid_thw, token_ids, attention_mask, state,
        embodiment_id, noise, *, num_steps=None, max_new_tokens=None,
        min_new_tokens=0, terminator_ids=None, closing_ids=None,
        raw_resize_frames=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn infer_resized_rgb_packed<'py>(
        &self,
        py: Python<'py>,
        mut packed: PyRefMut<'py, PackedRgbU8>,
        image_grid_thw: PyReadonlyArray2<'py, u32>,
        token_ids: PyReadonlyArray1<'py, u32>,
        attention_mask: PyReadonlyArray1<'py, u8>,
        state: PyReadonlyArrayDyn<'py, f32>,
        embodiment_id: Option<usize>,
        noise: PyReadonlyArrayDyn<'py, f32>,
        num_steps: Option<usize>,
        max_new_tokens: Option<usize>,
        min_new_tokens: usize,
        terminator_ids: Option<Vec<u32>>,
        closing_ids: Option<Vec<u32>>,
        raw_resize_frames: Option<PyReadonlyArray2<'py, u32>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let rgb = packed.take_bytes()?;
        drop(packed);
        self.inner.infer_resized_rgb_owned(
            py,
            rgb,
            image_grid_thw,
            token_ids,
            attention_mask,
            state,
            embodiment_id,
            noise,
            num_steps,
            max_new_tokens,
            min_new_tokens,
            terminator_ids,
            closing_ids,
            raw_resize_frames,
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod rgb_resize;

#[pymodule]
fn apxinf_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    module.add_function(wrap_pyfunction!(rgb_resize::_resize_libero_camera_pair, module)?)?;
    #[cfg(feature = "cuda")]
    module.add(
        "QWEN_DRIVE_FIXED_SCENE_TOKENS",
        apxinf_model::qwen_drive::FIXED_SCENE_TOKENS,
    )?;
    module.add_class::<ActionRunner>()?;
    module.add_class::<ActionContract>()?;
    module.add_class::<Calibrator>()?;
    module.add_class::<ActionDiagnostics>()?;
    module.add_class::<SpeechRunner>()?;
    module.add_class::<AsrRunner>()?;
    module.add_class::<DecisionRunner>()?;
    module.add_class::<PackedRgbU8>()?;
    module.add_class::<HfTokenizer>()?;
    module.add_class::<PySentencePieceTokenizer>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::PyArrayMethods;

    #[test]
    fn supplied_noise_preserves_joint_geometry_and_legacy_batches() {
        use numpy::ndarray::{ArrayD, IxDyn};
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let joint_shape = [1, 16, 9, 28, 28];
            let joint = ArrayD::<f32>::zeros(IxDyn(&joint_shape)).into_pyarray_bound(py);
            let tensor = supplied_latent_tensor(joint.readonly(), &joint_shape, false).unwrap();
            assert_eq!(tensor.shape().dims(), &joint_shape);
            assert!(supplied_latent_tensor(joint.readonly(), &[16, 7], true).is_err());

            let action = ArrayD::<f32>::zeros(IxDyn(&[16, 7])).into_pyarray_bound(py);
            assert!(supplied_latent_tensor(action.readonly(), &[16, 7], false).is_ok());
            assert!(supplied_latent_tensor(action.readonly(), &joint_shape, true).is_err());
            let batch = ArrayD::<f32>::zeros(IxDyn(&[1, 16, 7])).into_pyarray_bound(py);
            assert!(supplied_latent_tensor(batch.readonly(), &[16, 7], true).is_ok());
            assert!(supplied_latent_tensor(batch.readonly(), &[16, 7], false).is_err());
        });
    }

    #[test]
    fn supplied_noise_rejects_nonfinite_and_noncontiguous_arrays() {
        use numpy::ndarray::{ArrayD, IxDyn};
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let invalid = ArrayD::<f32>::from_elem(IxDyn(&[16, 7]), f32::NAN)
                .into_pyarray_bound(py);
            assert!(supplied_latent_tensor(invalid.readonly(), &[16, 7], false).is_err());
            let strided = ArrayD::<f32>::zeros(IxDyn(&[7, 16]))
                .reversed_axes()
                .into_pyarray_bound(py);
            assert!(supplied_latent_tensor(strided.readonly(), &[16, 7], false).is_err());
        });
    }

    mod decision {
        use super::*;
        use apxinf_model::{
            CodeDecisionRuntime, DecisionModel, DecisionOutput, DecisionSchema, DecisionScore,
            LlmCapabilities, SchemaDecisionAnswer, SchemaDecisionOutput, SchemaDecisionRuntime,
            SchemaDecisionScore,
        };

        const REQUEST: &str = include_str!("../../../verification/fixtures/decision/schema.json");

        struct StubCodeRuntime {
            output: Option<apxinf_core::Result<DecisionOutput>>,
        }

        impl CodeDecisionRuntime for StubCodeRuntime {
            fn capabilities(&self) -> LlmCapabilities {
                LlmCapabilities::TEXT_ONLY
            }

            fn decide(&mut self, input: DecisionInput<'_>) -> apxinf_core::Result<DecisionOutput> {
                assert_eq!(input.token_ids, [17, 42]);
                assert!(input.image.is_none());
                assert_eq!(input.candidate_count, 2);
                self.output.take().expect("unexpected inference call")
            }

            fn code_names(&self) -> &[String] {
                &[]
            }

            fn token_ids(&self) -> &[u32] {
                &[]
            }
        }

        struct StubSchemaRuntime {
            schema: DecisionSchema,
            output: Option<apxinf_core::Result<SchemaDecisionOutput>>,
        }

        impl SchemaDecisionRuntime for StubSchemaRuntime {
            fn capabilities(&self) -> LlmCapabilities {
                LlmCapabilities::TEXT_ONLY
            }

            fn decide_schema(
                &mut self,
                schema: &DecisionSchema,
            ) -> apxinf_core::Result<SchemaDecisionOutput> {
                assert_eq!(*schema, self.schema);
                assert_eq!(
                    schema
                        .questions
                        .iter()
                        .map(|question| question.id.as_str())
                        .collect::<Vec<_>>(),
                    ["zeta", "alpha"]
                );
                self.output.take().expect("unexpected schema call")
            }
        }

        fn schema_runner(output: apxinf_core::Result<SchemaDecisionOutput>) -> DecisionRunner {
            DecisionRunner {
                model: LoadedModel::Decision(DecisionModel::Schema(Box::new(StubSchemaRuntime {
                    schema: DecisionSchema::from_json(REQUEST).unwrap(),
                    output: Some(output),
                }))),
                device: Device::Cpu,
                model_path: PathBuf::from("/unused-checkpoint"),
            }
        }

        fn code_runner(output: apxinf_core::Result<DecisionOutput>) -> DecisionRunner {
            DecisionRunner {
                model: LoadedModel::Decision(DecisionModel::Code(Box::new(StubCodeRuntime {
                    output: Some(output),
                }))),
                device: Device::Cpu,
                model_path: PathBuf::from("/unused-checkpoint"),
            }
        }

        fn schema_output() -> SchemaDecisionOutput {
            SchemaDecisionOutput {
                answers: vec![
                    SchemaDecisionAnswer {
                        question_id: "zeta".into(),
                        selected_index: 1,
                        scores: vec![
                            SchemaDecisionScore {
                                code: "go".into(),
                                probability: 0.25,
                            },
                            SchemaDecisionScore {
                                code: "stay".into(),
                                probability: 0.75,
                            },
                        ],
                    },
                    SchemaDecisionAnswer {
                        question_id: "alpha".into(),
                        selected_index: 1,
                        scores: vec![
                            SchemaDecisionScore {
                                code: "low".into(),
                                probability: 0.125,
                            },
                            SchemaDecisionScore {
                                code: "medium".into(),
                                probability: 0.5,
                            },
                            SchemaDecisionScore {
                                code: "high".into(),
                                probability: 0.375,
                            },
                        ],
                    },
                ],
            }
        }

        #[test]
        fn schema_dispatch_preserves_question_order_and_scores() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let runner = Py::new(py, schema_runner(Ok(schema_output()))).unwrap();
                let kwargs = PyDict::new_bound(py);
                kwargs.set_item("request_json", REQUEST).unwrap();
                let result = runner
                    .bind(py)
                    .call_method("decide_schema", (), Some(&kwargs))
                    .unwrap();
                let locals = PyDict::new_bound(py);
                locals.set_item("result", result).unwrap();
                py.run_bound(
                    "assert result == {'answers': [\n\
                        {'question_id': 'zeta', 'selected_index': 1, 'scores': [\n\
                            {'code': 'go', 'token_id': None, 'probability': 0.25},\n\
                            {'code': 'stay', 'token_id': None, 'probability': 0.75}]},\n\
                        {'question_id': 'alpha', 'selected_index': 1, 'scores': [\n\
                            {'code': 'low', 'token_id': None, 'probability': 0.125},\n\
                            {'code': 'medium', 'token_id': None, 'probability': 0.5},\n\
                            {'code': 'high', 'token_id': None, 'probability': 0.375}]}]}",
                    None,
                    Some(&locals),
                )
                .unwrap();
            });
        }

        #[test]
        fn encoded_decision_keeps_existing_output() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let output = DecisionOutput {
                    selected_index: 1,
                    scores: vec![
                        DecisionScore {
                            code: "A".into(),
                            token_id: 101,
                            probability: 0.25,
                        },
                        DecisionScore {
                            code: "B".into(),
                            token_id: 102,
                            probability: 0.75,
                        },
                    ],
                };
                let runner = Py::new(py, code_runner(Ok(output))).unwrap();
                let token_ids = vec![17u32, 42].into_pyarray_bound(py);
                let result = runner
                    .bind(py)
                    .call_method1("decide", (token_ids, 2))
                    .unwrap();
                let locals = PyDict::new_bound(py);
                locals.set_item("result", result).unwrap();
                py.run_bound(
                    "assert result == {'selected_index': 1, 'scores': [\n\
                        {'code': 'A', 'token_id': 101, 'probability': 0.25},\n\
                        {'code': 'B', 'token_id': 102, 'probability': 0.75}]}",
                    None,
                    Some(&locals),
                )
                .unwrap();
            });
        }

        #[test]
        fn decision_protocol_rejects_the_wrong_python_method() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let schema = Py::new(py, schema_runner(Ok(schema_output()))).unwrap();
                let token_ids = vec![17u32, 42].into_pyarray_bound(py);
                let error = schema
                    .bind(py)
                    .call_method1("decide", (token_ids, 2))
                    .unwrap_err();
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                assert!(
                    error
                        .to_string()
                        .contains("decision model takes schema requests, not encoded prompts"),
                    "{error}"
                );

                let code = Py::new(
                    py,
                    code_runner(Err(apxinf_core::Error::Other(
                        "unexpected code inference".into(),
                    ))),
                )
                .unwrap();
                let error = code
                    .bind(py)
                    .call_method1("decide_schema", (REQUEST,))
                    .unwrap_err();
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                assert!(
                    error
                        .to_string()
                        .contains("decision model takes encoded prompts, not schema requests"),
                    "{error}"
                );
            });
        }

        #[test]
        fn schema_errors_reach_python() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let runner = Py::new(
                    py,
                    schema_runner(Err(apxinf_core::Error::Other(
                        "schema rejected by runtime".into(),
                    ))),
                )
                .unwrap();
                for invalid in [
                    "not JSON",
                    r#"{"state": {}, "questions": {}}"#,
                    r#"{"state": {}, "questions": {"q": {"type": "choice"}, "q": {"type": "score"}}}"#,
                    r#"{"state": {}, "questions": {"q": {"type": "choice", "unknown": true}}}"#,
                ] {
                    let error = runner
                        .bind(py)
                        .call_method1("decide_schema", (invalid,))
                        .unwrap_err();
                    assert!(error.is_instance_of::<PyValueError>(py), "{error}");
                    assert!(error.to_string().contains("decision request:"), "{error}");
                }
                let error = runner
                    .bind(py)
                    .call_method1("decide_schema", (REQUEST,))
                    .unwrap_err();
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                assert!(
                    error.to_string().contains("schema rejected by runtime"),
                    "{error}"
                );
            });
        }
    }

    #[test]
    fn parses_device_forms() {
        assert!(matches!(parse_device("cuda").unwrap(), Device::Cuda(0)));
        assert!(matches!(parse_device("hip").unwrap(), Device::Hip(0)));
        assert!(matches!(parse_device("hip:2").unwrap(), Device::Hip(2)));
        assert_eq!(parse_device("dcu").unwrap(), Device::Dcu(0));
        assert_eq!(parse_device("dcu:2").unwrap(), Device::Dcu(2));
        assert!(parse_device("dcu:-1").is_err());
        assert_eq!(parse_device("maca").unwrap(), Device::Maca(0));
        assert_eq!(parse_device("maca:2").unwrap(), Device::Maca(2));
        assert!(parse_device("maca:-1").is_err());
        assert!(matches!(parse_device("cuda:1").unwrap(), Device::Cuda(1)));
        assert!(matches!(parse_device("cpu").unwrap(), Device::Cpu));
        assert_eq!(parse_device("metal").unwrap(), Device::Metal(0));
        assert_eq!(parse_device("metal:1").unwrap(), Device::Metal(1));
        assert_eq!(parse_device("mlx:0").unwrap(), Device::Metal(0));
        assert!(parse_device("metal:").is_err());
        assert!(parse_device("mlx:-1").is_err());
        assert!(parse_device("tpu").is_err());
        assert!(parse_device("cuda:x").is_err());
    }

    #[test]
    fn parses_precision_forms() {
        assert_eq!(parse_precision("auto").unwrap(), ModelPrecision::Auto);
        assert_eq!(parse_precision("fp8").unwrap(), ModelPrecision::Fp8);
        assert_eq!(parse_precision("bf16").unwrap(), ModelPrecision::Bf16);
        assert_eq!(parse_precision("int8").unwrap(), ModelPrecision::W8A8);
        assert_eq!(parse_precision("w8a8").unwrap(), ModelPrecision::W8A8);
        assert!(parse_precision("fp4").is_err());
    }

    #[test]
    fn parses_layout_forms() {
        assert_eq!(parse_layout("nhwc").unwrap(), ImageLayout::Nhwc);
        assert_eq!(parse_layout("nchw").unwrap(), ImageLayout::Nchw);
        assert!(parse_layout("hwcn").is_err());
    }

    #[test]
    fn missing_config_falls_back_to_default() {
        let config = load_config(Path::new("/nonexistent/checkpoint")).unwrap();
        assert_eq!(config, Pi05Config::default());
    }

    #[test]
    fn packed_rgb_snapshots_and_consumes_once() {
        let mut first = vec![1u8, 2, 3];
        let second = vec![4u8, 5];
        let mut holder = PackedRgbU8::from_slices(&[&first, &second]).unwrap();
        first[0] = 99;
        assert_eq!(holder.take_bytes().unwrap(), vec![1, 2, 3, 4, 5]);
        assert!(holder.take_bytes().is_err());
    }

    #[test]
    fn packed_rgb_rejects_empty_and_excess_frames() {
        assert!(PackedRgbU8::from_slices(&[]).is_err());
        assert!(PackedRgbU8::from_slices(&[&[]]).is_err());
        let part = &[1u8][..];
        assert!(PackedRgbU8::from_slices(&vec![part; 65_536]).is_err());
    }

    #[test]
    fn speech_runner_from_pretrained_accepts_str_and_pathlike_and_rejects_non_path() {
        use pyo3::exceptions::PyTypeError;
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let cls = py.get_type_bound::<SpeechRunner>();
            let pathlib = py.import_bound("pathlib").unwrap();
            let missing_str = "/nonexistent/apxinf-speech-checkpoint";
            let missing_path = pathlib.call_method1("Path", (missing_str,)).unwrap();

            let ns = PyDict::new_bound(py);
            py.run_bound(
                "class CustomPath:\n    def __init__(self, value):\n        self._value = value\n    def __fspath__(self):\n        return self._value\ncustom_path = CustomPath('/nonexistent/apxinf-speech-checkpoint')\n",
                None,
                Some(&ns),
            )
            .unwrap();
            let custom_path = ns.get_item("custom_path").unwrap().unwrap();

            let kwargs = PyDict::new_bound(py);
            kwargs.set_item("device", "cpu").unwrap();
            for arg in [
                missing_str.into_py(py),
                missing_path.into_py(py),
                custom_path.into_py(py),
            ] {
                let err = cls
                    .call_method("from_pretrained", (arg,), Some(&kwargs))
                    .unwrap_err();
                assert!(err.is_instance_of::<PyRuntimeError>(py), "{err}");
            }

            let err = cls
                .call_method("from_pretrained", (123i64,), Some(&kwargs))
                .unwrap_err();
            assert!(err.is_instance_of::<PyTypeError>(py), "{err}");
        });
    }

    #[test]
    fn model_runner_load_assets_accepts_str_and_path_dicts_and_rejects_non_dict_or_bad_values() {
        use pyo3::exceptions::PyTypeError;
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let cls = py.get_type_bound::<ActionRunner>();
            let pathlib = py.import_bound("pathlib").unwrap();
            let types_mod = py.import_bound("types").unwrap();
            let path_obj = pathlib.call_method1("Path", ("/tmp/norm.json",)).unwrap();

            let str_assets = PyDict::new_bound(py);
            str_assets.set_item("norm", "/tmp/norm.json").unwrap();

            let path_assets = PyDict::new_bound(py);
            path_assets.set_item("norm", &path_obj).unwrap();

            let mixed_assets = PyDict::new_bound(py);
            mixed_assets.set_item("a", "/tmp/a.json").unwrap();
            mixed_assets.set_item("b", &path_obj).unwrap();

            for assets in [
                str_assets.into_py(py),
                path_assets.into_py(py),
                mixed_assets.into_py(py),
                py.None(),
            ] {
                let kwargs = PyDict::new_bound(py);
                kwargs.set_item("device", "cpu").unwrap();
                kwargs.set_item("assets", assets).unwrap();
                let err = cls
                    .call_method(
                        "load",
                        ("pi05", "/nonexistent/apxinf-model"),
                        Some(&kwargs),
                    )
                    .unwrap_err();
                assert!(err.is_instance_of::<PyRuntimeError>(py), "{err}");
            }

            let mapping_src = PyDict::new_bound(py);
            mapping_src.set_item("norm", "/tmp/norm.json").unwrap();
            let mapping_proxy = types_mod
                .call_method1("MappingProxyType", (mapping_src,))
                .unwrap();

            let bad_value = PyDict::new_bound(py);
            bad_value.set_item("norm", 123i64).unwrap();

            let bad_key = PyDict::new_bound(py);
            bad_key.set_item(1i64, "/tmp/norm.json").unwrap();

            for assets in [
                mapping_proxy.into_py(py),
                bad_value.into_py(py),
                bad_key.into_py(py),
            ] {
                let kwargs = PyDict::new_bound(py);
                kwargs.set_item("device", "cpu").unwrap();
                kwargs.set_item("assets", assets).unwrap();
                let err = cls
                    .call_method(
                        "load",
                        ("pi05", "/nonexistent/apxinf-model"),
                        Some(&kwargs),
                    )
                    .unwrap_err();
                assert!(err.is_instance_of::<PyTypeError>(py), "{err}");
            }
        });
    }
}
