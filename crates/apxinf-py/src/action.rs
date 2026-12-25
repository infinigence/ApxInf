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
use apxinf_model::{
    AutoModel, ExecutionMode, ImageLayout, InferenceSpec, LoadOptions, LoadedModel, Observation,
    Pi05Config, PreparationStatus, PreparedInference, SyntheticWeights, VisionObservation,
    VlaContract, VlaMetadata, VlaRequest,
};

use crate::{parse_device, parse_execution_policy, parse_layout, parse_precision, runtime_err};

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
pub(crate) struct PackedRgbU8 {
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

    /// Execute through a matching explicitly prepared plan when present; otherwise
    /// release any stale prepared plan before delegating to implicit runtime inference
    /// so two plans are never retained simultaneously.
    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> apxinf_core::Result<Vec<f32>> {
        let use_prepared = request.metadata.image_grid_thw.is_none()
            && self
                .prepared
                .borrow()
                .as_ref()
                .is_some_and(|plan| plan.spec().matches(request.observation));
        if use_prepared {
            let plan_ref = self.prepared.borrow();
            let plan = plan_ref.as_ref().expect("checked prepared plan");
            let action = plan.run(request)?;
            return self.model.action()?.action_to_host_f32(&action);
        }
        if self.prepared.borrow().is_some() {
            self.prepared.replace(None);
        }
        self.model.infer_host_f32(request)
    }

    /// Profiled counterpart to [`Self::infer_host_f32`]. Runtimes that do not
    /// expose phase profiling fail immediately without evicting an explicit plan
    /// or disturbing the caller's selected policy.
    fn infer_host_f32_profiled(
        &self,
        request: &VlaRequest<'_>,
    ) -> apxinf_core::Result<(Vec<f32>, BTreeMap<String, f64>)> {
        let vla = self.model.vla()?;
        if !vla.supports_profiling() {
            return vla.infer_host_f32_profiled(request);
        }
        let use_prepared = request.metadata.image_grid_thw.is_none()
            && self
                .prepared
                .borrow()
                .as_ref()
                .is_some_and(|plan| plan.spec().matches(request.observation));
        if use_prepared {
            let plan_ref = self.prepared.borrow();
            let plan = plan_ref.as_ref().expect("checked prepared plan");
            let (action, profile) = plan.run_profiled(request)?;
            return Ok((vla.action_to_host_f32(&action)?, profile));
        }
        request.observation.validate()?;
        if self.prepared.borrow().is_some() {
            self.prepared.replace(None);
        }
        vla.infer_host_f32_profiled(request)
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
        let flat = self.infer_host_f32(&request).map_err(runtime_err)?;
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
        let flat = self.infer_host_f32(&request).map_err(runtime_err)?;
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
        let (flat, profile) = self.infer_host_f32_profiled(&request).map_err(runtime_err)?;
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
        let (flat, profile) = self.infer_host_f32_profiled(&request).map_err(runtime_err)?;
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
        let execution_mode = match self.inner.prepared.borrow().as_ref().map(|p| p.status()) {
            Some(PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                ..
            }) => "graph",
            Some(PreparationStatus::Ready {
                mode: ExecutionMode::Eager,
                ..
            }) => "eager",
            Some(PreparationStatus::Invalidated) => "invalidated",
            Some(PreparationStatus::RuntimeManaged) | None => vla.execution_mode(),
        };
        Ok(ActionContract {
            device: self.inner.device.to_string(),
            model_variant: vla.model_variant().map(str::to_owned),
            execution_mode: execution_mode.to_owned(),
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
                vla.clear_prepared().map_err(runtime_err)?;
                self.inner.prepared.replace(None);
                Ok(())
            }
            Some(token_count) => {
                let spec = InferenceSpec {
                    token_count,
                    image_layout: image_layout.map(parse_layout).transpose()?,
                };
                spec.validate().map_err(runtime_err)?;
                let policy = parse_execution_policy(policy)?;
                vla.clear_prepared().map_err(runtime_err)?;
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
                    let flat = self.inner.infer_host_f32(&request).map_err(runtime_err)?;
                    self.inner.action_array(py, flat)?
                }
                (None, Some(seed)) => {
                    let request = VlaRequest::generated_with_metadata(
                        &observation,
                        RngKey::new(seed, sequence, draw),
                        metadata,
                    );
                    let flat = self.inner.infer_host_f32(&request).map_err(runtime_err)?;
                    self.inner.action_array(py, flat)?
                }
                (None, None) => {
                    let request = VlaRequest::generated_with_metadata(
                        &observation,
                        self.inner.next_sampling_rng()?,
                        metadata,
                    );
                    let flat = self.inner.infer_host_f32(&request).map_err(runtime_err)?;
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

    #[test]
    fn action_runner_infer_reuses_saved_prepared_plan_and_never_holds_two_plans() {
        use apxinf_model::{Action, ActionRuntime, ExecutionPolicy};

        #[derive(Default)]
        struct Stats {
            prepare_policies: Vec<ExecutionPolicy>,
            prepared_run_count: usize,
            implicit_infer_count: usize,
            clear_count: usize,
            live_plans: usize,
            max_live_plans: usize,
        }

        struct RecordingPlan {
            spec: InferenceSpec,
            mode: ExecutionMode,
            stats: Rc<RefCell<Stats>>,
        }

        impl Drop for RecordingPlan {
            fn drop(&mut self) {
                let mut stats = self.stats.borrow_mut();
                stats.live_plans = stats.live_plans.saturating_sub(1);
            }
        }

        impl PreparedInference for RecordingPlan {
            fn spec(&self) -> &InferenceSpec {
                &self.spec
            }

            fn status(&self) -> PreparationStatus {
                PreparationStatus::Ready {
                    mode: self.mode,
                    fallback_reason: None,
                }
            }

            fn run(&self, _request: &VlaRequest<'_>) -> apxinf_core::Result<Action> {
                self.stats.borrow_mut().prepared_run_count += 1;
                Ok(Action::new(Tensor::from_f32(
                    Shape::new(vec![2, 3]),
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                )?))
            }
        }

        struct RecordingRuntime {
            contract: VlaContract,
            stats: Rc<RefCell<Stats>>,
        }

        impl ActionRuntime for RecordingRuntime {
            fn contract(&self) -> VlaContract {
                self.contract
            }

            fn infer(&self, _request: &VlaRequest<'_>) -> apxinf_core::Result<Action> {
                let mut stats = self.stats.borrow_mut();
                stats.implicit_infer_count += 1;
                stats.max_live_plans = stats.max_live_plans.max(stats.live_plans + 1);
                Ok(Action::new(Tensor::from_f32(
                    Shape::new(vec![2, 3]),
                    &[9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
                )?))
            }

            fn prepare(
                &self,
                spec: &InferenceSpec,
            ) -> apxinf_core::Result<Box<dyn PreparedInference>> {
                self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
            }

            fn prepare_with_policy(
                &self,
                spec: &InferenceSpec,
                policy: ExecutionPolicy,
            ) -> apxinf_core::Result<Box<dyn PreparedInference>> {
                let mut stats = self.stats.borrow_mut();
                stats.prepare_policies.push(policy);
                stats.live_plans += 1;
                stats.max_live_plans = stats.max_live_plans.max(stats.live_plans);
                let mode = match policy {
                    ExecutionPolicy::Eager => ExecutionMode::Eager,
                    ExecutionPolicy::PreferGraph | ExecutionPolicy::RequireGraph => {
                        ExecutionMode::Graph
                    }
                };
                Ok(Box::new(RecordingPlan {
                    spec: *spec,
                    mode,
                    stats: Rc::clone(&self.stats),
                }))
            }

            fn clear_prepared(&self) -> apxinf_core::Result<()> {
                self.stats.borrow_mut().clear_count += 1;
                Ok(())
            }

            fn execution_mode(&self) -> &'static str {
                "unprepared"
            }

            fn infer_host_f32(&self, request: &VlaRequest<'_>) -> apxinf_core::Result<Vec<f32>> {
                let action = self.infer(request)?;
                self.action_to_host_f32(&action)
            }
        }

        let contract = VlaContract {
            action_shape: [2, 3],
            patch_shape: [8, 12],
            max_token_len: 16,
            num_views: 2,
            image_size: 4,
            patch_size: 2,
            accepts_rgb_u8: true,
        };
        let stats = Rc::new(RefCell::new(Stats::default()));
        let runner = ActionRunner {
            inner: Rc::new(ActionRunnerInner {
                model: LoadedModel::Action(Box::new(RecordingRuntime {
                    contract,
                    stats: Rc::clone(&stats),
                })),
                contract,
                action_tokens: None,
                device: Device::Cpu,
                sampling_seed: Cell::new(0),
                sampling_draw: Cell::new(0),
                prepared: RefCell::new(None),
            }),
        };

        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            use numpy::ndarray::Array4;

            let py_runner = Py::new(py, runner).unwrap();
            let bound_runner = py_runner.bind(py);
            let kwargs = PyDict::new_bound(py);
            kwargs.set_item("policy", "eager").unwrap();
            bound_runner
                .call_method("prepare", (4usize, "nhwc"), Some(&kwargs))
                .unwrap();

            let snap = bound_runner.call_method0("contract").unwrap();
            let mode: String = snap.getattr("execution_mode").unwrap().extract().unwrap();
            assert_eq!(mode, "eager");
            assert_eq!(stats.borrow().prepare_policies, vec![ExecutionPolicy::Eager]);
            assert_eq!(stats.borrow().live_plans, 1);

            let rgb = Array4::<u8>::zeros((2, 4, 4, 3)).into_pyarray_bound(py);
            let tokens4 = Array1::<u32>::from_vec(vec![1, 2, 3, 4]).into_pyarray_bound(py);
            for _ in 0..2 {
                let out = bound_runner
                    .call_method("infer", (&rgb, "nhwc", &tokens4), None)
                    .unwrap();
                let actions = out
                    .get_item("actions")
                    .unwrap()
                    .extract::<PyReadonlyArray2<'_, f32>>()
                    .unwrap();
                assert_eq!(actions.as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            }
            {
                let s = stats.borrow();
                assert_eq!(s.prepared_run_count, 2);
                assert_eq!(s.implicit_infer_count, 0);
                assert_eq!(s.prepare_policies.len(), 1);
                assert_eq!(s.max_live_plans, 1);
            }

            // Different shape drops the saved prepared plan before delegating to implicit infer.
            let tokens6 = Array1::<u32>::from_vec(vec![1, 2, 3, 4, 5, 6]).into_pyarray_bound(py);
            let out = bound_runner
                .call_method("infer", (&rgb, "nhwc", &tokens6), None)
                .unwrap();
            let actions = out
                .get_item("actions")
                .unwrap()
                .extract::<PyReadonlyArray2<'_, f32>>()
                .unwrap();
            assert_eq!(actions.as_slice().unwrap(), &[9.0; 6]);
            {
                let s = stats.borrow();
                assert_eq!(s.live_plans, 0);
                assert_eq!(s.implicit_infer_count, 1);
                assert_eq!(s.max_live_plans, 1);
            }

            // Re-prepare then explicit clear releases saved plan and calls clear_prepared.
            bound_runner
                .call_method("prepare", (4usize, "nhwc"), Some(&kwargs))
                .unwrap();
            assert_eq!(stats.borrow().live_plans, 1);
            let clear_before = stats.borrow().clear_count;
            bound_runner
                .call_method("prepare", (py.None(),), None)
                .unwrap();
            assert_eq!(stats.borrow().live_plans, 0);
            assert_eq!(stats.borrow().clear_count, clear_before + 1);
        });
    }

    #[test]
    fn action_runner_profile_preserves_prepared_plan_on_unsupported_and_reuses_when_supported() {
        use apxinf_model::{Action, ActionRuntime, ExecutionPolicy};

        #[derive(Default)]
        struct Stats {
            prepare_policies: Vec<ExecutionPolicy>,
            prepared_run_count: usize,
            prepared_profiled_run_count: usize,
            implicit_infer_count: usize,
            implicit_profiled_count: usize,
            live_plans: usize,
            max_live_plans: usize,
        }

        struct ProfilingPlan {
            spec: InferenceSpec,
            mode: ExecutionMode,
            supports_profiling: bool,
            stats: Rc<RefCell<Stats>>,
        }

        impl Drop for ProfilingPlan {
            fn drop(&mut self) {
                let mut stats = self.stats.borrow_mut();
                stats.live_plans = stats.live_plans.saturating_sub(1);
            }
        }

        impl PreparedInference for ProfilingPlan {
            fn spec(&self) -> &InferenceSpec {
                &self.spec
            }

            fn status(&self) -> PreparationStatus {
                PreparationStatus::Ready {
                    mode: self.mode,
                    fallback_reason: None,
                }
            }

            fn run(&self, _request: &VlaRequest<'_>) -> apxinf_core::Result<Action> {
                self.stats.borrow_mut().prepared_run_count += 1;
                Ok(Action::new(Tensor::from_f32(
                    Shape::new(vec![2, 3]),
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                )?))
            }

            fn run_profiled(
                &self,
                _request: &VlaRequest<'_>,
            ) -> apxinf_core::Result<(Action, BTreeMap<String, f64>)> {
                if !self.supports_profiling {
                    return Err(apxinf_core::Error::Other(
                        "this action runtime does not expose phase profiling".into(),
                    ));
                }
                self.stats.borrow_mut().prepared_profiled_run_count += 1;
                let mut profile = BTreeMap::new();
                profile.insert("plan_eager_ms".to_string(), 1.5);
                Ok((
                    Action::new(Tensor::from_f32(
                        Shape::new(vec![2, 3]),
                        &[2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                    )?),
                    profile,
                ))
            }
        }

        struct ProfilingRuntime {
            contract: VlaContract,
            supports_profiling: bool,
            stats: Rc<RefCell<Stats>>,
        }

        impl ActionRuntime for ProfilingRuntime {
            fn contract(&self) -> VlaContract {
                self.contract
            }

            fn infer(&self, _request: &VlaRequest<'_>) -> apxinf_core::Result<Action> {
                self.stats.borrow_mut().implicit_infer_count += 1;
                Ok(Action::new(Tensor::from_f32(
                    Shape::new(vec![2, 3]),
                    &[9.0; 6],
                )?))
            }

            fn prepare(
                &self,
                spec: &InferenceSpec,
            ) -> apxinf_core::Result<Box<dyn PreparedInference>> {
                self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
            }

            fn prepare_with_policy(
                &self,
                spec: &InferenceSpec,
                policy: ExecutionPolicy,
            ) -> apxinf_core::Result<Box<dyn PreparedInference>> {
                let mut stats = self.stats.borrow_mut();
                stats.prepare_policies.push(policy);
                stats.live_plans += 1;
                stats.max_live_plans = stats.max_live_plans.max(stats.live_plans);
                let mode = match policy {
                    ExecutionPolicy::Eager => ExecutionMode::Eager,
                    ExecutionPolicy::PreferGraph | ExecutionPolicy::RequireGraph => {
                        ExecutionMode::Graph
                    }
                };
                Ok(Box::new(ProfilingPlan {
                    spec: *spec,
                    mode,
                    supports_profiling: self.supports_profiling,
                    stats: Rc::clone(&self.stats),
                }))
            }

            fn clear_prepared(&self) -> apxinf_core::Result<()> {
                Ok(())
            }

            fn execution_mode(&self) -> &'static str {
                "unprepared"
            }

            fn infer_host_f32(&self, request: &VlaRequest<'_>) -> apxinf_core::Result<Vec<f32>> {
                let action = self.infer(request)?;
                self.action_to_host_f32(&action)
            }

            fn supports_profiling(&self) -> bool {
                self.supports_profiling
            }

            fn infer_host_f32_profiled(
                &self,
                _request: &VlaRequest<'_>,
            ) -> apxinf_core::Result<(Vec<f32>, BTreeMap<String, f64>)> {
                if !self.supports_profiling {
                    return Err(apxinf_core::Error::Other(
                        "this action runtime does not expose phase profiling".into(),
                    ));
                }
                self.stats.borrow_mut().implicit_profiled_count += 1;
                let mut profile = BTreeMap::new();
                profile.insert("implicit_ms".to_string(), 9.0);
                Ok((vec![8.0; 6], profile))
            }
        }

        let contract = VlaContract {
            action_shape: [2, 3],
            patch_shape: [8, 12],
            max_token_len: 16,
            num_views: 2,
            image_size: 4,
            patch_size: 2,
            accepts_rgb_u8: true,
        };

        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            use numpy::ndarray::Array4;

            let rgb = Array4::<u8>::zeros((2, 4, 4, 3)).into_pyarray_bound(py);
            let tokens4 = Array1::<u32>::from_vec(vec![1, 2, 3, 4]).into_pyarray_bound(py);
            let prepare_kwargs = PyDict::new_bound(py);
            prepare_kwargs.set_item("policy", "eager").unwrap();
            let profile_kwargs = PyDict::new_bound(py);
            profile_kwargs.set_item("profile", true).unwrap();

            // Part A: unsupported profiling preserves explicit Eager plan and policy.
            let stats_a = Rc::new(RefCell::new(Stats::default()));
            let runner_a = Py::new(
                py,
                ActionRunner {
                    inner: Rc::new(ActionRunnerInner {
                        model: LoadedModel::Action(Box::new(ProfilingRuntime {
                            contract,
                            supports_profiling: false,
                            stats: Rc::clone(&stats_a),
                        })),
                        contract,
                        action_tokens: None,
                        device: Device::Cpu,
                        sampling_seed: Cell::new(0),
                        sampling_draw: Cell::new(0),
                        prepared: RefCell::new(None),
                    }),
                },
            )
            .unwrap();
            let bound_a = runner_a.bind(py);
            bound_a
                .call_method("prepare", (4usize, "nhwc"), Some(&prepare_kwargs))
                .unwrap();
            assert_eq!(stats_a.borrow().live_plans, 1);
            assert_eq!(
                bound_a
                    .call_method0("contract")
                    .unwrap()
                    .getattr("execution_mode")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "eager"
            );

            let err = bound_a
                .call_method("infer", (&rgb, "nhwc", &tokens4), Some(&profile_kwargs))
                .unwrap_err();
            assert!(err.is_instance_of::<PyRuntimeError>(py), "{err}");
            assert!(
                err.to_string().contains("does not expose phase profiling"),
                "{err}"
            );
            assert_eq!(stats_a.borrow().live_plans, 1);
            assert_eq!(
                bound_a
                    .call_method0("contract")
                    .unwrap()
                    .getattr("execution_mode")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "eager"
            );

            let out = bound_a
                .call_method("infer", (&rgb, "nhwc", &tokens4), None)
                .unwrap();
            assert_eq!(
                out.get_item("actions")
                    .unwrap()
                    .extract::<PyReadonlyArray2<'_, f32>>()
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            );
            {
                let s = stats_a.borrow();
                assert_eq!(s.prepared_run_count, 1);
                assert_eq!(s.implicit_infer_count, 0);
                assert_eq!(s.prepare_policies, vec![ExecutionPolicy::Eager]);
            }

            // Part B: profiling-capable runtime reuses the explicit plan for matching profile=True.
            let stats_b = Rc::new(RefCell::new(Stats::default()));
            let runner_b = Py::new(
                py,
                ActionRunner {
                    inner: Rc::new(ActionRunnerInner {
                        model: LoadedModel::Action(Box::new(ProfilingRuntime {
                            contract,
                            supports_profiling: true,
                            stats: Rc::clone(&stats_b),
                        })),
                        contract,
                        action_tokens: None,
                        device: Device::Cpu,
                        sampling_seed: Cell::new(0),
                        sampling_draw: Cell::new(0),
                        prepared: RefCell::new(None),
                    }),
                },
            )
            .unwrap();
            let bound_b = runner_b.bind(py);
            bound_b
                .call_method("prepare", (4usize, "nhwc"), Some(&prepare_kwargs))
                .unwrap();
            let out_b = bound_b
                .call_method("infer", (&rgb, "nhwc", &tokens4), Some(&profile_kwargs))
                .unwrap();
            assert_eq!(
                out_b
                    .get_item("actions")
                    .unwrap()
                    .extract::<PyReadonlyArray2<'_, f32>>()
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[2.0; 6]
            );
            let profile_b: BTreeMap<String, f64> =
                out_b.get_item("profile").unwrap().extract().unwrap();
            assert_eq!(profile_b.get("plan_eager_ms"), Some(&1.5));
            {
                let s = stats_b.borrow();
                assert_eq!(s.prepared_profiled_run_count, 1);
                assert_eq!(s.implicit_profiled_count, 0);
                assert_eq!(s.live_plans, 1);
                assert_eq!(s.max_live_plans, 1);
            }
        });
    }

    #[test]
    fn action_runner_prepare_propagates_clear_prepared_error_and_does_not_build_new_plan() {
        use apxinf_model::{Action, ActionRuntime, ExecutionPolicy};

        struct Stats {
            fail_clear: bool,
            implicit_plan_live: bool,
            live_plans: usize,
            max_live_plans: usize,
            prepare_policies: Vec<ExecutionPolicy>,
        }

        struct OwnedPlan {
            spec: InferenceSpec,
            stats: Rc<RefCell<Stats>>,
        }

        impl Drop for OwnedPlan {
            fn drop(&mut self) {
                let mut stats = self.stats.borrow_mut();
                stats.live_plans = stats.live_plans.saturating_sub(1);
            }
        }

        impl PreparedInference for OwnedPlan {
            fn spec(&self) -> &InferenceSpec {
                &self.spec
            }

            fn status(&self) -> PreparationStatus {
                PreparationStatus::Ready {
                    mode: ExecutionMode::Eager,
                    fallback_reason: None,
                }
            }

            fn run(&self, _request: &VlaRequest<'_>) -> apxinf_core::Result<Action> {
                Ok(Action::new(Tensor::from_f32(
                    Shape::new(vec![2, 3]),
                    &[1.0; 6],
                )?))
            }
        }

        struct FailingClearRuntime {
            contract: VlaContract,
            stats: Rc<RefCell<Stats>>,
        }

        impl ActionRuntime for FailingClearRuntime {
            fn contract(&self) -> VlaContract {
                self.contract
            }

            fn infer(&self, _request: &VlaRequest<'_>) -> apxinf_core::Result<Action> {
                Ok(Action::new(Tensor::from_f32(
                    Shape::new(vec![2, 3]),
                    &[1.0; 6],
                )?))
            }

            fn prepare(
                &self,
                spec: &InferenceSpec,
            ) -> apxinf_core::Result<Box<dyn PreparedInference>> {
                self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
            }

            fn prepare_with_policy(
                &self,
                spec: &InferenceSpec,
                policy: ExecutionPolicy,
            ) -> apxinf_core::Result<Box<dyn PreparedInference>> {
                let mut stats = self.stats.borrow_mut();
                stats.prepare_policies.push(policy);
                stats.live_plans += 1;
                stats.max_live_plans = stats.max_live_plans.max(stats.live_plans);
                Ok(Box::new(OwnedPlan {
                    spec: *spec,
                    stats: Rc::clone(&self.stats),
                }))
            }

            fn clear_prepared(&self) -> apxinf_core::Result<()> {
                let mut stats = self.stats.borrow_mut();
                if stats.fail_clear {
                    return Err(apxinf_core::Error::Other("injected sync failure".into()));
                }
                if stats.implicit_plan_live {
                    stats.implicit_plan_live = false;
                    stats.live_plans = stats.live_plans.saturating_sub(1);
                }
                Ok(())
            }

            fn infer_host_f32(&self, request: &VlaRequest<'_>) -> apxinf_core::Result<Vec<f32>> {
                let action = self.infer(request)?;
                self.action_to_host_f32(&action)
            }
        }

        let contract = VlaContract {
            action_shape: [2, 3],
            patch_shape: [8, 12],
            max_token_len: 16,
            num_views: 2,
            image_size: 4,
            patch_size: 2,
            accepts_rgb_u8: true,
        };
        let stats = Rc::new(RefCell::new(Stats {
            fail_clear: true,
            implicit_plan_live: true,
            live_plans: 1,
            max_live_plans: 1,
            prepare_policies: Vec::new(),
        }));
        let runner = ActionRunner {
            inner: Rc::new(ActionRunnerInner {
                model: LoadedModel::Action(Box::new(FailingClearRuntime {
                    contract,
                    stats: Rc::clone(&stats),
                })),
                contract,
                action_tokens: None,
                device: Device::Cpu,
                sampling_seed: Cell::new(0),
                sampling_draw: Cell::new(0),
                prepared: RefCell::new(None),
            }),
        };

        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let py_runner = Py::new(py, runner).unwrap();
            let bound = py_runner.bind(py);
            let kwargs = PyDict::new_bound(py);
            kwargs.set_item("policy", "eager").unwrap();

            let err = bound
                .call_method("prepare", (4usize, "nhwc"), Some(&kwargs))
                .unwrap_err();
            assert!(err.is_instance_of::<PyRuntimeError>(py), "{err}");
            assert!(err.to_string().contains("injected sync failure"), "{err}");
            {
                let s = stats.borrow();
                assert!(s.prepare_policies.is_empty());
                assert!(s.implicit_plan_live);
                assert_eq!(s.live_plans, 1);
                assert_eq!(s.max_live_plans, 1);
            }

            stats.borrow_mut().fail_clear = false;
            bound
                .call_method("prepare", (4usize, "nhwc"), Some(&kwargs))
                .unwrap();
            {
                let s = stats.borrow();
                assert!(!s.implicit_plan_live);
                assert_eq!(s.prepare_policies, vec![ExecutionPolicy::Eager]);
                assert_eq!(s.live_plans, 1);
                assert_eq!(s.max_live_plans, 1);
            }
        });
    }
}
