//! Backend-neutral registry of model loaders, checkpoint detectors, backend
//! factories, and execution-policy admission entries.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use apxinf_core::{Backend, Device, Error, Result};
use once_cell::sync::Lazy;

use crate::auto::{LoadOptions, LoadedModel};

/// Hardware-family key for device-scoped registrations without importing any
/// backend crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Cpu,
    Cuda,
    Hip,
    Dcu,
    Maca,
    Metal,
}

impl From<Device> for DeviceKind {
    fn from(device: Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu,
            Device::Cuda(_) => Self::Cuda,
            Device::Hip(_) => Self::Hip,
            Device::Dcu(_) => Self::Dcu,
            Device::Maca(_) => Self::Maca,
            Device::Metal(_) => Self::Metal,
        }
    }
}

pub type ModelFactory = fn(&Path, Device, Arc<dyn Backend>, &LoadOptions) -> Result<LoadedModel>;
pub type DirectModelFactory = fn(&Path, Device, &LoadOptions) -> Result<LoadedModel>;
pub type PackageDetector = fn(&Path) -> Result<Option<String>>;
pub type ConfigDetector = fn(&serde_json::Value) -> Option<&'static str>;
pub type BackendFactory = fn(Device, bool, Option<String>) -> Result<Arc<dyn Backend>>;

static REGISTRY: Lazy<Mutex<HashMap<&'static str, ModelFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));
static DIRECT_REGISTRY: Lazy<Mutex<HashMap<(DeviceKind, &'static str), DirectModelFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));
static PACKAGE_DETECTORS: Lazy<Mutex<Vec<(&'static str, PackageDetector)>>> =
    Lazy::new(|| Mutex::new(Vec::new()));
static CONFIG_DETECTORS: Lazy<Mutex<Vec<(&'static str, ConfigDetector)>>> =
    Lazy::new(|| Mutex::new(Vec::new()));
static BACKEND_FACTORIES: Lazy<Mutex<HashMap<DeviceKind, BackendFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));
static EXECUTION_POLICY_SUPPORT: Lazy<Mutex<HashSet<(DeviceKind, &'static str)>>> =
    Lazy::new(|| Mutex::new(HashSet::new()));
static FAMILY_OVERRIDE_SUPPORT: Lazy<Mutex<HashSet<(DeviceKind, &'static str)>>> =
    Lazy::new(|| Mutex::new(HashSet::new()));

/// Register a model implementation under a stable name.
pub fn register(name: &'static str, factory: ModelFactory) {
    REGISTRY.lock().unwrap().insert(name, factory);
}

pub fn get(name: &str) -> Option<ModelFactory> {
    REGISTRY.lock().unwrap().get(name).copied()
}

pub fn list() -> Vec<&'static str> {
    let mut names = REGISTRY.lock().unwrap().keys().copied().collect::<Vec<_>>();
    names.sort_unstable();
    names
}

/// Register a direct device-native loader that bypasses `create_backend` when
/// the family owns its device context.
pub fn register_direct(device: DeviceKind, name: &'static str, factory: DirectModelFactory) {
    DIRECT_REGISTRY
        .lock()
        .unwrap()
        .insert((device, name), factory);
}

pub fn get_direct(device: DeviceKind, name: &str) -> Option<DirectModelFactory> {
    DIRECT_REGISTRY
        .lock()
        .unwrap()
        .get(&(device, name))
        .copied()
}

/// Register a package-level checkpoint detector that runs before `config.json`.
/// Deduplicated by `name` in insertion order.
pub fn register_package_detector(name: &'static str, detector: PackageDetector) {
    let mut guard = PACKAGE_DETECTORS.lock().unwrap();
    if let Some(entry) = guard.iter_mut().find(|(existing, _)| *existing == name) {
        entry.1 = detector;
    } else {
        guard.push((name, detector));
    }
}

pub fn package_detectors() -> Vec<PackageDetector> {
    PACKAGE_DETECTORS
        .lock()
        .unwrap()
        .iter()
        .map(|(_, d)| *d)
        .collect()
}

/// Register a `config.json` detector that runs before falling back to
/// `model_type`. Deduplicated by `name` in insertion order.
pub fn register_config_detector(name: &'static str, detector: ConfigDetector) {
    let mut guard = CONFIG_DETECTORS.lock().unwrap();
    if let Some(entry) = guard.iter_mut().find(|(existing, _)| *existing == name) {
        entry.1 = detector;
    } else {
        guard.push((name, detector));
    }
}

pub fn config_detectors() -> Vec<ConfigDetector> {
    CONFIG_DETECTORS
        .lock()
        .unwrap()
        .iter()
        .map(|(_, d)| *d)
        .collect()
}

/// Register a backend factory for a device kind.
pub fn register_backend(device: DeviceKind, factory: BackendFactory) {
    BACKEND_FACTORIES.lock().unwrap().insert(device, factory);
}

/// Look up a registered backend factory for a device kind without creating one.
pub fn get_backend(device: DeviceKind) -> Option<BackendFactory> {
    BACKEND_FACTORIES.lock().unwrap().get(&device).copied()
}

/// Create a portable backend using default online-tuning behavior.
pub fn create_backend(device: Device) -> Result<Arc<dyn Backend>> {
    create_backend_with_recipe_options(device, true, None)
}

/// Create a portable backend with explicit recipe/autotuning options.
pub fn create_backend_with_recipe_options(
    device: Device,
    allow_online_tune: bool,
    recipe_cache_dir: Option<String>,
) -> Result<Arc<dyn Backend>> {
    let factory = BACKEND_FACTORIES
        .lock()
        .unwrap()
        .get(&DeviceKind::from(device))
        .copied();
    if let Some(factory) = factory {
        return factory(device, allow_online_tune, recipe_cache_dir);
    }
    match device {
        Device::Cpu => Err(Error::Other("CPU backend not registered".into())),
        Device::Cuda(_) => Err(Error::Other("CUDA support not compiled in".into())),
        Device::Hip(_) => Err(Error::Other("HIP support not compiled in".into())),
        Device::Dcu(_) => Err(Error::Other(
            "DCU support not compiled in; enable the dcu feature".into(),
        )),
        Device::Maca(_) => Err(Error::UnsupportedDevice(device)),
        Device::Metal(_) => Err(Error::Other(
            "MLX support not compiled in; enable the mlx feature".into(),
        )),
    }
}

/// Declare that `(device, model_name)` consumes explicit `LoadOptions::execution_policy`.
pub fn register_execution_policy_support(device: DeviceKind, model_name: &'static str) {
    EXECUTION_POLICY_SUPPORT
        .lock()
        .unwrap()
        .insert((device, model_name));
}

pub fn supports_execution_policy(model_name: &str, device: Device) -> bool {
    EXECUTION_POLICY_SUPPORT
        .lock()
        .unwrap()
        .contains(&(DeviceKind::from(device), model_name))
}

/// Declare that `(device, model_name)` parses and validates `LoadOptions::family_overrides`.
pub fn register_family_override_support(device: DeviceKind, model_name: &'static str) {
    FAMILY_OVERRIDE_SUPPORT
        .lock()
        .unwrap()
        .insert((device, model_name));
}

pub fn supports_family_overrides(model_name: &str, device: Device) -> bool {
    FAMILY_OVERRIDE_SUPPORT
        .lock()
        .unwrap()
        .contains(&(DeviceKind::from(device), model_name))
}
