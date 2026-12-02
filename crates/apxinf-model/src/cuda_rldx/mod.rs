mod config;
pub(crate) mod load;
mod model;
mod model_runner;
mod weights;

pub(crate) fn register_builtin() {
    for name in ["RLDX-1", "rldx-1", "rldx", "cuda_rldx"] {
        crate::registry::register(name, load::load);
    }
}
