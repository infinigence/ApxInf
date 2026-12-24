mod backend;
mod config;
mod load;
mod model;
mod runtime;
mod weights;

pub use config::SmolVlaConfig;
pub use model::SmolVlaModel;
pub use runtime::SmolVlaModelRunner;
pub use weights::SmolVlaWeights;

pub(super) fn register_builtin() {
    apxinf_model_api::registry::register("smolvla", load::load_registered);
    apxinf_model_api::registry::register("smolvla_libero", load::load_registered);
}
