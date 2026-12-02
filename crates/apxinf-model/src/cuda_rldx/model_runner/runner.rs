use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::{transfers, ProviderWorkspace};

use super::super::{config::MAX_TOKENS, model::RldxModel};
use super::prepare::RldxPlan;
use crate::vla::{
    Action, ExecutionPolicy, InferenceSpec, InitialLatent, PreparedInference, VisionObservation,
    VlaContract, VlaRequest, VlaRuntime,
};

pub(crate) struct HostInputs {
    pub patches: Tensor,
    pub state: Tensor,
    pub noise: Option<Tensor>,
}

fn canonical(value: &Tensor, shape: &[usize], dtype: DType, label: &str) -> Result<Tensor> {
    if value.device() != Device::Cpu
        || value.shape().dims() != shape
        || !matches!(value.dtype(), DType::F32 | DType::BF16)
    {
        return Err(Error::Other(format!(
            "RLDX {label} requires a host F32/BF16 tensor {shape:?}"
        )));
    }
    let converted;
    let values = if value.dtype() == DType::F32 {
        value.as_f32()?
    } else {
        converted = value.to_f32_vec()?;
        &converted
    };
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::Other(format!(
            "RLDX {label} contains non-finite values"
        )));
    }
    if dtype == DType::BF16 {
        Tensor::from_bf16(
            shape.to_vec(),
            &values
                .iter()
                .copied()
                .map(half::bf16::from_f32)
                .collect::<Vec<_>>(),
        )
    } else if value.dtype() == DType::F32 {
        Ok(value.clone())
    } else {
        Tensor::from_f32(shape.to_vec(), values)
    }
}

pub(super) fn validate(request: &VlaRequest<'_>) -> Result<HostInputs> {
    let observation = request.observation;
    observation.validate()?;
    if observation.token_ids.len() > MAX_TOKENS
        || observation.token_ids.iter().any(|&token| token >= 153720)
    {
        return Err(Error::Other(
            "RLDX token count or vocabulary range is unsupported".into(),
        ));
    }
    if observation.action_mask.is_some() || request.metadata.embodiment_id.is_some_and(|id| id != 0)
    {
        return Err(Error::Other(
            "RLDX supports only GENERAL embodiment 0 without action masks".into(),
        ));
    }
    if let Some(mask) = request.metadata.attention_mask {
        if mask.len() != observation.token_ids.len() || mask.iter().any(|&value| value != 1) {
            return Err(Error::Other(
                "RLDX requires an unpadded attention mask".into(),
            ));
        }
    }
    if let Some(grids) = request.metadata.image_grid_thw {
        if grids.len() != 12 || grids.iter().any(|grid| *grid != [1, 16, 16]) {
            return Err(Error::Other(
                "RLDX requires twelve [1,16,16] image grids".into(),
            ));
        }
    }
    if request.metadata.planning.is_some_and(|options| {
        options.num_steps.is_some_and(|steps| steps != 4)
            || options.reasoning.is_some()
            || options.raw_rgb_resize.is_some()
    }) {
        return Err(Error::Other(
            "RLDX supports four Euler steps without reasoning or runtime resize".into(),
        ));
    }
    let patches = match &observation.vision {
        VisionObservation::Patches(value) => {
            canonical(value, &[3072, 1536], DType::BF16, "patches")?
        }
        _ => {
            return Err(Error::Other(
                "RLDX requires processor-produced patches".into(),
            ))
        }
    };
    let state = observation
        .state
        .as_ref()
        .ok_or_else(|| Error::Other("RLDX requires normalized state [1,64]".into()))?;
    let state = canonical(state, &[1, 64], DType::BF16, "state")?;
    let noise = match request.initial_latent {
        InitialLatent::Provided(value) => {
            Some(canonical(value, &[16, 64], DType::F32, "initial latent")?)
        }
        InitialLatent::Generate { .. } => None,
    };
    Ok(HostInputs {
        patches,
        state,
        noise,
    })
}

pub(crate) struct RldxModelRunner {
    model: Rc<RldxModel>,
    provider: ProviderWorkspace,
    cached: RefCell<Option<Rc<RldxPlan>>>,
    mode: Cell<&'static str>,
    policy: ExecutionPolicy,
}

impl RldxModelRunner {
    pub fn new(model: Rc<RldxModel>, policy: ExecutionPolicy) -> Self {
        Self {
            model,
            provider: ProviderWorkspace::default(),
            cached: RefCell::new(None),
            mode: Cell::new("unprepared"),
            policy,
        }
    }

    fn plan(&self, sample: &VlaRequest<'_>, policy: ExecutionPolicy) -> Result<Rc<RldxPlan>> {
        validate(sample)?;
        Ok(Rc::new(RldxPlan::new(
            Rc::clone(&self.model),
            self.provider.clone(),
            sample,
            policy,
        )?))
    }
}

impl VlaRuntime for RldxModelRunner {
    fn model_variant(&self) -> Option<&'static str> {
        Some("bf16")
    }

    fn contract(&self) -> VlaContract {
        VlaContract {
            action_shape: [16, 64],
            patch_shape: [3072, 1536],
            max_token_len: MAX_TOKENS,
            num_views: 12,
            image_size: 256,
            patch_size: 16,
            accepts_rgb_u8: false,
        }
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let cached = self.cached.borrow().clone();
        let plan = match cached {
            Some(plan) if plan.matches(request) => plan,
            _ => {
                let plan = self.plan(request, self.policy)?;
                *self.cached.borrow_mut() = Some(Rc::clone(&plan));
                plan
            }
        };
        self.mode.set(plan.mode_name());
        plan.run(request)
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        _policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        spec.validate()?;
        Err(Error::Other("RLDX preparation requires prepare_for with actual tokens to establish image positions and frame compression".into()))
    }

    fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        let plan = self.plan(sample, policy)?;
        self.mode.set(plan.mode_name());
        Ok(Box::new(plan))
    }

    fn clear_prepared(&self) -> Result<()> {
        *self.cached.borrow_mut() = None;
        self.mode.set("unprepared");
        Ok(())
    }

    fn execution_mode(&self) -> &'static str {
        self.mode.get()
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let output = self.infer(request)?;
        self.model.context.synchronize().map_err(Error::Cuda)?;
        transfers::to_cpu(output.tensor())?.to_f32_vec()
    }
}
