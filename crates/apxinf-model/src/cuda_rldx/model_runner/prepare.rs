use std::{cell::RefCell, rc::Rc};

use apxinf_core::{DType, Error, NormalGenerator, Result, Shape, Tensor};
use apxinf_cuda_new::ops::{ExecutionSession, GraphWorkspace};
use apxinf_cuda_new::{
    capture, sampling::create_normal_generator, transfers, CapturedGraph, ProviderWorkspace,
};

use super::super::model::{blocks::bf16::TextProfile, RldxModel};
use super::runner::validate;
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, InferenceSpec, InitialLatent, PreparationStatus,
    PreparedInference, VlaRequest,
};

pub(super) struct RldxPlan {
    graph: Option<CapturedGraph>,
    output: Option<Tensor>,
    session: ExecutionSession,
    text: TextProfile,
    patches: Tensor,
    state: Tensor,
    noise: Tensor,
    generator: RefCell<Box<dyn NormalGenerator>>,
    model: Rc<RldxModel>,
    spec: InferenceSpec,
    token_ids: Vec<u32>,
    fallback: Option<String>,
}

impl RldxPlan {
    pub fn new(
        model: Rc<RldxModel>,
        provider: ProviderWorkspace,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Self> {
        let host = validate(sample)?;
        let context = &model.context;
        let patches = transfers::to_cuda(&host.patches, 0)?;
        let state = transfers::to_cuda(&host.state, 0)?;
        let noise = context.allocate_output(Shape::new(vec![16, 64]), DType::F32)?;
        let mut generator = create_normal_generator(context, noise.clone())?;
        match sample.initial_latent {
            InitialLatent::Provided(_) => {
                transfers::copy_cpu_to_cuda(host.noise.as_ref().unwrap(), &noise)?
            }
            InitialLatent::Generate { rng } => {
                generator.generate(rng)?;
            }
        }
        let ids = sample
            .observation
            .token_ids
            .iter()
            .map(|&token| token as usize)
            .collect::<Vec<_>>();
        let text = TextProfile::new(context, &model.host.tensors, &ids)?;
        let session = ExecutionSession::with_provider_workspace(
            GraphWorkspace::new(1024 * 1024 * 1024, 0)?,
            provider,
        );
        let forward = || model.forward(&text, &patches, &state, &noise);
        let warmed = session.prepare(forward)?;
        context.synchronize().map_err(Error::Cuda)?;
        drop(warmed);
        let mut output = None;
        let mut fallback = None;
        let graph = if policy == ExecutionPolicy::Eager {
            None
        } else {
            let captured = RefCell::new(None);
            match capture(context, || {
                *captured.borrow_mut() = Some(session.run(forward)?);
                Ok(())
            }) {
                Ok(graph) => {
                    output =
                        Some(captured.into_inner().ok_or_else(|| {
                            Error::Other("RLDX capture produced no action".into())
                        })?);
                    Some(graph)
                }
                Err(error) if policy == ExecutionPolicy::PreferGraph => {
                    fallback = Some(error.to_string());
                    None
                }
                Err(error) => return Err(error),
            }
        };
        Ok(Self {
            graph,
            output,
            session,
            text,
            patches,
            state,
            noise,
            generator: RefCell::new(generator),
            model,
            spec: sample.observation.inference_spec(),
            token_ids: sample.observation.token_ids.clone(),
            fallback,
        })
    }

    pub fn matches(&self, request: &VlaRequest<'_>) -> bool {
        self.spec.matches(request.observation) && self.token_ids == request.observation.token_ids
    }

    pub fn mode_name(&self) -> &'static str {
        if self.graph.is_some() {
            "graph"
        } else {
            "eager"
        }
    }

    fn execute(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let host = validate(request)?;
        if !self.matches(request) {
            return Err(Error::Other(
                "RLDX prepared tokens/profile changed; prepare a new plan".into(),
            ));
        }
        let context = &self.model.context;
        context.synchronize().map_err(Error::Cuda)?;
        transfers::copy_cpu_to_cuda(&host.patches, &self.patches)?;
        transfers::copy_cpu_to_cuda(&host.state, &self.state)?;
        match request.initial_latent {
            InitialLatent::Provided(_) => {
                transfers::copy_cpu_to_cuda(host.noise.as_ref().unwrap(), &self.noise)?
            }
            InitialLatent::Generate { rng } => {
                self.generator.borrow_mut().generate(rng)?;
            }
        }
        if let Some(graph) = &self.graph {
            graph.replay()?;
            Ok(Action::new(self.output.as_ref().unwrap().clone()))
        } else {
            self.session
                .run(|| {
                    self.model
                        .forward(&self.text, &self.patches, &self.state, &self.noise)
                })
                .map(Action::new)
        }
    }
}

impl PreparedInference for Rc<RldxPlan> {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        PreparationStatus::Ready {
            mode: if self.graph.is_some() {
                ExecutionMode::Graph
            } else {
                ExecutionMode::Eager
            },
            fallback_reason: self.fallback.clone(),
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.execute(request)
    }
}
