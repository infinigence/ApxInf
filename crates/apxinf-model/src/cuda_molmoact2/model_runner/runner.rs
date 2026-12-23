//! Request binding for the existing VLA interface: validation of what a request may carry, and the
//! public shape contract of this fixed LIBERO BF16 profile.
use crate::cuda_molmoact2::backend::ops::GemmPolicy;
use crate::cuda_molmoact2::backend::{AttentionPolicy, CudaBuffer, CudaContext};
use crate::cuda_molmoact2::config::MolmoAct2Config;
use crate::cuda_molmoact2::math::NUM_VIEWS;
use crate::cuda_molmoact2::model::{HostPlan, MolmoAct2Model};
use crate::cuda_molmoact2::weights::Bf16Weights;
use crate::vla::*;
use apxinf_core::{DType, Device, Error, Result};
use std::{cell::RefCell, rc::Rc};

use super::prepare::{Plan, Resources};

pub(super) fn invalid(message: &str) -> Error {
    Error::Other(format!("MolmoAct2: {message}"))
}

pub(in crate::cuda_molmoact2) struct ModelRunner {
    pub(super) ctx: Rc<CudaContext>,
    pub(super) model: Rc<MolmoAct2Model>,
    pub(super) resources: RefCell<Resources>,
    /// How `infer` executes. Every policy keeps the most recently used prepared plan (a plan reserves a
    /// workspace arena and the prepared native executions; a graph plan also owns the captured graph,
    /// so the implicit cache holds one; explicit `prepare_for` plans are caller-owned):
    /// * `Eager` — a *prepared eager* plan: stable buffers, an `ExecutionSession` and the prepared native
    ///   executions are kept and reused, the host enqueues every operator on each request, and nothing is
    ///   captured or replayed;
    /// * `PreferGraph` / `RequireGraph` — the same plan plus the captured whole-model graph (`PreferGraph`
    ///   falls back to the prepared eager plan, with the reason, when capture fails).
    ///
    /// The raw eager path (`ModelRunner::run`: nothing prepared, every execution created and destroyed
    /// per call, one synchronization per GEMM) is not an execution mode of `infer`; it only serves the
    /// tuning pre-run below.
    policy: ExecutionPolicy,
    /// The backend was loaded with online tuning: a real request is run through the raw eager path (tuning
    /// allowed) before a plan is prepared, so recipes are tuned on real data and preparation itself never
    /// tunes. `run` never builds a plan, so this does not recurse.
    tune: bool,
    prepared: RefCell<Option<Rc<Plan>>>,
}

impl ModelRunner {
    pub fn with_policy(
        ctx: Rc<CudaContext>,
        weights: Rc<Bf16Weights>,
        cfg: MolmoAct2Config,
        gemm: GemmPolicy,
        attention: AttentionPolicy,
        policy: ExecutionPolicy,
    ) -> Result<Self> {
        let tune = gemm.online_tune || attention.online_tune;
        let model = Rc::new(MolmoAct2Model::new(ctx.clone(), weights, cfg, gemm, attention)?);
        let resources = RefCell::new(Resources::new(&ctx, model.config())?);
        Ok(Self { ctx, model, resources, policy, tune, prepared: RefCell::new(None) })
    }

    /// The implicit plan, if one is prepared (tests).
    #[cfg(test)]
    pub(in crate::cuda_molmoact2) fn implicit_plan(&self) -> Option<Rc<Plan>> {
        self.prepared.borrow().clone()
    }

    fn horizon(&self) -> usize {
        self.model.config().expert.max_action_horizon
    }

    fn action_width(&self) -> usize {
        self.model.config().expert.max_action_dim
    }

    pub(super) fn validate_request(&self, request: &VlaRequest<'_>) -> Result<()> {
        validate_request(self.model.config(), request)
    }

    /// A plan for the structure of `sample`, optionally tuned on the real sample first.
    fn build_plan(&self, sample: &VlaRequest<'_>, host: HostPlan, policy: ExecutionPolicy) -> Result<Plan> {
        if self.tune {
            // Recipes tuned on the real request (a miss resolves once, then the plan only reuses them).
            self.run(sample)?;
        }
        Plan::build(self.model.clone(), self.ctx.clone(), sample, host, policy)
    }

    /// The implicit-cache path of `infer`, for every policy: reuse the plan when the request has the same
    /// structure (new content is written in place), otherwise replace it. With `Eager` the plan has no
    /// graph; the first call and a structure change prepare (probe, prepare), later calls of the same
    /// structure only rewrite the stable buffers and run the traversal on the prepared executions.
    fn infer_planned(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.validate_request(request)?;
        request.observation.validate()?;
        let host = self.model.analyze(&request.observation.token_ids)?;
        // The hit is looked up in its own scope: no handle to the cached plan may survive into the rebuild
        // below, otherwise the old arena, graph and native GEMM/Attention executions stay alive while the
        // replacement is prepared (two complete plans at once).
        let hit = self.prepared.borrow().as_ref().filter(|plan| plan.matches(&host)).cloned();
        if let Some(plan) = hit {
            return plan.run_host(request, &host);
        }
        // Structure change or first call: release the old plan first, then prepare its replacement.
        self.clear_prepared()?;
        let plan = Rc::new(self.build_plan(request, host.clone(), self.policy)?);
        *self.prepared.borrow_mut() = Some(plan.clone());
        plan.run_host(request, &host)
    }
}

/// Everything a request may carry. State is part of the prompt tokens in this model, so a
/// continuous state, masks, grids, embodiment ids and planning options are all rejected.
pub(super) fn validate_request(cfg: &MolmoAct2Config, request: &VlaRequest<'_>) -> Result<()> {
    let observation = request.observation;
    observation.validate()?;
    let size = cfg.vit.image_size;
    match &observation.vision {
        VisionObservation::RgbU8 { bytes, layout: ImageLayout::Nhwc } if bytes.len() == NUM_VIEWS * size * size * 3 => {}
        _ => return Err(invalid(&format!("expected {NUM_VIEWS} NHWC {size}x{size} RGB uint8 images in one buffer"))),
    }
    let max_tokens = cfg.text.max_positions;
    if observation.token_ids.len() > max_tokens {
        return Err(invalid(&format!("{} prompt tokens exceed the {max_tokens} positions of the model", observation.token_ids.len())));
    }
    if observation.state.is_some() {
        return Err(invalid("the state is encoded in the prompt tokens; a continuous state is not accepted"));
    }
    let metadata = &request.metadata;
    if observation.action_mask.is_some()
        || metadata.attention_mask.is_some()
        || metadata.image_grid_thw.is_some()
        || metadata.embodiment_id.is_some()
        || metadata.planning.is_some()
    {
        return Err(invalid("this profile takes no action mask, attention mask, grids, embodiment id or planning options"));
    }
    if let InitialLatent::Provided(noise) = request.initial_latent {
        let want = [1, cfg.expert.max_action_horizon, cfg.expert.max_action_dim];
        if noise.device() != Device::Cpu
            || noise.dtype() != DType::F32
            || noise.shape().dims() != want
            || noise.as_f32()?.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(&format!("supplied noise must be finite host FP32 {want:?}")));
        }
    }
    Ok(())
}

impl VlaRuntime for ModelRunner {
    fn model_variant(&self) -> Option<&'static str> {
        Some("bf16")
    }

    fn contract(&self) -> VlaContract {
        let cfg = self.model.config();
        let side = cfg.patch_side();
        VlaContract {
            action_shape: [self.horizon(), self.action_width()],
            patch_shape: [NUM_VIEWS * side * side, cfg.vit.patch_size * cfg.vit.patch_size * 3],
            max_token_len: cfg.text.max_positions,
            num_views: NUM_VIEWS,
            image_size: cfg.vit.image_size,
            patch_size: cfg.vit.patch_size,
            accepts_rgb_u8: true,
        }
    }

    /// The full noise tensor keeps its leading batch axis (`[1, horizon, width]`), as the official run.
    fn initial_latent_shape(&self) -> Vec<usize> {
        vec![1, self.horizon(), self.action_width()]
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.infer_planned(request)
    }

    /// The token structure of a request (image layout, prefill segments, visible context rows) is part of
    /// the compiled traversal and cannot be derived from a token count, so a plan is always built from a
    /// real sample: use `prepare_for`.
    fn prepare(&self, _spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        Err(invalid("a prepared plan needs the prompt tokens (image layout and context rows depend on them); use prepare_for with a sample request"))
    }

    /// Build a caller-owned plan for the structure of `sample`. `RequireGraph` fails when capture fails;
    /// `PreferGraph` reports an eager plan with its fallback reason. The plan keeps no image / noise value
    /// of the sample, and does not touch the runner's implicit cache.
    fn prepare_for(&self, sample: &VlaRequest<'_>, policy: ExecutionPolicy) -> Result<Box<dyn PreparedInference>> {
        self.validate_request(sample)?;
        sample.observation.validate()?;
        let host = self.model.analyze(&sample.observation.token_ids)?;
        Ok(Box::new(self.build_plan(sample, host, policy)?))
    }

    /// Evict the implicit plan (arena, captured graph). Caller-owned plans stay alive.
    fn clear_prepared(&self) -> Result<()> {
        self.ctx.synchronize().map_err(Error::Cuda)?;
        drop(self.prepared.borrow_mut().take());
        Ok(())
    }

    /// Mode of implicit `infer`, not of caller-owned plans returned by `prepare_for`.
    /// An `Eager` runner reports `eager`; graph policies report the implicit plan mode.
    fn execution_mode(&self) -> &'static str {
        if self.policy == ExecutionPolicy::Eager {
            return "eager";
        }
        match self.prepared.borrow().as_ref() {
            None => "unprepared",
            Some(plan) if plan.is_graph() => "graph",
            Some(_) => "eager",
        }
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let action = self.infer(request)?;
        let mut bytes = vec![0u8; self.horizon() * self.action_width() * 4];
        CudaBuffer::from_tensor(action.tensor())
            .map_err(Error::Cuda)?
            .copy_to_host(&mut bytes)
            .map_err(Error::Cuda)?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_molmoact2::config::tests::libero_json;
    use apxinf_core::Tensor;

    fn cfg() -> MolmoAct2Config {
        MolmoAct2Config::from_json(&libero_json()).unwrap()
    }

    fn observation() -> Observation {
        Observation {
            vision: VisionObservation::RgbU8 { bytes: vec![0; 2 * 378 * 378 * 3], layout: ImageLayout::Nhwc },
            token_ids: vec![1, 2, 3],
            state: None,
            action_mask: None,
        }
    }

    fn noise() -> Tensor {
        Tensor::zeros(vec![1, 10, 32], DType::F32)
    }

    #[test]
    fn a_complete_request_with_full_noise_is_accepted() {
        let (o, n) = (observation(), noise());
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_ok());
        assert!(validate_request(&cfg(), &VlaRequest::generated(&o, apxinf_core::RngKey::new(1, 0, 0))).is_ok());
    }

    #[test]
    fn wrong_images_tokens_and_unsupported_inputs_are_rejected() {
        let n = noise();
        let mut o = observation();
        o.vision = VisionObservation::RgbU8 { bytes: vec![0; 2 * 378 * 378 * 3 - 1], layout: ImageLayout::Nhwc };
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "short image buffer");
        o.vision = VisionObservation::RgbU8 { bytes: vec![0; 2 * 378 * 378 * 3], layout: ImageLayout::Nchw };
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "NCHW");
        o.vision = VisionObservation::Patches(Tensor::zeros(vec![2, 2], DType::F32));
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "patch input");

        let mut o = observation();
        o.token_ids.clear();
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "no tokens");
        let mut o = observation();
        o.token_ids = vec![0; 16385];
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "too many tokens");

        let mut o = observation();
        o.state = Some(Tensor::zeros(vec![8], DType::F32));
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "continuous state");
        let mut o = observation();
        o.action_mask = Some(Tensor::zeros(vec![10, 32], DType::F32));
        assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "action mask");
        let o = observation();
        let mut request = VlaRequest::provided(&o, &n);
        let planning = PlanningOptions::default();
        request.metadata.planning = Some(&planning);
        assert!(validate_request(&cfg(), &request).is_err(), "planning options");
        let mut request = VlaRequest::provided(&o, &n);
        request.metadata.embodiment_id = Some(0);
        assert!(validate_request(&cfg(), &request).is_err(), "embodiment id");
    }

    #[test]
    fn noise_must_be_the_full_finite_host_fp32_tensor() {
        let o = observation();
        for bad in [
            Tensor::zeros(vec![10, 32], DType::F32),
            Tensor::zeros(vec![1, 10, 7], DType::F32),
            Tensor::zeros(vec![1, 10, 32], DType::BF16),
        ] {
            assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &bad)).is_err());
        }
        let mut values = vec![0.0f32; 320];
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[17] = non_finite;
            let n = Tensor::from_f32(vec![1, 10, 32], &values).unwrap();
            assert!(validate_request(&cfg(), &VlaRequest::provided(&o, &n)).is_err(), "{non_finite}");
        }
    }

    mod behavior {
        //! Maintained behaviour tests of the runner.
        //!
        //! `synthetic_prompts_have_the_structure_the_checkpoint_test_relies_on` runs everywhere. The checkpoint test
        //! is `#[ignore]`d: it needs a CUDA device and the public `allenai/MolmoAct2-LIBERO` checkpoint,
        //! `APXINF_MOLMOACT2_TEST_CHECKPOINT=<checkpoint directory> cargo test -p apxinf-model --features cuda
        //! --release --lib execution_paths_agree_and_follow_the_runner_contract -- --ignored --nocapture`.
        //! Its inputs are built from the checkpoint config alone (a pseudo-random image pair, a prompt of
        //! the right image-token layout, a pseudo-random noise tensor), so no exported reference data is needed. It is
        //! deliberately one sequential test: it loads the 21 GB of weights once and drops every plan before the next
        //! one is built, so only one prepared profile is alive at a time.
        //!
        //! What it fixes: the three execution paths (raw eager, prepared eager, prepared graph) return bit-identical
        //! actions; changed images / prompt / noise take effect and restoring them restores the result; returned
        //! actions survive later requests and plan teardown; a different token structure replaces the cached plan;
        //! rejected requests leave the plan usable; a failed capture is an error for `RequireGraph` and a recorded
        //! fallback for `PreferGraph` and does not touch `Eager`. Numerical agreement with the official model is
        //! not tested here (see `doc/molmoact2.md`).
        use super::super::super::prepare::inject_capture_failure;
        use super::super::ModelRunner;
        use crate::cuda_molmoact2::backend::ops::{gemm::PlanarSwiGlu, GemmPolicy};
        use crate::cuda_molmoact2::backend::{AttentionPolicy, CudaBuffer, CudaContext};
        use crate::cuda_molmoact2::config::tests::libero_json;
        use crate::cuda_molmoact2::config::MolmoAct2Config;
        use crate::cuda_molmoact2::math::{encoder_attention_mask, plan_prefill_segments, two_view_layout, PoolingMaps, NUM_VIEWS};
        use crate::cuda_molmoact2::weights::Bf16Weights;
        use crate::vla::*;
        use apxinf_core::{DType, Error, Result, RngKey, Tensor};
        use std::{path::PathBuf, rc::Rc};

        const HORIZON: usize = 10;
        const WIDTH: usize = 32;
        const PHYSICAL_DIMS: usize = 7;

        fn lcg(state: &mut u64) -> u64 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *state >> 33
        }

        /// Two NHWC RGB views of pseudo-random bytes.
        fn image(cfg: &MolmoAct2Config, seed: u64) -> Vec<u8> {
            let mut state = seed;
            (0..NUM_VIEWS * cfg.vit.image_size * cfg.vit.image_size * 3).map(|_| lcg(&mut state) as u8).collect()
        }

        /// Full noise `[1, horizon, width]` in `[-2, 2)`.
        fn noise(seed: u64) -> Tensor {
            let mut state = seed;
            let values: Vec<f32> = (0..HORIZON * WIDTH).map(|_| (lcg(&mut state) % 4096) as f32 / 1024.0 - 2.0).collect();
            Tensor::from_f32(vec![1, HORIZON, WIDTH], &values).unwrap()
        }

        /// `[bos] (start, patches, end, text) x views, text...` with `text_len` plain tokens; when `action_span` is set
        /// the last three text tokens are an action span instead (same length, three fewer visible context rows).
        fn prompt(cfg: &MolmoAct2Config, text_len: usize, salt: u32, action_span: bool) -> Vec<u32> {
            let tokens = &cfg.image_tokens;
            let patches = PoolingMaps::new(NUM_VIEWS, cfg.patch_side(), cfg.pooling).rows / NUM_VIEWS;
            let mut ids = vec![cfg.eos_token_id];
            for _ in 0..NUM_VIEWS {
                ids.push(tokens.start);
                ids.extend(std::iter::repeat(tokens.patch).take(patches));
                ids.push(tokens.end);
                ids.push(1000); // text between the two image runs keeps them two runs
            }
            ids.extend((0..text_len as u32).map(|i| 2000 + (salt * 131 + i * 7) % 4000));
            if action_span {
                let n = ids.len();
                ids[n - 3] = cfg.action_start_token_id;
                ids[n - 1] = cfg.action_end_token_id;
            }
            ids
        }

        #[test]
        fn synthetic_prompts_have_the_structure_the_checkpoint_test_relies_on() {
            let cfg = MolmoAct2Config::from_json(&libero_json()).unwrap();
            // (token layout, prefill segments, visible context rows)
            let analyse = |ids: &[u32]| {
                let valid = vec![true; ids.len()];
                let (layout, _) = two_view_layout(&cfg, ids, &valid).unwrap();
                let segments = plan_prefill_segments(&layout.token_type, &valid).unwrap();
                let rows = encoder_attention_mask(&cfg, ids, &valid).iter().filter(|&&visible| visible).count();
                (layout, segments, rows)
            };
            let a = analyse(&prompt(&cfg, 24, 0, false));
            assert_eq!(a.0.image_runs.len(), NUM_VIEWS);
            let same_structure = analyse(&prompt(&cfg, 24, 1, false));
            assert_eq!((&a.0, &a.1, a.2), (&same_structure.0, &same_structure.1, same_structure.2));
            let longer = analyse(&prompt(&cfg, 30, 0, false));
            assert_ne!(a.0.token_type.len(), longer.0.token_type.len());
            let span = analyse(&prompt(&cfg, 24, 0, true));
            assert_eq!((&a.0, &a.1), (&span.0, &span.1), "only the visible rows differ");
            assert_eq!(span.2 + 3, a.2);
        }

        struct Input {
            observation: Observation,
            noise: Tensor,
        }

        impl Input {
            fn new(cfg: &MolmoAct2Config, image_seed: u64, token_ids: &[u32], noise_seed: u64) -> Self {
                let observation = Observation {
                    vision: VisionObservation::RgbU8 { bytes: image(cfg, image_seed), layout: ImageLayout::Nhwc },
                    token_ids: token_ids.to_vec(),
                    state: None,
                    action_mask: None,
                };
                Self { observation, noise: noise(noise_seed) }
            }

            fn request(&self) -> VlaRequest<'_> {
                VlaRequest::provided(&self.observation, &self.noise)
            }
        }

        fn bytes(action: &Action) -> Vec<u8> {
            let mut out = vec![0u8; HORIZON * WIDTH * 4];
            CudaBuffer::from_tensor(action.tensor()).unwrap().copy_to_host(&mut out).unwrap();
            let values: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect();
            assert!(values.iter().all(|v| v.is_finite()), "non-finite action");
            assert!(values.chunks(WIDTH).all(|row| row[PHYSICAL_DIMS..].iter().all(|v| *v == 0.0)), "padded action dimensions must be zero");
            out
        }

        fn mode(plan: &dyn PreparedInference) -> (ExecutionMode, Option<String>) {
            match plan.status() {
                PreparationStatus::Ready { mode, fallback_reason } => (mode, fallback_reason),
                other => panic!("plan is not ready: {other:?}"),
            }
        }

        /// Resets the injected capture failure even when an assertion fails.
        struct CaptureFailure;

        impl CaptureFailure {
            fn inject() -> Self {
                inject_capture_failure(true);
                Self
            }
        }

        impl Drop for CaptureFailure {
            fn drop(&mut self) {
                inject_capture_failure(false);
            }
        }

        #[test]
        #[ignore = "requires a CUDA device and APXINF_MOLMOACT2_TEST_CHECKPOINT"]
        fn execution_paths_agree_and_follow_the_runner_contract() -> Result<()> {
            let dir = PathBuf::from(std::env::var("APXINF_MOLMOACT2_TEST_CHECKPOINT").expect("APXINF_MOLMOACT2_TEST_CHECKPOINT"));
            let cfg = MolmoAct2Config::from_file(&dir.join("config.json"))?;
            let ctx = Rc::new(CudaContext::new_with_autotune(0, false).map_err(Error::Cuda)?);
            let weights = Rc::new(Bf16Weights::load(&dir, &cfg, &ctx)?);
            let packed = weights.expert.blocks.iter().filter(|block| {
                matches!(&block.mlp, crate::cuda_molmoact2::weights::ExpertMlp::Packed { .. })
            }).count();
            eprintln!("MolmoAct2 packed Expert FFN blocks: {packed}/{}", cfg.expert.layers);
            let packed_qkv = weights.expert.blocks.iter().filter(|block| {
                matches!(&block.self_qkv, crate::cuda_molmoact2::weights::ExpertQkv::Packed { .. })
            }).count();
            eprintln!("MolmoAct2 packed Expert QKV blocks: {packed_qkv}/{}", cfg.expert.layers);
            let packed_vlm = weights.planar_vlm_blocks();
            if weights.vlm_planar.is_some() && (cfg.text.hidden, cfg.text.intermediate) == (2560, 9728) {
                assert_eq!(packed_vlm, cfg.text.layers - 1, "every executed VLM FFN should pack");
            }
            let gemm = GemmPolicy { online_tune: false, ..Default::default() };
            let attention = AttentionPolicy { online_tune: false, ..Default::default() };
            // The `Eager` policy: `infer` is prepared eager. Graph plans are built explicitly with `prepare_for`.
            let runner = ModelRunner::with_policy(ctx, weights, cfg.clone(), gemm, attention, ExecutionPolicy::Eager)?;

            let ids_a = prompt(&cfg, 24, 0, false);
            assert!(!PlanarSwiGlu::supports_rows(ids_a.len()), "this profile must exercise the dense fallback");
            let scratch_bytes = if packed_vlm == 0 { 0 } else { 3 * 2560 * 9728 * 2 };
            assert_eq!(ids_a.len(), 423, "pin the ordinary-length LIBERO regression");
            let a = Input::new(&cfg, 1, &ids_a, 1);
            let ids_c = prompt(&cfg, 30, 0, false); // another token structure
            let c = Input::new(&cfg, 1, &ids_c, 1);
            let ids_e = prompt(&cfg, 24, 0, true); // same length, fewer visible context rows
            let e = Input::new(&cfg, 1, &ids_e, 1);

            // The reference path: raw eager, nothing prepared and nothing shared between calls.
            let raw_a = bytes(&runner.run(&a.request())?);

            // ---- public `infer` with the Eager policy is the prepared eager path
            assert_eq!(runner.execution_mode(), "eager");
            let first_infer = std::time::Instant::now();
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a, "prepared eager equals raw eager");
            let plan = runner.implicit_plan().expect("infer prepares a plan");
            eprintln!("MolmoAct2 eager probe bytes={}, first infer including preparation={:?}", plan.probe_bytes, first_infer.elapsed());
            assert_eq!(plan.probe_bytes, 256 << 20);
            assert!(!plan.is_graph());
            assert_eq!(plan.vlm_ffn_selection(), (0, scratch_bytes), "prepared eager reserves at most one layer of dense scratch");
            assert_eq!(mode(&*plan), (ExecutionMode::Eager, None));
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a);
            assert!(Rc::ptr_eq(&plan, &runner.implicit_plan().unwrap()), "the same structure reuses the plan");

            // ---- changed content takes effect; the original request restores the result
            let other_image = Input::new(&cfg, 2, &ids_a, 1);
            let other_prompt = Input::new(&cfg, 1, &prompt(&cfg, 24, 1, false), 1);
            let other_noise = Input::new(&cfg, 1, &ids_a, 2);
            for (label, input) in [("image", &other_image), ("prompt", &other_prompt), ("noise", &other_noise)] {
                assert_ne!(bytes(&runner.infer(&input.request())?), raw_a, "changing the {label} must change the actions");
                assert!(Rc::ptr_eq(&plan, &runner.implicit_plan().unwrap()));
                assert_eq!(bytes(&runner.infer(&a.request())?), raw_a, "restoring the {label} restores the result");
            }
            let all_changed = Input::new(&cfg, 2, &prompt(&cfg, 24, 1, false), 2);
            let raw_changed = bytes(&runner.run(&all_changed.request())?);
            assert_eq!(bytes(&runner.infer(&all_changed.request())?), raw_changed, "in-place rebinding equals a fresh raw run");
            assert_eq!(plan.recovery_waits.get(), 0, "successful requests skip the pre-bind wait");
            plan.fail_after_enqueue.set(true);
            let error = runner.infer(&all_changed.request()).err().expect("injected eager failure");
            assert!(error.to_string().contains("injected failure after enqueue"));
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a, "eager recovers after enqueue");
            assert_eq!(plan.recovery_waits.get(), 1);
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a);
            assert_eq!(plan.recovery_waits.get(), 1, "successful recovery clears the pending state");
            drop(plan); // no handle to a plan may outlive its eviction below

            // ---- an earlier result is independent of later requests and of plan teardown
            let held = runner.infer(&a.request())?;
            assert_eq!(bytes(&held), raw_a);
            runner.infer(&all_changed.request())?;
            assert_eq!(bytes(&held), raw_a, "a later request must not overwrite an earlier result");
            runner.clear_prepared()?;
            assert!(runner.implicit_plan().is_none());
            assert_eq!(bytes(&held), raw_a, "a result outlives its plan");

            // ---- rejected requests leave the plan usable
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a);
            let plan = runner.implicit_plan().unwrap();
            let mut with_state = Input::new(&cfg, 1, &ids_a, 1);
            with_state.observation.state = Some(Tensor::zeros(vec![8], DType::F32));
            assert!(runner.infer(&with_state.request()).is_err(), "a continuous state is rejected");
            let wrong_noise = Tensor::zeros(vec![HORIZON, WIDTH], DType::F32);
            assert!(runner.infer(&VlaRequest::provided(&a.observation, &wrong_noise)).is_err(), "noise without the batch axis is rejected");
            assert!(Rc::ptr_eq(&plan, &runner.implicit_plan().unwrap()), "a rejection keeps the cached plan");
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a);
            let plan_a = Rc::downgrade(&plan);
            drop(plan);

            // ---- device-generated noise: deterministic per key, different between keys
            let generated = |seed: u64| -> Result<Vec<u8>> { Ok(bytes(&runner.infer(&VlaRequest::generated(&a.observation, RngKey::new(seed, 0, 0)))?)) };
            let (g1, g1_again, g2) = (generated(1)?, generated(1)?, generated(2)?);
            assert_eq!(g1, g1_again);
            assert_ne!(g1, g2);

            // ---- a different structure replaces (and releases) the plan, a fewer-rows one too; going back works
            runner.infer(&c.request())?;
            assert!(plan_a.upgrade().is_none(), "a longer prompt prepares another plan and releases the old one");
            let plan_c = Rc::downgrade(&runner.implicit_plan().unwrap());
            runner.infer(&e.request())?;
            assert!(plan_c.upgrade().is_none(), "fewer visible context rows prepare another plan");
            assert_eq!(bytes(&runner.infer(&a.request())?), raw_a);
            runner.clear_prepared()?;

            // ---- explicit plans, one at a time
            let eager = runner.prepare_for(&a.request(), ExecutionPolicy::Eager)?;
            assert_eq!(mode(&*eager), (ExecutionMode::Eager, None));
            assert_eq!(bytes(&eager.run(&a.request())?), raw_a);
            assert!(eager.run(&c.request()).is_err(), "another token count does not fit the plan");
            assert!(eager.run(&e.request()).is_err(), "other visible context rows do not fit the plan");
            assert_eq!(bytes(&eager.run(&a.request())?), raw_a, "a rejected request leaves the plan usable");
            drop(eager);

            let started = std::time::Instant::now();
            let graph = runner.build_plan(&a.request(), runner.model.analyze(&ids_a)?, ExecutionPolicy::RequireGraph)?;
            eprintln!("MolmoAct2 graph probe bytes={}, preparation={:?}", graph.probe_bytes, started.elapsed());
            assert_eq!(graph.probe_bytes, 256 << 20);
            assert_eq!(mode(&graph), (ExecutionMode::Graph, None));
            assert_eq!(graph.vlm_ffn_selection(), (0, scratch_bytes), "graph reserves at most one layer of dense scratch");
            assert_eq!(bytes(&graph.run(&a.request())?), raw_a, "graph equals raw eager");
            assert_eq!(bytes(&graph.run(&a.request())?), raw_a, "replays repeat");
            eprintln!("MolmoAct2 dense VLM FFN fallback: rows={}, scratch bytes={scratch_bytes}, eager/graph parity", ids_a.len());
            assert_eq!(graph.recovery_waits.get(), 0);
            graph.fail_after_enqueue.set(true);
            let error = graph.run(&all_changed.request()).err().expect("injected graph failure");
            assert!(error.to_string().contains("injected failure after enqueue"));
            assert_eq!(bytes(&graph.run(&a.request())?), raw_a, "graph recovers after enqueue");
            assert_eq!(graph.recovery_waits.get(), 1);
            assert_eq!(bytes(&graph.run(&all_changed.request())?), raw_changed, "changed inputs reach the graph");
            assert_eq!(graph.recovery_waits.get(), 1);
            assert!(graph.run(&e.request()).is_err());
            assert_eq!(bytes(&graph.run(&a.request())?), raw_a);
            drop(graph);

            // a second token structure: graph equals prepared eager
            let (eager_c, graph_c) = {
                let eager = runner.prepare_for(&c.request(), ExecutionPolicy::Eager)?;
                let eager_c = bytes(&eager.run(&c.request())?);
                drop(eager);
                let graph = runner.prepare_for(&c.request(), ExecutionPolicy::RequireGraph)?;
                (eager_c, bytes(&graph.run(&c.request())?))
            };
            assert_eq!(eager_c, graph_c);
            assert_ne!(eager_c, raw_a);

            // ---- capture failure: an error for RequireGraph, a recorded fallback for PreferGraph, nothing for Eager
            {
                let _failing = CaptureFailure::inject();
                assert!(runner.prepare_for(&a.request(), ExecutionPolicy::RequireGraph).is_err());
                let fallback = runner.prepare_for(&a.request(), ExecutionPolicy::PreferGraph)?;
                let (fallback_mode, reason) = mode(&*fallback);
                assert_eq!(fallback_mode, ExecutionMode::Eager);
                assert!(reason.is_some_and(|r| r.contains("injected capture failure")));
                assert_eq!(bytes(&fallback.run(&a.request())?), raw_a, "the fallback plan computes the same actions");
                drop(fallback);
                let eager = runner.prepare_for(&a.request(), ExecutionPolicy::Eager)?;
                assert_eq!(mode(&*eager), (ExecutionMode::Eager, None), "Eager never captures");
            }
            let recovered = runner.prepare_for(&a.request(), ExecutionPolicy::RequireGraph)?;
            assert_eq!(mode(&*recovered), (ExecutionMode::Graph, None));
            assert_eq!(bytes(&recovered.run(&a.request())?), raw_a);
            drop(recovered);

            // Same build, checkpoint, shape and policy; change only probe sizing.
            for adaptive in [false, true, true, false] {
                let host = runner.model.analyze(&ids_a)?;
                let started = std::time::Instant::now();
                let plan = if adaptive {
                    runner.build_plan(&a.request(), host, ExecutionPolicy::RequireGraph)?
                } else {
                    super::super::super::prepare::Plan::build_with_probe_capacities(
                        Rc::clone(&runner.model), Rc::clone(&runner.ctx), &a.request(), host,
                        ExecutionPolicy::RequireGraph, &[3 << 30],
                    )?
                };
                eprintln!("MolmoAct2 probe A/B adaptive={adaptive} bytes={} build_ms={:.3}",
                    plan.probe_bytes, started.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(plan.probe_bytes, if adaptive { 256 << 20 } else { 3 << 30 });
                assert_eq!(bytes(&plan.run(&a.request())?), raw_a);
            }
            Ok(())
        }
    }
}
