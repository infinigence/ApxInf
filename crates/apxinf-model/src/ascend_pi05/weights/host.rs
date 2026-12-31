//! Typed π0.5 checkpoint weights.
//!
//! LeRobot checkpoints use Hugging Face's `[out, in]` linear layout. ApxInf's
//! row-major GEMMs consume `[in, out]`, so every projection is physically
//! transposed while loading. Gemma language RMSNorm parameters are learned
//! offsets and are converted once to their final `1 + weight` scale.

use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Tensor};
use half::bf16;

use crate::ascend_pi05::{GemmaVariantConfig, Pi05Config};

const ROOT: &str = "paligemma_with_expert";

#[derive(Debug)]
pub struct LinearWeights {
    /// Physical `[in, out]` matrix used by row-major GEMM. BF16 in the plain and
    /// int8-dynamic recipes; F8E4M3 `[out, in]` codes in the offline FP8 recipe.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    /// FP8 per-output-channel dequant scale `[out]`. F32 for the six
    /// `fp8_dynamic_layers` sites (the runtime quantizes the activation per
    /// token); I64 for cast-only sites, pre-encoded to the
    /// `npu_trans_quant_param` form `aclnnQuantMatmulV4` requires when no
    /// `pertokenScale` is given. Unit scale for non-FP8 weights.
    pub weight_scale: Tensor,
    /// True when the runtime quantizes this projection's activation per token
    /// (`fp8_dynamic_layers`). False for cast-only sites and non-FP8 weights.
    pub fp8_dynamic: bool,
}

impl LinearWeights {
    /// BF16/int8 construction with the unit-scale, non-FP8 defaults.
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            weight,
            bias,
            weight_scale: Tensor::from_f32(vec![1], &[1.0]).expect("unit scale"),
            fp8_dynamic: false,
        }
    }
}

#[derive(Debug)]
pub struct LayerNormWeights {
    pub weight: Tensor,
    pub bias: Tensor,
}

#[derive(Debug)]
pub struct AdaRmsNormWeights {
    /// Conditioning projection `[width, 3 * width]`.
    pub modulation: LinearWeights,
}

#[derive(Debug)]
pub struct VisionBlockWeights {
    pub norm1: LayerNormWeights,
    pub q: LinearWeights,
    pub k: LinearWeights,
    pub v: LinearWeights,
    pub output: LinearWeights,
    pub norm2: LayerNormWeights,
    pub fc1: LinearWeights,
    pub fc2: LinearWeights,
}

#[derive(Debug)]
pub struct VisionWeights {
    /// Flattened patch convolution `[3 * patch * patch, vision_width]`.
    pub patch_embedding: LinearWeights,
    pub position_embedding: Tensor,
    pub blocks: Vec<VisionBlockWeights>,
    pub post_layer_norm: LayerNormWeights,
    pub multimodal_projector: LinearWeights,
    /// Tied PaliGemma token embedding `[vocab, language_width]`.
    pub token_embedding: Tensor,
}

#[derive(Debug)]
pub struct GemmaAttentionWeights {
    pub q: LinearWeights,
    pub k: LinearWeights,
    pub v: LinearWeights,
    pub output: LinearWeights,
}

#[derive(Debug)]
pub struct GemmaMlpWeights {
    pub gate: LinearWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
}

#[derive(Debug)]
pub struct LanguageLayerWeights {
    /// Final multiplicative scale, after applying Gemma's `1 + weight` rule.
    pub input_norm_scale: Tensor,
    pub attention: GemmaAttentionWeights,
    pub post_attention_norm_scale: Tensor,
    pub mlp: GemmaMlpWeights,
}

#[derive(Debug)]
pub struct ActionLayerWeights {
    pub input_norm: AdaRmsNormWeights,
    pub attention: GemmaAttentionWeights,
    pub post_attention_norm: AdaRmsNormWeights,
    pub mlp: GemmaMlpWeights,
}

#[derive(Debug)]
pub struct Pi05Weights {
    pub vision: VisionWeights,
    pub language_layers: Vec<LanguageLayerWeights>,
    pub language_final_norm_scale: Tensor,
    pub action_layers: Vec<ActionLayerWeights>,
    pub action_final_norm: AdaRmsNormWeights,
    pub action_in: LinearWeights,
    pub action_out: LinearWeights,
    pub time_mlp_in: LinearWeights,
    pub time_mlp_out: LinearWeights,
}

impl Pi05Weights {
    /// Load a single-file or sharded LeRobot/OpenPI SafeTensors checkpoint.
    pub fn from_safetensors(config: &Pi05Config, path: &Path) -> Result<Self> {
        Self::from_safetensors_with_recipe(config, path, false, false, false)
    }

    pub(in crate::ascend_pi05) fn from_safetensors_with_recipe(
        config: &Pi05Config,
        path: &Path,
        int8: bool,
        fp8: bool,
        mxfp4: bool,
    ) -> Result<Self> {
        let io_start = std::time::Instant::now();
        let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
            .map_err(|error| Error::Other(format!("load π0.5 SafeTensors: {error}")))?;
        let io_elapsed = io_start.elapsed();
        let map_start = std::time::Instant::now();
        let result = Self::from_map_with_recipe(config, tensors, int8, fp8, None, mxfp4);
        eprintln!(
            "[apxinf] from_safetensors: io={:.3}s from_map={:.3}s total={:.3}s",
            io_elapsed.as_secs_f64(),
            map_start.elapsed().as_secs_f64(),
            io_start.elapsed().as_secs_f64(),
        );
        result
    }

    /// Consume a LeRobot/OpenPI π0.5 safetensors map and validate every tensor
    /// required by the inference graph. Unused action LM-head weights may remain.
    pub fn from_map(config: &Pi05Config, tensors: HashMap<String, Tensor>) -> Result<Self> {
        Self::from_map_with_recipe(config, tensors, false, false, None, false)
    }

    /// Build the typed host weights for one quantization recipe.
    ///
    /// `fp8` reads the offline FP8 (`fp8-mixed6`) checkpoint schema: the 126
    /// language linears are pre-quantized to F8E4M3 `qweight` plus a
    /// per-output-channel `weight_scale`, while vision and the action expert
    /// keep canonical BF16 weights. `fp8_dynamic` names the per-token dynamic
    /// sites (defaults to the six `fp8-mixed6` `mlp.down_proj` layers).
    pub(super) fn from_map_with_recipe(
        config: &Pi05Config,
        mut tensors: HashMap<String, Tensor>,
        int8: bool,
        fp8: bool,
        fp8_dynamic: Option<Vec<String>>,
        #[allow(unused_variables)] mxfp4: bool,
    ) -> Result<Self> {
        config.validate()?;
        normalize_lerobot_prefix(&mut tensors);

        let _vision_start = std::time::Instant::now();
        let vision_prefix = format!("{ROOT}.paligemma.model.vision_tower.vision_model");
        let language_prefix = format!("{ROOT}.paligemma.model.language_model");
        let action_prefix = format!("{ROOT}.gemma_expert.model");
        // Full-domain offline MXFP4 detection (ViT 162 + LLM 126 + DiT 126 =
        // 414 quantized sites, aligned with the offline exporter's
        // `ckpt_mxfp4_w4a4`). When true, the vision/language/action towers take
        // their pre-quantized qweight/weight_scale payloads instead of the
        // canonical BF16 weights; Connector/ActionIO/adarms/norm/embed stay
        // BF16 in every case.
        #[cfg(feature = "ascend-950-mxfp4")]
        let mxfp4_offline_full = mxfp4
            && super::mxfp4::offline_checkpoint_full_present(
                &tensors,
                &[
                    format!("{language_prefix}.layers.0.self_attn.q_proj.qweight"),
                    format!("{vision_prefix}.encoder.layers.0.self_attn.q_proj.qweight"),
                    format!("{action_prefix}.layers.0.self_attn.q_proj.qweight"),
                ],
            );
        #[cfg(not(feature = "ascend-950-mxfp4"))]
        let mxfp4_offline_full = false;
        if mxfp4_offline_full {
            eprintln!(
                "[apxinf] mxfp4: full-domain offline checkpoint detected \
                 (ViT 162 + LLM 126 + DiT 126 = 414 sites) — loading pre-quantized \
                 E2M1/E8M0 payloads (no RTN)"
            );
        }
        // `fp8-mixed6` pre-quantizes the vision tower: every projection stores
        // `qweight`/`weight_scale` instead of a BF16 `weight`. The older `fp8`
        // checkpoint keeps vision BF16 and quantizes at upload, so the loader
        // picks the schema per checkpoint rather than per flag.
        #[cfg(feature = "ascend-950-fp8")]
        let vision_offline_fp8 = fp8
            && super::fp8_static::has_offline_fp8(
                &tensors,
                &format!(
                    "{vision_prefix}.encoder.layers.0.self_attn.q_proj"
                ),
            );
        let vision_linear =
            |tensors: &mut HashMap<String, Tensor>, name: &str| -> Result<LinearWeights> {
                #[cfg(feature = "ascend-950-fp8")]
                if vision_offline_fp8 {
                    return super::fp8_static::take_offline_fp8_linear(tensors, name);
                }
                take_linear_recipe(tensors, name, mxfp4_offline_full, true)
            };
        let mut vision_blocks = Vec::with_capacity(config.vision_depth);
        for layer in 0..config.vision_depth {
            let p = format!("{vision_prefix}.encoder.layers.{layer}");
            vision_blocks.push(VisionBlockWeights {
                norm1: take_layer_norm(&mut tensors, &format!("{p}.layer_norm1"))?,
                q: vision_linear(&mut tensors, &format!("{p}.self_attn.q_proj"))?,
                k: vision_linear(&mut tensors, &format!("{p}.self_attn.k_proj"))?,
                v: vision_linear(&mut tensors, &format!("{p}.self_attn.v_proj"))?,
                output: vision_linear(&mut tensors, &format!("{p}.self_attn.out_proj"))?,
                norm2: take_layer_norm(&mut tensors, &format!("{p}.layer_norm2"))?,
                fc1: vision_linear(&mut tensors, &format!("{p}.mlp.fc1"))?,
                fc2: vision_linear(&mut tensors, &format!("{p}.mlp.fc2"))?,
            });
        }

        let patch_weight_name = format!("{vision_prefix}.embeddings.patch_embedding.weight");
        let patch_weight = take(&mut tensors, &patch_weight_name)?;
        let expected_patch_elements =
            config.vision_width * 3 * config.patch_size * config.patch_size;
        if patch_weight.numel() != expected_patch_elements {
            return Err(Error::Other(format!(
                "{patch_weight_name}: expected {expected_patch_elements} elements, got {}",
                patch_weight.numel()
            )));
        }
        let patch_weight = patch_weight.reshape(vec![
            config.vision_width,
            3 * config.patch_size * config.patch_size,
        ])?;
        let patch_embedding = LinearWeights::new(
            transpose_2d(&patch_weight)?,
            Some(take(
                &mut tensors,
                &format!("{vision_prefix}.embeddings.patch_embedding.bias"),
            )?),
        );

        let vision = VisionWeights {
            patch_embedding,
            position_embedding: take(
                &mut tensors,
                &format!("{vision_prefix}.embeddings.position_embedding.weight"),
            )?,
            blocks: vision_blocks,
            post_layer_norm: take_layer_norm(
                &mut tensors,
                &format!("{vision_prefix}.post_layernorm"),
            )?,
            multimodal_projector: take_linear(
                &mut tensors,
                &format!("{ROOT}.paligemma.model.multi_modal_projector.linear"),
                true,
            )?,
            token_embedding: take_any(
                &mut tensors,
                &[
                    format!("{ROOT}.paligemma.model.language_model.embed_tokens.weight"),
                    format!("{ROOT}.paligemma.lm_head.weight"),
                ],
            )?,
        };

        let _vision_elapsed = _vision_start.elapsed();
        let _lang_start = std::time::Instant::now();
        let language_prefix = format!("{ROOT}.paligemma.model.language_model");

        let language_layers = match (fp8, mxfp4) {
            // MXFP4 W4A4 (950 op set only; `load.rs` rejects the variant on
            // other builds before reaching this point). An offline MXFP4
            // checkpoint (`qweight`/`weight_scale` payloads) loads untouched; a
            // canonical BF16 checkpoint falls back to the load-time RTN.
            (false, true) => {
                #[cfg(feature = "ascend-950-mxfp4")]
                {
                    if super::mxfp4::offline_checkpoint_present(&tensors, &language_prefix) {
                        eprintln!(
                            "[apxinf] mxfp4: offline checkpoint detected — \
                             loading pre-quantized E2M1/E8M0 payloads (no RTN)"
                        );
                        super::mxfp4::load_language_layers_offline(
                            config,
                            &mut tensors,
                            &language_prefix,
                        )?
                    } else {
                        eprintln!(
                            "[apxinf] mxfp4: canonical BF16 checkpoint — \
                             online RTN quantization at load time"
                        );
                        super::mxfp4::load_language_layers(config, &mut tensors, &language_prefix)?
                    }
                }
                #[cfg(not(feature = "ascend-950-mxfp4"))]
                {
                    return Err(Error::Other(
                        "PI0.5 mxfp4 requires the `ascend-950-mxfp4` build".into(),
                    ));
                }
            }
            #[cfg(feature = "ascend-950-fp8")]
            (true, _) => {
                let dynamic = Some(
                    fp8_dynamic.unwrap_or_else(super::fp8_static::default_dynamic_sites),
                );
                super::fp8_static::load_language_layers(
                    config,
                    &mut tensors,
                    &language_prefix,
                    &dynamic,
                )?
            }
            #[cfg(not(feature = "ascend-950-fp8"))]
            (true, _) => return Err(Error::Other("PI0.5 FP8 weights require ascend-950-fp8".into())),
            (false, false) => {

        // Phase 5c: Parallelize transpose_and_fold across language layers.
        // Step 1: Serially extract all tensors from the HashMap.
        struct LayerRaw {
            attention_scale: Tensor,
            mlp_scale: Tensor,
            q_weight: Tensor,
            k_weight: Tensor,
            v_weight: Tensor,
            o_linear: LinearWeights,
            gate_weight: Tensor,
            up_weight: Tensor,
            down_linear: LinearWeights,
        }
        let mut layer_raws: Vec<LayerRaw> = Vec::with_capacity(config.language.depth);
        for layer in 0..config.language.depth {
            let p = format!("{language_prefix}.layers.{layer}");
            let attention_scale =
                add_one(take(&mut tensors, &format!("{p}.input_layernorm.weight"))?)?;
            let mlp_scale = add_one(take(
                &mut tensors,
                &format!("{p}.post_attention_layernorm.weight"),
            )?)?;
            let attn_p = format!("{p}.self_attn");
            let mlp_p = format!("{p}.mlp");
            layer_raws.push(LayerRaw {
                attention_scale,
                mlp_scale,
                q_weight: take(&mut tensors, &format!("{attn_p}.q_proj.weight"))?,
                k_weight: take(&mut tensors, &format!("{attn_p}.k_proj.weight"))?,
                v_weight: take(&mut tensors, &format!("{attn_p}.v_proj.weight"))?,
                o_linear: take_linear(&mut tensors, &format!("{attn_p}.o_proj"), false)?,
                gate_weight: take(&mut tensors, &format!("{mlp_p}.gate_proj.weight"))?,
                up_weight: take(&mut tensors, &format!("{mlp_p}.up_proj.weight"))?,
                down_linear: take_linear(&mut tensors, &format!("{mlp_p}.down_proj"), false)?,
            });
        }

        // Step 2: Parallel transpose_and_fold — each layer is independent.
        std::thread::scope(|s| {
            let handles: Vec<_> = layer_raws
                .into_iter()
                .map(|raw| {
                    s.spawn(move || {
                        let attention = GemmaAttentionWeights {
                            q: LinearWeights::new(
                                transpose_and_fold(&raw.q_weight, &raw.attention_scale)?,
                                None,
                            ),
                            k: LinearWeights::new(
                                transpose_and_fold(&raw.k_weight, &raw.attention_scale)?,
                                None,
                            ),
                            v: LinearWeights::new(
                                transpose_and_fold(&raw.v_weight, &raw.attention_scale)?,
                                None,
                            ),
                            output: raw.o_linear,
                        };
                        let mlp = GemmaMlpWeights {
                            gate: LinearWeights::new(
                                if int8 {
                                    transpose_2d(&raw.gate_weight)?
                                } else {
                                    transpose_and_fold(&raw.gate_weight, &raw.mlp_scale)?
                                },
                                None,
                            ),
                            up: LinearWeights::new(
                                if int8 {
                                    transpose_2d(&raw.up_weight)?
                                } else {
                                    transpose_and_fold(&raw.up_weight, &raw.mlp_scale)?
                                },
                                None,
                            ),
                            down: raw.down_linear,
                        };
                        Ok(LanguageLayerWeights {
                            input_norm_scale: ones(raw.attention_scale.shape().dims())?,
                            attention,
                            post_attention_norm_scale: if int8 {
                                raw.mlp_scale
                            } else {
                                ones(raw.mlp_scale.shape().dims())?
                            },
                            mlp,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?
            }
        };

        let _lang_elapsed = _lang_start.elapsed();
        let _action_start = std::time::Instant::now();
        let action_prefix = format!("{ROOT}.gemma_expert.model");
        // `fp8-mixed6` also pre-quantizes the action expert, so its projections
        // store `qweight`/`weight_scale` instead of BF16 `weight`.
        #[cfg(feature = "ascend-950-fp8")]
        let action_offline_fp8 = fp8
            && super::fp8_static::has_offline_fp8(
                &tensors,
                &format!("{action_prefix}.layers.0.self_attn.q_proj"),
            );
        #[cfg(not(feature = "ascend-950-fp8"))]
        let action_offline_fp8 = false;
        let mut action_layers = Vec::with_capacity(config.action_expert.depth);
        for layer in 0..config.action_expert.depth {
            let p = format!("{action_prefix}.layers.{layer}");
            action_layers.push(ActionLayerWeights {
                input_norm: take_ada_norm(&mut tensors, &format!("{p}.input_layernorm"))?,
                attention: take_attention(&mut tensors, &p, action_offline_fp8, mxfp4_offline_full)?,
                post_attention_norm: take_ada_norm(
                    &mut tensors,
                    &format!("{p}.post_attention_layernorm"),
                )?,
                mlp: take_mlp(&mut tensors, &p, action_offline_fp8, mxfp4_offline_full)?,
            });
        }

        let _action_elapsed = _action_start.elapsed();
        let weights = Self {
            vision,
            language_layers,
            language_final_norm_scale: add_one(take(
                &mut tensors,
                &format!("{language_prefix}.norm.weight"),
            )?)?,
            action_layers,
            action_final_norm: take_ada_norm(&mut tensors, &format!("{action_prefix}.norm"))?,
            action_in: take_linear(&mut tensors, "action_in_proj", true)?,
            action_out: take_linear(&mut tensors, "action_out_proj", true)?,
            time_mlp_in: take_linear(&mut tensors, "time_mlp_in", true)?,
            time_mlp_out: take_linear(&mut tensors, "time_mlp_out", true)?,
        };

        eprintln!(
            "[apxinf] from_map phases: vision={:.3}s language={:.3}s action={:.3}s",
            _vision_elapsed.as_secs_f64(),
            _lang_elapsed.as_secs_f64(),
            _action_elapsed.as_secs_f64(),
        );
        let _ = (); // suppress unused warnings when phase timing is compiled out
        validate_shapes(config, &weights)?;
        Ok(weights)
    }

    /// Build deterministic random host weights for a config, with no checkpoint.
    ///
    /// Latency depends only on tensor shape and dtype, so a benchmark that only
    /// measures the engine (L0/L1) needs no trained weights. Every tensor is
    /// produced directly at ApxInf's final `[in, out]` orientation (no transpose
    /// or scale fold), filled by a seeded LCG in a small range so deep BF16/FP8
    /// stacks stay finite. RMSNorm scales are ones (the language folder already
    /// folds the learned offset into the projections, so the runtime multiplies
    /// by unit scale); LayerNorm gamma is one and beta is zero.
    pub fn synthetic(config: &Pi05Config, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = SyntheticRng::new(seed);

        let lang = &config.language;
        let action = &config.action_expert;
        let vision_qkv = config.vision_width; // SigLIP heads*head_dim == width
        let patch_width = 3 * config.patch_size * config.patch_size;

        let mut vision_blocks = Vec::with_capacity(config.vision_depth);
        for _ in 0..config.vision_depth {
            vision_blocks.push(VisionBlockWeights {
                norm1: synthetic_layer_norm(config.vision_width)?,
                q: synthetic_linear(&mut rng, config.vision_width, vision_qkv, true)?,
                k: synthetic_linear(&mut rng, config.vision_width, vision_qkv, true)?,
                v: synthetic_linear(&mut rng, config.vision_width, vision_qkv, true)?,
                output: synthetic_linear(&mut rng, vision_qkv, config.vision_width, true)?,
                norm2: synthetic_layer_norm(config.vision_width)?,
                fc1: synthetic_linear(&mut rng, config.vision_width, config.vision_mlp_dim, true)?,
                fc2: synthetic_linear(&mut rng, config.vision_mlp_dim, config.vision_width, true)?,
            });
        }

        let vision = VisionWeights {
            patch_embedding: synthetic_linear(&mut rng, patch_width, config.vision_width, true)?,
            position_embedding: synthetic_tensor(
                &mut rng,
                vec![config.patches_per_view(), config.vision_width],
            )?,
            blocks: vision_blocks,
            post_layer_norm: synthetic_layer_norm(config.vision_width)?,
            multimodal_projector: synthetic_linear(
                &mut rng,
                config.vision_width,
                lang.width,
                true,
            )?,
            token_embedding: synthetic_tensor(&mut rng, vec![config.vocab_size, lang.width])?,
        };

        let mut language_layers = Vec::with_capacity(lang.depth);
        for _ in 0..lang.depth {
            language_layers.push(LanguageLayerWeights {
                input_norm_scale: ones(&[lang.width])?,
                attention: synthetic_attention(&mut rng, lang)?,
                post_attention_norm_scale: ones(&[lang.width])?,
                mlp: synthetic_mlp(&mut rng, lang)?,
            });
        }

        let mut action_layers = Vec::with_capacity(action.depth);
        for _ in 0..action.depth {
            action_layers.push(ActionLayerWeights {
                input_norm: synthetic_ada_norm(&mut rng, action.width)?,
                attention: synthetic_attention(&mut rng, action)?,
                post_attention_norm: synthetic_ada_norm(&mut rng, action.width)?,
                mlp: synthetic_mlp(&mut rng, action)?,
            });
        }

        let weights = Self {
            vision,
            language_layers,
            language_final_norm_scale: ones(&[lang.width])?,
            action_layers,
            action_final_norm: synthetic_ada_norm(&mut rng, action.width)?,
            action_in: synthetic_linear(&mut rng, config.action_dim, action.width, true)?,
            action_out: synthetic_linear(&mut rng, action.width, config.action_dim, true)?,
            time_mlp_in: synthetic_linear(&mut rng, action.width, action.width, true)?,
            time_mlp_out: synthetic_linear(&mut rng, action.width, action.width, true)?,
        };

        validate_shapes(config, &weights)?;
        Ok(weights)
    }
}

/// Small deterministic LCG used only to fill synthetic benchmark weights.
struct SyntheticRng {
    state: u64,
}

impl SyntheticRng {
    /// Peak magnitude of every synthetic weight element. Small enough that deep
    /// BF16/FP8 stacks cannot overflow and trip the runtime's finite-output gate.
    const AMPLITUDE: f32 = 0.02;

    fn new(seed: u64) -> Self {
        // Offset the seed so seed=0 does not start the LCG at a fixed point.
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.state >> 33) as u32; // top 31 bits
        let unit = bits as f32 / (1u32 << 31) as f32; // [0, 1)
        (unit * 2.0 - 1.0) * Self::AMPLITUDE
    }
}

fn synthetic_tensor(rng: &mut SyntheticRng, shape: Vec<usize>) -> Result<Tensor> {
    let count: usize = shape.iter().product();
    let values: Vec<bf16> = (0..count).map(|_| bf16::from_f32(rng.next_f32())).collect();
    Tensor::from_bf16(shape, &values)
}

fn synthetic_linear(
    rng: &mut SyntheticRng,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinearWeights> {
    Ok(LinearWeights::new(
        synthetic_tensor(rng, vec![in_dim, out_dim])?,
        has_bias
            .then(|| synthetic_tensor(rng, vec![out_dim]))
            .transpose()?,
    ))
}

fn synthetic_layer_norm(dim: usize) -> Result<LayerNormWeights> {
    let weight = vec![bf16::ONE; dim];
    let bias = vec![bf16::ZERO; dim];
    Ok(LayerNormWeights {
        weight: Tensor::from_bf16(vec![dim], &weight)?,
        bias: Tensor::from_bf16(vec![dim], &bias)?,
    })
}

fn synthetic_ada_norm(rng: &mut SyntheticRng, width: usize) -> Result<AdaRmsNormWeights> {
    Ok(AdaRmsNormWeights {
        modulation: synthetic_linear(rng, width, 3 * width, true)?,
    })
}

fn synthetic_attention(
    rng: &mut SyntheticRng,
    config: &GemmaVariantConfig,
) -> Result<GemmaAttentionWeights> {
    let q = config.num_heads * config.head_dim;
    let kv = config.num_kv_heads * config.head_dim;
    Ok(GemmaAttentionWeights {
        q: synthetic_linear(rng, config.width, q, false)?,
        k: synthetic_linear(rng, config.width, kv, false)?,
        v: synthetic_linear(rng, config.width, kv, false)?,
        output: synthetic_linear(rng, q, config.width, false)?,
    })
}

fn synthetic_mlp(rng: &mut SyntheticRng, config: &GemmaVariantConfig) -> Result<GemmaMlpWeights> {
    Ok(GemmaMlpWeights {
        gate: synthetic_linear(rng, config.width, config.mlp_dim, false)?,
        up: synthetic_linear(rng, config.width, config.mlp_dim, false)?,
        down: synthetic_linear(rng, config.mlp_dim, config.width, false)?,
    })
}

fn take_attention(
    tensors: &mut HashMap<String, Tensor>,
    layer: &str,
    offline_fp8: bool,
    mx: bool,
) -> Result<GemmaAttentionWeights> {
    let p = format!("{layer}.self_attn");
    let linear = |tensors: &mut HashMap<String, Tensor>, name: &str| -> Result<LinearWeights> {
        #[cfg(feature = "ascend-950-fp8")]
        if offline_fp8 {
            return super::fp8_static::take_offline_fp8_linear(tensors, name);
        }
        take_linear_recipe(tensors, name, mx, false)
    };
    Ok(GemmaAttentionWeights {
        q: linear(tensors, &format!("{p}.q_proj"))?,
        k: linear(tensors, &format!("{p}.k_proj"))?,
        v: linear(tensors, &format!("{p}.v_proj"))?,
        output: linear(tensors, &format!("{p}.o_proj"))?,
    })
}

fn take_mlp(
    tensors: &mut HashMap<String, Tensor>,
    layer: &str,
    offline_fp8: bool,
    mx: bool,
) -> Result<GemmaMlpWeights> {
    let p = format!("{layer}.mlp");
    let linear = |tensors: &mut HashMap<String, Tensor>, name: &str| -> Result<LinearWeights> {
        #[cfg(feature = "ascend-950-fp8")]
        if offline_fp8 {
            return super::fp8_static::take_offline_fp8_linear(tensors, name);
        }
        take_linear_recipe(tensors, name, mx, false)
    };
    Ok(GemmaMlpWeights {
        gate: linear(tensors, &format!("{p}.gate_proj"))?,
        up: linear(tensors, &format!("{p}.up_proj"))?,
        down: linear(tensors, &format!("{p}.down_proj"))?,
    })
}

fn take_layer_norm(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
) -> Result<LayerNormWeights> {
    Ok(LayerNormWeights {
        weight: take(tensors, &format!("{prefix}.weight"))?,
        bias: take(tensors, &format!("{prefix}.bias"))?,
    })
}

fn take_ada_norm(tensors: &mut HashMap<String, Tensor>, prefix: &str) -> Result<AdaRmsNormWeights> {
    Ok(AdaRmsNormWeights {
        modulation: take_linear(tensors, &format!("{prefix}.dense"), true)?,
    })
}

/// Linear payload fetch that honours the online/offline quantization recipe.
/// `mx` selects the packed E2M1 `qweight` + E8M0 `weight_scale` schema used by
/// the offline `ckpt_mxfp4_w4a4` checkpoint; every other recipe keeps the
/// canonical BF16 `weight`.
fn take_linear_recipe(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    #[allow(unused_variables)] mx: bool,
    has_bias: bool,
) -> Result<LinearWeights> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if mx {
        return super::mxfp4::take_mx_linear(tensors, name, has_bias);
    }
    take_linear(tensors, name, has_bias)
}

fn take_linear(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    has_bias: bool,
) -> Result<LinearWeights> {
    let weight = transpose_2d(&take(tensors, &format!("{prefix}.weight"))?)?;
    let bias = has_bias
        .then(|| take(tensors, &format!("{prefix}.bias")))
        .transpose()?;
    Ok(LinearWeights::new(weight, bias))
}

pub(super) fn take(tensors: &mut HashMap<String, Tensor>, name: &str) -> Result<Tensor> {
    tensors
        .remove(name)
        .ok_or_else(|| Error::Other(format!("missing π0.5 weight `{name}`")))
}

fn take_any(tensors: &mut HashMap<String, Tensor>, names: &[String]) -> Result<Tensor> {
    for name in names {
        if let Some(tensor) = tensors.remove(name) {
            return Ok(tensor);
        }
    }
    Err(Error::Other(format!(
        "missing π0.5 weight (accepted aliases: {})",
        names.join(", ")
    )))
}

fn normalize_lerobot_prefix(tensors: &mut HashMap<String, Tensor>) {
    let canonical_prefix = format!("{ROOT}.");
    let wrapped_prefix = format!("model.{ROOT}.");
    if tensors
        .keys()
        .any(|name| name.starts_with(&canonical_prefix))
        || !tensors.keys().any(|name| name.starts_with(&wrapped_prefix))
    {
        return;
    }
    *tensors = std::mem::take(tensors)
        .into_iter()
        .map(|(name, tensor)| {
            let name = name.strip_prefix("model.").unwrap_or(&name).to_owned();
            (name, tensor)
        })
        .collect();
}

pub(super) fn transpose_2d(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "π0.5 linear weight must be 2D, got shape {dims:?}"
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    match tensor.dtype() {
        DType::F32 => {
            let src = tensor.as_f32()?;
            let mut dst = vec![0.0; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_f32(vec![cols, rows], &dst)
        }
        DType::F16 => {
            let src = tensor.as_f16()?;
            let mut dst = vec![half::f16::ZERO; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_f16(vec![cols, rows], &dst)
        }
        DType::BF16 => {
            // Blocked transpose for cache efficiency: process BLOCK×BLOCK tiles
            // so both src and dst accesses stay within L1/L2 cache.
            const BLOCK: usize = 64;
            let src = tensor.as_bf16()?;
            let mut dst = vec![bf16::ZERO; src.len()];
            for row_start in (0..rows).step_by(BLOCK) {
                let row_end = (row_start + BLOCK).min(rows);
                for col_start in (0..cols).step_by(BLOCK) {
                    let col_end = (col_start + BLOCK).min(cols);
                    for row in row_start..row_end {
                        let src_base = row * cols;
                        for col in col_start..col_end {
                            dst[col * rows + row] = src[src_base + col];
                        }
                    }
                }
            }
            Tensor::from_bf16(vec![cols, rows], &dst)
        }
        DType::F8E4M3 => {
            let src = tensor.as_f8_e4m3()?;
            let mut dst = vec![0u8; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_f8_e4m3(vec![cols, rows], &dst)
        }
        dtype => Err(Error::Other(format!(
            "π0.5 cannot transpose a {dtype} checkpoint tensor"
        ))),
    }
}

pub(super) fn add_one(tensor: Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims().to_vec();
    match tensor.dtype() {
        DType::F32 => {
            let values = tensor.as_f32()?.iter().map(|x| x + 1.0).collect::<Vec<_>>();
            Tensor::from_f32(dims, &values)
        }
        DType::F16 => {
            let values = tensor
                .as_f16()?
                .iter()
                .map(|x| half::f16::from_f32(x.to_f32() + 1.0))
                .collect::<Vec<_>>();
            Tensor::from_f16(dims, &values)
        }
        DType::BF16 => {
            let values = tensor
                .as_bf16()?
                .iter()
                .map(|x| bf16::from_f32(x.to_f32() + 1.0))
                .collect::<Vec<_>>();
            Tensor::from_bf16(dims, &values)
        }
        DType::F8E4M3 => Err(Error::Other(
            "π0.5 RMSNorm parameters cannot be stored as unscaled FP8".into(),
        )),
        dtype => Err(Error::Other(format!(
            "π0.5 RMSNorm parameters cannot use dtype {dtype}"
        ))),
    }
}

fn ones(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32(shape.to_vec(), &vec![1.0; shape.iter().product()])
}

/// Transpose a 2D weight and fold a per-row scale in a single pass.
///
/// Input weight is [out_features, in_features] (safetensors layout).
/// Output weight is [in_features, out_features] with each output row `r`
/// multiplied by `scale[r]`. This merges `transpose_2d` + `fold_input_scale`
/// into one traversal, halving memory bandwidth for the 5 folded linears
/// per language layer.
fn transpose_and_fold(tensor: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 || scale.shape().dims() != [dims[1]] {
        return Err(Error::Other(format!(
            "π0.5 transpose_and_fold mismatch: weight {dims:?}, scale {:?}",
            scale.shape().dims()
        )));
    }
    // Input: [out_features, in_features] (safetensors layout).
    // Scale: [in_features] — one multiplier per input feature.
    // Output: [in_features, out_features] — transposed, each output row `r`
    // (corresponding to input feature r) multiplied by scale[r].
    let (rows, cols) = (dims[0], dims[1]);
    let scale_f32 = scale.to_f32_vec()?;
    if tensor.dtype() == DType::BF16 {
        const BLOCK: usize = 64;
        let src = tensor.as_bf16()?;
        let mut dst = vec![bf16::ZERO; src.len()];
        for row_start in (0..rows).step_by(BLOCK) {
            let row_end = (row_start + BLOCK).min(rows);
            for col_start in (0..cols).step_by(BLOCK) {
                let col_end = (col_start + BLOCK).min(cols);
                for col in col_start..col_end {
                    let multiplier = scale_f32[col];
                    let dst_base = col * rows;
                    for row in row_start..row_end {
                        dst[dst_base + row] =
                            bf16::from_f32(src[row * cols + col].to_f32() * multiplier);
                    }
                }
            }
        }
        return Tensor::from_bf16(vec![cols, rows], &dst);
    }
    // F32 fallback
    let src = tensor.to_f32_vec()?;
    let mut dst = vec![0.0f32; src.len()];
    for col in 0..cols {
        let multiplier = scale_f32[col];
        let dst_base = col * rows;
        for row in 0..rows {
            dst[dst_base + row] = src[row * cols + col] * multiplier;
        }
    }
    Tensor::from_f32(vec![cols, rows], &dst)
}

fn fold_input_scale(mut linear: LinearWeights, scale: &Tensor) -> Result<LinearWeights> {
    let dims = linear.weight.shape().dims();
    if dims.len() != 2 || scale.shape().dims() != [dims[0]] {
        return Err(Error::Other(format!(
            "π0.5 input-scale fold mismatch: weight {dims:?}, scale {:?}",
            scale.shape().dims()
        )));
    }
    // BF16 fast path: keep weight dtype as BF16, avoid F32 round-trip that would
    // force downstream concat_host_2d and to_bf16_host onto the slow F32 path.
    // Scale is small (2048 elems) — convert to f32 regardless of its dtype.
    if linear.weight.dtype() == DType::BF16 {
        let mut weight = linear.weight.as_bf16()?.to_vec();
        let scale_f32 = scale.to_f32_vec()?;
        for (row, multiplier) in weight.chunks_exact_mut(dims[1]).zip(&scale_f32) {
            for value in row {
                *value = bf16::from_f32(value.to_f32() * multiplier);
            }
        }
        linear.weight = Tensor::from_bf16(dims.to_vec(), &weight)?;
        return Ok(linear);
    }
    let mut weight = linear.weight.to_f32_vec()?;
    let scale = scale.to_f32_vec()?;
    for (row, multiplier) in weight.chunks_exact_mut(dims[1]).zip(scale) {
        for value in row {
            *value *= multiplier;
        }
    }
    linear.weight = Tensor::from_f32(dims.to_vec(), &weight)?;
    Ok(linear)
}

fn validate_shapes(config: &Pi05Config, weights: &Pi05Weights) -> Result<()> {
    expect_shape(
        "token_embedding",
        &weights.vision.token_embedding,
        &[config.vocab_size, config.language.width],
    )?;
    expect_linear(
        "multimodal_projector",
        &weights.vision.multimodal_projector,
        config.vision_width,
        config.language.width,
    )?;
    expect_linear(
        "action_in_proj",
        &weights.action_in,
        config.action_dim,
        config.action_expert.width,
    )?;
    expect_linear(
        "action_out_proj",
        &weights.action_out,
        config.action_expert.width,
        config.action_dim,
    )?;
    expect_linear(
        "time_mlp_in",
        &weights.time_mlp_in,
        config.action_expert.width,
        config.action_expert.width,
    )?;
    expect_linear(
        "time_mlp_out",
        &weights.time_mlp_out,
        config.action_expert.width,
        config.action_expert.width,
    )?;
    validate_expert_shapes("language", &config.language, &weights.language_layers)?;
    validate_action_shapes(&config.action_expert, &weights.action_layers)?;
    Ok(())
}

fn validate_expert_shapes(
    name: &str,
    config: &GemmaVariantConfig,
    layers: &[LanguageLayerWeights],
) -> Result<()> {
    if layers.len() != config.depth {
        return Err(Error::Other(format!(
            "{name}: expected {} layers, got {}",
            config.depth,
            layers.len()
        )));
    }
    for (index, layer) in layers.iter().enumerate() {
        validate_attention(name, index, config, &layer.attention)?;
        validate_mlp(name, index, config, &layer.mlp)?;
    }
    Ok(())
}

fn validate_action_shapes(
    config: &GemmaVariantConfig,
    layers: &[ActionLayerWeights],
) -> Result<()> {
    if layers.len() != config.depth {
        return Err(Error::Other(format!(
            "action: expected {} layers, got {}",
            config.depth,
            layers.len()
        )));
    }
    for (index, layer) in layers.iter().enumerate() {
        validate_attention("action", index, config, &layer.attention)?;
        validate_mlp("action", index, config, &layer.mlp)?;
    }
    Ok(())
}

fn validate_attention(
    name: &str,
    index: usize,
    config: &GemmaVariantConfig,
    attention: &GemmaAttentionWeights,
) -> Result<()> {
    expect_linear(
        &format!("{name}.{index}.q"),
        &attention.q,
        config.width,
        config.num_heads * config.head_dim,
    )?;
    let kv = config.num_kv_heads * config.head_dim;
    expect_linear(&format!("{name}.{index}.k"), &attention.k, config.width, kv)?;
    expect_linear(&format!("{name}.{index}.v"), &attention.v, config.width, kv)?;
    expect_linear(
        &format!("{name}.{index}.output"),
        &attention.output,
        config.num_heads * config.head_dim,
        config.width,
    )
}

fn validate_mlp(
    name: &str,
    index: usize,
    config: &GemmaVariantConfig,
    mlp: &GemmaMlpWeights,
) -> Result<()> {
    expect_linear(
        &format!("{name}.{index}.gate"),
        &mlp.gate,
        config.width,
        config.mlp_dim,
    )?;
    expect_linear(
        &format!("{name}.{index}.up"),
        &mlp.up,
        config.width,
        config.mlp_dim,
    )?;
    expect_linear(
        &format!("{name}.{index}.down"),
        &mlp.down,
        config.mlp_dim,
        config.width,
    )
}

fn expect_linear(name: &str, linear: &LinearWeights, input: usize, output: usize) -> Result<()> {
    // FP8 `[N,K]` transposeB layout keeps the checkpoint's `[out,in]` codes
    // untransposed; the BF16 path physically transposes to `[in,out]`.
    if linear.weight.dtype() == DType::F8E4M3 {
        expect_shape(name, &linear.weight, &[output, input])?;
        expect_shape(&format!("{name}.weight_scale"), &linear.weight_scale, &[output])?;
    } else if linear.weight.dtype() == DType::E2M1Pair {
        // MXFP4 packed codes keep the reference `[N, K] = [out, in]`
        // orientation with two 4-bit codes per byte -> `[output, K/2]`; the
        // OCP-MX E8M0 block scales carry one byte per 32 elements ->
        // `[output, K/32]`. K is the kernel width: the logical input rounded up
        // to a multiple of 64 (ViT fc2: 4304 -> 4352, zero-padded by the
        // exporter; aligned sites are unchanged).
        let k_kernel = input.div_ceil(64) * 64;
        expect_shape(name, &linear.weight, &[output, k_kernel / 2])?;
        expect_shape(
            &format!("{name}.weight_scale"),
            &linear.weight_scale,
            &[output, k_kernel / 32],
        )?;
    } else {
        expect_shape(name, &linear.weight, &[input, output])?;
    }
    if let Some(bias) = &linear.bias {
        expect_shape(&format!("{name}.bias"), bias, &[output])?;
    }
    Ok(())
}

fn expect_shape(name: &str, tensor: &Tensor, expected: &[usize]) -> Result<()> {
    if tensor.shape().dims() != expected {
        return Err(Error::Other(format!(
            "π0.5 {name}: expected shape {expected:?}, got {:?}",
            tensor.shape().dims()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_f32_is_physical() {
        let tensor = Tensor::from_f32(vec![2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let transposed = transpose_2d(&tensor).unwrap();
        assert_eq!(transposed.shape().dims(), &[3, 2]);
        assert_eq!(transposed.as_f32().unwrap(), &[1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    fn transpose_bf16_preserves_dtype() {
        let values = [1., 2., 3., 4.].map(bf16::from_f32);
        let tensor = Tensor::from_bf16(vec![2, 2], &values).unwrap();
        let transposed = transpose_2d(&tensor).unwrap();
        assert_eq!(transposed.dtype(), DType::BF16);
        assert_eq!(
            transposed
                .as_bf16()
                .unwrap()
                .iter()
                .map(|x| x.to_f32())
                .collect::<Vec<_>>(),
            vec![1., 3., 2., 4.]
        );
    }

    #[test]
    fn gemma_norm_offset_is_finalized_once() {
        let tensor = Tensor::from_f32(vec![3], &[-0.5, 0.0, 0.5]).unwrap();
        assert_eq!(add_one(tensor).unwrap().as_f32().unwrap(), &[0.5, 1.0, 1.5]);
    }

    #[test]
    fn missing_key_names_the_checkpoint_tensor() {
        let error = take(&mut HashMap::new(), "a.b.weight").unwrap_err();
        assert!(error.to_string().contains("a.b.weight"));
    }

    #[test]
    fn normalizes_lerobot_model_namespace() {
        let mut tensors = HashMap::from([
            (
                format!("model.{ROOT}.paligemma.lm_head.weight"),
                Tensor::zeros(vec![1], DType::F32),
            ),
            (
                "model.action_in_proj.bias".to_string(),
                Tensor::zeros(vec![1], DType::F32),
            ),
        ]);
        normalize_lerobot_prefix(&mut tensors);
        assert!(tensors.contains_key(&format!("{ROOT}.paligemma.lm_head.weight")));
        assert!(tensors.contains_key("action_in_proj.bias"));
    }

    #[test]
    fn synthetic_weights_pass_shape_validation() {
        // validate_shapes runs inside synthetic(); reaching Ok proves every
        // validated linear/embedding shape is consistent with the config.
        for config in [Pi05Config::default(), Pi05Config::thor_two_view()] {
            let weights = Pi05Weights::synthetic(&config, 7).unwrap();
            assert_eq!(weights.language_layers.len(), config.language.depth);
            assert_eq!(weights.action_layers.len(), config.action_expert.depth);
            assert_eq!(
                weights.vision.position_embedding.shape().dims(),
                &[config.patches_per_view(), config.vision_width]
            );
        }
    }

    #[test]
    fn synthetic_weights_are_deterministic() {
        let a = Pi05Weights::synthetic(&Pi05Config::thor_two_view(), 3).unwrap();
        let b = Pi05Weights::synthetic(&Pi05Config::thor_two_view(), 3).unwrap();
        assert_eq!(
            a.action_in.weight.as_bf16().unwrap(),
            b.action_in.weight.as_bf16().unwrap()
        );
    }
}
