//! BF16 composition of the MolmoAct2 vision encoder, pooling connector and VLM prefill.
//!
//! Rounding follows the official `bf16 + autocast` execution wherever the existing L3 operators
//! can express it; each place where it cannot is listed next to the call instead of being hidden:
//! * ViT LayerNorm: computed in FP32 from BF16 input and rounded once to BF16 (official: FP32
//!   output consumed by an autocast linear, i.e. rounded once at the cast). The remaining FP32
//!   evaluation-order difference to the official operator is not zero.
//! * Residual adds, GELU, SiLU and the gating product each round to BF16 separately, as in torch.
//! * Weighted RMSNorm (hidden and per-head Q/K): the official module rounds `x * rsqrt` to BF16
//!   and then `w * that` again (two roundings), composed from the unit-weight `norm`
//!   and an elementwise product.
//! * RoPE: the official BF16 path rounds `q*cos`, `rotate_half(q)*sin` and their sum separately.
//!   Use swap-gather, two elementwise products, and an add on the official BF16 cos/sin
//!   operands to reproduce all three roundings.
//! * Patch normalization: the official GPU path (`images.float() / 255.0 * 2.0 - 1.0`, then BF16)
//!   multiplies by the FP32 reciprocal of 255 (see the pinned CUDA scalar-division
//!   reference in `doc/molmoact2.md`). The shared `RgbToPatchesReciprocal` gather semantic
//!   expresses exactly that (`((float(v) * float(1/255)) * 2) - 1` in FP32, one BF16 rounding); the
//!   plain `RgbToPatches` (true FP32 division) differs from it only at byte value 127.
use crate::cuda_molmoact2::backend::ops::{
    attention::{GroupedBf16Prefill, ShortCrossAttention}, norm::{indexed_context_rms, supports_indexed_context},
    concat_rows, elementwise_activation, elementwise_add, elementwise_mul, embedding_gather, gemm, gemm_bias,
    gemm::{PlanarSwiGlu, PlanarSwiGluDenseScratch},
    norm::{fused_add_norm, Affine, BiasOrder, FusedAddNormArgs, NormKind, NormNumerics},
    pointwise::silu_mul, AttentionNumerics, ElementwiseActivation, GemmArgs, GemmBiasArgs, GemmPolicy, WeightVersion,
};
use crate::cuda_molmoact2::backend::{
    attention, gather, norm, AttentionArgs, AttentionMask, AttentionPolicy,
    CaptureCompletion, CudaBuffer, CudaContext, GatherArgs, GatherPatchGeometry, GatherSemantic, NormArgs,
};
use crate::cuda_molmoact2::config::MolmoAct2Config;
use crate::cuda_molmoact2::model::VlmState;
use crate::cuda_molmoact2::math::{
    half_swap_ids, plan_prefill_segments, rope_operands_per_head, rope_table, two_view_layout, AttentionSegment,
    PoolingMaps, SegmentKind, TokenLayout, NUM_VIEWS,
};
use crate::cuda_molmoact2::weights::{upload, Bf16Weights, DenseVlmMlp, LayerNorm, Linear, VitQkv, VlmMlp};
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use std::{cell::RefCell, collections::BTreeSet, ops::Range, rc::Rc};

/// Which attention stream a per-head Q/K operation works on.
#[derive(Clone, Copy)]
enum Qk {
    Query = 0,
    Key = 1,
}

/// Per-head operands of the official BF16 Q/K path for one head count.
struct QkOperands {
    heads: usize,
    /// `[tokens * heads]` zeros: broadcast ids for the per-head norm weight.
    zero_ids: Tensor,
    /// `[tokens * heads, head_dim]` BF16 `[cos, cos]` rows.
    cos: Tensor,
    /// `[tokens * heads, head_dim]` BF16 `[-sin, +sin]` rows (the sign of `rotate_half` folded in).
    sin: Tensor,
    /// `[tokens * heads * 2]` ids swapping the two halves of each row (see `math::half_swap_ids`).
    swap_ids: Tensor,
}

/// Request-lifetime inputs derived from the token ids (the "prepared profile").
pub(in crate::cuda_molmoact2) struct Prepared {
    pub tokens: usize,
    pub layout: TokenLayout,
    pub maps: PoolingMaps,
    pub plan: Vec<AttentionSegment>,
    planar_vlm_blocks: usize,
    grouped_prefill: bool,
    /// Single stream-ordered layer workspace, not a second copy of the model weights.
    dense_vlm_fallback: Option<PlanarSwiGluDenseScratch>,
    token_ids: Tensor,
    /// `[tokens]` zeros: gather ids that broadcast a one-row table to every position.
    zero_ids: Tensor,
    /// For each position: row of `[connector rows; 0]` to add (the last row is all zeros).
    merge_ids: Tensor,
    /// `[rows*4]` key/value gather ids for the pooling attention.
    key_ids: Tensor,
    /// `[rows, padded_patches]` BF16 averaging matrix for the masked-mean query.
    mean_matrix: Tensor,
    /// Interleave ids turning `[h_a; h_b; zeros]` rows into `[patch, 2*hidden]` feature rows.
    interleave_ids: Tensor,
    /// Official-rounding Q/K operands, indexed by [`Qk`].
    qk: [QkOperands; 2],
    /// `[max(pad_rows, 1), vit_hidden]` zero rows that pad the stacked ViT features to the GEMM width.
    zero_vit_rows: Tensor,
    /// `[1, text_hidden]` zero row: the "no image feature" entry of the merge table.
    zero_text_row: Tensor,
    /// Some positions are invalid (padding): their attention output rows are never produced by a
    /// segment, so they are zeroed instead of left undefined (see `prefill`).
    has_padding: bool,
}

impl Prepared {
    pub(in crate::cuda_molmoact2::model) fn supports_segmented_graph(&self) -> bool {
        // The unpack workspace is bound to the whole-model stream.
        self.grouped_prefill && self.dense_vlm_fallback.is_none()
    }

    #[cfg(test)]
    pub fn vlm_ffn_selection(&self) -> (usize, usize) {
        let scratch_bytes = self.dense_vlm_fallback.as_ref()
            .map_or(0, PlanarSwiGluDenseScratch::bytes);
        (self.planar_vlm_blocks, scratch_bytes)
    }
}

/// Host-side result of analysing one request's prompt tokens ([`Bf16Blocks::analyze`]).
///
/// *Structure* (image token layout, prefill attention segments, number of visible context rows) fixes
/// every kernel launch and tensor shape of a prepared profile; *contents* (the token ids and the visible
/// row indices) only feed gather tables and can be rewritten in place. A prepared profile accepts a new
/// request exactly when [`HostPlan::same_structure`] holds.
#[derive(Clone)]
pub(in crate::cuda_molmoact2) struct HostPlan {
    pub ids: Vec<i32>,
    pub rows: Vec<i32>,
    valid: Vec<bool>,
    layout: TokenLayout,
    maps: PoolingMaps,
    plan: Vec<AttentionSegment>,
}

impl HostPlan {
    pub fn tokens(&self) -> usize {
        self.ids.len()
    }

    pub fn same_structure(&self, other: &HostPlan) -> bool {
        self.valid == other.valid
            && self.layout == other.layout
            && self.maps == other.maps
            && self.plan == other.plan
            && self.rows.len() == other.rows.len()
    }
}

/// One VLM layer's attention cache entry as the action expert consumes it: `[tokens, kv_heads,
/// head_dim]` BF16, keys after Q/K-norm and RoPE.
pub struct LayerKv {
    pub key: Tensor,
    pub value: Tensor,
}

pub(in crate::cuda_molmoact2) struct Bf16Blocks {
    ctx: Rc<CudaContext>,
    weights: Rc<Bf16Weights>,
    cfg: MolmoAct2Config,
    gemm: GemmPolicy,
    attention: AttentionPolicy,
    numerics: AttentionNumerics,
    short_cross: Option<ShortCrossAttention>,
    grouped_prefill: Option<GroupedBf16Prefill>,
    reported_prefill_routes: RefCell<BTreeSet<(usize, bool)>>,
    /// All-ones weights for the unit-weight RMSNorm of the two-step composition (hidden / head width).
    ones_hidden: Tensor,
    ones_head: Tensor,
    /// Unit weights of the action expert's non-affine norms (hidden / head width).
    ones_expert_hidden: Tensor,
    ones_expert_head: Tensor,
}

mod expert {
    //! BF16 composition of the MolmoAct2 action expert: the context adapter and the flow velocity network.
    //!
    //! The expert is its own network (hidden 768, 36 blocks, 8 heads of width 96). Each block runs a
    //! self-attention over the action rows, a cross-attention over the VLM context of the same layer, and an
    //! MLP, each modulated by the timestep conditioning (`x * (1 + scale) + shift`, residual gate). All
    //! rounding follows the official BF16 execution:
    //! * RMS norms of the expert are non-affine: `bf16(x * rsqrt(mean(x^2) + eps))`, i.e. the unit-weight L3
    //!   norm (the VLM's weighted Q/K norm does not apply here);
    //! * `_modulate` is three separately rounded BF16 operations, `x * bf16(1 + scale)` then `+ shift`; the
    //!   residual `x + gate * out` is a rounded product then a rounded sum;
    //! * RoPE of the self-attention is `x1*cos - x2*sin`, `x1*sin + x2*cos` on a BF16 cache with every product
    //!   and the sum rounded to BF16, which is the same arithmetic as the VLM's composed rotation;
    //! * cross-attention has no RoPE; the context path is `context_{k,v}_proj`, `context_norm`, head reshape,
    //!   and (keys only) the block's cross `k_norm`, in that order;
    //! * the cross-attention mask is realised by gathering visible context rows, either before the
    //!   projection or from its BF16 result during indexed normalization. The visible set matches the
    //!   official additive mask.
    //!
    //! Timestep conditioning and per-step modulation depend only on the checkpoint, so they are computed
    //! once ([`ExpertCache`]) like the official modulation cache; the VLM context and the per-request
    //! projection are rebuilt for every observation.
    use super::*;
    use crate::cuda_molmoact2::backend::ops::{elementwise_scale, ResidualGate};
    use crate::cuda_molmoact2::backend::{
        quantization, residual_add, BiasOrder, NormNumerics, QuantizationArgs,
        QuantizationSemantic, ResidualAddArgs,
    };
    use crate::cuda_molmoact2::math::{
        block_modulation_ids, encoder_attention_mask, expert_inv_freq, final_modulation_ids, timestep_embedding,
    };

    /// Epsilon of the expert's block / context / final RMS norms (the official constructors use 1e-6).
    const EXPERT_NORM_EPS: f32 = 1e-6;

    /// Rows of the VLM context the action expert attends, derived from the token ids by the official
    /// encoder-mask rule (valid tokens, minus every EOS, minus each action span).
    pub(in crate::cuda_molmoact2) struct ContextRows {
        pub count: usize,
        ids: Tensor,
    }

    /// Shift and `1 + scale` expanded per action row for the separate modulation math.
    /// The gated residual reads the unexpanded `[steps * 3, 3, hidden]` (shift, scale, gate) table.
    struct BlockModulation {
        shift: Tensor,
        one_plus_scale: Tensor,
        style: Tensor,
    }

    /// Checkpoint-only expert operands, built once.
    pub(in crate::cuda_molmoact2) struct ExpertCache {
        rows: usize,
        blocks: Vec<BlockModulation>,
        /// `[steps * rows, hidden]`.
        final_shift: Tensor,
        final_one_plus_scale: Tensor,
        /// `[rows * heads, head_dim]` BF16 `[cos, cos]` / `[-sin, +sin]` rows and the half-swap gather ids.
        rope_cos: Tensor,
        rope_sin: Tensor,
        swap_ids: Tensor,
        /// `[rows, max_action_dim]` BF16: 1 for the valid action dimensions, 0 for the padding.
        action_mask: Tensor,
    }

    /// Per-request cross-attention context: for each of the 36 blocks the projected, normalised keys and
    /// values `[1, rows, heads, head_dim]` over the visible VLM rows.
    pub(in crate::cuda_molmoact2) struct ExpertContext {
        pub layers: Vec<(Tensor, Tensor)>,
        indexed: bool,
    }

    impl ExpertContext {
        pub fn with_capacity(layers: usize) -> Self {
            Self { layers: Vec::with_capacity(layers), indexed: false }
        }

        pub fn append(&mut self, other: Self) -> Result<()> {
            if !self.layers.is_empty() && self.indexed != other.indexed {
                return Err(Error::Other("MolmoAct2 graph: expert groups disagree on context layout".into()));
            }
            self.indexed = other.indexed;
            self.layers.extend(other.layers);
            Ok(())
        }
    }

    impl Bf16Blocks {
        fn upload_i32(&self, v: &[i32]) -> Result<Tensor> {
            upload(&Tensor::from_i32(vec![v.len()], v)?, self.ctx.device_id())
        }

        fn upload_bf16(&self, shape: &[usize], v: &[half::bf16]) -> Result<Tensor> {
            upload(&Tensor::from_bf16(shape.to_vec(), v)?, self.ctx.device_id())
        }

        fn ones(&self, shape: &[usize]) -> Result<Tensor> {
            self.upload_bf16(shape, &vec![half::bf16::ONE; shape.iter().product()])
        }

        /// Non-affine RMSNorm over the last axis of `x [rows, cols]`: the unit-weight L3 norm.
        fn expert_rms(&self, x: &Tensor, eps: f32) -> Result<Tensor> {
            let cols = *x.shape().dims().last().ok_or_else(|| Error::Other("MolmoAct2 expert: scalar norm input".into()))?;
            let out = self.bf(x.shape().dims())?;
            norm(&self.ctx, NormArgs::rms(x, self.ones_for(cols)?, &out, eps))?;
            Ok(out)
        }

        fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            let out = self.bf(a.shape().dims())?;
            elementwise_mul(&self.ctx, a, b, &out)?;
            Ok(out)
        }

        /// Official `_modulate`: `bf16(bf16(x * (1 + scale)) + shift)`.
        fn modulate(&self, x: &Tensor, one_plus_scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
            self.add(&self.mul(x, one_plus_scale)?, shift)
        }

        /// Residual with a gated branch: `bf16(x + bf16(gate * branch))`.
        fn gated_residual(&self, x: &Tensor, branch: &Tensor, style: &Tensor) -> Result<Tensor> {
            let hidden = self.bf(x.shape().dims())?;
            residual_add(
                &self.ctx,
                ResidualAddArgs {
                    input: branch,
                    bias: None,
                    residual: x,
                    gate: Some(ResidualGate::GroupedStyle {
                        style,
                        numerics: NormNumerics::StagedBf16,
                    }),
                    hidden: &hidden,
                    bias_order: BiasOrder::SingleRound,
                },
            )?;
            Ok(hidden)
        }

        pub fn cast_f32_to_bf16(&self, x: &Tensor) -> Result<Tensor> {
            let mut out = self.bf(x.shape().dims())?;
            quantization(&self.ctx, QuantizationArgs::new(QuantizationSemantic::CastF32ToBf16, x, &mut out))?;
            Ok(out)
        }

        pub fn cast_bf16_to_f32(&self, x: &Tensor, out: &mut Tensor) -> Result<()> {
            quantization(&self.ctx, QuantizationArgs::new(QuantizationSemantic::CastBf16ToF32, x, out))
        }

        // ---------------------------------------------------------------- request-independent cache

        /// Timestep conditioning and per-step modulation tables for `steps` flow steps over `rows` action
        /// rows, plus the RoPE operands and the padded-dimension mask. `valid_action_dims` is the number of
        /// leading action dimensions that carry an action (the rest of the padded width stays zero).
        pub fn expert_cache(&self, steps: usize, rows: usize, valid_action_dims: usize) -> Result<ExpertCache> {
            let ex = &self.cfg.expert;
            let w = &self.weights.expert;
            if steps == 0 || rows == 0 || valid_action_dims == 0 || valid_action_dims > ex.max_action_dim {
                return Err(Error::Other("MolmoAct2 expert: invalid steps / rows / action width".into()));
            }
            let h = ex.hidden;

            // conditioning = time_embed(t_i): sinusoid (BF16) -> linear -> SiLU -> linear.
            let sinusoid = self.upload_bf16(&[steps, ex.time_embed_dim], &timestep_embedding(steps, ex.time_embed_dim))?;
            let hidden = self.activate(&self.linear(&sinusoid, &w.time_in)?, ElementwiseActivation::Silu)?;
            let conditioning = self.linear(&hidden, &w.time_out)?;
            // Every modulation is `linear(silu(conditioning))`.
            let act = self.activate(&conditioning, ElementwiseActivation::Silu)?;

            let ones_blocks = self.ones(&[steps * 3 * rows, h])?;
            let shift_ids = self.upload_i32(&block_modulation_ids(steps, rows, 0))?;
            let scale_ids = self.upload_i32(&block_modulation_ids(steps, rows, 1))?;
            let mut blocks = Vec::with_capacity(w.blocks.len());
            for blk in &w.blocks {
                // [steps, 9 * hidden] -> rows (step * 9 + stage * 3 + kind) of width hidden.
                let table = self.linear(&act, &blk.modulation)?.reshape(dims(&[steps * 9, h]))?;
                let n = steps * 3 * rows;
                let shift = self.gather_rows(&table, &shift_ids, n)?;
                let scale = self.gather_rows(&table, &scale_ids, n)?;
                let style = table.reshape(dims(&[steps * 3, 3, h]))?;
                blocks.push(BlockModulation { shift, one_plus_scale: self.add(&scale, &ones_blocks)?, style });
            }
            let final_table = self.linear(&act, &w.final_modulation)?.reshape(dims(&[steps * 2, h]))?;
            let n = steps * rows;
            let final_shift = self.gather_rows(&final_table, &self.upload_i32(&final_modulation_ids(steps, rows, 0))?, n)?;
            let final_scale = self.gather_rows(&final_table, &self.upload_i32(&final_modulation_ids(steps, rows, 1))?, n)?;
            let final_one_plus_scale = self.add(&final_scale, &self.ones(&[n, h])?)?;

            // Self-attention RoPE operands for `rows` positions x `heads` heads.
            let (heads, hd) = (ex.heads, ex.head_dim);
            let table = rope_table(&expert_inv_freq(hd), rows);
            let (cos, sin) = rope_operands_per_head(&table, rows, heads, hd / 2);
            let r = rows * heads;
            let mut mask = vec![half::bf16::ZERO; rows * ex.max_action_dim];
            for row in mask.chunks_mut(ex.max_action_dim) {
                row[..valid_action_dims].fill(half::bf16::ONE);
            }
            Ok(ExpertCache {
                rows,
                blocks,
                final_shift,
                final_one_plus_scale,
                rope_cos: self.upload_bf16(&[r, hd], &cos)?,
                rope_sin: self.upload_bf16(&[r, hd], &sin)?,
                swap_ids: self.upload_i32(&half_swap_ids(r))?,
                action_mask: self.upload_bf16(&[rows, ex.max_action_dim], &mask)?,
            })
        }

        // ---------------------------------------------------------------- context adapter

        /// Indices of the VLM rows the expert may attend (official `_get_encoder_attention_mask`, action mode
        /// `both`).
        pub(super) fn visible_rows(&self, token_ids: &[u32], valid: &[bool]) -> Result<Vec<i32>> {
            let mask = encoder_attention_mask(&self.cfg, token_ids, valid);
            let rows: Vec<i32> = mask.iter().enumerate().filter(|&(_, &m)| m).map(|(i, _)| i as i32).collect();
            if rows.is_empty() {
                return Err(Error::Other("MolmoAct2 input: the expert would see no context rows".into()));
            }
            Ok(rows)
        }

        /// Visible VLM rows for one request, uploaded.
        pub fn context_rows_host(&self, host: &HostPlan) -> Result<ContextRows> {
            Ok(ContextRows { count: host.rows.len(), ids: self.upload_i32(&host.rows)? })
        }

        /// Overwrite the visible row indices in place (same count: the shapes of a prepared profile).
        pub(super) fn write_context_rows(&self, rows: &ContextRows, ids: &[i32]) -> Result<()> {
            if ids.len() != rows.count {
                return Err(Error::Other("MolmoAct2: the number of visible context rows changed".into()));
            }
            let bytes: Vec<u8> = ids.iter().flat_map(|x| x.to_ne_bytes()).collect();
            io(io(CudaBuffer::from_tensor(&rows.ids))?.copy_from_host_on(&bytes, self.ctx.stream()))
        }

        /// One layer of the context adapter: gather the visible rows of the VLM cache `[tokens, kv_heads,
        /// head_dim]` -> shared `context_{k,v}_proj` (no bias) -> `context_norm` -> head reshape -> (keys
        /// only) the block's cross `k_norm`. Returns `[1, rows, heads, head_dim]` tensors.
        fn expert_context_layer(&self, kv: &LayerKv, rows: &ContextRows, indexed: bool) -> Result<(Tensor, Tensor)> {
            let ex = &self.cfg.expert;
            let w = &self.weights.expert;
            let kv_width = self.cfg.text.kv_heads * self.cfg.text.head_dim;
            let tokens = kv.key.shape().dims()[0];
            if indexed {
                let projected_key = self.linear(&kv.key.reshape(dims(&[tokens, kv_width]))?, &w.context_k)?;
                let projected_value = self.linear(&kv.value.reshape(dims(&[tokens, kv_width]))?, &w.context_v)?;
                let (key, value) = indexed_context_rms(
                    &self.ctx, &projected_key, &projected_value, &rows.ids, EXPERT_NORM_EPS, ex.qk_norm_eps,
                )?;
                let shape = [1, rows.count, ex.heads, ex.head_dim];
                return Ok((key.reshape(dims(&shape))?, value.reshape(dims(&shape))?));
            }
            let project = |t: &Tensor, proj: &Linear, key_norm: bool| -> Result<Tensor> {
                let visible = self.gather_rows(&t.reshape(dims(&[tokens, kv_width]))?, &rows.ids, rows.count)?;
                let normed = self.expert_rms(&self.linear(&visible, proj)?, EXPERT_NORM_EPS)?;
                let heads = normed.reshape(dims(&[rows.count * ex.heads, ex.head_dim]))?;
                let out = if key_norm { self.expert_rms(&heads, ex.qk_norm_eps)? } else { heads };
                out.reshape(dims(&[1, rows.count, ex.heads, ex.head_dim]))
            };
            Ok((project(&kv.key, &w.context_k, true)?, project(&kv.value, &w.context_v, false)?))
        }

        /// The whole adapter: one `(K, V)` pair per VLM layer.
        pub fn expert_context(&self, kv: &[LayerKv], rows: &ContextRows) -> Result<ExpertContext> {
            if kv.len() != self.weights.expert.blocks.len() {
                return Err(Error::Other(format!("MolmoAct2 expert: {} K/V layers for {} blocks", kv.len(), self.weights.expert.blocks.len())));
            }
            self.expert_context_range(kv, rows)
        }

        pub(in crate::cuda_molmoact2::model) fn expert_context_range(&self, kv: &[LayerKv], rows: &ContextRows) -> Result<ExpertContext> {
            let indexed = self.short_cross.is_some() && kv.first().is_some_and(|layer| {
                supports_indexed_context(&self.ctx, layer.key.shape().dims()[0], rows.count)
            });
            let mut layers = Vec::with_capacity(kv.len());
            for layer in kv {
                layers.push(self.expert_context_layer(layer, rows, indexed)?);
            }
            Ok(ExpertContext { layers, indexed })
        }

        // ---------------------------------------------------------------- velocity network

        /// RoPE of the self-attention on normalised rows `[rows * heads, head_dim]` (see module docs).
        fn expert_rope(&self, n: &Tensor, cache: &ExpertCache) -> Result<Tensor> {
            let ex = &self.cfg.expert;
            let rows = cache.rows * ex.heads;
            let halves = n.reshape(dims(&[rows * 2, ex.head_dim / 2]))?;
            let swapped = self.gather_rows(&halves, &cache.swap_ids, rows * 2)?.reshape(dims(&[rows, ex.head_dim]))?;
            let (p1, p2) = (self.bf(&[rows, ex.head_dim])?, self.bf(&[rows, ex.head_dim])?);
            elementwise_mul(&self.ctx, n, &cache.rope_cos, &p1)?;
            elementwise_mul(&self.ctx, &swapped, &cache.rope_sin, &p2)?;
            self.add(&p1, &p2)
        }

        /// Modulation operands of one `(step, stage)`: `[rows, hidden]` views of a block table.
        fn stage_rows(&self, table: &Tensor, step: usize, stage: usize, cache: &ExpertCache) -> Result<Tensor> {
            self.rows_view(table, (step * 3 + stage) * cache.rows, cache.rows, &[cache.rows, self.cfg.expert.hidden])
        }

        fn residual_style(&self, m: &BlockModulation, step: usize, stage: usize) -> Result<Tensor> {
            self.rows_view(&m.style, step * 3 + stage, 1, &[1, 3, self.cfg.expert.hidden])
        }

        /// Modulation at a block's input, or at the final projection after the last block.
        fn expert_input_modulation(&self, index: usize, step: usize, cache: &ExpertCache) -> Result<(Tensor, Tensor)> {
            if let Some(block) = cache.blocks.get(index) {
                Ok((self.stage_rows(&block.one_plus_scale, step, 0, cache)?,
                    self.stage_rows(&block.shift, step, 0, cache)?))
            } else {
                let rows = cache.rows;
                let shape = [rows, self.cfg.expert.hidden];
                Ok((self.rows_view(&cache.final_one_plus_scale, step * rows, rows, &shape)?,
                    self.rows_view(&cache.final_shift, step * rows, rows, &shape)?))
            }
        }

        fn expert_rms_modulate(&self, x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
            use crate::cuda_molmoact2::backend::ops::norm::{rms_modulate, supports_rms_modulation};
            if supports_rms_modulation(&self.ctx, x) {
                return rms_modulate(&self.ctx, x, scale, shift, EXPERT_NORM_EPS);
            }
            self.modulate(&self.expert_rms(x, EXPERT_NORM_EPS)?, scale, shift)
        }

        /// A prepared time-only modulation vector repeats across every action row.
        fn compact_expert_modulation(&self, scale: &Tensor, shift: &Tensor) -> Result<(Tensor, Tensor)> {
            let shape = [1, self.cfg.expert.hidden];
            Ok((self.rows_view(scale, 0, 1, &shape)?, self.rows_view(shift, 0, 1, &shape)?))
        }

        /// Return the residual and, for a packed FFN, the next projection's modulated input.
        fn expert_block(
            &self,
            index: usize,
            x: &Tensor,
            step: usize,
            cache: &ExpertCache,
            context: &(Tensor, Tensor),
            short_cross: Option<&ShortCrossAttention>,
            prepared_input: Option<Tensor>,
        ) -> Result<(Tensor, Option<Tensor>)> {
            let ex = &self.cfg.expert;
            let blk = &self.weights.expert.blocks[index];
            let m = &cache.blocks[index];
            let (rows, heads, hd) = (cache.rows, ex.heads, ex.head_dim);
            let attention = |q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
                let mut out = self.bf(&[1, rows, heads, hd])?;
                self.dense_attention(q, k, v, &mut out, false)?;
                out.reshape(dims(&[rows, ex.hidden]))
            };
            let per_head = |t: &Tensor| -> Result<Tensor> { t.reshape(dims(&[rows * heads, hd])) };

            use crate::cuda_molmoact2::{
                backend::ops::gemm::packed_swiglu::ResidualRmsModulation,
                weights::ExpertMlp,
            };
            let residual_modulation = |residual: &Tensor, branch: &Tensor, stage: usize| -> Result<(Tensor, Tensor)> {
                let style = self.residual_style(m, step, stage)?;
                let scale = self.stage_rows(&m.one_plus_scale, step, stage + 1, cache)?;
                let shift = self.stage_rows(&m.shift, step, stage + 1, cache)?;
                if matches!(&blk.mlp, ExpertMlp::Packed { .. }) {
                    let (scale, shift) = self.compact_expert_modulation(&scale, &shift)?;
                    return ResidualRmsModulation {
                        residual, gate_style: &style, scale: &scale, shift: &shift, eps: EXPERT_NORM_EPS,
                    }.run(&self.ctx, branch);
                }
                let hidden = self.gated_residual(residual, branch, &style)?;
                let norm = self.expert_rms(&hidden, EXPERT_NORM_EPS)?;
                let input = self.modulate(&norm, &scale, &shift)?;
                Ok((hidden, input))
            };

            // self-attention: Q/K non-affine norm, RoPE, no mask, no causal.
            let h = match prepared_input {
                Some(h) => h,
                None => {
                    let (scale, shift) = self.expert_input_modulation(index, step, cache)?;
                    self.expert_rms_modulate(x, &scale, &shift)?
                }
            };
            use crate::cuda_molmoact2::weights::ExpertQkv;
            let attn = match &blk.self_qkv {
                ExpertQkv::Packed { weight, bias } => weight.run(
                    &self.ctx, &h, bias, &cache.rope_cos, &cache.rope_sin, ex.qk_norm_eps,
                )?,
                ExpertQkv::Dense { q, k, v } => {
                    let q = self.expert_rms(&per_head(&self.linear(&h, q)?)?, ex.qk_norm_eps)?;
                    let k = self.expert_rms(&per_head(&self.linear(&h, k)?)?, ex.qk_norm_eps)?;
                    let v = self.linear(&h, v)?;
                    let q = self.expert_rope(&q, cache)?.reshape(dims(&[1, rows, heads, hd]))?;
                    let k = self.expert_rope(&k, cache)?.reshape(dims(&[1, rows, heads, hd]))?;
                    attention(&q, &k, &v.reshape(dims(&[1, rows, heads, hd]))?)?
                }
            };
            let (x1, h) = residual_modulation(x, &self.linear(&attn, &blk.self_out)?, 0)?;

            // cross-attention over this layer's context; the queries are normalised, the keys already are.
            let q = self.linear(&h, &blk.cross_q)?;
            let attn = if let Some(op) = short_cross {
                op.run(&self.ctx, &q, &context.0, &context.1, &self.ones_expert_head, ex.qk_norm_eps)?
            } else {
                let q = self.expert_rms(&per_head(&q)?, ex.qk_norm_eps)?;
                attention(&q.reshape(dims(&[1, rows, heads, hd]))?, &context.0, &context.1)?
            };
            let (x2, h) = residual_modulation(&x1, &self.linear(&attn, &blk.cross_out)?, 1)?;

            // MLP: down(silu(gate(h)) * up(h)).
            let style = self.residual_style(m, step, 2)?;
            match &blk.mlp {
                ExpertMlp::Dense { gate, up, down } => {
                    let gate = self.linear(&h, gate)?;
                    let up = self.linear(&h, up)?;
                    let mlp = self.linear(&silu_mul(&self.ctx, &gate, &up)?, down)?;
                    Ok((self.gated_residual(&x2, &mlp, &style)?, None))
                }
                ExpertMlp::Packed { weights, bias: [gate, up, down] } => {
                    let op = self.weights.expert.packed_mlp.as_ref().ok_or_else(|| {
                        Error::Other("packed Expert weights are missing their activation table".into())
                    })?;
                    let (scale, shift) = self.expert_input_modulation(index + 1, step, cache)?;
                    let (scale, shift) = self.compact_expert_modulation(&scale, &shift)?;
                    let (hidden, input) = op.run(&self.ctx, &h, weights, [gate, up, down], ResidualRmsModulation {
                        residual: &x2, gate_style: &style, scale: &scale, shift: &shift, eps: EXPERT_NORM_EPS,
                    })?;
                    Ok((hidden, Some(input)))
                }
            }
        }

        /// Velocity `[rows, max_action_dim]` of the trajectory `[rows, max_action_dim]` at flow step `step`
        /// (before the padded-dimension mask).
        fn expert_velocity(
            &self,
            trajectory: &Tensor,
            step: usize,
            cache: &ExpertCache,
            context: &ExpertContext,
        ) -> Result<Tensor> {
            let hidden = self.expert_embed(trajectory)?;
            let (hidden, modulation) = self.expert_velocity_range(hidden, None, 0, step, cache, context)?;
            self.expert_finish_velocity(&hidden, modulation, step, cache)
        }

        pub(in crate::cuda_molmoact2::model) fn expert_embed(&self, trajectory: &Tensor) -> Result<Tensor> {
            self.linear(trajectory, &self.weights.expert.action_embed)
        }

        pub(in crate::cuda_molmoact2::model) fn expert_velocity_range(
            &self,
            mut x: Tensor,
            mut prepared_input: Option<Tensor>,
            first: usize,
            step: usize,
            cache: &ExpertCache,
            context: &ExpertContext,
        ) -> Result<(Tensor, Option<Tensor>)> {
            let short_cross = self.short_cross.as_ref().filter(|_| context.indexed);
            for (offset, ctx_layer) in context.layers.iter().enumerate() {
                (x, prepared_input) = self.expert_block(first + offset, &x, step, cache, ctx_layer, short_cross, prepared_input)?;
            }
            Ok((x, prepared_input))
        }

        pub(in crate::cuda_molmoact2::model) fn expert_finish_velocity(
            &self, x: &Tensor, prepared_input: Option<Tensor>, step: usize, cache: &ExpertCache,
        ) -> Result<Tensor> {
            let w = &self.weights.expert;
            let h = match prepared_input {
                Some(h) => h,
                None => {
                    let (scale, shift) = self.expert_input_modulation(w.blocks.len(), step, cache)?;
                    self.expert_rms_modulate(x, &scale, &shift)?
                }
            };
            self.linear(&h, &w.final_out)
        }

        /// Start the BF16 trajectory `[rows, max_action_dim]` with the padded noise dimensions zeroed.
        pub fn expert_initial_trajectory(&self, noise: &Tensor, cache: &ExpertCache) -> Result<Tensor> {
            let ex = &self.cfg.expert;
            if noise.dtype() != DType::BF16 || noise.shape().dims() != [cache.rows, ex.max_action_dim] {
                return Err(Error::Other(format!("MolmoAct2 flow: noise must be BF16 [{}, {}]", cache.rows, ex.max_action_dim)));
            }
            self.mul(noise, &cache.action_mask)
        }

        /// Evaluate the BF16 expert at one modulation index.
        pub fn expert_step_velocity(
            &self,
            trajectory: &Tensor,
            step: usize,
            cache: &ExpertCache,
            context: &ExpertContext,
        ) -> Result<Tensor> {
            self.expert_velocity(trajectory, step, cache, context)
        }

        /// Mask padded velocity, then apply `x <- bf16(x + bf16(dt * v))` with separate BF16 buffers.
        pub fn expert_euler_update(&self, trajectory: &Tensor, velocity: &Tensor, cache: &ExpertCache, dt: f32) -> Result<Tensor> {
            let velocity = self.mul(velocity, &cache.action_mask)?;
            let delta = self.bf(velocity.shape().dims())?;
            elementwise_scale(&self.ctx, &velocity, &delta, dt)?;
            self.add(trajectory, &delta)
        }
    }
}
pub(in crate::cuda_molmoact2) use expert::{ContextRows, ExpertCache, ExpertContext};

fn io<T>(r: std::result::Result<T, String>) -> Result<T> {
    r.map_err(Error::Cuda)
}

fn dims(d: &[usize]) -> Shape {
    Shape::new(d.to_vec())
}

fn uses_grouped_prefill(plan: &[AttentionSegment], tokens: usize) -> bool {
    if !GroupedBf16Prefill::supports_tokens(tokens) {
        return false;
    }
    let [prefix, first, middle, second, suffix] = plan else { return false };
    let causal = |segment: &AttentionSegment, queries: Range<usize>, keys: usize| {
        segment.kind == SegmentKind::Causal && segment.queries == queries
            && matches!(segment.key_ranges.as_slice(), [range] if *range == (0..keys))
    };
    causal(prefix, 0..4, 4)
        && first.kind == SegmentKind::Full && first.queries == (4..202)
        && first.key_ranges == [0..202, 205..403]
        && causal(middle, 202..205, 205)
        && second.kind == SegmentKind::Full && second.queries == (205..403)
        && matches!(second.key_ranges.as_slice(), [range] if *range == (0..403))
        && causal(suffix, 403..tokens, tokens)
}

#[cfg(test)]
mod grouped_prefill_tests {
    use super::{plan_prefill_segments, uses_grouped_prefill};

    #[test]
    fn grouped_prefill_requires_the_signed_mask_layout() {
        for tokens in [423, 487, 489, 497] {
            let mut images = vec![false; tokens];
            images[4..202].fill(true);
            images[205..403].fill(true);
            let mut valid = vec![true; tokens];
            let plan = plan_prefill_segments(&images, &valid).unwrap();
            assert_eq!(uses_grouped_prefill(&plan, tokens), tokens != 423);
            valid[204] = false;
            let padded = plan_prefill_segments(&images, &valid).unwrap();
            assert!(!uses_grouped_prefill(&padded, tokens));
            valid[204] = true;
            images[202] = true;
            let shifted = plan_prefill_segments(&images, &valid).unwrap();
            assert!(!uses_grouped_prefill(&shifted, tokens));
        }
    }
}

impl Bf16Blocks {
    pub fn new(
        ctx: Rc<CudaContext>,
        weights: Rc<Bf16Weights>,
        cfg: MolmoAct2Config,
        gemm: GemmPolicy,
        attention: AttentionPolicy,
        numerics: AttentionNumerics,
    ) -> Result<Self> {
        let ones = |n: usize| upload(&Tensor::from_bf16(vec![n], &vec![half::bf16::ONE; n])?, ctx.device_id());
        let (ones_hidden, ones_head) = (ones(cfg.text.hidden)?, ones(cfg.text.head_dim)?);
        let (ones_expert_hidden, ones_expert_head) = (ones(cfg.expert.hidden)?, ones(cfg.expert.head_dim)?);
        let ex = &cfg.expert;
        let kv_width = cfg.text.kv_heads * cfg.text.head_dim;
        let short_cross = if numerics == AttentionNumerics::Flexible
            && (ex.max_action_horizon, ex.hidden, ex.heads, ex.head_dim, kv_width) == (10, 768, 8, 96, 1024)
        {
            ShortCrossAttention::try_new(&ctx)?
        } else {
            None
        };
        let text = &cfg.text;
        let grouped_prefill = if numerics == AttentionNumerics::Flexible
            && (text.heads, text.kv_heads, text.head_dim) == (32, 8, 128)
        {
            GroupedBf16Prefill::try_new(&ctx)?
        } else {
            None
        };
        Ok(Self {
            ctx,
            weights,
            cfg,
            gemm,
            attention,
            numerics,
            short_cross,
            grouped_prefill,
            reported_prefill_routes: RefCell::new(BTreeSet::new()),
            ones_hidden,
            ones_head,
            ones_expert_hidden,
            ones_expert_head,
        })
    }

    fn alloc(&self, d: &[usize], dtype: DType) -> Result<Tensor> {
        self.ctx.allocate_output(dims(d), dtype)
    }

    fn bf(&self, d: &[usize]) -> Result<Tensor> {
        self.alloc(d, DType::BF16)
    }

    // ---------------------------------------------------------------- prepared inputs

    /// Host-only analysis of the prompt tokens: the structure a prepared profile is built for (image
    /// layout, prefill segments, number of visible context rows) and the token-dependent contents
    /// (ids, visible row indices). No device work.
    pub fn analyze(&self, token_ids: &[u32], valid: &[bool]) -> Result<HostPlan> {
        let (layout, maps) = two_view_layout(&self.cfg, token_ids, valid)?;
        let plan = plan_prefill_segments(&layout.token_type, valid)?;
        if token_ids.len() > self.cfg.text.max_positions {
            return Err(Error::Other("MolmoAct2 input: sequence exceeds max_position_embeddings".into()));
        }
        let vocab = (self.cfg.text.vocab + self.cfg.text.additional_vocab) as u32;
        if token_ids.iter().any(|&i| i >= vocab) {
            return Err(Error::Other("MolmoAct2 input: token id outside the embedding table".into()));
        }
        Ok(HostPlan {
            ids: token_ids.iter().map(|&i| i as i32).collect(),
            valid: valid.to_vec(),
            rows: self.visible_rows(token_ids, valid)?,
            layout,
            maps,
            plan,
        })
    }

    pub fn prepare_host(&self, host: &HostPlan) -> Result<Prepared> {
        let device = self.ctx.device_id();
        let HostPlan { ids, valid, layout, maps, plan, .. } = host.clone();
        let tokens = ids.len();
        let rows = maps.rows;
        let zero_row = rows as i32;
        let mut merge = vec![zero_row; tokens];
        for (k, &p) in layout.patch_positions.iter().enumerate() {
            merge[p] = k as i32;
        }
        let key_ids: Vec<i32> = maps.key_indices()?;
        let patches = maps.total_patches();
        let padded = patches.div_ceil(8) * 8;
        let mean: Vec<half::bf16> = maps.mean_matrix(padded).into_iter().map(half::bf16::from_f32).collect();
        // Table rows: [layer a: patches][layer b: patches][zeros: padded - patches].
        let (a0, b0, z0) = (0i32, patches as i32, 2 * patches as i32);
        let mut inter = Vec::with_capacity(2 * padded);
        for p in 0..padded {
            if p < patches {
                inter.extend([a0 + p as i32, b0 + p as i32]);
            } else {
                let z = z0 + (p - patches) as i32;
                inter.extend([z, z]);
            }
        }
        let table = rope_table(&self.weights.inv_freq, tokens);
        let zeros = |rows: usize, cols: usize| upload(&Tensor::zeros(dims(&[rows, cols]), DType::BF16), device);
        let width = self.cfg.text.head_dim;
        let qk_operands = |heads: usize| -> Result<QkOperands> {
            let rows = tokens * heads;
            let (cos, sin) = rope_operands_per_head(&table, tokens, heads, width / 2);
            Ok(QkOperands {
                heads,
                zero_ids: upload(&Tensor::from_i32(vec![rows], &vec![0i32; rows])?, device)?,
                cos: upload(&Tensor::from_bf16(vec![rows, width], &cos)?, device)?,
                sin: upload(&Tensor::from_bf16(vec![rows, width], &sin)?, device)?,
                swap_ids: upload(&Tensor::from_i32(vec![rows * 2], &half_swap_ids(rows))?, device)?,
            })
        };
        let packed = self.weights.planar_vlm_blocks();
        let planar_vlm_blocks = if PlanarSwiGlu::supports_rows(tokens) { packed } else { 0 };
        let dense_vlm_fallback = if packed > 0 && planar_vlm_blocks == 0 {
            Some(PlanarSwiGluDenseScratch::new(&self.ctx)?)
        } else {
            None
        };
        let grouped_prefill = self.grouped_prefill.is_some()
            && valid.iter().all(|&value| value)
            && uses_grouped_prefill(&plan, tokens);
        Ok(Prepared {
            tokens,
            layout,
            maps,
            plan,
            planar_vlm_blocks,
            grouped_prefill,
            dense_vlm_fallback,
            token_ids: upload(&Tensor::from_i32(vec![tokens], &ids)?, device)?,
            zero_ids: upload(&Tensor::from_i32(vec![tokens], &vec![0i32; tokens])?, device)?,
            merge_ids: upload(&Tensor::from_i32(vec![tokens], &merge)?, device)?,
            key_ids: upload(&Tensor::from_i32(vec![key_ids.len()], &key_ids)?, device)?,
            mean_matrix: upload(&Tensor::from_bf16(vec![rows, padded], &mean)?, device)?,
            interleave_ids: upload(&Tensor::from_i32(vec![inter.len()], &inter)?, device)?,
            qk: [qk_operands(self.cfg.text.heads)?, qk_operands(self.cfg.text.kv_heads)?],
            zero_vit_rows: zeros((padded - patches).max(1), self.cfg.vit.hidden)?,
            zero_text_row: zeros(1, self.cfg.text.hidden)?,
            has_padding: valid.iter().any(|&v| !v),
        })
    }

    pub fn report_vlm_ffn(&self, prep: &Prepared) {
        let planar = prep.planar_vlm_blocks;
        if (planar > 0 || prep.grouped_prefill || prep.dense_vlm_fallback.is_some())
            && self.reported_prefill_routes.borrow_mut().insert((prep.tokens, prep.grouped_prefill))
        {
            let layers = self.weights.blocks.len().saturating_sub(1);
            if planar > 0 {
                eprintln!("MolmoAct2 planar VLM FFN blocks: {planar}/{layers} (rows={})", prep.tokens);
            }
            if let Some(scratch) = &prep.dense_vlm_fallback {
                eprintln!("MolmoAct2 dense VLM FFN fallback: rows={}, scratch bytes={}", prep.tokens, scratch.bytes());
            }
            if prep.grouped_prefill {
                eprintln!("MolmoAct2 grouped VLM attention blocks: {layers}/{layers} (rows={})", prep.tokens);
            }
        }
    }

    /// Rewrite the token-dependent contents of a prepared profile in place (token ids and visible context
    /// rows). Fails before touching the device when the request's structure differs from the one the
    /// profile was built for; the caller then has to prepare again.
    pub fn update_inputs(&self, prep: &Prepared, rows: &ContextRows, host: &HostPlan) -> Result<()> {
        let same = prep.tokens == host.tokens()
            && prep.layout == host.layout
            && prep.plan == host.plan
            && prep.has_padding == host.valid.iter().any(|&v| !v)
            && rows.count == host.rows.len();
        if !same {
            return Err(Error::Other(
                "MolmoAct2: the prompt tokens do not have the image layout / context size this plan was prepared for".into(),
            ));
        }
        let bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        io(io(CudaBuffer::from_tensor(&prep.token_ids))?.copy_from_host_on(&bytes(&host.ids), self.ctx.stream()))?;
        self.write_context_rows(rows, &host.rows)
    }

    // ---------------------------------------------------------------- small helpers

    fn linear(&self, x: &Tensor, l: &Linear) -> Result<Tensor> {
        let m = x.shape().dims()[0];
        let n = l.weight.shape().dims()[1];
        let mut out = self.bf(&[m, n])?;
        {
            let mut g = GemmArgs::new(x, &l.weight, &mut out);
            g.policy = self.gemm.clone();
            g.weight_version = Some(WeightVersion::new(1));
            match &l.bias {
                Some(bias) => gemm_bias(&self.ctx, GemmBiasArgs { gemm: g, bias })?,
                None => gemm(&self.ctx, g)?,
            }
        }
        Ok(out)
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let out = self.bf(a.shape().dims())?;
        elementwise_add(&self.ctx, a, b, &out)?;
        Ok(out)
    }

    fn activate(&self, x: &Tensor, act: ElementwiseActivation) -> Result<Tensor> {
        let out = self.bf(x.shape().dims())?;
        elementwise_activation(&self.ctx, x, &out, act)?;
        Ok(out)
    }

    fn layer_norm(&self, x: &Tensor, n: &LayerNorm, eps: f32) -> Result<Tensor> {
        let out = self.bf(x.shape().dims())?;
        norm(&self.ctx, NormArgs::layer(x, &n.weight, &n.bias, &out, eps))?;
        Ok(out)
    }

    fn rms(&self, x: &Tensor, w: &Tensor, eps: f32, prep: &Prepared) -> Result<Tensor> {
        self.rms_rows(x, w, eps, &prep.zero_ids)
    }

    fn ones_for(&self, cols: usize) -> Result<&Tensor> {
        if cols == self.cfg.text.hidden {
            Ok(&self.ones_hidden)
        } else if cols == self.cfg.text.head_dim {
            Ok(&self.ones_head)
        } else if cols == self.cfg.expert.hidden {
            Ok(&self.ones_expert_hidden)
        } else if cols == self.cfg.expert.head_dim {
            Ok(&self.ones_expert_head)
        } else {
            Err(Error::Other(format!("no unit norm weight of width {cols}")))
        }
    }

    /// Weighted RMSNorm of `x [rows, cols]`. Official module: `bf16(x * rsqrt)` first, then `w * that`
    /// rounded again. The two roundings are composed from existing operators: unit-weight RMSNorm,
    /// then an elementwise product with the weight broadcast to every row (`bcast_ids` = `rows` zeros
    /// selecting the single row of the one-row weight table).
    fn rms_rows(&self, x: &Tensor, w: &Tensor, eps: f32, bcast_ids: &Tensor) -> Result<Tensor> {
        let rows = x.shape().dims()[0];
        let cols = w.shape().dims()[0];
        let unit = self.bf(x.shape().dims())?;
        norm(&self.ctx, NormArgs::rms(x, self.ones_for(cols)?, &unit, eps))?;
        let table = w.reshape(dims(&[1, cols]))?;
        let wide = self.gather_rows(&table, bcast_ids, rows)?;
        let out = self.bf(x.shape().dims())?;
        elementwise_mul(&self.ctx, &wide, &unit, &out)?;
        Ok(out)
    }

    /// Per-head Q/K RMSNorm of `x [tokens, heads, head_dim]`; returns `[tokens * heads, head_dim]`.
    fn qk_norm(&self, x: &Tensor, w: &Tensor, which: Qk, prep: &Prepared) -> Result<Tensor> {
        let ops = &prep.qk[which as usize];
        let rows = prep.tokens * ops.heads;
        let x2 = x.reshape(dims(&[rows, self.cfg.text.head_dim]))?;
        self.rms_rows(&x2, w, self.cfg.text.eps, &ops.zero_ids)
    }

    /// Official BF16 rotary embedding of normalized rows `n [tokens * heads, head_dim]`:
    /// `bf16(bf16(n * cos) + bf16(rotate_half(n) * sin))`, with `rotate_half(n) * sin` evaluated as
    /// `swap_halves(n) * [-sin, +sin]` (bit-identical, see `math::rope_operands_per_head`).
    /// Returns `[tokens, heads, head_dim]`.
    fn qk_rope(&self, n: &Tensor, which: Qk, prep: &Prepared) -> Result<Tensor> {
        let ops = &prep.qk[which as usize];
        let t = &self.cfg.text;
        let rows = prep.tokens * ops.heads;
        let halves = n.reshape(dims(&[rows * 2, t.head_dim / 2]))?;
        let swapped = self.gather_rows(&halves, &ops.swap_ids, rows * 2)?.reshape(dims(&[rows, t.head_dim]))?;
        let (p1, p2) = (self.bf(&[rows, t.head_dim])?, self.bf(&[rows, t.head_dim])?);
        elementwise_mul(&self.ctx, n, &ops.cos, &p1)?;
        elementwise_mul(&self.ctx, &swapped, &ops.sin, &p2)?;
        self.add(&p1, &p2)?.reshape(dims(&[prep.tokens, ops.heads, t.head_dim]))
    }

    fn staged_qk_norm_rope(
        &self, x: &Tensor, w: &Tensor, which: Qk, prep: &Prepared,
    ) -> Result<Option<Tensor>> {
        if self.ctx.caps().sm != 110 || self.cfg.text.head_dim != 128 {
            return Ok(None);
        }
        let ops = &prep.qk[which as usize];
        let flat = x.reshape(dims(&[prep.tokens * ops.heads, 128]))?;
        let out = self.bf(flat.shape().dims())?;
        if crate::cuda_molmoact2::backend::ops::rope::staged_rms_rope_128(
            &self.ctx, &flat, w, &ops.cos, &ops.sin, self.cfg.text.eps, &out,
        )? {
            return Ok(Some(out.reshape(x.shape().clone())?));
        }
        Ok(None)
    }

    /// Per-head Q/K norm followed by RoPE, preserving the official BF16 roundings.
    fn qk_norm_rope(&self, x: &Tensor, w: &Tensor, which: Qk, prep: &Prepared) -> Result<Tensor> {
        if let Some(out) = self.staged_qk_norm_rope(x, w, which, prep)? {
            return Ok(out);
        }
        let n = self.qk_norm(x, w, which, prep)?;
        self.qk_rope(&n, which, prep)
    }

    fn prefill_qk_norm_rope(
        &self,
        q: (&Tensor, &Tensor),
        k: (&Tensor, &Tensor),
        projections: [Option<CaptureCompletion>; 3],
        prep: &Prepared,
    ) -> Result<(Tensor, Tensor)> {
        let ordered = || Ok((
            self.qk_norm_rope(q.0, q.1, Qk::Query, prep)?,
            self.qk_norm_rope(k.0, k.1, Qk::Key, prep)?,
        ));
        let [Some(q_done), Some(k_done), Some(v_done)] = projections else {
            return ordered();
        };
        if q_done == k_done || q_done == v_done || k_done == v_done {
            return ordered();
        }
        // Record only the single-kernel staged path. Each norm reads its own
        // live projection and immutable weights/tables, and writes a distinct
        // live output without using arena or provider scratch.
        let Some(q_out) = self.staged_qk_norm_rope(q.0, q.1, Qk::Query, prep)? else {
            return ordered();
        };
        let q_norm_done = CaptureCompletion::current(&self.ctx)?;
        let Some(k_out) = self.staged_qk_norm_rope(k.0, k.1, Qk::Key, prep)? else {
            let n = self.qk_norm(k.0, k.1, Qk::Key, prep)?;
            return Ok((q_out, self.qk_rope(&n, Qk::Key, prep)?));
        };
        if let (Some(q_norm_done), Some(k_norm_done)) = (q_norm_done, CaptureCompletion::current(&self.ctx)?) {
            CaptureCompletion::record_projection_norm_join(
                &self.ctx, [q_done, k_done, v_done], [q_norm_done, k_norm_done],
            )?;
        }
        Ok((q_out, k_out))
    }

    fn gather_rows(&self, table: &Tensor, ids: &Tensor, rows: usize) -> Result<Tensor> {
        let cols = table.shape().dims()[1];
        let out = self.bf(&[rows, cols])?;
        embedding_gather(&self.ctx, table, ids, &out)?;
        Ok(out)
    }

    /// Rows `[start, start+n)` of `t` (any rank >= 2, leading dim = rows) as a view with `shape`.
    fn rows_view(&self, t: &Tensor, start: usize, n: usize, shape: &[usize]) -> Result<Tensor> {
        let d = t.shape().dims();
        let row_bytes = t.size_in_bytes() / d[0];
        let buf = io(CudaBuffer::from_tensor(t))?;
        io(io(buf.view(start * row_bytes, n * row_bytes))?.as_tensor(dims(shape), t.dtype()))
    }

    /// Concatenate row ranges of `t` into one tensor of shape `[total, tail...]`; a single range
    /// is returned as a view without copying.
    fn gather_ranges(&self, t: &Tensor, ranges: &[Range<usize>]) -> Result<Tensor> {
        let d = t.shape().dims();
        let tail = &d[1..];
        let shape_for = |n: usize| -> Vec<usize> { std::iter::once(n).chain(tail.iter().copied()).collect() };
        if let [r] = ranges {
            return self.rows_view(t, r.start, r.len(), &shape_for(r.len()));
        }
        let total: usize = ranges.iter().map(|r| r.len()).sum();
        let out = self.alloc(&shape_for(total), t.dtype())?;
        let row_bytes = t.size_in_bytes() / d[0];
        let src = io(CudaBuffer::from_tensor(t))?;
        let dst = io(CudaBuffer::from_tensor(&out))?;
        let mut at = 0usize;
        for r in ranges {
            let n = r.len() * row_bytes;
            let s = io(src.view(r.start * row_bytes, n))?;
            let dview = io(dst.view(at, n))?;
            io(dview.copy_from_device_async(&s, n, self.ctx.stream()))?;
            at += n;
        }
        Ok(out)
    }

    fn dense_attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, out: &mut Tensor, causal: bool) -> Result<()> {
        let mut args = AttentionArgs::new(q, k, v, out);
        if causal {
            args.mask = AttentionMask::Causal;
        }
        args.numerics = self.numerics;
        args.policy = self.attention.clone();
        attention(&self.ctx, args)
    }

    // ---------------------------------------------------------------- vision encoder

    /// uint8 RGB `[views, size, size, 3]` -> normalized BF16 patch rows `[views * patches, 3 * p * p]`,
    /// emitted per patch in `(c, dy, dx)` order (the checkpoint's patch weight is permuted to match).
    fn patchify(&self, rgb: &CudaBuffer) -> Result<Tensor> {
        let v = &self.cfg.vit;
        let side = self.cfg.patch_side();
        let (rows, patch_dim) = (NUM_VIEWS * side * side, v.patch_size * v.patch_size * 3);
        let mut patches = self.bf(&[rows, patch_dim])?;
        // The official GPU normalization multiplies by the FP32 reciprocal of 255 (see the module note).
        let mut args = GatherArgs::rgb_to_patches(
            rgb,
            &mut patches,
            GatherPatchGeometry { views: NUM_VIEWS, image_size: v.image_size, patch_size: v.patch_size, nhwc: true },
        );
        args.semantic = GatherSemantic::RgbToPatchesReciprocal;
        gather(&self.ctx, args)?;
        Ok(patches)
    }

    fn vision_residual_norm(&self, residual: &Tensor, delta: &Tensor, norm: &LayerNorm, eps: f32) -> Result<(Tensor, Tensor)> {
        let hidden = self.bf(residual.shape().dims())?;
        let normalized = self.bf(residual.shape().dims())?;
        fused_add_norm(&self.ctx, FusedAddNormArgs {
            input: delta,
            bias: None,
            residual,
            gate: None,
            hidden: &hidden,
            normalized: Some(&normalized),
            kind: NormKind::Layer,
            affine: Affine::Weight { weight: &norm.weight, bias: Some(&norm.bias), offset: false },
            quantized: None,
            numerics: NormNumerics::Flexible,
            bias_order: BiasOrder::SingleRound,
            eps,
        })?;
        Ok((hidden, normalized))
    }

    /// Returns the two selected ViT block outputs `[views * patches, hidden]` in concatenation order.
    fn vision(&self, rgb: &CudaBuffer) -> Result<Vec<Tensor>> {
        let patches = self.patchify(rgb)?;
        let v = &self.cfg.vit;
        let w = &self.weights;
        let side = self.cfg.patch_side();
        let rows = NUM_VIEWS * side * side;
        // Patch embedding rounds the linear output (with bias) to BF16, then the positional
        // embedding is added with a second rounding, as torch does.
        let projected = self.linear(&patches, &w.patch_embedding)?;
        let mut x = self.bf(&[rows, v.hidden])?;
        {
            let mut g = GatherArgs::new(GatherSemantic::BiasPosition, &projected, &mut x);
            g.position = Some(&w.positional_embedding);
            g.tokens_per_view = side * side;
            gather(&self.ctx, g)?;
        }
        let mut selected: Vec<Option<Tensor>> = vec![None; self.cfg.adapter.vit_layers.len()];
        let fuse_residuals = self.ctx.caps().sm == 110 && (rows, v.hidden) == (1458, 1152);
        let mut next_attention_input = None;
        for (i, blk) in w.vit.iter().enumerate() {
            let n1 = match next_attention_input.take() {
                Some(input) => input,
                None => self.layer_norm(&x, &blk.attention_norm, v.eps)?,
            };
            let a = match &blk.qkv {
                VitQkv::Packed(qkv) => {
                    let attention = w.vit_packed_attention.as_ref().ok_or_else(|| {
                        Error::Other("MolmoAct2 ViT: missing packed attention operator".into())
                    })?;
                    attention.run(&self.ctx, &self.linear(&n1, qkv)?)?
                }
                VitQkv::Separate([q, k, value]) => {
                    let shape = [NUM_VIEWS, side * side, v.heads, v.head_dim];
                    let q = self.linear(&n1, q)?.reshape(dims(&shape))?;
                    let k = self.linear(&n1, k)?.reshape(dims(&shape))?;
                    let value = self.linear(&n1, value)?.reshape(dims(&shape))?;
                    let mut output = self.bf(&shape)?;
                    self.dense_attention(&q, &k, &value, &mut output, false)?;
                    output
                }
            };
            let o = self.linear(&a.reshape(dims(&[rows, v.hidden]))?, &blk.wo)?;
            let (x1, n2) = if fuse_residuals {
                self.vision_residual_norm(&x, &o, &blk.ffn_norm, v.eps)?
            } else {
                let residual = self.add(&x, &o)?;
                let normalized = self.layer_norm(&residual, &blk.ffn_norm, v.eps)?;
                (residual, normalized)
            };
            let h = if let Some(up_gelu) = &w.vit_up_gelu {
                let bias = blk.w1.bias.as_ref().ok_or_else(|| {
                    Error::Other("MolmoAct2 ViT: missing FFN-up bias".into())
                })?;
                up_gelu.run(&self.ctx, &n2, &blk.w1.weight, bias)?
            } else {
                let h = self.linear(&n2, &blk.w1)?;
                self.activate(&h, ElementwiseActivation::GeluTanh)?
            };
            let m = self.linear(&h, &blk.w2)?;
            if let Some(next) = w.vit.get(i + 1).filter(|_| fuse_residuals) {
                let (residual, normalized) = self.vision_residual_norm(&x1, &m, &next.attention_norm, v.eps)?;
                x = residual;
                next_attention_input = Some(normalized);
            } else {
                x = self.add(&x1, &m)?;
            }
            for (slot, &layer) in self.cfg.adapter.vit_layers.iter().enumerate() {
                if layer == i {
                    selected[slot] = Some(x.clone());
                }
            }
        }
        selected
            .into_iter()
            .map(|s| s.ok_or_else(|| Error::Other("selected ViT layer was not executed".into())))
            .collect()
    }

    // ---------------------------------------------------------------- pooling + connector

    fn connector(&self, selected: &[Tensor], prep: &Prepared) -> Result<Tensor> {
        let (v, a) = (&self.cfg.vit, &self.cfg.adapter);
        let w = &self.weights;
        let patches = prep.maps.total_patches();
        let padded = patches.div_ceil(8) * 8;
        let heads = a.heads;
        // `[h_a; h_b; zero rows]` -> interleave -> `[padded, 2*hidden]` feature rows (a|b per patch).
        let stacked = concat_rows(&self.ctx, &concat_rows(&self.ctx, &selected[0], &selected[1])?, &prep.zero_vit_rows)?;
        let feats = self
            .gather_rows(&stacked, &prep.interleave_ids, 2 * padded)?
            .reshape(dims(&[padded, 2 * v.hidden]))?;

        // Masked-mean query: averaging matrix @ features (FP32 accumulate, one BF16 rounding).
        let mut query = self.bf(&[prep.maps.rows, 2 * v.hidden])?;
        {
            let mut g = GemmArgs::new(&prep.mean_matrix, &feats, &mut query);
            g.policy = self.gemm.clone();
            gemm(&self.ctx, g)?;
        }
        let rows = prep.maps.rows;
        let q = self.linear(&query, &w.pooling.wq)?;
        // K/V are projected once per patch row, then gathered per window; invalid window cells
        // repeat the valid ones so each row presents exactly its valid key set (see PoolingMaps).
        let k_all = self.linear(&feats, &w.pooling.wk)?;
        let v_all = self.linear(&feats, &w.pooling.wv)?;
        let k = self.gather_rows(&k_all, &prep.key_ids, rows * 4)?;
        let vv = self.gather_rows(&v_all, &prep.key_ids, rows * 4)?;
        let q4 = q.reshape(dims(&[rows, 1, heads, a.head_dim]))?;
        let k4 = k.reshape(dims(&[rows, 4, heads, a.head_dim]))?;
        let v4 = vv.reshape(dims(&[rows, 4, heads, a.head_dim]))?;
        let mut att = self.bf(&[rows, 1, heads, a.head_dim])?;
        self.dense_attention(&q4, &k4, &v4, &mut att, false)?;
        let pooled = self.linear(&att.reshape(dims(&[rows, a.hidden]))?, &w.pooling.wo)?;
        // Projector: w2(silu(w1 x) * w3 x), each step rounded to BF16 like torch.
        let gate = self.linear(&pooled, &w.projector.w1)?;
        let up = self.linear(&pooled, &w.projector.w3)?;
        self.linear(&silu_mul(&self.ctx, &gate, &up)?, &w.projector.w2)
    }

    // ---------------------------------------------------------------- embeddings

    fn embed(&self, connector: &Tensor, prep: &Prepared) -> Result<Tensor> {
        let tokens = prep.tokens;
        let wte = self.gather_rows(&self.weights.wte, &prep.token_ids, tokens)?;
        let table = concat_rows(&self.ctx, connector, &prep.zero_text_row)?;
        let image = self.gather_rows(&table, &prep.merge_ids, tokens)?;
        // `x[is_patch] += image_features`: one BF16 add; rows without an image feature add zero.
        self.add(&wte, &image)
    }

    // ---------------------------------------------------------------- VLM prefill

    fn prefill_attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, prep: &Prepared, out: &Tensor) -> Result<()> {
        let t = &self.cfg.text;
        let run_segment = |seg: &AttentionSegment| -> Result<()> {
            let tq = seg.queries.len();
            let qv = self.rows_view(q, seg.queries.start, tq, &[1, tq, t.heads, t.head_dim])?;
            let ks = self.gather_ranges(k, &seg.key_ranges)?;
            let vs = self.gather_ranges(v, &seg.key_ranges)?;
            let tk = ks.shape().dims()[0];
            let ks = ks.reshape(dims(&[1, tk, t.kv_heads, t.head_dim]))?;
            let vs = vs.reshape(dims(&[1, tk, t.kv_heads, t.head_dim]))?;
            let mut o = self.rows_view(out, seg.queries.start, tq, &[1, tq, t.heads, t.head_dim])?;
            self.dense_attention(&qv, &ks, &vs, &mut o, seg.kind == SegmentKind::Causal)
        };
        if let Some(op) = self.grouped_prefill.as_ref().filter(|_| prep.grouped_prefill) {
            // The three middle rows and the four grouped output ranges are disjoint.
            return op.run_with_middle(&self.ctx, [q, k, v], out, || run_segment(&prep.plan[2]));
        }
        prep.plan.iter().try_for_each(run_segment)
    }

    pub(in crate::cuda_molmoact2::model) fn prefill_range(
        &self,
        mut state: VlmState,
        prep: &Prepared,
        layers: Range<usize>,
    ) -> Result<(VlmState, Vec<LayerKv>)> {
        let t = &self.cfg.text;
        let tokens = prep.tokens;
        let mut kv = Vec::with_capacity(layers.len());
        let (last, preceding) = self.weights.blocks.split_last().ok_or_else(|| {
            Error::Other("MolmoAct2 prefill: missing final VLM block".into())
        })?;
        let include_last = layers.end == self.weights.blocks.len();
        for i in layers.start..layers.end.min(preceding.len()) {
            let blk = &preceding[i];
            let x = state.residual;
            let h = match state.normalized.take() {
                Some(normalized) => normalized,
                None => self.rms(&x, &blk.attn_norm, t.eps, prep)?,
            };
            let completion = || {
                if prep.grouped_prefill {
                    CaptureCompletion::current(&self.ctx)
                } else {
                    Ok(None)
                }
            };
            let q = self.linear(&h, &blk.q)?.reshape(dims(&[tokens, t.heads, t.head_dim]))?;
            let q_done = completion()?;
            let k = self.linear(&h, &blk.k)?.reshape(dims(&[tokens, t.kv_heads, t.head_dim]))?;
            let k_done = completion()?;
            let v = self.linear(&h, &blk.v)?.reshape(dims(&[tokens, t.kv_heads, t.head_dim]))?;
            let v_done = completion()?;
            let (q_out, k_out) = self.prefill_qk_norm_rope(
                (&q, &blk.q_norm), (&k, &blk.k_norm), [q_done, k_done, v_done], prep,
            )?;
            let attn = self.bf(&[tokens, t.heads, t.head_dim])?;
            if prep.has_padding {
                // Invalid positions are not queries of any segment; define their attention output as
                // zero (finite) rather than leaving device memory undefined. The official masked
                // attention gives such rows an arbitrary/NaN-prone value; they are masked out of the
                // action expert's context either way.
                io(io(CudaBuffer::from_tensor(&attn))?.zero_async(self.ctx.stream()))?;
            }
            self.prefill_attention(&q_out, &k_out, &v, prep, &attn)?;
            let o = self.linear(&attn.reshape(dims(&[tokens, t.heads * t.head_dim]))?, &blk.attn_out)?;
            let separate = || -> Result<_> {
                let residual = self.add(&x, &o)?;
                let normalized = self.rms(&residual, &blk.ff_norm, t.eps, prep)?;
                Ok((residual, normalized))
            };
            let dense = |weights: &DenseVlmMlp| -> Result<_> {
                let (residual, n) = separate()?;
                let gate = self.linear(&n, &weights.gate)?;
                let up = self.linear(&n, &weights.up)?;
                Ok((residual, self.linear(&silu_mul(&self.ctx, &gate, &up)?, &weights.down)?))
            };
            let next = &self.weights.blocks[i + 1];
            state = match &blk.mlp {
                VlmMlp::Dense(weights) => {
                    let (residual, down) = dense(weights)?;
                    VlmState::from_residual(self.add(&residual, &down)?)
                }
                VlmMlp::Planar(weights) if prep.planar_vlm_blocks > 0 => {
                    let op = self.weights.vlm_planar.as_ref().ok_or_else(|| {
                        Error::Other("MolmoAct2 VLM: missing planar SwiGLU operator".into())
                    })?;
                    if t.eps == 1.0e-6 {
                        let (residual, down) = op.run_residual_rms(&self.ctx, &x, &o, &blk.ff_norm, t.eps, weights)?;
                        // The next block needs both the rounded residual and its attention input.
                        // The segmented graph carries both across the same VLM child edge.
                        let (residual, normalized) = op.residual_rms(&self.ctx, &residual, &down, &next.attn_norm, t.eps)?;
                        VlmState { residual, normalized: Some(normalized) }
                    } else {
                        let (residual, n) = separate()?;
                        let down = op.run(&self.ctx, &n, weights)?;
                        VlmState::from_residual(self.add(&residual, &down)?)
                    }
                }
                VlmMlp::Planar(weights) => {
                    let scratch = prep.dense_vlm_fallback.as_ref().ok_or_else(|| {
                        Error::Other("MolmoAct2 VLM: missing scratch for packed SwiGLU fallback".into())
                    })?;
                    let (residual, n) = separate()?;
                    let down = scratch.run(&self.ctx, &n, weights, &self.gemm)?;
                    VlmState::from_residual(self.add(&residual, &down)?)
                }
            };
            kv.push(LayerKv { key: k_out, value: v });
        }
        if include_last {
            // The action expert consumes the final block's K/V, formed before attention and the MLP.
            let h = match state.normalized.take() {
                Some(normalized) => normalized,
                None => self.rms(&state.residual, &last.attn_norm, t.eps, prep)?,
            };
            let k = self.linear(&h, &last.k)?.reshape(dims(&[tokens, t.kv_heads, t.head_dim]))?;
            let v = self.linear(&h, &last.v)?.reshape(dims(&[tokens, t.kv_heads, t.head_dim]))?;
            let key = self.qk_norm_rope(&k, &last.k_norm, Qk::Key, prep)?;
            kv.push(LayerKv { key, value: v });
        }
        Ok((state, kv))
    }

    pub(in crate::cuda_molmoact2::model) fn encode_prefix(&self, rgb: &CudaBuffer, prep: &Prepared) -> Result<Tensor> {
        let selected = self.vision(rgb)?;
        let connector = self.connector(&selected, prep)?;
        self.embed(&connector, prep)
    }

    /// Vision encoder -> pooling connector -> embedding merge -> 36-layer prefill.
    pub fn encode(&self, rgb: &CudaBuffer, prep: &Prepared) -> Result<Vec<LayerKv>> {
        let x = self.encode_prefix(rgb, prep)?;
        let state = VlmState::from_residual(x);
        let (_, kv) = self.prefill_range(state, prep, 0..self.weights.blocks.len())?;
        Ok(kv)
    }
}
